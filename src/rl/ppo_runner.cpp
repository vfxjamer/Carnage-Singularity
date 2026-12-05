// buta-ppo/src/rl/ppo_runner.cpp
#include "ppo_runner.hpp"
#include "rollout_buffer.hpp"
#include "opponent_pool.hpp"
#include "env/vec_env.hpp"
#include "platform/cpu.hpp"
#include "platform/process.hpp"
#include "util/event_file_writer.hpp"
#include "util/file_utils.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <limits>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <ctime>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace buta_ppo::rl {

namespace {
// File names inside each `<bot name>_<steps>/` checkpoint directory.
constexpr const char* MODEL_FILE = "model.pt";
constexpr const char* OPTIMIZER_FILE = "optimizer.pt";
// Suffix of the PFSP pool's directory, `<bot name>_pool/`, next to the checkpoints.
// Checkpoint loading skips it, since "pool" isn't a step count.
constexpr const char* POOL_DIR_SUFFIX = "_pool";
// Suffix of the Evaluation pool's directory.
constexpr const char* EVAL_DIR_SUFFIX = "_eval";

void append_csv_rows(const fs::path& path, const std::string& header, const std::string& rows) {
    if (rows.empty()) return;
    std::error_code ec;
    if (!path.parent_path().empty()) {
        fs::create_directories(path.parent_path(), ec);
    }
    const bool write_header = !fs::exists(path, ec) || fs::file_size(path, ec) == 0;
    std::ofstream out(path, std::ios::app);
    if (!out) return;
    if (write_header) {
        out << header;
    }
    out << rows;
    out.flush();
}

/**
 * @brief Converts an episode limit in seconds to physics ticks, 120 per second. 0 stays 0, which turns it off.
 *
 * @throws std::invalid_argument If the limit is negative, not finite, too large, or shorter than one tick.
 */
int limit_ticks(float seconds, const std::string& name) {
    constexpr double TICKS_PER_SECOND = 120.0;
    if (!std::isfinite(seconds) || seconds < 0.0f) {
        throw std::invalid_argument(name + " must be finite and at least 0 (0 turns it off).");
    }
    const double ticks = std::round(static_cast<double>(seconds) * TICKS_PER_SECOND);
    if (ticks > static_cast<double>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(name + " is too large. Set it to 0 to turn the limit off.");
    }
    if (seconds > 0.0f && ticks == 0.0) {
        throw std::invalid_argument(name + " must be 0 (off) or at least one physics tick, 1/120 of a second.");
    }
    return static_cast<int>(ticks);
}

/**
 * @brief The newest `<bot name>_<steps>/` directory in `dir` that contains a model, and its steps.
 */
std::optional<std::pair<fs::path, int64_t>> find_latest_checkpoint(const std::string& dir, const std::string& bot_name) {
    if (!fs::exists(dir)) return std::nullopt;

    std::optional<std::pair<fs::path, int64_t>> latest;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (!entry.is_directory() || !fs::exists(entry.path() / MODEL_FILE)) continue;

        const std::string name = entry.path().filename().string();
        const size_t delim_pos = name.find_last_of('_');
        if (delim_pos == std::string::npos || name.substr(0, delim_pos) != bot_name) continue;

        // The whole suffix must be the step count, so in-progress `<bot name>_<steps>.tmp` saves are skipped.
        int64_t steps = 0;
        const char* first = name.data() + delim_pos + 1;
        const char* last = name.data() + name.size();
        const auto [ptr, ec] = std::from_chars(first, last, steps);
        if (ec != std::errc{} || ptr != last || first == last) continue;

        if (!latest || steps > latest->second) {
            latest = {entry.path(), steps};
        }
    }
    return latest;
}
} // namespace

int64_t latest_checkpoint_steps(const std::string& dir, const std::string& bot_name) {
    const auto latest = find_latest_checkpoint(dir, bot_name);
    return latest ? latest->second : 0;
}

size_t learner_agents_for(size_t envs, const RunnerConfig& config) {
    const std::vector<size_t> counts = compute_env_counts(envs, config.match_distributions);
    size_t learners = 0;
    for (size_t d = 0; d < counts.size(); d++) {
        const MatchDistribution& dist = config.match_distributions[d];
        // As VecEnv assigns them: a share of the even-team envs, where the past version plays one team.
        size_t opponent_envs = 0;
        if (config.pfsp_cfg.enabled() && !config.render && dist.blue_players == dist.orange_players) {
            opponent_envs = static_cast<size_t>(std::lround(config.pfsp_cfg.envs * static_cast<float>(counts[d])));
        }
        learners += counts[d] * dist.total_players() - opponent_envs * dist.blue_players;
    }
    return learners;
}

size_t RunnerConfig::total_envs() const {
    if (num_envs > 0) return num_envs;
    if (target_steps_per_agent == 0) {
        throw std::invalid_argument("Set num_envs or target_steps_per_agent, since both are 0.");
    }

    // Steps per agent only shrink as envs grow, so stop once they fall below a tenth of the target.
    size_t best = 2;
    double best_error = std::numeric_limits<double>::infinity();
    for (size_t envs = 2; envs < 1'000'000; envs++) {
        const size_t learners = learner_agents_for(envs, *this);
        if (learners == 0) continue;
        const double steps_per_agent = static_cast<double>(target_steps_per_update) / static_cast<double>(learners);
        const double error = std::abs(std::log(steps_per_agent / static_cast<double>(target_steps_per_agent)));
        if (error < best_error) {
            best_error = error;
            best = envs;
        }
        if (steps_per_agent < 0.1 * static_cast<double>(target_steps_per_agent)) break;
    }
    return best;
}

PPORunner::PPORunner(const RunnerConfig& config) : PPORunner(config, false) {}

PPORunner::PPORunner(const RunnerConfig& config, bool benchmark_child)
    : config_(config), device_(torch::cuda::is_available() ? torch::Device(torch::kCUDA, 0) : torch::Device(torch::kCPU)),
      offload_device_(device_), buffer_device_(device_), benchmark_child_(benchmark_child) {
    // Training runs at full speed even while another window is in front, and the main thread isn't held up by the
    // workers it wakes.
    platform::reduce_power_throttling();
    platform::disable_priority_boost();

    if (torch::cuda::is_available()) {
        if (config_.use_dual_gpu && torch::cuda::device_count() >= 2 && !benchmark_child_ && !config_.render) {
            offload_device_ = torch::Device(torch::kCUDA, 1);
        }
        if (!benchmark_child_) {
            std::cout << "CUDA detected. Running learner on " << device_;
            if (offload_device_ != device_) {
                std::cout << " + data-parallel training & PFSP offload on " << offload_device_;
            }
            std::cout << ".\n";
        }
        at::globalContext().setUserEnabledCuDNN(true);
        at::globalContext().setBenchmarkCuDNN(true);

        // TF32 matmuls for the fp32 rollout inference (training matmuls run in bf16 under autocast).
        // TF32 keeps fp32 range and accumulation with a 10-bit mantissa, still above bf16's 7.
        at::globalContext().setAllowTF32CuBLAS(true);
    } else {
        throw std::runtime_error("CUDA not found. CPU is currently not supported.");
    }

    if (config_.benchmark && config_.render) {
        throw std::invalid_argument("benchmark and render can't both be set.");
    }
    if (config_.calibrate_nexto_ladder && (config_.benchmark || config_.render)) {
        throw std::invalid_argument("calibrate_nexto_ladder can't be set with benchmark or render.");
    }

    // A benchmark runner's config was already checked by the benchmark that made it.
    if (!benchmark_child_) {
        validate_rewards();
        validate_metrics();
        validate_cpu_pinning();
    }

    // A run name is a directory under logs/, which TensorBoard shows as the run.
    const fs::path run_name(config_.run_name);
    if (run_name.is_absolute() || std::any_of(run_name.begin(), run_name.end(), [](const fs::path& p) { return p == ".."; })) {
        throw std::invalid_argument("run_name must be a relative path inside logs/, without '..': \"" + config_.run_name + "\".");
    }

    // Converted before the benchmark returns below, so a bad value fails once here instead of in every candidate.
    episode_limits_ = {limit_ticks(config_.no_touch_timeout_seconds, "no_touch_timeout_seconds"),
                       limit_ticks(config_.episode_time_limit_seconds, "episode_time_limit_seconds")};
    if (!benchmark_child_ && episode_limits_.no_touch_ticks > 0 && episode_limits_.time_limit_ticks > 0 &&
        episode_limits_.no_touch_ticks > episode_limits_.time_limit_ticks) {
        warn("no_touch_timeout_seconds is longer than episode_time_limit_seconds, so it never ends an episode.",
             "No-touch timeout unused");
    }

    // Resolve the automatic env and thread counts once, so everything after sees the actual values.
    // Nothing is pinned yet, so the allowed CPUs are the whole process's.
    allowed_cpus_ = platform::allowed_cpus().size();
    if (!config_.render) {
        config_.num_envs = config_.total_envs();
        // Unpinned, one CPU is left for the main thread, which is slower when it has to share every CPU with workers.
        if (config_.num_threads == 0) {
            config_.num_threads = config_.worker_cpus.empty() ? std::max<size_t>(1, allowed_cpus_ - 1) : config_.worker_cpus.size();
        }

        // Evaluation rates every even layout trained on, unless the team sizes are set.
        EvalConfig& eval = config_.eval_cfg;
        if (eval.enabled() && eval.team_sizes.empty()) {
            for (const MatchDistribution& dist : config_.match_distributions) {
                if (dist.weight > 0.0f && dist.blue_players == dist.orange_players) {
                    eval.team_sizes.push_back(dist.blue_players);
                }
            }
            if (eval.team_sizes.empty()) {
                throw std::invalid_argument("Evaluation needs even teams to rate. Set eval_cfg.team_sizes, or turn "
                                            "evaluation off with eval_cfg.steps_per_eval = 0.");
            }
            std::sort(eval.team_sizes.begin(), eval.team_sizes.end());
            eval.team_sizes.erase(std::unique(eval.team_sizes.begin(), eval.team_sizes.end()), eval.team_sizes.end());
        }
    }

    // The benchmark builds a runner for each config it measures instead. A ladder calibration only needs the threads.
    if ((config_.benchmark && !benchmark_child_) || config_.calibrate_nexto_ladder) {
        return;
    }

    setup_dimensions_and_buffers();
}

PPORunner::~PPORunner() = default;

std::string PPORunner::log_dir() const {
    return config_.run_name.empty() ? "logs" : (fs::path("logs") / config_.run_name).string();
}

int64_t PPORunner::load_latest_checkpoint(const std::string& dir) {
    if (!fs::exists(dir)) {
        fs::create_directories(dir);
        return 0;
    }

    const auto latest = find_latest_checkpoint(dir, config_.bot_name);
    if (!latest) {
        std::cout << "No valid checkpoints found for bot '" << config_.bot_name << "'. Starting fresh training.\n";
        return 0;
    }
    const auto& [latest_dir, max_steps] = *latest;

    const std::string model_path = (latest_dir / MODEL_FILE).string();
    const ModelConfig current = model_config();

    // Checkpoints saved before models stored their config only get the weight check below.
    const std::optional<ModelConfig> saved = read_model_config(model_path);
    if (saved && (saved->network != current.network || saved->max_players_per_team != current.max_players_per_team)) {
        throw std::runtime_error("Could not resume from the latest checkpoint, " + model_path + ". It was trained with\n  " +
                                 describe_model_config(*saved) + "\nbut the config gives\n  " +
                                 describe_model_config(current) + "\nA changed obs_size or action_size means the obs "
                                 "builder or action parser changed. Change bot_name or move the checkpoint out of " +
                                 dir + " to start fresh.");
    }
    if (saved && saved->ticks_per_step != current.ticks_per_step) {
        warn("The latest checkpoint was trained with ticks_per_step " + std::to_string(saved->ticks_per_step) +
             ", but the config gives " + std::to_string(current.ticks_per_step) + ". Training continues with " +
             std::to_string(current.ticks_per_step) + ", and checkpoints from now on store it.",
             "ticks_per_step changed");
    }

    try {
        actor_critic_->load_weights(model_path);
    } catch (const std::runtime_error& e) {
        throw std::runtime_error(std::string("Could not resume from the latest checkpoint: ") + e.what() +
                                 ". A changed network config (ac_cfg layers or layer norm), max_players_per_team or "
                                 "obs builder makes old checkpoints unusable. Change bot_name or move the checkpoint "
                                 "out of " + dir + " to start fresh.");
    }
    std::cout << "Latest Model Found: " << latest_dir.string() << " (Lifetime Steps: " << max_steps << ")\n";

    const fs::path optimizer_path = latest_dir / OPTIMIZER_FILE;
    if (!fs::exists(optimizer_path)) {
        std::cout << "No optimizer state found. Starting with a fresh optimizer.\n";
    } else if (trainer_->load_optimizer(optimizer_path.string())) {
        std::cout << "Optimizer state restored.\n";
    } else {
        warn("The checkpoint's optimizer state could not be used, see above. Starting with a fresh optimizer.",
             "Fresh optimizer");
    }
    return max_steps;
}

void PPORunner::validate_rewards() {
    // Only layouts that get envs matter.
    size_t largest_team = 0;
    bool has_empty_team = false;
    for (const auto& dist : config_.match_distributions) {
        if (dist.weight <= 0.0f) continue;
        largest_team = std::max({largest_team, dist.blue_players, dist.orange_players});
        has_empty_team |= dist.blue_players == 0 || dist.orange_players == 0;
    }

    for (const std::string& warning : reward::validate_reward_entries(config_.reward_entries, largest_team, has_empty_team)) {
        warn(warning, "Reward config");
    }
}

void PPORunner::validate_metrics() {
    std::vector<std::pair<size_t, size_t>> layouts;
    for (const auto& dist : config_.match_distributions) {
        if (dist.weight > 0.0f) layouts.emplace_back(dist.blue_players, dist.orange_players);
    }
    for (const std::string& warning : metric::validate_metric_entries(config_.metric_entries, config_.metric_env_share, layouts)) {
        warn(warning, "Metric config");
    }
}

void PPORunner::validate_cpu_pinning() {
    // Runs before any thread is pinned, so the allowed CPUs are the whole process's, e.g. as limited by `taskset`.
    platform::validate_cpus(config_.main_thread_cpus, "main_thread_cpus");
    platform::validate_cpus(config_.worker_cpus, "worker_cpus");

    for (const int cpu : config_.main_thread_cpus) {
        if (std::find(config_.worker_cpus.begin(), config_.worker_cpus.end(), cpu) != config_.worker_cpus.end()) {
            warn("main_thread_cpus and worker_cpus share CPU " + std::to_string(cpu)
                 + ", so the env workers can take turns with the main thread on it.", "Main thread shares CPU " + std::to_string(cpu));
            break;
        }
    }
}

void PPORunner::setup_dimensions_and_buffers() {

    if (config_.render) {
        config_.num_envs = 1;
        config_.num_threads = 1;
        config_.num_minibatches = 1;
    }

    vec_env_ = std::make_unique<env::VecEnv>(
        config_.total_envs(),
        config_.match_distributions,
        (config_.render && !config_.render_setter_distributions.empty()) ? config_.render_setter_distributions
                                                                          : config_.setter_distributions,
        config_.reward_entries,
        config_.metric_entries,
        config_.num_threads, 
        config_.ticks_per_step, 
        episode_limits_,
        config_.max_players_per_team,
        config_.render,
        config_.pfsp_cfg,
        config_.worker_cpus,
        config_.render_external_bots,
        config_.metric_env_share
    );

    total_agents_ = vec_env_->get_total_agents();
    learner_agents_ = vec_env_->get_learner_agents();
    obs_size_ = vec_env_->get_single_obs_size();
    const size_t action_space_size = vec_env_->get_action_space_size();

    if (config_.render) {
        config_.target_steps_per_update = learner_agents_;
    }

    // Every minibatch must be the same size for the captured training graph, so the buffer grows until the
    // minibatches divide its steps. That's usually a step or two, but some minibatch counts need many more.
    buffer_size_ = (config_.target_steps_per_update + learner_agents_ - 1) / learner_agents_;
    const size_t target_buffer_size = buffer_size_;
    while ((buffer_size_ * learner_agents_) % config_.num_minibatches != 0) {
        buffer_size_++;
    }
    if (!benchmark_child_ && buffer_size_ * 20 > target_buffer_size * 21) {
        // The minibatch count closest to the configured one that needs no growth. 1 always qualifies.
        const size_t target_steps = target_buffer_size * learner_agents_;
        const size_t requested = config_.num_minibatches;
        const auto distance = [requested](size_t m) { return m > requested ? m - requested : requested - m; };
        size_t suggested = 1;
        for (size_t m = 2; m <= 2 * requested; m++) {
            if (target_steps % m == 0 && distance(m) < distance(suggested)) suggested = m;
        }
        std::ostringstream growth;
        growth << std::fixed << std::setprecision(1)
               << 100.0 * static_cast<double>(buffer_size_ - target_buffer_size) / static_cast<double>(target_buffer_size);
        warn("num_minibatches = " + std::to_string(config_.num_minibatches) + " doesn't divide the steps per update "
             "evenly, so each agent's steps per update grew from " + std::to_string(target_buffer_size) + " to " +
             std::to_string(buffer_size_) + " (+" + growth.str() + "% steps, time and memory per update). "
             "num_minibatches = " + std::to_string(suggested) + " would keep " + std::to_string(target_buffer_size) + ".",
             "Steps per update +" + growth.str() + "%");
    }

    // Initialize staging buffers for deferred truncation critic forward pass.
    // Reserve about 2× the rows a typical update stages; vectors keep capacity after clear(), so a larger update grows them once.
    deferred_idx_.reserve(2 * learner_agents_);
    deferred_obs_.reserve(2 * learner_agents_ * obs_size_);

    total_steps_per_update_ = static_cast<int64_t>(buffer_size_ * learner_agents_);
    config_.ppo_cfg.mini_batch_size = total_steps_per_update_ / static_cast<int64_t>(config_.num_minibatches);

    if (!benchmark_child_ && !config_.render) {
        std::cout << "Envs: " << config_.num_envs << " (" << learner_agents_ << " learner agents, " << buffer_size_
                  << " steps each per update), worker threads: " << config_.num_threads << "\n";
        // Only when metric options are in use, so other configs print as before.
        const bool options_used = config_.metric_env_share < 1.0f ||
            std::any_of(config_.metric_entries.begin(), config_.metric_entries.end(), [](const metric::MetricEntry& e) {
                return !e.options.layouts.empty() || e.options.env_share.has_value();
            });
        if (options_used) {
            const auto s = vec_env_->get_metric_sampling();
            std::cout << "Metrics: " << config_.metric_entries.size() << " entries, computed in " << s.measuring_envs
                      << " of " << config_.num_envs << " envs (" << s.min_active << "-" << s.max_active
                      << " entries per env), metric_env_share " << config_.metric_env_share << "\n";
        }
    }

    config_.ac_cfg.obs_size = static_cast<int64_t>(obs_size_);
    config_.ac_cfg.action_size = static_cast<int64_t>(action_space_size);
    
    actor_critic_ = ActorCritic(config_.ac_cfg);
    actor_critic_->to(device_);

    ActorCritic replica_ac{nullptr};
    if (offload_device_.is_cuda() && offload_device_ != device_) {
        c10::cuda::OptionalCUDAGuard sec_guard(offload_device_);
        replica_ac = ActorCritic(config_.ac_cfg);
        replica_ac->to(offload_device_);
    }

    trainer_ = std::make_unique<PPOTrainer>(
        config_.ppo_cfg, actor_critic_, device_, !benchmark_child_, replica_ac, offload_device_
    );

    // Opponent slots only run inference, so their weights never need gradients (placed on offload_device_).
    {
        c10::cuda::OptionalCUDAGuard offload_guard(offload_device_.is_cuda() ? std::optional<c10::Device>(offload_device_) : std::nullopt);
        for (size_t slot = 0; slot < vec_env_->get_num_opponent_slots(); slot++) {
            ActorCritic opponent(config_.ac_cfg);
            opponent->to(offload_device_);
            for (auto& param : opponent->parameters()) {
                param.requires_grad_(false);
            }
            opponent_slots_.push_back(opponent);
            opponent_streams_.push_back(at::cuda::getStreamFromPool());
        }
    }
    if (!opponent_slots_.empty()) {
        opponent_pool_ = std::make_unique<OpponentPool>(config_.pfsp_cfg, model_config());
        loaded_slot_steps_.assign(opponent_slots_.size(), -2);
    }

    // Setup gauntlet for evaluation.
    if (config_.eval_cfg.enabled() && !config_.render && !benchmark_child_) {
        gauntlet_ = std::make_unique<Gauntlet>(config_.eval_cfg, model_config(), config_.eval_cfg.team_sizes,
                                               config_.num_threads, config_.worker_cpus, device_);
    }

    buffer_ = std::make_unique<RolloutBuffer>(
        buffer_size_, learner_agents_, obs_size_, action_space_size, buffer_device_
    );

    // Actions cover every row, since VecEnv reads each agent's action from its row.
    const int64_t t_agents = static_cast<int64_t>(total_agents_);
    const int64_t l_agents = static_cast<int64_t>(learner_agents_);
    const auto cpu_int_opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true);
    actions_cpu_ = torch::empty({t_agents}, cpu_int_opts);

    const auto float_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
    const auto bool_opts = torch::TensorOptions().dtype(torch::kBool).device(device_);
    const auto buf_float_opts = torch::TensorOptions().dtype(torch::kFloat32).device(buffer_device_);
    const auto offload_float_opts = torch::TensorOptions().dtype(torch::kFloat32).device(offload_device_);
    step_obs_gpu_ = torch::empty({l_agents, static_cast<int64_t>(obs_size_)}, float_opts);
    step_masks_gpu_ = torch::empty({l_agents, static_cast<int64_t>(action_space_size)}, float_opts);
    step_masks_bool_gpu_ = torch::empty({l_agents, static_cast<int64_t>(action_space_size)}, bool_opts);
    step_rewards_gpu_ = torch::empty({l_agents}, buf_float_opts);
    step_term_gpu_ = torch::empty({l_agents}, buf_float_opts);
    step_trunc_gpu_ = torch::empty({l_agents}, buf_float_opts);
    step_dones_gpu_ = torch::empty({l_agents}, buf_float_opts);

    const int64_t o_agents = t_agents - l_agents;
    opp_obs_gpu_ = torch::empty({o_agents, static_cast<int64_t>(obs_size_)}, offload_float_opts);
    opp_masks_gpu_ = torch::empty({o_agents, static_cast<int64_t>(action_space_size)}, offload_float_opts);
}

void PPORunner::setup_rollout_groups(const torch::Tensor& obs, const torch::Tensor& masks) {
    rollout_groups_.clear();
    for (const env::EnvGroup& env_group : vec_env_->get_groups()) {
        auto group = std::make_unique<RolloutGroup>();
        const auto begin = static_cast<int64_t>(env_group.learner_begin);
        const auto count = static_cast<int64_t>(env_group.learner_count());
        group->learner_begin = begin;
        group->learner_count = count;

        group->obs_src = obs.narrow(0, begin, count);
        group->masks_src = masks.narrow(0, begin, count);
        group->actions_cpu = actions_cpu_.narrow(0, begin, count);
        group->obs_gpu = step_obs_gpu_.narrow(0, begin, count);
        group->masks_gpu = step_masks_gpu_.narrow(0, begin, count);
        group->masks_bool_gpu = step_masks_bool_gpu_.narrow(0, begin, count);
        group->rewards_gpu = step_rewards_gpu_.narrow(0, begin, count);
        group->term_gpu = step_term_gpu_.narrow(0, begin, count);
        group->trunc_gpu = step_trunc_gpu_.narrow(0, begin, count);
        group->dones_gpu = step_dones_gpu_.narrow(0, begin, count);
        group->buffer_step_gpu = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).device(buffer_device_));

        int64_t group_opp_begin = -1;
        int64_t group_opp_end = -1;
        for (const env::RowRange& rows : env_group.opponent_slots) {
            const auto opp_begin = static_cast<int64_t>(rows.begin);
            const auto opp_count = static_cast<int64_t>(rows.count);
            if (opp_count > 0) {
                group->has_opponents = true;
                if (group_opp_begin < 0) {
                    group_opp_begin = opp_begin;
                    group_opp_end = opp_begin + opp_count;
                } else {
                    TORCH_CHECK(opp_begin == group_opp_end, "Expected contiguous opponent rows within EnvGroup.");
                    group_opp_end += opp_count;
                }
            }
            const int64_t staging_begin = opp_begin - static_cast<int64_t>(learner_agents_);
            group->opponents.push_back({
                obs.narrow(0, opp_begin, opp_count),
                masks.narrow(0, opp_begin, opp_count),
                opp_obs_gpu_.narrow(0, staging_begin, opp_count),
                opp_masks_gpu_.narrow(0, staging_begin, opp_count),
                actions_cpu_.narrow(0, opp_begin, opp_count)
            });
        }
        if (group->has_opponents) {
            const int64_t opp_total = group_opp_end - group_opp_begin;
            const int64_t all_staging_begin = group_opp_begin - static_cast<int64_t>(learner_agents_);
            group->all_opp_obs_src = obs.narrow(0, group_opp_begin, opp_total);
            group->all_opp_masks_src = masks.narrow(0, group_opp_begin, opp_total);
            group->all_opp_obs_gpu = opp_obs_gpu_.narrow(0, all_staging_begin, opp_total);
            group->all_opp_masks_gpu = opp_masks_gpu_.narrow(0, all_staging_begin, opp_total);
            group->all_opp_actions_cpu = actions_cpu_.narrow(0, group_opp_begin, opp_total);
        }

        rollout_groups_.push_back(std::move(group));
    }
}

void PPORunner::load_opponent_slot(size_t slot, const std::vector<torch::Tensor>& params) {
    c10::cuda::OptionalCUDAGuard offload_guard(offload_device_.is_cuda() ? std::optional<c10::Device>(offload_device_) : std::nullopt);
    const std::vector<torch::Tensor> slot_params = opponent_slots_.at(slot)->parameters();
    TORCH_CHECK(slot_params.size() == params.size(), "Opponent weights don't match the network config.");

    torch::NoGradGuard no_grad;
    for (size_t i = 0; i < params.size(); i++) {
        if (!params[i].defined()) continue;
        TORCH_CHECK(slot_params[i].sizes() == params[i].sizes(), "Opponent weights don't match the network config.");
        if (params[i].device() == offload_device_) {
            slot_params[i].copy_(params[i], true);
        } else {
            slot_params[i].copy_(params[i].to(offload_device_), false);
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> PPORunner::inference_graph_logic(RolloutGroup& group) {
    group.obs_gpu.copy_(group.obs_src, true);
    group.masks_gpu.copy_(group.masks_src, true);
    group.masks_bool_gpu.copy_(group.masks_gpu, true);

    torch::Tensor actions, log_probs, values;
    {
        AmpAutocastGuard amp_guard(device_);
        std::tie(actions, log_probs, values) = actor_critic_->get_action_and_value(group.obs_gpu, group.masks_bool_gpu);
    }

    // Non-blocking, since synchronizing isn't allowed during capture. `infer_group` syncs after replay.
    group.actions_cpu.copy_(actions.to(torch::kInt32), true);

    return { actions, log_probs, values.squeeze(-1) };
}

void PPORunner::unified_opponent_inference_graph_logic(RolloutGroup& group) {
    AmpAutocastGuard amp_guard(offload_device_);
    group.all_opp_obs_gpu.copy_(group.all_opp_obs_src, true);
    group.all_opp_masks_gpu.copy_(group.all_opp_masks_src, true);
    const torch::Tensor opp_actions = opponent_slots_[0]->sample_action(group.all_opp_obs_gpu, group.all_opp_masks_gpu);
    group.all_opp_actions_cpu.copy_(opp_actions.to(torch::kInt32), true);
}

void PPORunner::opponent_inference_graph_logic(RolloutGroup& group) {
    // Copy the group's entire opponent slice in 2 contiguous H2D DMAs instead of per-slot fragmented copies.
    group.all_opp_obs_gpu.copy_(group.all_opp_obs_src, true);
    group.all_opp_masks_gpu.copy_(group.all_opp_masks_src, true);

    const at::cuda::CUDAStream opp_main_stream = at::cuda::getCurrentCUDAStream();
    at::cuda::CUDAEvent fork;
    fork.record(opp_main_stream);

    for (size_t slot = 0; slot < group.opponents.size(); slot++) {
        RolloutGroup::OpponentRows& opp = group.opponents[slot];
        if (opp.obs_src.size(0) == 0) continue;

        const at::cuda::CUDAStream slot_stream = opponent_streams_[slot];
        fork.block(slot_stream);
        {
            at::cuda::CUDAStreamGuard stream_guard(slot_stream);
            AmpAutocastGuard amp_guard(offload_device_);
            const torch::Tensor opp_actions = opponent_slots_[slot]->sample_action(opp.obs_gpu, opp.masks_gpu);
            opp.actions_cpu.copy_(opp_actions.to(torch::kInt32), true);
        }

        at::cuda::CUDAEvent join;
        join.record(slot_stream);
        join.block(opp_main_stream);
    }
}

void PPORunner::infer_group(RolloutGroup& group, const torch::Tensor& obs, const torch::Tensor& masks) {
    if (!group.captured) {
        c10::cuda::OptionalCUDAGuard dev_guard(device_.is_cuda() ? std::optional<c10::Device>(device_) : std::nullopt);
        at::cuda::CUDAStream capture_stream = at::cuda::getStreamFromPool();
        {
            at::cuda::CUDAEvent ready;
            ready.record(at::cuda::getCurrentCUDAStream());
            ready.block(capture_stream);
        }
        {
            at::cuda::CUDAStreamGuard stream_guard(capture_stream);
            for (int i = 0; i < 3; i++) {
                (void)inference_graph_logic(group);
            }
            capture_stream.synchronize();

            c10::cuda::CUDACachingAllocator::emptyCache();
            group.graph.capture_begin();
            std::tie(group.actions_gpu, group.log_probs_gpu, group.values_gpu) = inference_graph_logic(group);
            group.graph.capture_end();
        }
        group.captured = true;
    }

    if (group.has_opponents) {
        c10::cuda::OptionalCUDAGuard offload_guard(offload_device_.is_cuda() ? std::optional<c10::Device>(offload_device_) : std::nullopt);
        if (unified_opp_) {
            if (!group.unified_opp_captured) {
                at::cuda::CUDAStream opp_capture_stream = at::cuda::getStreamFromPool();
                {
                    at::cuda::CUDAEvent ready;
                    ready.record(at::cuda::getCurrentCUDAStream());
                    ready.block(opp_capture_stream);
                }
                {
                    at::cuda::CUDAStreamGuard stream_guard(opp_capture_stream);
                    for (int i = 0; i < 3; i++) {
                        unified_opponent_inference_graph_logic(group);
                    }
                    opp_capture_stream.synchronize();

                    c10::cuda::CUDACachingAllocator::emptyCache();
                    group.unified_opp_graph.capture_begin();
                    unified_opponent_inference_graph_logic(group);
                    group.unified_opp_graph.capture_end();
                }
                group.unified_opp_captured = true;
            }
        } else if (!group.opp_captured) {
            at::cuda::CUDAStream opp_capture_stream = at::cuda::getStreamFromPool();
            {
                at::cuda::CUDAEvent ready;
                ready.record(at::cuda::getCurrentCUDAStream());
                ready.block(opp_capture_stream);
            }
            {
                at::cuda::CUDAStreamGuard stream_guard(opp_capture_stream);
                for (int i = 0; i < 3; i++) {
                    opponent_inference_graph_logic(group);
                }
                opp_capture_stream.synchronize();

                c10::cuda::CUDACachingAllocator::emptyCache();
                group.opp_graph.capture_begin();
                opponent_inference_graph_logic(group);
                group.opp_graph.capture_end();
            }
            group.opp_captured = true;
        }
    }

    // The graph baked in the source rows' addresses.
    TORCH_CHECK(obs.data_ptr() == group.obs_src.data_ptr() && masks.data_ptr() == group.masks_src.data_ptr(),
                "Rollout inference graph inputs must be the group's rows of VecEnv's persistent obs and mask buffers.");

    {
        c10::cuda::OptionalCUDAGuard dev_guard(device_.is_cuda() ? std::optional<c10::Device>(device_) : std::nullopt);
        group.graph.replay();
    }
    if (group.has_opponents) {
        c10::cuda::OptionalCUDAGuard offload_guard(offload_device_.is_cuda() ? std::optional<c10::Device>(offload_device_) : std::nullopt);
        if (unified_opp_) {
            group.unified_opp_graph.replay();
        } else {
            group.opp_graph.replay();
        }
    }
    {
        c10::cuda::OptionalCUDAGuard dev_guard(device_.is_cuda() ? std::optional<c10::Device>(device_) : std::nullopt);
        at::cuda::getCurrentCUDAStream().synchronize();
    }
    if (group.has_opponents) {
        c10::cuda::OptionalCUDAGuard offload_guard(offload_device_.is_cuda() ? std::optional<c10::Device>(offload_device_) : std::nullopt);
        at::cuda::getCurrentCUDAStream().synchronize();
    }
}

void PPORunner::insert_graph_logic(RolloutGroup& group) {
    group.rewards_gpu.copy_(group.rewards_src, true);
    group.term_gpu.copy_(group.term_src, true);
    group.trunc_gpu.copy_(group.trunc_src, true);
    torch::max_out(group.dones_gpu, group.term_gpu, group.trunc_gpu);

    const bool offloaded = (buffer_device_ != device_);
    buffer_->insert(
        group.buffer_step_gpu, group.learner_begin,
        offloaded ? group.buf_obs_gpu : group.obs_gpu,
        offloaded ? group.buf_actions_gpu : group.actions_gpu,
        offloaded ? group.buf_masks_gpu : group.masks_bool_gpu,
        group.rewards_gpu, group.dones_gpu,
        offloaded ? group.buf_log_probs_gpu : group.log_probs_gpu,
        offloaded ? group.buf_values_gpu : group.values_gpu
    );
    group.buffer_step_gpu.add_(1);
}

void PPORunner::finish_group_step(RolloutGroup& group, size_t step, const env::BatchedStepResult& step_res) {
    // The insert graph writes the step on the device, so the host's step has to be the one it writes next.
    if (step != group.buffer_step || step >= buffer_size_) {
        throw std::logic_error("Rollout step " + std::to_string(step) + " doesn't match the buffer step "
                               + std::to_string(group.buffer_step) + " the insert graph writes next.");
    }

    // Store truncated states for deferred bootstrapping.
    const float* truncated = step_res.truncated.data_ptr<float>();
    const float* terminal_obs = step_res.terminal_observations.data_ptr<float>();
    const int64_t obs_size = step_res.terminal_observations.size(1);

    for (int64_t i = 0; i < group.learner_count; i++) {
        if (truncated[i] == 0.0f) continue;
        deferred_idx_.push_back(static_cast<int64_t>(step) * static_cast<int64_t>(learner_agents_) + group.learner_begin + i);
        const float* row = terminal_obs + i * obs_size;
        deferred_obs_.insert(deferred_obs_.end(), row, row + obs_size);
    }

    c10::cuda::OptionalCUDAGuard buf_guard(buffer_device_.is_cuda() ? std::optional<c10::Device>(buffer_device_) : std::nullopt);
    if (buffer_device_ != device_) {
        if (!group.buf_obs_gpu.defined()) {
            group.buf_obs_gpu = torch::empty_like(group.obs_gpu, buffer_device_);
            group.buf_actions_gpu = torch::empty_like(group.actions_gpu, buffer_device_);
            group.buf_masks_gpu = torch::empty_like(group.masks_bool_gpu, buffer_device_);
            group.buf_log_probs_gpu = torch::empty_like(group.log_probs_gpu, buffer_device_);
            group.buf_values_gpu = torch::empty_like(group.values_gpu, buffer_device_);
        }
        group.buf_obs_gpu.copy_(group.obs_gpu, true);
        group.buf_actions_gpu.copy_(group.actions_gpu, true);
        group.buf_masks_gpu.copy_(group.masks_bool_gpu, true);
        group.buf_log_probs_gpu.copy_(group.log_probs_gpu, true);
        group.buf_values_gpu.copy_(group.values_gpu, true);
    }

    if (!group.insert_captured) {
        group.rewards_src = step_res.rewards;
        group.term_src = step_res.terminated;
        group.trunc_src = step_res.truncated;

        insert_graph_logic(group);

        at::cuda::CUDAStream capture_stream = at::cuda::getStreamFromPool();
        {
            at::cuda::CUDAEvent ready;
            ready.record(at::cuda::getCurrentCUDAStream());
            ready.block(capture_stream);
        }
        {
            at::cuda::CUDAStreamGuard stream_guard(capture_stream);
            c10::cuda::CUDACachingAllocator::emptyCache();
            group.insert_graph.capture_begin();
            insert_graph_logic(group);
            group.insert_graph.capture_end();
        }
        group.insert_captured = true;
    } else {
        TORCH_CHECK(step_res.rewards.data_ptr() == group.rewards_src.data_ptr()
                    && step_res.terminated.data_ptr() == group.term_src.data_ptr()
                    && step_res.truncated.data_ptr() == group.trunc_src.data_ptr(),
                    "Rollout insert graph inputs must be the group's rows of VecEnv's persistent result buffers.");
        group.insert_graph.replay();
    }
    group.buffer_step++;
}

double PPORunner::collect_rollout() {
    // Pipelined rollout over two env groups: while one group's physics runs on the workers, the main thread
    // uploads the other group's results and runs its inference. Each env still acts on its own latest obs
    // before it advances, so there is no action delay; only the order of steps across groups changes.
    RolloutGroup& group_a = *rollout_groups_[0];
    RolloutGroup& group_b = *rollout_groups_[1];
    int* const actions_ptr = actions_cpu_.data_ptr<int>();
    const size_t num_steps = buffer_size_;

    // Time the main thread spends blocked on the env workers. A large share of the rollout means physics is the
    // limit, and a share near 0 means the main thread's own work is.
    double physics_wait_seconds = 0.0;
    const auto wait_for_physics = [&] {
        const auto wait_start = std::chrono::high_resolution_clock::now();
        env::BatchedStepResult res = vec_env_->wait();
        physics_wait_seconds += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - wait_start).count();
        return res;
    };

    {
        c10::cuda::OptionalCUDAGuard buf_guard(buffer_device_.is_cuda() ? std::optional<c10::Device>(buffer_device_) : std::nullopt);
        for (const auto& group : rollout_groups_) {
            group->buffer_step = 0;
            group->buffer_step_gpu.zero_();
        }
    }

    infer_group(group_a, group_a.obs_src, group_a.masks_src);
    vec_env_->step_async(0, actions_ptr);
    infer_group(group_b, group_b.obs_src, group_b.masks_src);

    for (size_t t = 0; t < num_steps; ++t) {
        const bool has_next = t + 1 < num_steps;

        const auto res_a = wait_for_physics();
        vec_env_->step_async(1, actions_ptr);
        finish_group_step(group_a, t, res_a);
        if (has_next) infer_group(group_a, res_a.observations, res_a.action_masks);

        const auto res_b = wait_for_physics();
        if (has_next) vec_env_->step_async(0, actions_ptr);
        finish_group_step(group_b, t, res_b);
        if (has_next) infer_group(group_b, res_b.observations, res_b.action_masks);
    }

    {
        c10::cuda::OptionalCUDAGuard buf_guard(buffer_device_.is_cuda() ? std::optional<c10::Device>(buffer_device_) : std::nullopt);
        for (const auto& group : rollout_groups_) {
            const int64_t device_steps = group->buffer_step_gpu.item<int64_t>();
            if (group->buffer_step != num_steps || device_steps != static_cast<int64_t>(num_steps)) {
                throw std::logic_error("The rollout buffer got " + std::to_string(device_steps) + " steps on the GPU and "
                                       + std::to_string(group->buffer_step) + " on the CPU from an env group, but needs "
                                       + std::to_string(num_steps) + ".");
            }
        }
    }

    // Deferred truncations forward pass for values.
    const int64_t n = static_cast<int64_t>(deferred_idx_.size());
    if (n > 0) {
        torch::Tensor truncated_values;
        {
            c10::cuda::OptionalCUDAGuard dev_guard(device_.is_cuda() ? std::optional<c10::Device>(device_) : std::nullopt);
            AmpAutocastGuard amp_guard(device_);
            torch::Tensor deferred_obs_gpu = torch::from_blob(deferred_obs_.data(), {n, static_cast<int64_t>(obs_size_)}, torch::kFloat32).to(device_);
            torch::NoGradGuard no_grad;
            truncated_values = actor_critic_->forward_critic(deferred_obs_gpu).squeeze(-1).to(torch::kFloat32);
        }

        c10::cuda::OptionalCUDAGuard buf_guard(buffer_device_.is_cuda() ? std::optional<c10::Device>(buffer_device_) : std::nullopt);
        torch::Tensor deferred_idx_gpu = torch::from_blob(deferred_idx_.data(), n, torch::kInt64).to(buffer_device_);
        torch::Tensor values_on_buf = truncated_values.device() == buffer_device_ ? truncated_values : truncated_values.to(buffer_device_);
        buffer_->rewards_.view({-1}).index_add_(0, deferred_idx_gpu, values_on_buf * config_.ppo_cfg.gae_gamma);
    }
    deferred_idx_.clear();
    deferred_obs_.clear();

    return physics_wait_seconds;
}

void PPORunner::warn(const std::string& message, const std::string& reminder) {
    // cout is fully buffered when redirected, so flush it first to keep the warning next to what it's about.
    std::cout << std::flush;
    std::cerr << "[WARN] " << message << "\n";
    warnings_.push_back({message, reminder, current_update_});
}

void PPORunner::print_warning_reminders() const {
    if (warnings_.empty()) return;

    std::vector<std::string> shown;
    std::cout << " | Warnings:    ";
    for (const RunWarning& warning : warnings_) {
        if (std::find(shown.begin(), shown.end(), warning.reminder) != shown.end()) continue;
        std::cout << (shown.empty() ? "" : ", ") << warning.reminder << " ("
                  << (warning.update == 0 ? "startup" : "update " + std::to_string(warning.update)) << ")";
        shown.push_back(warning.reminder);
    }
    std::cout << "\n";
}

void PPORunner::print_warning_summary() const {
    if (warnings_.empty()) return;

    std::cout << std::flush;
    std::cerr << "\nWarnings from this run:\n";
    for (const RunWarning& warning : warnings_) {
        std::cerr << " [" << (warning.update == 0 ? "startup" : "update " + std::to_string(warning.update)) << "] "
                  << warning.message << "\n";
    }
    std::cerr << "\n";
}

void PPORunner::check_rollout_bottleneck(double physics_wait) {
    // About 20 updates is long enough to ignore single slow updates and short swings in the bot's play.
    constexpr size_t WINDOW = 20;
    // Phys Wait above this means physics is the limit, below the other the main thread is.
    constexpr double PHYSICS_BOUND = 0.30;
    constexpr double MAIN_BOUND = 0.10;
    // CPUs without a worker before physics-bound warns. A single one is normal: the main thread's spare hyperthread.
    constexpr size_t MIN_IDLE_CPUS = 2;

    if (recent_physics_wait_.size() < WINDOW) {
        recent_physics_wait_.push_back(physics_wait);
    } else {
        recent_physics_wait_[next_physics_wait_] = physics_wait;
    }
    next_physics_wait_ = (next_physics_wait_ + 1) % WINDOW;
    if (recent_physics_wait_.size() < WINDOW) return;

    std::vector<double> sorted = recent_physics_wait_;
    std::nth_element(sorted.begin(), sorted.begin() + WINDOW / 2, sorted.end());
    const double median_wait = sorted[WINDOW / 2];
    const int wait_percent = static_cast<int>(std::lround(100.0 * median_wait));

    // CPUs with no worker on them: the main thread takes its pinned CPUs, or one CPU when unpinned. Pinned workers
    // can't use CPUs outside worker_cpus, and too few threads leave some of their CPUs empty.
    const std::vector<int>& main_cpus = config_.main_thread_cpus;
    const std::vector<int>& worker_cpus = config_.worker_cpus;
    const size_t main_taken = main_cpus.empty() ? 1 : main_cpus.size();
    size_t idle_cpus = 0;
    if (worker_cpus.empty()) {
        idle_cpus = allowed_cpus_ > main_taken + config_.num_threads ? allowed_cpus_ - main_taken - config_.num_threads : 0;
    } else {
        std::vector<int> used = worker_cpus;
        used.insert(used.end(), main_cpus.begin(), main_cpus.end());
        std::sort(used.begin(), used.end());
        used.erase(std::unique(used.begin(), used.end()), used.end());
        idle_cpus = (worker_cpus.size() > config_.num_threads ? worker_cpus.size() - config_.num_threads : 0)
                  + (allowed_cpus_ > used.size() ? allowed_cpus_ - used.size() : 0);
    }

    if (!warned_physics_bound_ && median_wait >= PHYSICS_BOUND && idle_cpus >= MIN_IDLE_CPUS) {
        warned_physics_bound_ = true;
        warn("Physics was the limit over the last " + std::to_string(WINDOW) + " updates (Phys Wait "
             + std::to_string(wait_percent) + "%), while about " + std::to_string(idle_cpus) + " CPUs had no env worker. "
             + "More worker threads should be faster: try num_threads = 0, or compare setups with benchmark mode.",
             "Physics-bound with ~" + std::to_string(idle_cpus) + " idle CPUs");
    }

    // Unpinned with a worker for every CPU, the main thread has no CPU to itself and waits its turn with the workers.
    const bool main_shares_cpus = main_cpus.empty() && worker_cpus.empty() && config_.num_threads >= allowed_cpus_;
    if (!warned_main_bound_ && median_wait <= MAIN_BOUND && main_shares_cpus && allowed_cpus_ >= 4) {
        warned_main_bound_ = true;
        warn("The main thread was the limit over the last " + std::to_string(WINDOW) + " updates (Phys Wait "
             + std::to_string(wait_percent) + "%), and shares every CPU with the " + std::to_string(config_.num_threads)
             + " env workers. Pinning it to a core of its own or a worker fewer may be faster: compare setups with "
             + "benchmark mode.", "Main-thread-bound, sharing every CPU");
    }
}

void PPORunner::compute_advantages() {
    torch::Tensor next_values;
    {
        c10::cuda::OptionalCUDAGuard dev_guard(device_.is_cuda() ? std::optional<c10::Device>(device_) : std::nullopt);
        // The full obs buffer holds every group's latest obs, and its first rows are the learners'.
        step_obs_gpu_.copy_(batched_obs_.narrow(0, 0, static_cast<int64_t>(learner_agents_)), true);
        torch::NoGradGuard no_grad;
        next_values = actor_critic_->forward_critic(step_obs_gpu_).squeeze(-1);
    }
    buffer_->compute_returns_and_advantages(next_values, config_.ppo_cfg.gae_gamma, config_.ppo_cfg.gae_lambda);
}

ModelConfig PPORunner::model_config() const {
    return {config_.ac_cfg, static_cast<int64_t>(config_.max_players_per_team), config_.ticks_per_step};
}

void PPORunner::save_checkpoint(const std::string& dir) const {
    const fs::path final_dir = fs::path(dir) / (config_.bot_name + "_" + std::to_string(global_step_));
    const fs::path tmp_dir = final_dir.string() + ".tmp";

    // Write into a temp dir and rename once complete so an interrupted save never looks like a valid checkpoint.
    util::remove_all_with_retry(tmp_dir);
    util::retry_while_in_use([&] { fs::create_directories(tmp_dir); });
    save_model(actor_critic_, model_config(), (tmp_dir / MODEL_FILE).string());
    trainer_->save_optimizer((tmp_dir / OPTIMIZER_FILE).string());

    util::remove_all_with_retry(final_dir);
    util::rename_with_retry(tmp_dir, final_dir);

    // The pool saves its snapshots as they're added, so only the latest win records are left to write.
    if (opponent_pool_) {
        opponent_pool_->save_state();
    }
    std::cout << "Checkpoint saved to: " << final_dir.string() << "\n";
}

template <class T>
void PPORunner::log_scalar(const std::string& tag, int64_t step, T value) {
    logger_->add_scalar(tag, step, static_cast<float>(value));
    telemetry_.values[tag] = static_cast<double>(value);
}

void PPORunner::flush_log() {
    if (logger_->flush() || log_write_failed_) return;
    log_write_failed_ = true;
    warn("Could not write to the TensorBoard log, so nothing more is logged this run. Is the disk full?",
         "TensorBoard log not written");
}

void PPORunner::check_stop_condition() {
    if (!config_.stop_condition || stop_reason_) return;
    const std::optional<std::string> reason = config_.stop_condition(telemetry_, config_);
    if (!reason) return;

    stop_reason_ = *reason;
    const std::string message = "Stop condition at " + std::to_string(telemetry_.steps) + " steps: " + *reason +
                                ". Training stops after this update and saves a checkpoint.";
    warn(message, "Stopping: " + *reason);

    // Kept apart from the console, which an unattended run may not keep.
    std::ofstream out(log_dir() + "/" + config_.bot_name + ".stops.txt", std::ios::app);
    const std::time_t now = std::time(nullptr);
    out << std::put_time(std::localtime(&now), "%Y-%m-%d %H:%M:%S") << "  " << telemetry_.steps << " steps  " << *reason
        << "\n";
}

void PPORunner::write_log_window() {
    LogWindow& window = log_window_;
    telemetry_ = {global_step_, window.steps, {}};
    const double steps = static_cast<double>(window.steps);
    const double updates = static_cast<double>(window.updates);

    // Rewards and metrics accumulated inside the envs since the last log.
    vec_env_->update_telemetry_breakdowns();
    // Components are the raw values, before the reward options. Magnitudes are the absolute values the agents received.
    struct RewardSummaryRow {
        std::string name;
        double mean_raw = 0.0;
        double mean_mag = 0.0;
        double fire_pct = 0.0;
        double share_pct = 0.0;
        uint64_t fired = 0;
    };
    std::vector<RewardSummaryRow> reward_rows;
    double total_raw = 0.0;
    double total_magnitude = 0.0;
    for (const auto& [name, accumulation] : vec_env_->get_reward_breakdown()) {
        total_raw += accumulation.raw;
        total_magnitude += accumulation.magnitude;
        log_scalar("Reward_Components/" + name, global_step_, static_cast<float>(accumulation.raw / steps));
        log_scalar("Reward_Magnitude/" + name, global_step_, static_cast<float>(accumulation.magnitude / steps));
        const double fire_pct = accumulation.samples > 0
            ? (100.0 * static_cast<double>(accumulation.fired) / static_cast<double>(accumulation.samples))
            : 0.0;
        log_scalar("Reward_Fire_Rate/" + name, global_step_, static_cast<float>(fire_pct));
        reward_rows.push_back({
            name,
            accumulation.raw / steps,
            accumulation.magnitude / steps,
            fire_pct,
            0.0,
            accumulation.fired
        });
    }
    log_scalar("Reward/Mean_Step", global_step_, static_cast<float>(total_raw / steps));
    log_scalar("Reward/Mean_Abs_Step", global_step_, static_cast<float>(total_magnitude / steps));

    // Each reward's fraction of the total magnitude, which sums to 1. Skipped when no reward was received.
    if (total_magnitude > 0.0) {
        for (const auto& [name, accumulation] : vec_env_->get_reward_breakdown()) {
            log_scalar("Reward_Share/" + name, global_step_, static_cast<float>(accumulation.magnitude / total_magnitude));
        }
        for (auto& row : reward_rows) {
            const auto& acc = vec_env_->get_reward_breakdown().at(row.name);
            row.share_pct = 100.0 * (acc.magnitude / total_magnitude);
        }
    }
    std::sort(reward_rows.begin(), reward_rows.end(), [](const RewardSummaryRow& a, const RewardSummaryRow& b) {
        if (a.share_pct != b.share_pct) return a.share_pct > b.share_pct;
        if (a.fire_pct != b.fire_pct) return a.fire_pct > b.fire_pct;
        return a.name < b.name;
    });

    {
        const std::ios_base::fmtflags prev_flags = std::cout.flags();
        const std::streamsize prev_prec = std::cout.precision();
        std::cout << "[Telemetry @ " << global_step_ << " steps]\n";
        if (!latest_elos_.empty()) {
            std::cout << " | Elo:     ";
            for (size_t i = 0; i < latest_elos_.size(); ++i) {
                const auto& e = latest_elos_[i];
                std::cout << (i == 0 ? "" : ", ") << e.team_size << "v" << e.team_size << " "
                          << std::fixed << std::setprecision(1) << e.elo << " +- " << e.std_error
                          << " (at " << e.step << " steps)";
            }
            std::cout << "\n";
        } else if (gauntlet_) {
            std::cout << " | Elo:     pending first evaluation\n";
        }

        std::vector<std::string> unfired;
        bool printed_header = false;
        std::ostringstream csv_rows;
        csv_rows << std::fixed << std::setprecision(6);
        for (const auto& row : reward_rows) {
            csv_rows << global_step_ << ',' << row.name << ',' << row.mean_raw << ','
                     << row.mean_mag << ',' << row.fire_pct << ',' << row.share_pct << '\n';
            if (row.fired == 0) {
                unfired.push_back(row.name);
                continue;
            }
            std::cout << (printed_header ? " |          " : " | Fired:   ")
                      << std::left << std::setw(22) << row.name << std::right
                      << " mean=" << std::showpos << std::fixed << std::setprecision(6) << std::setw(10) << row.mean_raw
                      << std::noshowpos
                      << "  fire=" << std::setprecision(2) << std::setw(6) << row.fire_pct << "%"
                      << "  share=" << std::setprecision(1) << std::setw(5) << row.share_pct << "%\n";
            printed_header = true;
        }
        if (!printed_header) {
            std::cout << " | Fired:   none (0 rewards fired in window)\n";
        }
        if (!unfired.empty()) {
            std::cout << " | Unfired: ";
            for (size_t i = 0; i < unfired.size(); ++i) {
                std::cout << (i == 0 ? "" : ", ") << unfired[i];
            }
            std::cout << "\n";
        }
        std::cout.flags(prev_flags);
        std::cout.precision(prev_prec);

        if (!checkpoint_dir_.empty()) {
            append_csv_rows(
                fs::path(checkpoint_dir_) / (config_.bot_name + "_rewards.csv"),
                "step,reward,mean_per_step,mean_abs_per_step,fire_percent,share_percent\n",
                csv_rows.str()
            );
        }
    }

    // Custom Metrics.
    for (const auto& [name, accumulation] : vec_env_->get_metric_breakdown()) {
        if (accumulation.count == 0) continue;
        log_scalar("Metrics/" + name, global_step_, static_cast<float>(accumulation.value / accumulation.count));
    }

    log_scalar("Episode/Goals", global_step_, static_cast<float>(window.goals));
    log_scalar("Episode/Truncations", global_step_,
                        static_cast<float>(window.no_touch_truncations + window.time_limit_truncations));
    log_scalar("Episode/Truncations_No_Touch", global_step_, static_cast<float>(window.no_touch_truncations));
    log_scalar("Episode/Truncations_Time_Limit", global_step_, static_cast<float>(window.time_limit_truncations));

    // PFSP totals over the window. Truncated episodes aren't counted.
    if (!opponent_slots_.empty()) {
        log_scalar("PFSP/Pool_Size", global_step_, static_cast<float>(opponent_pool_->size()));
        log_scalar("PFSP/Games", global_step_, static_cast<float>(window.pfsp_games));
        if (window.pfsp_games > 0) {
            log_scalar("PFSP/Win_Rate", global_step_,
                                static_cast<float>(window.pfsp_wins) / static_cast<float>(window.pfsp_games));
        }
    }

    // Trainer metrics are averaged over the window's updates, which all have the same number of steps.
    const auto mean_metric = [&](const std::string& name) {
        return static_cast<float>(window.train_metrics.at(name) / updates);
    };
    log_scalar("Performance/Total_SPS", global_step_, steps / window.update_seconds);
    log_scalar("Performance/Rollout_SPS", global_step_, steps / window.rollout_seconds);
    log_scalar("Performance/Collection_SPS", global_step_, steps / std::max(1e-9, window.rollout_seconds));
    log_scalar("Performance/Consumption_SPS", global_step_, steps / std::max(1e-9, window.consumption_seconds));
    log_scalar("Performance/Collection_Time", global_step_, window.rollout_seconds);
    log_scalar("Performance/Consumption_Time", global_step_, window.consumption_seconds);
    log_scalar("Performance/Rollout_Physics_Wait", global_step_, window.physics_wait_seconds / window.rollout_seconds);

    // What the envs cost to step since the last log. Touches and repredictions explain most of the step time's rise
    // as a bot learns to play the ball.
    const env::EnvCostCounts cost = vec_env_->collect_cost_counts();
    if (cost.env_steps > 0) {
        const auto env_steps = static_cast<double>(cost.env_steps);
        log_scalar("Performance/Env_Step_Microseconds", global_step_, 1e6 * cost.step_seconds / env_steps);
        log_scalar("Performance/Touch_Ticks_Per_Env_Step", global_step_, static_cast<double>(cost.touch_ticks) / env_steps);
        log_scalar("Performance/Repredictions_Per_Env_Step", global_step_, static_cast<double>(cost.repredictions) / env_steps);
    }
    log_scalar("Loss/Policy", global_step_, mean_metric("policy_loss"));
    log_scalar("Loss/Value", global_step_, mean_metric("value_loss"));
    log_scalar("Loss/Entropy", global_step_, mean_metric("entropy"));
    log_scalar("Policy/Normalized_Entropy", global_step_, mean_metric("normalized_entropy"));
    log_scalar("Policy/Approx_KL", global_step_, mean_metric("approx_kl"));
    log_scalar("Policy/Clip_Fraction", global_step_, mean_metric("clip_fraction"));
    log_scalar("Policy/LR_Scale", global_step_, mean_metric("lr_scale"));
    log_scalar("Value/Explained_Variance", global_step_, mean_metric("explained_variance"));
    flush_log();

    window = {};
}

void PPORunner::prepare_rollouts() {
    if (vec_env_->get_groups().size() < 2) {
        throw std::invalid_argument("Training needs at least 2 envs, since the rollout is pipelined over two env groups.");
    }

    const auto reset_res = vec_env_->reset();
    batched_obs_ = reset_res.observations;
    setup_rollout_groups(reset_res.observations, reset_res.action_masks);
}

void PPORunner::run_training(int num_updates, const std::atomic<bool>& stop_flag, const std::string& checkpoint_dir) {

    fs::create_directories(log_dir());
    const std::string log_file = log_dir() + "/" + config_.bot_name + ".tfevents";
    logger_ = std::make_unique<util::EventFileWriter>(log_file);
    if (!logger_->repair_report().empty()) {
        warn(logger_->repair_report(), "TensorBoard log repaired");
    }

    // The main thread runs inference and the step bookkeeping. Pinned only here, after the env workers and CUDA have
    // started their threads, since on Linux threads it starts from now on inherit its CPUs. Unpinned again when
    // training ends, so a runner built afterwards (the next stage of a training plan) starts from the process's CPUs.
    const platform::AffinityRestorer restore_main_thread_cpus;
    if (!config_.main_thread_cpus.empty() && !platform::pin_current_thread(config_.main_thread_cpus)) {
        warn("Could not pin the main thread to main_thread_cpus. It runs unpinned.", "Main thread unpinned");
    }

    prepare_rollouts();

    // Seed an empty pool with the starting learner, so there is always a version to play.
    const int64_t snapshot_interval = config_.pfsp_cfg.snapshot_interval;
    if (opponent_pool_) {
        if (opponent_pool_->empty()) {
            opponent_pool_->add(global_step_, actor_critic_);
        }
        next_snapshot_step_ = (global_step_ / snapshot_interval + 1) * snapshot_interval;
    }

    // Periodic checkpoints land on multiples of the interval, so they stay on schedule across resumes.
    const int64_t checkpoint_interval = config_.steps_per_checkpoint;
    if (checkpoint_interval > 0) {
        next_checkpoint_step_ = (global_step_ / checkpoint_interval + 1) * checkpoint_interval;
    }

    // Evaluations land on multiples of the interval, like checkpoints. A run without anchors gets its first one now.
    const int64_t steps_per_eval = config_.eval_cfg.steps_per_eval;
    if (gauntlet_) {
        if (gauntlet_->empty()) {
            run_evaluation();
        }
        next_eval_step_ = (global_step_ / steps_per_eval + 1) * steps_per_eval;
    }

    // TensorBoard logs land on multiples of the interval like checkpoints. 0 logs every update.
    const int64_t log_interval = config_.steps_per_log > 0 ? config_.steps_per_log : total_steps_per_update_;
    next_log_step_ = (global_step_ / log_interval + 1) * log_interval;

    for (int update = 1; update <= num_updates; ++update) {
        current_update_ = update;

        if (stop_flag) {
            std::cout << "\nTraining interrupted by user. Stopping...\n";
            break;
        }
        if (config_.train_until_steps > 0 && global_step_ >= config_.train_until_steps) {
            std::cout << "\nReached train_until_steps (" << config_.train_until_steps << "). Stopping...\n";
            break;
        }
        if (stop_reason_) {
            std::cout << "\nStop condition: " << *stop_reason_ << ". Stopping...\n";
            break;
        }

        const auto t_start = std::chrono::high_resolution_clock::now();
        const auto rollout_start = std::chrono::high_resolution_clock::now();

        // This update's opponents: past versions sampled from the pool, or a copy of the current learner
        // until the PFSP start steps.
        std::vector<size_t> opponent_picks;
        std::vector<int64_t> opponent_versions; // Kept for the console, since a snapshot added later invalidates the picks.
        if (opponent_pool_ && global_step_ >= config_.pfsp_cfg.start_steps) {
            opponent_picks = opponent_pool_->sample(opponent_slots_.size());
            for (const size_t pick : opponent_picks) {
                opponent_versions.push_back((*opponent_pool_)[pick].steps);
            }
        }
        unified_opp_ = false;
        if (!opponent_slots_.empty()) {
            if (opponent_picks.empty()) {
                unified_opp_ = true;
                load_opponent_slot(0, actor_critic_->parameters());
                loaded_slot_steps_[0] = -1;
            } else {
                unified_opp_ = std::all_of(
                    opponent_versions.begin(), opponent_versions.end(),
                    [&](int64_t v) { return v == opponent_versions[0]; }
                );
                if (unified_opp_) {
                    if (loaded_slot_steps_[0] != opponent_versions[0]) {
                        load_opponent_slot(0, (*opponent_pool_)[opponent_picks[0]].params);
                        loaded_slot_steps_[0] = opponent_versions[0];
                    }
                } else {
                    for (size_t slot = 0; slot < opponent_slots_.size(); slot++) {
                        if (loaded_slot_steps_[slot] != opponent_versions[slot]) {
                            load_opponent_slot(slot, (*opponent_pool_)[opponent_picks[slot]].params);
                            loaded_slot_steps_[slot] = opponent_versions[slot];
                        }
                    }
                }
            }
        }

        const double physics_wait_seconds = collect_rollout();

        // Successful rollout, increment global steps.
        global_step_ += total_steps_per_update_;

        // Episode counts are collected every update for the console, and summed into the log window.
        const env::EpisodeCounts episodes = vec_env_->collect_episode_counts();
        log_window_.goals += episodes.goals;
        log_window_.no_touch_truncations += episodes.no_touch_truncations;
        log_window_.time_limit_truncations += episodes.time_limit_truncations;

        // PFSP results against this update's opponent slots. Truncated episodes aren't counted.
        uint32_t pfsp_wins = 0;
        uint32_t pfsp_games = 0;
        const auto pfsp_outcomes = vec_env_->collect_pfsp_outcomes();
        for (size_t slot = 0; slot < pfsp_outcomes.size(); slot++) {
            const uint32_t games = pfsp_outcomes[slot].wins + pfsp_outcomes[slot].losses;
            pfsp_wins += pfsp_outcomes[slot].wins;
            pfsp_games += games;
            if (!opponent_picks.empty()) {
                opponent_pool_->record(opponent_picks[slot], pfsp_outcomes[slot].wins, pfsp_outcomes[slot].losses);
            }
        }
        log_window_.pfsp_wins += pfsp_wins;
        log_window_.pfsp_games += pfsp_games;

        const auto rollout_end = std::chrono::high_resolution_clock::now();

        // GAE & Optimize.
        const auto gae_start = std::chrono::high_resolution_clock::now();
        compute_advantages();
        const auto gae_end = std::chrono::high_resolution_clock::now();
        trainer_->set_lr_scale(config_.ppo_cfg.lr_schedule.scale_at(global_step_));
        const auto metrics = trainer_->train_step(*buffer_);

        const bool metrics_finite = std::isfinite(metrics.at("policy_loss"))
                                 && std::isfinite(metrics.at("value_loss"))
                                 && std::isfinite(metrics.at("explained_variance"));
        if (!metrics_finite) {
            warn("Training produced non-finite metrics (policy_loss/value_loss/explained_variance); stopping without saving a corrupted checkpoint.",
                 "Non-finite training state");
            stop_reason_ = "non-finite training metrics";
        }

        // Snapshot the freshly trained learner into the pool. Invalidates `opponent_picks`.
        if (metrics_finite && opponent_pool_ && global_step_ >= next_snapshot_step_) {
            opponent_pool_->add(global_step_, actor_critic_);
            next_snapshot_step_ = (global_step_ / snapshot_interval + 1) * snapshot_interval;
        }

        const auto t_end = std::chrono::high_resolution_clock::now();
        
        const std::chrono::duration<double> update_time = t_end - t_start;
        const std::chrono::duration<double> rollout_time = rollout_end - rollout_start;
        const std::chrono::duration<double> gae_time = gae_end - gae_start;
        const double collection_time = rollout_time.count();
        const double train_time = update_time.count() - collection_time - gae_time.count();
        const double consumption_time = gae_time.count() + train_time;

        const double total_sps = total_steps_per_update_ / update_time.count();
        const double collection_sps = total_steps_per_update_ / std::max(1e-9, collection_time);
        const double consumption_sps = total_steps_per_update_ / std::max(1e-9, consumption_time);
        const double physics_wait_percent = 100.0 * physics_wait_seconds / std::max(1e-9, collection_time);

        log_window_.steps += total_steps_per_update_;
        log_window_.updates++;
        log_window_.update_seconds += update_time.count();
        log_window_.rollout_seconds += collection_time;
        log_window_.consumption_seconds += consumption_time;
        log_window_.physics_wait_seconds += physics_wait_seconds;
        for (const auto& [name, value] : metrics) {
            log_window_.train_metrics[name] += value;
        }
        if (global_step_ >= next_log_step_) {
            write_log_window();
            check_stop_condition();
            next_log_step_ = (global_step_ / log_interval + 1) * log_interval;
        }

        std::cout << "Update: " << update 
                  << "\nLifetime Steps: " << global_step_
                  << " (Batch: " << total_steps_per_update_ << ", Minibatch: " << config_.ppo_cfg.mini_batch_size << ")"
                  << "\n | Total SPS:   " << static_cast<int64_t>(total_sps)
                  << "\n |  | Collect:  " << static_cast<int64_t>(collection_sps)
                  << "\n |  | Consume:  " << static_cast<int64_t>(consumption_sps)
                  << "\n | Time:        " << std::fixed << std::setprecision(4) << update_time.count() << "s"
                  << "\n |  | Collect:  " << collection_time << "s"
                  << "\n |  | Consume:  " << consumption_time << "s (GAE " << gae_time.count() << "s, Train " << train_time << "s)"
                  << "\n | Phys Wait:   " << std::setprecision(1) << physics_wait_percent << "% of collection"
                  << "\n | Policy Loss: " << std::defaultfloat << std::setprecision(6) << metrics.at("policy_loss")
                  << "\n | Value Loss:  " << metrics.at("value_loss")
                  << "\n | Entropy:     " << metrics.at("entropy")
                  << "\n | Norm Ent:    " << metrics.at("normalized_entropy")
                  << "\n | Approx KL:   " << metrics.at("approx_kl")
                  << "\n | Clip Frac:   " << metrics.at("clip_fraction")
                  << "\n | Expl Var:    " << metrics.at("explained_variance")
                  << "\n | Episodes:    " << episodes.goals << " goals, " << episodes.no_touch_truncations << " no touch, "
                  << episodes.time_limit_truncations << " time limit\n";
        if (config_.ppo_cfg.lr_schedule.shape != LrSchedule::Shape::Constant) {
            std::cout << " | LR Scale:    " << metrics.at("lr_scale") << "\n";
        }
        if (!pfsp_outcomes.empty()) {
            std::cout << " | PFSP Wins:   " << pfsp_wins << " / " << pfsp_games << " games";
            if (opponent_versions.empty()) {
                std::cout << " vs current learner";
            } else {
                std::cout << " vs";
                for (size_t slot = 0; slot < opponent_versions.size(); slot++) {
                    std::cout << (slot == 0 ? " " : ", ") << opponent_versions[slot];
                }
            }
            std::cout << " (pool: " << opponent_pool_->size() << ")\n";
        }

        check_rollout_bottleneck(physics_wait_seconds / rollout_time.count());
        print_warning_reminders();

        if (gauntlet_ && global_step_ >= next_eval_step_) {
            run_evaluation();
            check_stop_condition();
            next_eval_step_ = (global_step_ / steps_per_eval + 1) * steps_per_eval;
        }


        if (metrics_finite && checkpoint_interval > 0 && global_step_ >= next_checkpoint_step_) {
            save_checkpoint(checkpoint_dir);
            last_checkpoint_step_ = global_step_;
            next_checkpoint_step_ = (global_step_ / checkpoint_interval + 1) * checkpoint_interval;
        }
        if (!metrics_finite) {
            break;
        }
    }

    // Log the partial window left by an interrupted or finished run.
    if (log_window_.updates > 0) {
        write_log_window();
    }

    // Skip the final save if the last update already wrote it or the run halted due to non-finite state.
    if (global_step_ != last_checkpoint_step_ && stop_reason_ != std::optional<std::string>("non-finite training metrics")) {
        save_checkpoint(checkpoint_dir);
    }

    // Last, so the warnings are the first thing seen after the run.
    print_warning_summary();
}

void PPORunner::run_render(const std::atomic<bool>& stop_flag) {
    auto reset_res = vec_env_->reset();
    torch::Tensor current_obs = reset_res.observations;
    torch::Tensor current_masks = reset_res.action_masks;

    std::cout << "Starting visualizer... Press Ctrl+C to stop.\n"
              << "While the viewer follows a car (1-8, or C to cycle): Backspace starts a new episode, F4 replays "
                 "the episode's start.\n";

    while (!stop_flag) {
        if (auto keys_reset = vec_env_->handle_viewer_keys()) {
            current_obs = keys_reset->observations;
            current_masks = keys_reset->action_masks;
        }

        step_obs_gpu_.copy_(current_obs, true);
        step_masks_gpu_.copy_(current_masks, true);

        const torch::Tensor actions_gpu = config_.render_best_action
            ? actor_critic_->best_action(step_obs_gpu_, step_masks_gpu_)
            : actor_critic_->sample_action(step_obs_gpu_, step_masks_gpu_);

        actions_cpu_.copy_(actions_gpu, false);
        
        // VecEnv blocks to maintain regular time scale.
        auto step_res = vec_env_->step(actions_cpu_.data_ptr<int>()); 

        current_obs = step_res.observations;
        current_masks = step_res.action_masks;
    }
}

void PPORunner::run_ladder_calibration(const std::string& checkpoint_dir) {
    const EvalConfig& eval = config_.eval_cfg;
    if (eval.nexto_calibration_bank_size == 0 || eval.nexto_calibration_rungs_above == 0) {
        throw std::invalid_argument("eval_cfg.nexto_calibration_bank_size and nexto_calibration_rungs_above must be positive.");
    }

    // The shipped ladder is for the default settings. A ladder for others goes where evaluation looks for one, so the
    // shipped file isn't overwritten, unless `nexto_ladder_path` was set to a file of the user's own.
    const EvalConfig defaults;
    const bool default_settings = eval.nexto_model_path == defaults.nexto_model_path && eval.pos_jitter == defaults.pos_jitter
                                  && eval.yaw_jitter == defaults.yaw_jitter && eval.game_cap_seconds == defaults.game_cap_seconds;
    const fs::path out = (default_settings || eval.nexto_ladder_path != defaults.nexto_ladder_path)
                             ? fs::path(eval.nexto_ladder_path)
                             : fs::path(checkpoint_dir) / NextoLadder::CALIBRATED_FILE;

    const NextoLadderSettings settings{eval.nexto_model_path, eval.pos_jitter, eval.yaw_jitter, eval.game_cap_seconds};
    NextoLadder::Calibration calibration;
    calibration.bank_size = eval.nexto_calibration_bank_size;
    calibration.bank_seed = eval.bank_seed;
    calibration.rungs_above = eval.nexto_calibration_rungs_above;
    calibration.num_threads = config_.num_threads;
    calibration.worker_cpus = config_.worker_cpus;
    calibration.max_players_per_team = config_.max_players_per_team;
    calibration.ticks_per_step = config_.ticks_per_step;
    calibration.virtual_draws = eval.virtual_draws;

    external::NextoOptions options;
    options.device = device_;
    const auto nexto = std::make_shared<external::NextoBot>(eval.nexto_model_path, options);
    std::cout << "Calibrating the Nexto ladder: " << calibration.bank_size << " kickoffs per team size and pairing, "
              << calibration.rungs_above << " rung(s) above each, for " << out.string() << ".\n";
    const std::string text = NextoLadder::calibrate(settings, calibration, nexto);
    if (!out.parent_path().empty()) fs::create_directories(out.parent_path());
    util::write_text_file(out, text);
    std::cout << "Wrote the Nexto ladder to " << out.string() << ". Evaluation uses it from the next start; an "
              << "evaluation ledger rated with another ladder is moved aside, and its Elo curve starts over.\n";
}

void PPORunner::run_evaluation() {
    const EvalResult result = gauntlet_->run(global_step_, actor_critic_);
    telemetry_ = {global_step_, 0, {}};
    if (!result.played) {
        std::cout << " | Evaluation: the learner is now the first anchor, the reference at 0 Elo.\n";
        return;
    }

    for (const EvalSizeResult& size : result.sizes) {
        const std::string mode = std::to_string(size.team_size) + "v" + std::to_string(size.team_size);
        const double games = size.wins + size.losses + size.draws;
        log_scalar("Skill/" + mode + "_Elo", global_step_, size.elo);
        log_scalar("Skill/" + mode + "_Elo_Std_Error", global_step_, size.elo_std_error);
        // Against the snapshot anchors, which a run's first evaluation with Nexto doesn't play.
        if (games > 0) {
            log_scalar("Skill/" + mode + "_Score", global_step_, (size.wins + size.draws * 0.5f) / games);
            log_scalar("Skill/" + mode + "_Draw_Rate", global_step_, size.draws / games);
            log_scalar("Skill/" + mode + "_Mean_Game_Seconds", global_step_, size.mean_game_seconds);
        }
        if (size.nexto_beta) {
            log_scalar("Skill/" + mode + "_Nexto_Beta", global_step_, *size.nexto_beta);
            log_scalar("Skill/" + mode + "_Nexto_Score", global_step_, size.nexto_score);
        }
        if (size.nexto_gap_elo) {
            log_scalar("Skill/" + mode + "_Nexto_Gap", global_step_, *size.nexto_gap_elo);
            log_scalar("Skill/" + mode + "_Nexto_Gap_Std_Error", global_step_, size.nexto_gap_std_error);
        }
        std::cout << " | Eval " << mode << ":     " << std::fixed << std::setprecision(1) << size.elo << " +- "
                  << size.elo_std_error << " Elo";
        if (games > 0) {
            std::cout << " (W " << size.wins << " L " << size.losses << " D " << size.draws << ")";
        }
        if (size.nexto_gap_elo) {
            std::cout << ", Nexto gap " << *size.nexto_gap_elo << " +- " << size.nexto_gap_std_error;
        }
        std::cout << std::defaultfloat << "\n";
    }
    log_scalar("Skill/Active_Anchors", global_step_, static_cast<float>(result.anchors_played.size()));
    std::cout << " | Eval Played: ";
    for (size_t i = 0; i < result.anchors_played.size(); i++) {
        std::cout << (i == 0 ? "" : ", ") << result.anchors_played[i];
    }
    std::cout << (result.anchors_played.empty() ? "none" : "") << "\n";
    if (!result.nexto_played.empty()) {
        std::cout << " | Eval Nexto:  ";
        for (size_t i = 0; i < result.nexto_played.size(); i++) {
            const EvalNextoResult& n = result.nexto_played[i];
            std::cout << (i == 0 ? "" : ", ") << n.team_size << "v" << n.team_size << " beta " << std::setprecision(6)
                      << n.beta << " (W "
                      << n.wins << " L " << n.losses << " D " << n.draws << ")";
        }
        std::cout << "\n";
    }
    log_scalar("Performance/Eval_Time", global_step_, static_cast<float>(result.seconds));
    flush_log();
    std::cout << " | Eval Time:   " << std::fixed << std::setprecision(2) << result.seconds << "s"
              << (result.promoted ? ", the learner is now an anchor" : "") << std::defaultfloat << "\n";

    latest_elos_.clear();
    std::ostringstream elo_rows;
    elo_rows << std::fixed << std::setprecision(3);
    for (const EvalSizeResult& size : result.sizes) {
        latest_elos_.push_back({size.team_size, size.elo, size.elo_std_error, global_step_});
        elo_rows << global_step_ << ',' << size.team_size << "v" << size.team_size << ','
                 << size.elo << ',' << size.elo_std_error << ','
                 << size.wins << ',' << size.losses << ',' << size.draws << ',';
        if (size.nexto_beta) {
            elo_rows << *size.nexto_beta << ',' << size.nexto_score;
        } else {
            elo_rows << ',';
        }
        elo_rows << '\n';
    }
    if (!checkpoint_dir_.empty()) {
        append_csv_rows(
            fs::path(checkpoint_dir_) / (config_.bot_name + "_elo.csv"),
            "step,mode,elo,std_error,wins,losses,draws,nexto_beta,nexto_score\n",
            elo_rows.str()
        );
    }
}

void PPORunner::run(int num_updates, const std::atomic<bool>& stop_flag, const std::string& checkpoint_dir) {
    checkpoint_dir_ = checkpoint_dir;
    if (config_.benchmark) {
        run_benchmark(stop_flag);
        return;
    }
    if (config_.calibrate_nexto_ladder) {
        run_ladder_calibration(checkpoint_dir);
        return;
    }

    global_step_ = load_latest_checkpoint(checkpoint_dir);

    if (opponent_pool_) {
        opponent_pool_->open(fs::path(checkpoint_dir) / (config_.bot_name + POOL_DIR_SUFFIX), global_step_);
    }

    if (gauntlet_) {
        gauntlet_->open(fs::path(checkpoint_dir) / (config_.bot_name + EVAL_DIR_SUFFIX), global_step_);
        constexpr double ELO_PER_RATING = 400.0 / 2.30258509299404568402;
        latest_elos_.clear();
        std::unordered_map<int, EvalLedger::Rating> newest;
        for (const auto& r : gauntlet_->ledger().ratings()) {
            auto it = newest.find(r.team_size);
            if (it == newest.end() || r.learner_steps >= it->second.learner_steps) {
                newest[r.team_size] = r;
            }
        }
        for (const auto& [team_size, r] : newest) {
            latest_elos_.push_back({
                static_cast<size_t>(team_size),
                r.rating * ELO_PER_RATING,
                r.std_error * ELO_PER_RATING,
                r.learner_steps
            });
        }
        std::sort(latest_elos_.begin(), latest_elos_.end(), [](const LatestElo& a, const LatestElo& b) {
            return a.team_size < b.team_size;
        });
    }

    if (config_.render) {
        run_render(stop_flag);
    } else if (config_.train_until_steps > 0 && global_step_ >= config_.train_until_steps) {
        // Nothing to train, and nothing to save: the checkpoint just loaded is already the newest.
        std::cout << "The latest checkpoint is already at train_until_steps (" << config_.train_until_steps
                  << "). Nothing to train.\n";
    } else {
        run_training(num_updates, stop_flag, checkpoint_dir);
    }
}

} // namespace buta_ppo::rl