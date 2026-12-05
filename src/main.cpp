// buta-ppo/src/main.cpp
#include "rl/ppo_runner.hpp"
#include "rl/training_plan.hpp"
#include "state/setters.hpp"
#include "reward/rewards.hpp"
#include "metric/metrics.hpp"
#include "external/bots.hpp" // IWYU pragma: keep
#include "platform/process.hpp"
#include "util/console.hpp"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace ffi = buta_ppo::ffi;
using namespace buta_ppo::rl;
using namespace buta_ppo::env;
using namespace buta_ppo::state;
using namespace buta_ppo::reward;
using namespace buta_ppo::metric;
using namespace buta_ppo::external;

std::atomic<bool> g_stop_training{false};

int main(int argc, char* argv[]) {
    // Numbers in the console output get thousands separators: 1,234,567.
    buta_ppo::util::use_thousands_separators(std::cout);
    // Ctrl+C, the stop request from a process manager (systemd, docker stop, Slurm), or on Windows Ctrl+Break or
    // closing the console window, finishes the current update and saves a checkpoint.
    buta_ppo::platform::install_stop_handler(g_stop_training);

    if (!ffi::init("assets/collision_meshes", true)) {
        std::cerr << "[ERROR] Failed to initialize RocketSim.\n";
        return 1;
    }
    if (!ffi::init_ball_sim("assets/collision_meshes", true)) {
        std::cerr << "[ERROR] Failed to initialize BallSim.\n";
        return 1;
    }

    RunnerConfig base;

    base.bot_name = "carnage_buta";
    base.render = false;
    base.render_best_action = true;
    base.benchmark = false;
    base.use_dual_gpu = true;

    std::string checkpoint_dir = "checkpoints";
    int64_t max_steps_this_call = 0;
    size_t cli_num_envs = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--benchmark") {
            base.benchmark = true;
        } else if (arg == "--render") {
            base.render = true;
        } else if (arg == "--single-gpu") {
            base.use_dual_gpu = false;
        } else if (arg == "--num-envs" && i + 1 < argc) {
            cli_num_envs = static_cast<size_t>(std::stoull(argv[++i]));
        } else if (arg == "--max-steps" && i + 1 < argc) {
            max_steps_this_call = std::stoll(argv[++i]);
        } else if (arg == "--checkpoint-dir" && i + 1 < argc) {
            checkpoint_dir = argv[++i];
        } else {
            std::cerr << "[ERROR] Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    // Immutable across all stages of a training plan: size slots for up to 3v3 / 1v3.
    base.max_players_per_team = 3;
    base.ticks_per_step = 8;
    base.num_envs = cli_num_envs; // 0 = auto-sized from target_steps_per_agent per stage.
    base.num_threads = 0;

    // Default Buta-PPO MLP architecture (shared trunk + branched actor/critic MLPs).
    base.ac_cfg.use_tcern = false;
    base.ac_cfg.shared_layers = { 1280, 1280, 1024 };
    base.ac_cfg.actor_layers  = { 768, 512 };
    base.ac_cfg.critic_layers = { 1024, 768 };
    base.ac_cfg.use_layer_norm = true;

    // Dual-T4 Kaggle rollout & batch setup (25k minibatch throughout; 4 workers + 40 steps/agent halves rollout GPU syncs).
    base.target_steps_per_update = 50'000;
    base.num_minibatches = 2;
    base.target_steps_per_agent = 40;
    base.num_threads = 4;
    base.steps_per_checkpoint = 5'000'000;
    base.steps_per_log = 500'000;

    base.no_touch_timeout_seconds = 10.0f;
    base.episode_time_limit_seconds = 120.0f;

    // Phase 1 rewards (0 -> 110M): Air = 0.15f (with z > 85 uu floor-turtle guard), GroundedIdle = -0.015f/tick.
    base.reward_entries = {
        {"TouchBall", create_touch_ball_reward(), 50.0f},
        {"VelocityToBall", create_velocity_to_ball_reward(), 5.0f},
        {"FaceBall", create_face_ball_reward(), 1.0f},
        {"Air", create_air_reward(), 0.15f},
        {"GroundedIdle", create_grounded_idle_reward(16), 0.015f}
    };

    base.metric_entries = {
        {"InAirRatio", create_in_air_ratio_metric()}
    };

    // Phase 1 learning rate 2e-4 across Muon 2D weights and AdamW stems/heads/vectors.
    base.ppo_cfg.optimizer = OptimizerConfig::muon(2e-4f, 2e-4f, 0.01f);
    base.ppo_cfg.epochs = 1;
    base.ppo_cfg.clip_ratio = 0.20f;
    base.ppo_cfg.value_coef = 0.50f;
    base.ppo_cfg.max_grad_norm = 0.50f;
    base.ppo_cfg.gae_lambda = 0.95f;
    base.ppo_cfg.gae_gamma = 0.990f;
    base.ppo_cfg.entropy_coef = 0.020f;

    base.pfsp_cfg.envs = 0.30f;
    base.pfsp_cfg.versions = 5;
    base.eval_cfg.steps_per_eval = 5'000'000;
    base.stop_condition = [](const TelemetryPoint& tp, const RunnerConfig&) -> std::optional<std::string> {
        for (const char* tag : {"Loss/Policy", "Loss/Value", "Loss/Entropy", "Value/Explained_Variance"}) {
            if (const auto v = tp.find(tag); v.has_value() && !std::isfinite(*v)) {
                return std::string("non-finite telemetry detected at ") + tag;
            }
        }
        return std::nullopt;
    };

    // Phase 1 (0 -> 110M) then Phase 2 (+1.5B -> 1.61B), 1v1 only with 3v3-compatible 319-dim obs.
    const std::vector<TrainingStage> stages = {
        {
            "Stage 1: 1v1 Phase 1 (110M)",
            110'000'000LL,
            [](RunnerConfig& c) {
                c.match_distributions = {{1, 1, 1.0f}};
                c.target_steps_per_update = 50'000;
                c.num_minibatches = 2; // 25k minibatch
                c.setter_distributions = {
                    {create_default_kickoff_setter(), 0.10f},
                    {create_random_state_setter(true, true, true), 0.45f},
                    {create_random_state_setter(true, true, false), 0.45f}
                };
                c.ppo_cfg.gae_gamma = 0.990f;
                c.ppo_cfg.entropy_coef = 0.020f;
            }
        },
        {
            "Stage 2: 1v1 Phase 2 (+1.5B -> 1.61B)",
            1'610'000'000LL,
            [](RunnerConfig& c) {
                c.match_distributions = {{1, 1, 1.0f}};
                c.target_steps_per_update = 100'000;
                c.num_minibatches = 4; // 25k minibatch
                c.setter_distributions = {
                    {create_default_kickoff_setter(), 0.50f},
                    {create_random_state_setter(true, true, true), 0.25f},
                    {create_random_state_setter(true, true, false), 0.25f}
                };
                // Replace Phase 1 rewards with Carnage-aligned Phase 2 stack + VelocityBallToGoal (Air = 0.15f, GroundedIdle = -0.015f).
                c.reward_entries = {
                    {"TouchBall", create_touch_ball_tick_decay_reward(120.0f), 1.0f},
                    {"VelocityBallToGoal", create_velocity_ball_to_goal_reward(), 1.0f},
                    {"Air", create_air_reward(), 0.15f},
                    {"Goal", create_goal_reward(), 40.0f, {.opp_scale = 1.0f}},
                    {"GoalSpeed", create_goal_speed_reward(216.0f), 65.0f},
                    {"SaveBoost", create_save_boost_reward(0.5f), 0.15f},
                    {"BoostPickup", create_boost_pickup_reward(1.12f), 5.0f, {.opp_scale = 1.0f}},
                    {"WaveDash", create_wave_dash_reward(), 5.0f},
                    {"WallWaveDash", create_wall_wave_dash_reward(), 10.0f},
                    {"SupersonicSpeed", create_supersonic_speed_reward(), 0.002f},
                    {"SupersonicBoostWaste", create_supersonic_boost_waste_reward(), 0.1f},
                    {"GroundedIdle", create_grounded_idle_reward(16), 0.015f},
                    {"AirTouch", create_air_touch_reward(1.75f, 5.0f / 15.0f), 15.0f}
                };
                c.ppo_cfg.gae_gamma = 0.990f;
                c.ppo_cfg.entropy_coef = 0.020f;
            }
        }
    };

    try {
        run_training_plan(base, stages, g_stop_training, checkpoint_dir, max_steps_this_call);
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }

    return 0;
}
