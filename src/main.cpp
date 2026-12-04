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

    // Custom TCERN architecture (Ego + BallTraj Cross-Attn + Car Cross-Attn + Pre-LN SwiGLU ResNet; ~13.29M total).
    base.ac_cfg.use_tcern = true;
    base.ac_cfg.shared_layers = { 512 };
    base.ac_cfg.actor_layers  = { 512 };
    base.ac_cfg.critic_layers = { 576 };
    base.ac_cfg.use_layer_norm = true;

    // Dual-T4 Kaggle rollout & batch setup (learner/TCERN on cuda:0, RolloutBuffer/PFSP on cuda:1).
    base.target_steps_per_update = 200'000;
    base.num_minibatches = 4;
    base.target_steps_per_agent = 160;
    base.steps_per_checkpoint = 15'000'000;
    base.steps_per_log = 500'000;

    base.no_touch_timeout_seconds = 10.0f;
    base.episode_time_limit_seconds = 120.0f;

    // Baseline rewards; custom championship rewards can be swapped in here before Stage 1 starts.
    base.reward_entries = {
        {"VelocityToBall", create_velocity_to_ball_reward(), 0.1f},
        {"VelocityBallToGoal", create_velocity_ball_to_goal_reward(), 0.5f},
        {"TouchBall", create_touch_ball_reward(), 1.0f},
        {"Goal", create_goal_reward(), 50.0f, {.opp_scale = 1.0f}}
    };

    base.metric_entries = {
        {"InAirRatio", create_in_air_ratio_metric()}
    };

    // Muon on 2D hidden/attention weights, AdamW on stems/heads/vectors, conservative critic LR.
    base.ppo_cfg.optimizer = OptimizerConfig::muon(3e-4f, 2.5e-4f, 0.01f);
    base.ppo_cfg.optimizer.critic.with_lr(2e-4f);
    base.ppo_cfg.epochs = 2;
    base.ppo_cfg.clip_ratio = 0.20f;
    base.ppo_cfg.value_coef = 0.50f;
    base.ppo_cfg.max_grad_norm = 0.50f;
    base.ppo_cfg.gae_lambda = 0.95f;
    base.ppo_cfg.gae_gamma = 0.990f;
    base.ppo_cfg.entropy_coef = 0.050f;

    base.pfsp_cfg.envs = 0.30f;
    base.pfsp_cfg.versions = 5;
    base.eval_cfg.steps_per_eval = 50'000'000;

    const std::vector<TrainingStage> stages = {
        {
            "Stage 1: 1v1 Foundation",
            2'000'000'000LL,
            [](RunnerConfig& c) {
                c.match_distributions = {{1, 1, 1.0f}};
                c.setter_distributions = {
                    {create_default_kickoff_setter(), 0.40f},
                    {create_random_state_setter(true, true, true), 0.35f},
                    {create_random_state_setter(true, true, false), 0.25f}
                };
                c.ppo_cfg.gae_gamma = 0.990f;
                c.ppo_cfg.entropy_coef = 0.050f;
            }
        },
        {
            "Stage 2: 1v1 SSL Mechanics",
            20'000'000'000LL,
            [](RunnerConfig& c) {
                c.match_distributions = {{1, 1, 1.0f}};
                c.setter_distributions = {
                    {create_default_kickoff_setter(), 0.35f},
                    {create_random_state_setter(true, true, true), 0.25f},
                    {create_random_state_setter(true, true, false), 0.40f}
                };
                c.ppo_cfg.gae_gamma = 0.995f;
                c.ppo_cfg.entropy_coef = 0.030f;
            }
        },
        {
            "Stage 3: 2v2 Championship",
            35'000'000'000LL,
            [](RunnerConfig& c) {
                c.match_distributions = {
                    {2, 2, 0.80f},
                    {1, 1, 0.20f}
                };
                c.ppo_cfg.gae_gamma = 0.997f;
                c.ppo_cfg.entropy_coef = 0.025f;
            }
        },
        {
            "Stage 4: 3v3 Championship",
            50'000'000'000LL,
            [](RunnerConfig& c) {
                c.match_distributions = {
                    {3, 3, 0.65f},
                    {2, 2, 0.20f},
                    {1, 1, 0.15f}
                };
                c.ppo_cfg.gae_gamma = 0.997f;
                c.ppo_cfg.entropy_coef = 0.020f;
            }
        },
        {
            "Stage 5: 1v2 Outnumbered",
            100'000'000'000LL,
            [](RunnerConfig& c) {
                c.match_distributions = {
                    {1, 2, 0.85f},
                    {1, 1, 0.15f}
                };
                c.ppo_cfg.gae_gamma = 0.998f;
                c.ppo_cfg.entropy_coef = 0.018f;
            }
        },
        {
            "Stage 6: 1v3 Championship Polish",
            150'000'000'000LL,
            [](RunnerConfig& c) {
                c.match_distributions = {
                    {1, 3, 0.85f},
                    {1, 1, 0.05f},
                    {2, 2, 0.05f},
                    {3, 3, 0.05f}
                };
                c.ppo_cfg.gae_gamma = 0.998f;
                c.ppo_cfg.entropy_coef = 0.015f;
                c.ppo_cfg.clip_ratio = 0.15f;
                c.ppo_cfg.lr_schedule = LrSchedule::linear(100'000'000'000LL, 145'000'000'000LL, 1.0f, 0.25f);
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