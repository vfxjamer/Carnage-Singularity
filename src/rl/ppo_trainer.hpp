// buta-ppo/src/rl/ppo_trainer.hpp
#pragma once

#include "actor_critic.hpp"
#include "optimizers.hpp"

#include <torch/torch.h>
#include <ATen/autocast_mode.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CUDAGraph.h>

#include <memory>
#include <optional>
#include <unordered_map>
#include <string>
#include <vector>

// Forward declaration.
namespace buta_ppo::rl { class RolloutBuffer; }

namespace buta_ppo::rl {

/**
 * @brief The config for the PPO hyperparameters and values.
 */
struct PPOConfig {
    float clip_ratio = 0.2f;
    float value_coef = 0.5f;
    float entropy_coef = 0.035f;
    float target_kl = 0.015f; // Does nothing, may add functionality later.
    float max_grad_norm = 0.5f;

    int epochs = 3;
    int64_t mini_batch_size = 1024; // Highly hardware-dependant. This is set by runner config initialization.

    float gae_gamma = 0.99f;
    float gae_lambda = 0.95f;

    // Optimizer per network section and parameter role. See `OptimizerConfig` presets.
    OptimizerConfig optimizer = OptimizerConfig::adam(3e-4f);
    // Scales every learning rate above by lifetime steps, e.g. for a decay. The default keeps them as set.
    LrSchedule lr_schedule;
};

/**
 * @brief Returns BF16 on Ampere+ (sm >= 80) and FP16 Tensor Core dtype on Turing/Volta (sm < 80).
 */
inline c10::ScalarType preferred_amp_dtype(torch::Device device) {
    if (!device.is_cuda()) return torch::kFloat32;
    const auto idx = device.index() >= 0 ? device.index() : 0;
    const auto* props = at::cuda::getDeviceProperties(idx);
    return props->major >= 8 ? torch::kBFloat16 : torch::kFloat16;
}

/**
 * @brief Enables hardware-native AMP mixed precision (BF16 on Ampere+, FP16 on Turing/Volta) for its scope.
 */
struct AmpAutocastGuard {
    bool prev_enabled = false;
    c10::ScalarType prev_dtype = torch::kFloat32;
    bool active = false;

    explicit AmpAutocastGuard(torch::Device device = torch::kCUDA) {
        prev_enabled = at::autocast::is_autocast_enabled(torch::kCUDA);
        prev_dtype = at::autocast::get_autocast_dtype(torch::kCUDA);
        const auto target = preferred_amp_dtype(device);
        if (target != torch::kFloat32) {
            active = true;
            at::autocast::set_autocast_enabled(torch::kCUDA, true);
            at::autocast::set_autocast_dtype(torch::kCUDA, target);
        }
    }

    ~AmpAutocastGuard() {
        if (active) {
            at::autocast::set_autocast_enabled(torch::kCUDA, prev_enabled);
            at::autocast::set_autocast_dtype(torch::kCUDA, prev_dtype);
            at::autocast::clear_cache();
        }
    }
};

using BFloat16AutocastGuard = AmpAutocastGuard;

/**
 * @brief Core training class that encapsulates the model and updating it according to collected experience.
 */
class PPOTrainer {
private:
    PPOConfig config_;
    ActorCritic actor_critic_;
    torch::Device device_;

    bool dual_gpu_train_ = false;
    ActorCritic sec_actor_critic_{nullptr};
    torch::Device sec_device_{torch::kCPU};

    std::vector<std::string> param_names_;
    std::vector<torch::Tensor> params_;
    std::vector<torch::Tensor> sec_params_;

    // One graph-safe optimizer per distinct spec. Together they cover every parameter exactly once.
    std::vector<std::unique_ptr<GraphSafeOptimizer>> optimizers_;
    // Every learning rate is multiplied by `lr_scale_` inside the training graph (masked by `step_ok` on overflow).
    torch::Tensor base_lr_scale_;
    torch::Tensor lr_scale_;
    float lr_scale_value_ = 1.0f;

    // CUDA-Graph-safe dynamic GradScaler state for FP16 Tensor Cores (init 4.0f, clamped [0.25f, 16.0f]).
    bool use_amp_scaler_ = false;
    torch::Tensor grad_scale_;
    torch::Tensor sec_grad_scale_;
    torch::Tensor growth_tracker_;
    torch::Tensor found_inf_;
    torch::Tensor pri_unscale_factor_;
    torch::Tensor sec_weight_factor_;

    // Pre-allocated gradient buffers so graph capture and reduction operate on fixed tensor addresses.
    std::vector<torch::Tensor> grads_;
    std::vector<torch::Tensor> sec_grads_;
    std::vector<torch::Tensor> stage_grads_;
    std::vector<torch::Tensor> pri_param_views_;
    std::vector<torch::Tensor> sec_param_views_;
    std::vector<torch::Tensor> pri_flat_grad_vec_;
    std::vector<torch::Tensor> stage_flat_grad_vec_;
    torch::Tensor flat_pri_grads_;
    torch::Tensor flat_sec_grads_;
    torch::Tensor flat_stage_grads_;
    torch::Tensor flat_pri_params_;
    torch::Tensor flat_sec_params_;
    // Half-precision packed buffers halve cross-GPU PCIe transfer bytes without changing master FP32 weights.
    torch::Tensor flat_sec_grads_comm_;
    torch::Tensor flat_stage_grads_comm_;
    torch::Tensor flat_pri_params_comm_;
    torch::Tensor flat_sec_params_comm_;

    // Mini-batch shuffling.
    torch::Tensor batch_indices_;

    // CUDA Graph state.
    at::cuda::CUDAGraph graph_;
    at::cuda::CUDAGraph sec_graph_;
    at::cuda::CUDAGraph step_graph_;
    bool graph_captured_ = false;

    int64_t pri_mb_size_ = 0;
    int64_t sec_mb_size_ = 0;

    // Graph inputs (primary).
    torch::Tensor static_mb_obs_;
    torch::Tensor static_mb_actions_;
    torch::Tensor static_mb_action_masks_;
    torch::Tensor static_mb_old_log_probs_;
    torch::Tensor static_mb_advantages_;
    torch::Tensor static_mb_returns_;

    // Staging inputs on the buffer's device when RolloutBuffer lives on a second GPU.
    torch::Tensor stage_mb_obs_;
    torch::Tensor stage_mb_actions_;
    torch::Tensor stage_mb_action_masks_;
    torch::Tensor stage_mb_old_log_probs_;
    torch::Tensor stage_mb_advantages_;
    torch::Tensor stage_mb_returns_;

    // Graph inputs (secondary worker GPU).
    torch::Tensor sec_mb_obs_;
    torch::Tensor sec_mb_actions_;
    torch::Tensor sec_mb_action_masks_;
    torch::Tensor sec_mb_old_log_probs_;
    torch::Tensor sec_mb_advantages_;
    torch::Tensor sec_mb_returns_;

    // Graph outputs (primary & secondary).
    torch::Tensor static_policy_loss_;
    torch::Tensor static_approx_kl_;
    torch::Tensor static_clip_fraction_;
    torch::Tensor static_value_loss_;
    torch::Tensor static_entropy_;
    torch::Tensor static_normalized_entropy_;

    torch::Tensor sec_policy_loss_;
    torch::Tensor sec_approx_kl_;
    torch::Tensor sec_clip_fraction_;
    torch::Tensor sec_value_loss_;
    torch::Tensor sec_entropy_;
    torch::Tensor sec_normalized_entropy_;

    void graph_safe_clip_grad_norm(const std::vector<torch::Tensor>& grads, float max_norm);
    void setup_mb_buffers(int64_t mb_size, int64_t obs_dim, int64_t mask_dim, torch::Device buf_dev);
    void clear_mb_buffers();
    void copy_minibatch_inputs(
        const torch::Tensor& mb_inds, const torch::Tensor& b_obs, const torch::Tensor& b_actions,
        const torch::Tensor& b_action_masks, const torch::Tensor& b_log_probs,
        const torch::Tensor& b_advantages, const torch::Tensor& b_returns,
        torch::Device buf_dev, bool has_pending_step_event, at::cuda::CUDAEvent* step_done_0
    );
    void capture_active_graphs(bool capture_dual);
    [[nodiscard]] std::vector<std::pair<std::string, torch::Tensor>> optimizer_state() const;

    void forward_backward_on(
        ActorCritic& model, torch::Tensor& flat_grads, torch::Device dev,
        const torch::Tensor& loss_scale,
        const torch::Tensor& mb_obs, const torch::Tensor& mb_actions, const torch::Tensor& mb_masks,
        const torch::Tensor& mb_old_log_probs, const torch::Tensor& mb_advantages, const torch::Tensor& mb_returns,
        torch::Tensor& out_policy_loss, torch::Tensor& out_approx_kl, torch::Tensor& out_clip_fraction,
        torch::Tensor& out_value_loss, torch::Tensor& out_entropy, torch::Tensor& out_normalized_entropy
    );
    void pack_primary_params_comm(bool non_blocking);
    void execute_sec_minibatch_graph_logic();
    void reduce_and_step_graph_logic();

public:
    /**
     * @param verbose Whether to print the network's parameter counts.
     */
    PPOTrainer(PPOConfig config, ActorCritic actor_critic, torch::Device device, bool verbose = true,
               ActorCritic secondary_actor_critic = ActorCritic{nullptr},
               std::optional<torch::Device> secondary_device = std::nullopt);

    /**
     * @brief Executes PPO optimization loop over collected rollouts.
     * 
     * @param buffer The Rollout buffer containing all the data for training.
     * @return Metrics averaged over minibatches: losses, entropy, normalized entropy, approx KL, and clip fraction.
     */
    [[nodiscard]] std::unordered_map<std::string, float> train_step(const RolloutBuffer& buffer);

    /**
     * @brief Sets the factor every learning rate is multiplied by from the next `train_step` on (1 at the start).
     *
     * @param scale The factor, usually `PPOConfig::lr_schedule` at the current steps.
     */
    void set_lr_scale(float scale);

    /**
     * @brief Saves the state of every optimizer, keyed by state and parameter name.
     *
     * @param path The file to write the optimizer state to.
     */
    void save_optimizer(const std::string& path) const;

    /**
     * @brief Loads optimizer state written by `save_optimizer` into the existing state tensors.
     *
     * If the file can't be read or doesn't match the network, the current state is left untouched.
     *
     * @param path The file to read the optimizer state from.
     * @return Whether the optimizer state was restored.
     */
    bool load_optimizer(const std::string& path);

    /**
     * @brief The core compute during consumption designed for CUDA graph capture and replay.
     */
    void execute_minibatch_graph_logic();
};

} // namespace buta_ppo::rl