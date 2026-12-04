// buta-ppo/src/rl/ppo_trainer.cpp
#include "ppo_trainer.hpp"
#include "rollout_buffer.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>

#if defined(__linux__)
#include <dlfcn.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <utility>

namespace buta_ppo::rl {

namespace {

void configure_fast_cuda_paths(torch::Device pri, std::optional<torch::Device> sec) {
    if (!pri.is_cuda()) return;
    at::globalContext().setAllowFP16ReductionCuBLAS(true);
    at::globalContext().setAllowFP16BF16ReductionMathSDP(true);

#if defined(__linux__)
    if (sec.has_value() && sec->is_cuda() && *sec != pri) {
        using CanAccessFn = int (*)(int*, int, int);
        using SetDevFn = int (*)(int);
        using EnablePeerFn = int (*)(int, unsigned int);
        using LastErrFn = int (*)();

        const auto can_access = reinterpret_cast<CanAccessFn>(dlsym(RTLD_DEFAULT, "cudaDeviceCanAccessPeer"));
        const auto set_dev = reinterpret_cast<SetDevFn>(dlsym(RTLD_DEFAULT, "cudaSetDevice"));
        const auto enable_peer = reinterpret_cast<EnablePeerFn>(dlsym(RTLD_DEFAULT, "cudaDeviceEnablePeerAccess"));
        const auto last_err = reinterpret_cast<LastErrFn>(dlsym(RTLD_DEFAULT, "cudaGetLastError"));
        if (can_access && set_dev && enable_peer && last_err) {
            const int d0 = pri.index() >= 0 ? pri.index() : 0;
            const int d1 = sec->index() >= 0 ? sec->index() : 1;
            int can_01 = 0, can_10 = 0;
            if (can_access(&can_01, d0, d1) == 0 && can_01) {
                set_dev(d0);
                if (enable_peer(d1, 0) != 0) (void)last_err();
            }
            if (can_access(&can_10, d1, d0) == 0 && can_10) {
                set_dev(d1);
                if (enable_peer(d0, 0) != 0) (void)last_err();
            }
            set_dev(d0);
        }
    }
#else
    (void)sec;
#endif
}

} // namespace

PPOTrainer::PPOTrainer(PPOConfig config, ActorCritic actor_critic, torch::Device device, bool verbose,
                       ActorCritic secondary_actor_critic, std::optional<torch::Device> secondary_device)
    : config_(config), actor_critic_(actor_critic), device_(device) {
    const std::vector<ParamInfo> layout = actor_critic_->parameter_layout();
    for (const auto& info : layout) {
        param_names_.push_back(info.name);
        params_.push_back(info.tensor);
    }

    int64_t shared_count = 0, actor_count = 0, critic_count = 0;
    for (const auto& info : layout) {
        switch (info.section) {
            case ParamSection::Shared: shared_count += info.tensor.numel(); break;
            case ParamSection::Actor:  actor_count += info.tensor.numel(); break;
            case ParamSection::Critic: critic_count += info.tensor.numel(); break;
        }
    }

    config_.lr_schedule.validate();
    {
        c10::cuda::OptionalCUDAGuard train_guard(device_.is_cuda() ? std::optional<c10::Device>(device_) : std::nullopt);
        const auto scalar_f32 = torch::TensorOptions().device(device_).dtype(torch::kFloat32);
        const auto scalar_i32 = torch::TensorOptions().device(device_).dtype(torch::kInt32);
        base_lr_scale_ = torch::ones({}, scalar_f32);
        lr_scale_ = torch::ones({}, scalar_f32);
        optimizers_ = build_optimizers(layout, config_.optimizer, lr_scale_);

        use_amp_scaler_ = (preferred_amp_dtype(device_) == torch::kFloat16);
        grad_scale_ = torch::full({}, use_amp_scaler_ ? 4.0f : 1.0f, scalar_f32);
        growth_tracker_ = torch::zeros({}, scalar_i32);
        found_inf_ = torch::zeros({}, scalar_f32);
        pri_unscale_factor_ = torch::ones({}, scalar_f32);
        sec_weight_factor_ = torch::ones({}, scalar_f32);
    }
    configure_fast_cuda_paths(device_, secondary_device);

    grads_.reserve(params_.size());
    {
        c10::cuda::OptionalCUDAGuard train_guard(device_.is_cuda() ? std::optional<c10::Device>(device_) : std::nullopt);
        int64_t pri_total_numel = 0;
        for (const auto& p : params_) {
            pri_total_numel += p.numel();
        }
        flat_pri_grads_ = torch::zeros({pri_total_numel}, torch::TensorOptions().device(device_).dtype(torch::kFloat32));
        torch::NoGradGuard no_grad;
        int64_t off = 0;
        for (auto& p : params_) {
            const int64_t n = p.numel();
            p.mutable_grad() = flat_pri_grads_.narrow(0, off, n).view(p.sizes());
            grads_.push_back(p.grad());
            off += n;
        }
        pri_flat_grad_vec_ = {flat_pri_grads_};
    }

    if (secondary_actor_critic.get() != nullptr && secondary_device.has_value()
        && secondary_device->is_cuda() && *secondary_device != device_ && config_.mini_batch_size >= 4) {
        dual_gpu_train_ = true;
        sec_actor_critic_ = secondary_actor_critic;
        sec_device_ = *secondary_device;

        c10::cuda::OptionalCUDAGuard sec_guard(sec_device_);
        sec_grad_scale_ = torch::full({}, use_amp_scaler_ ? 4.0f : 1.0f, torch::TensorOptions().device(sec_device_).dtype(torch::kFloat32));
        for (const auto& info : sec_actor_critic_->parameter_layout()) {
            sec_params_.push_back(info.tensor);
        }
        TORCH_CHECK(sec_params_.size() == params_.size(), "Secondary replica parameter count mismatch.");
        int64_t total_numel = 0;
        for (const auto& sp : sec_params_) {
            total_numel += sp.numel();
        }
        const auto sec_opts = torch::TensorOptions().device(sec_device_).dtype(torch::kFloat32);
        const auto sec_comm_opts = torch::TensorOptions().device(sec_device_).dtype(torch::kFloat16);
        flat_sec_grads_ = torch::zeros({total_numel}, sec_opts);
        flat_sec_params_ = torch::empty({total_numel}, sec_opts);
        flat_sec_grads_comm_ = torch::empty({total_numel}, sec_comm_opts);
        flat_sec_params_comm_ = torch::empty({total_numel}, sec_comm_opts);
        sec_grads_.reserve(sec_params_.size());
        sec_param_views_.reserve(sec_params_.size());
        {
            torch::NoGradGuard no_grad;
            int64_t off = 0;
            for (auto& sp : sec_params_) {
                const int64_t n = sp.numel();
                sp.mutable_grad() = flat_sec_grads_.narrow(0, off, n).view(sp.sizes());
                sec_grads_.push_back(sp.grad());
                sec_param_views_.push_back(flat_sec_params_.narrow(0, off, n).view(sp.sizes()));
                off += n;
            }
        }

        c10::cuda::OptionalCUDAGuard pri_guard(device_);
        const auto pri_opts = torch::TensorOptions().device(device_).dtype(torch::kFloat32);
        const auto pri_comm_opts = torch::TensorOptions().device(device_).dtype(torch::kFloat16);
        flat_stage_grads_ = torch::empty({total_numel}, pri_opts);
        flat_pri_params_ = torch::empty({total_numel}, pri_opts);
        flat_stage_grads_comm_ = torch::empty({total_numel}, pri_comm_opts);
        flat_pri_params_comm_ = torch::empty({total_numel}, pri_comm_opts);
        stage_grads_.reserve(params_.size());
        pri_param_views_.reserve(params_.size());
        {
            torch::NoGradGuard no_grad;
            int64_t off = 0;
            for (const auto& p : params_) {
                const int64_t n = p.numel();
                stage_grads_.push_back(flat_stage_grads_.narrow(0, off, n).view(p.sizes()));
                pri_param_views_.push_back(flat_pri_params_.narrow(0, off, n).view(p.sizes()));
                off += n;
            }
            stage_flat_grad_vec_ = {flat_stage_grads_};
        }
    }

    if (verbose) {
        const auto amp_str = preferred_amp_dtype(device_) == torch::kFloat16 ? "FP16 Tensor Cores"
                           : preferred_amp_dtype(device_) == torch::kBFloat16 ? "BF16" : "FP32";
        std::cout << "Model Parameters: " << shared_count + actor_count + critic_count
                  << "\n | Shared: " << shared_count
                  << "\n | Actor:  " << actor_count
                  << "\n | Critic: " << critic_count
                  << "\n | Precision: " << amp_str
                  << (dual_gpu_train_ ? (" | Data-Parallel GPUs: " + device_.str() + " + " + sec_device_.str()) : "")
                  << "\n";
    }
}

void PPOTrainer::set_lr_scale(float scale) {
    if (scale != lr_scale_value_) {
        base_lr_scale_.fill_(scale);
        lr_scale_.fill_(scale);
        lr_scale_value_ = scale;
    }
}

std::vector<std::pair<std::string, torch::Tensor>> PPOTrainer::optimizer_state() const {
    std::vector<std::pair<std::string, torch::Tensor>> state;
    for (const auto& opt : optimizers_) {
        auto opt_state = opt->named_state();
        state.insert(state.end(), std::make_move_iterator(opt_state.begin()), std::make_move_iterator(opt_state.end()));
    }
    return state;
}

void PPOTrainer::save_optimizer(const std::string& path) const {
    torch::serialize::OutputArchive archive;
    for (const auto& [key, tensor] : optimizer_state()) {
        archive.write(key, tensor, /*is_buffer=*/true);
    }
    archive.save_to(path);
}

bool PPOTrainer::load_optimizer(const std::string& path) {
    torch::serialize::InputArchive archive;
    try {
        archive.load_from(path, device_);
    } catch (const std::exception& e) {
        std::cerr << "[WARN] Could not read optimizer state from " << path << ": " << e.what() << "\n";
        return false;
    }

    // Read and validate every entry before touching the live state so a mismatch leaves it untouched.
    // A changed network or optimizer type shows up here as a missing key or a shape mismatch.
    const auto state = optimizer_state();
    std::vector<torch::Tensor> loaded;
    loaded.reserve(state.size());
    for (const auto& [key, target] : state) {
        torch::Tensor t;
        if (!archive.try_read(key, t, /*is_buffer=*/true) || !t.sizes().equals(target.sizes())) {
            std::cerr << "[WARN] Optimizer state in " << path << " does not match the current network and optimizers at '"
                      << key << "'.\n";
            return false;
        }
        loaded.push_back(t);
    }

    // Copy into the existing tensors so their device addresses (used by the CUDA graph) stay fixed.
    torch::NoGradGuard no_grad;
    for (size_t i = 0; i < state.size(); ++i) {
        state[i].second.copy_(loaded[i]);
    }
    return true;
}

void PPOTrainer::graph_safe_clip_grad_norm(const std::vector<torch::Tensor>& grads, float max_norm) {
    if (grads.empty()) return;

    torch::NoGradGuard no_grad;

    // Multi-tensor kernels: per-grad norms in one launch, then the global norm from the stacked norms.
    const std::vector<torch::Tensor> norms = torch::_foreach_norm(grads, 2);
    torch::Tensor total_norm = torch::linalg_vector_norm(torch::stack(norms), 2);
    torch::Tensor clip_coef = torch::clamp_max(max_norm / (total_norm + 1e-6f), 1.0f);

    torch::_foreach_mul_(grads, clip_coef);
}

void PPOTrainer::forward_backward_on(
    ActorCritic& model, torch::Tensor& flat_grads, torch::Device dev,
    const torch::Tensor& loss_scale,
    const torch::Tensor& mb_obs, const torch::Tensor& mb_actions, const torch::Tensor& mb_masks,
    const torch::Tensor& mb_old_log_probs, const torch::Tensor& mb_advantages, const torch::Tensor& mb_returns,
    torch::Tensor& out_policy_loss, torch::Tensor& out_approx_kl, torch::Tensor& out_clip_fraction,
    torch::Tensor& out_value_loss, torch::Tensor& out_entropy, torch::Tensor& out_normalized_entropy
) {
    torch::Tensor loss;
    {
        AmpAutocastGuard amp_guard(dev);

        auto [new_log_probs, entropy, new_values] = model->evaluate_actions(mb_obs, mb_actions, mb_masks);

        torch::Tensor log_ratio = new_log_probs - mb_old_log_probs;
        torch::Tensor ratio = log_ratio.exp();

        torch::Tensor approx_kl = ((ratio - 1.0f) - log_ratio).mean();
        torch::Tensor clip_fraction = ((ratio - 1.0f).abs() > config_.clip_ratio).to(torch::kFloat32).mean();

        torch::Tensor pg_loss1 = mb_advantages * ratio;
        torch::Tensor pg_loss2 = mb_advantages * torch::clamp(ratio, 1.0f - config_.clip_ratio, 1.0f + config_.clip_ratio);
        torch::Tensor policy_loss = -torch::min(pg_loss1, pg_loss2).mean();

        torch::Tensor value_loss = torch::nn::functional::mse_loss(new_values.squeeze(-1), mb_returns);
        torch::Tensor entropy_loss = -entropy.mean() * config_.entropy_coef;

        torch::Tensor num_valid = mb_masks.sum(-1).to(torch::kFloat32).clamp_min(2.0f);
        torch::Tensor normalized_entropy = (entropy.detach() / num_valid.log()).mean();

        loss = policy_loss + config_.value_coef * value_loss + entropy_loss;

        out_policy_loss.copy_(policy_loss.detach());
        out_approx_kl.copy_(approx_kl.detach());
        out_clip_fraction.copy_(clip_fraction.detach());
        out_value_loss.copy_(value_loss.detach());
        out_entropy.copy_(entropy.mean().detach());
        out_normalized_entropy.copy_(normalized_entropy);
    }

    // Zero the single backing gradient buffer so all views clear in one launch while keeping addresses fixed.
    flat_grads.zero_();
    (loss * loss_scale).backward();
}

void PPOTrainer::pack_primary_params_comm(bool non_blocking) {
    torch::NoGradGuard no_grad;
    torch::_foreach_copy_(pri_param_views_, params_, non_blocking);
    flat_pri_params_comm_.copy_(flat_pri_params_, non_blocking);
}

void PPOTrainer::execute_sec_minibatch_graph_logic() {
    {
        torch::NoGradGuard no_grad;
        flat_sec_params_.copy_(flat_sec_params_comm_, true);
        torch::_foreach_copy_(sec_params_, sec_param_views_, true);
    }
    forward_backward_on(
        sec_actor_critic_, flat_sec_grads_, sec_device_, sec_grad_scale_,
        sec_mb_obs_, sec_mb_actions_, sec_mb_action_masks_,
        sec_mb_old_log_probs_, sec_mb_advantages_, sec_mb_returns_,
        sec_policy_loss_, sec_approx_kl_, sec_clip_fraction_,
        sec_value_loss_, sec_entropy_, sec_normalized_entropy_
    );
    {
        torch::NoGradGuard no_grad;
        // Preserve any Inf/NaN into FP16 comm so the primary GradScaler catches secondary overflow and skips cleanly.
        flat_sec_grads_comm_.copy_(flat_sec_grads_ / sec_grad_scale_, true);
    }
}

void PPOTrainer::reduce_and_step_graph_logic() {
    if (dual_gpu_train_) {
        {
            torch::NoGradGuard no_grad;
            flat_stage_grads_.copy_(flat_stage_grads_comm_, true);
        }
        const float total_mb = static_cast<float>(pri_mb_size_ + sec_mb_size_);
        const float w0 = static_cast<float>(pri_mb_size_) / total_mb;
        const float w1 = static_cast<float>(sec_mb_size_) / total_mb;

        if (use_amp_scaler_) {
            torch::NoGradGuard no_grad;
            found_inf_.zero_();
            pri_unscale_factor_.copy_(grad_scale_).reciprocal_().mul_(w0);
            sec_weight_factor_.fill_(w1);
            torch::_amp_foreach_non_finite_check_and_unscale_(pri_flat_grad_vec_, found_inf_, pri_unscale_factor_);
            torch::_amp_foreach_non_finite_check_and_unscale_(stage_flat_grad_vec_, found_inf_, sec_weight_factor_);

            const torch::Tensor step_ok = (found_inf_ == 0.0f).to(torch::kFloat32);
            flat_pri_grads_.nan_to_num_(0.0, 0.0, 0.0).mul_(step_ok);
            flat_stage_grads_.nan_to_num_(0.0, 0.0, 0.0).mul_(step_ok);
            flat_pri_grads_.add_(flat_stage_grads_);
            lr_scale_.copy_(base_lr_scale_).mul_(step_ok);
        } else {
            torch::NoGradGuard no_grad;
            flat_pri_grads_.mul_(w0);
            flat_pri_grads_.add_(flat_stage_grads_, w1);
            lr_scale_.copy_(base_lr_scale_);
        }
    } else if (use_amp_scaler_) {
        torch::NoGradGuard no_grad;
        found_inf_.zero_();
        pri_unscale_factor_.copy_(grad_scale_).reciprocal_();
        torch::_amp_foreach_non_finite_check_and_unscale_(pri_flat_grad_vec_, found_inf_, pri_unscale_factor_);

        const torch::Tensor step_ok = (found_inf_ == 0.0f).to(torch::kFloat32);
        flat_pri_grads_.nan_to_num_(0.0, 0.0, 0.0).mul_(step_ok);
        lr_scale_.copy_(base_lr_scale_).mul_(step_ok);
    } else {
        lr_scale_.copy_(base_lr_scale_);
    }

    {
        torch::NoGradGuard no_grad;
        const torch::Tensor total_norm = torch::linalg_vector_norm(flat_pri_grads_, 2);
        const torch::Tensor clip_coef = torch::clamp_max(config_.max_grad_norm / (total_norm + 1e-6f), 1.0f);
        flat_pri_grads_.mul_(clip_coef);
    }
    for (const auto& opt : optimizers_) {
        opt->step();
    }
    if (use_amp_scaler_) {
        torch::NoGradGuard no_grad;
        torch::_amp_update_scale_(grad_scale_, growth_tracker_, found_inf_, /*growth=*/2.0, /*backoff=*/0.5, /*growth_interval=*/1000);
        grad_scale_.clamp_(0.25f, 16.0f);
    }
    if (dual_gpu_train_) {
        pack_primary_params_comm(true);
    }
}

void PPOTrainer::execute_minibatch_graph_logic() {
    forward_backward_on(
        actor_critic_, flat_pri_grads_, device_, grad_scale_,
        static_mb_obs_, static_mb_actions_, static_mb_action_masks_,
        static_mb_old_log_probs_, static_mb_advantages_, static_mb_returns_,
        static_policy_loss_, static_approx_kl_, static_clip_fraction_,
        static_value_loss_, static_entropy_, static_normalized_entropy_
    );
    if (!dual_gpu_train_) {
        reduce_and_step_graph_logic();
    }
}

void PPOTrainer::setup_mb_buffers(int64_t mb_size, int64_t obs_dim, int64_t mask_dim, torch::Device buf_dev) {
    const bool offloaded = (buf_dev != device_);
    const auto float_opts = torch::TensorOptions().device(device_).dtype(torch::kFloat32);
    const auto int_opts = torch::TensorOptions().device(device_).dtype(torch::kInt64);
    const auto bool_opts = torch::TensorOptions().device(device_).dtype(torch::kBool);

    sec_mb_size_ = dual_gpu_train_ ? (mb_size / 2) : 0;
    pri_mb_size_ = mb_size - sec_mb_size_;

    static_mb_obs_ = torch::empty({pri_mb_size_, obs_dim}, float_opts);
    static_mb_actions_ = torch::empty({pri_mb_size_}, int_opts);
    static_mb_action_masks_ = torch::empty({pri_mb_size_, mask_dim}, bool_opts);
    static_mb_old_log_probs_ = torch::empty({pri_mb_size_}, float_opts);
    static_mb_advantages_ = torch::empty({pri_mb_size_}, float_opts);
    static_mb_returns_ = torch::empty({pri_mb_size_}, float_opts);

    static_policy_loss_ = torch::zeros({1}, float_opts);
    static_approx_kl_ = torch::zeros({1}, float_opts);
    static_clip_fraction_ = torch::zeros({1}, float_opts);
    static_value_loss_ = torch::zeros({1}, float_opts);
    static_entropy_ = torch::zeros({1}, float_opts);
    static_normalized_entropy_ = torch::zeros({1}, float_opts);

    if (offloaded || dual_gpu_train_) {
        const torch::Device stage_dev = offloaded ? buf_dev : device_;
        const int64_t stage_rows = offloaded ? pri_mb_size_ : sec_mb_size_;
        c10::cuda::OptionalCUDAGuard stage_guard(stage_dev.is_cuda() ? std::optional<c10::Device>(stage_dev) : std::nullopt);
        const auto b_float_opts = torch::TensorOptions().device(stage_dev).dtype(torch::kFloat32);
        const auto b_int_opts = torch::TensorOptions().device(stage_dev).dtype(torch::kInt64);
        const auto b_bool_opts = torch::TensorOptions().device(stage_dev).dtype(torch::kBool);
        stage_mb_obs_ = torch::empty({stage_rows, obs_dim}, b_float_opts);
        stage_mb_actions_ = torch::empty({stage_rows}, b_int_opts);
        stage_mb_action_masks_ = torch::empty({stage_rows, mask_dim}, b_bool_opts);
        stage_mb_old_log_probs_ = torch::empty({stage_rows}, b_float_opts);
        stage_mb_advantages_ = torch::empty({stage_rows}, b_float_opts);
        stage_mb_returns_ = torch::empty({stage_rows}, b_float_opts);
    } else {
        stage_mb_obs_ = torch::Tensor();
        stage_mb_actions_ = torch::Tensor();
        stage_mb_action_masks_ = torch::Tensor();
        stage_mb_old_log_probs_ = torch::Tensor();
        stage_mb_advantages_ = torch::Tensor();
        stage_mb_returns_ = torch::Tensor();
    }

    if (dual_gpu_train_) {
        c10::cuda::OptionalCUDAGuard sec_guard(sec_device_);
        const auto s_float_opts = torch::TensorOptions().device(sec_device_).dtype(torch::kFloat32);
        const auto s_int_opts = torch::TensorOptions().device(sec_device_).dtype(torch::kInt64);
        const auto s_bool_opts = torch::TensorOptions().device(sec_device_).dtype(torch::kBool);

        sec_mb_obs_ = torch::empty({sec_mb_size_, obs_dim}, s_float_opts);
        sec_mb_actions_ = torch::empty({sec_mb_size_}, s_int_opts);
        sec_mb_action_masks_ = torch::empty({sec_mb_size_, mask_dim}, s_bool_opts);
        sec_mb_old_log_probs_ = torch::empty({sec_mb_size_}, s_float_opts);
        sec_mb_advantages_ = torch::empty({sec_mb_size_}, s_float_opts);
        sec_mb_returns_ = torch::empty({sec_mb_size_}, s_float_opts);

        sec_policy_loss_ = torch::zeros({1}, s_float_opts);
        sec_approx_kl_ = torch::zeros({1}, s_float_opts);
        sec_clip_fraction_ = torch::zeros({1}, s_float_opts);
        sec_value_loss_ = torch::zeros({1}, s_float_opts);
        sec_entropy_ = torch::zeros({1}, s_float_opts);
        sec_normalized_entropy_ = torch::zeros({1}, s_float_opts);
    } else {
        sec_mb_obs_ = torch::Tensor();
        sec_mb_actions_ = torch::Tensor();
        sec_mb_action_masks_ = torch::Tensor();
        sec_mb_old_log_probs_ = torch::Tensor();
        sec_mb_advantages_ = torch::Tensor();
        sec_mb_returns_ = torch::Tensor();
        sec_policy_loss_ = torch::Tensor();
        sec_approx_kl_ = torch::Tensor();
        sec_clip_fraction_ = torch::Tensor();
        sec_value_loss_ = torch::Tensor();
        sec_entropy_ = torch::Tensor();
        sec_normalized_entropy_ = torch::Tensor();
    }
}

void PPOTrainer::clear_mb_buffers() {
    static_mb_obs_ = torch::Tensor();
    static_mb_actions_ = torch::Tensor();
    static_mb_action_masks_ = torch::Tensor();
    static_mb_old_log_probs_ = torch::Tensor();
    static_mb_advantages_ = torch::Tensor();
    static_mb_returns_ = torch::Tensor();
    stage_mb_obs_ = torch::Tensor();
    stage_mb_actions_ = torch::Tensor();
    stage_mb_action_masks_ = torch::Tensor();
    stage_mb_old_log_probs_ = torch::Tensor();
    stage_mb_advantages_ = torch::Tensor();
    stage_mb_returns_ = torch::Tensor();
    sec_mb_obs_ = torch::Tensor();
    sec_mb_actions_ = torch::Tensor();
    sec_mb_action_masks_ = torch::Tensor();
    sec_mb_old_log_probs_ = torch::Tensor();
    sec_mb_advantages_ = torch::Tensor();
    sec_mb_returns_ = torch::Tensor();
}

void PPOTrainer::copy_minibatch_inputs(
    const torch::Tensor& mb_inds, const torch::Tensor& b_obs, const torch::Tensor& b_actions,
    const torch::Tensor& b_action_masks, const torch::Tensor& b_log_probs,
    const torch::Tensor& b_advantages, const torch::Tensor& b_returns,
    torch::Device buf_dev, bool has_pending_step_event, at::cuda::CUDAEvent* step_done_0
) {
    const bool offloaded = (buf_dev != device_);
    const int64_t mb_size = mb_inds.size(0);

    if (dual_gpu_train_ && !offloaded) {
        const torch::Tensor pri_inds = mb_inds.slice(0, 0, pri_mb_size_);
        const torch::Tensor sec_inds = mb_inds.slice(0, pri_mb_size_, mb_size);

        torch::index_select_out(static_mb_obs_, b_obs, 0, pri_inds);
        torch::index_select_out(static_mb_actions_, b_actions, 0, pri_inds);
        torch::index_select_out(static_mb_action_masks_, b_action_masks, 0, pri_inds);
        torch::index_select_out(static_mb_old_log_probs_, b_log_probs, 0, pri_inds);
        torch::index_select_out(static_mb_advantages_, b_advantages, 0, pri_inds);
        torch::index_select_out(static_mb_returns_, b_returns, 0, pri_inds);

        torch::index_select_out(stage_mb_obs_, b_obs, 0, sec_inds);
        torch::index_select_out(stage_mb_actions_, b_actions, 0, sec_inds);
        torch::index_select_out(stage_mb_action_masks_, b_action_masks, 0, sec_inds);
        torch::index_select_out(stage_mb_old_log_probs_, b_log_probs, 0, sec_inds);
        torch::index_select_out(stage_mb_advantages_, b_advantages, 0, sec_inds);
        torch::index_select_out(stage_mb_returns_, b_returns, 0, sec_inds);

        if (!has_pending_step_event) {
            pack_primary_params_comm(true);
        }
        at::cuda::CUDAEvent inputs_ready_0;
        inputs_ready_0.record(at::cuda::getCurrentCUDAStream(device_.index()));

        {
            c10::cuda::OptionalCUDAGuard sec_guard(sec_device_);
            const auto sec_stream = at::cuda::getCurrentCUDAStream(sec_device_.index());
            inputs_ready_0.block(sec_stream);
            torch::NoGradGuard no_grad;
            sec_grad_scale_.copy_(grad_scale_, true);
            flat_sec_params_comm_.copy_(flat_pri_params_comm_, true);
            sec_mb_obs_.copy_(stage_mb_obs_, true);
            sec_mb_actions_.copy_(stage_mb_actions_, true);
            sec_mb_action_masks_.copy_(stage_mb_action_masks_, true);
            sec_mb_old_log_probs_.copy_(stage_mb_old_log_probs_, true);
            sec_mb_advantages_.copy_(stage_mb_advantages_, true);
            sec_mb_returns_.copy_(stage_mb_returns_, true);
        }
    } else if (dual_gpu_train_) {
        at::cuda::CUDAEvent weights_ready_0;
        if (!has_pending_step_event) {
            pack_primary_params_comm(true);
            weights_ready_0.record(at::cuda::getCurrentCUDAStream(device_.index()));
        }

        at::cuda::CUDAEvent inputs_ready_1;
        {
            c10::cuda::OptionalCUDAGuard sec_guard(sec_device_);
            const auto sec_stream = at::cuda::getCurrentCUDAStream(sec_device_.index());
            if (has_pending_step_event && step_done_0 != nullptr) {
                step_done_0->block(sec_stream);
            } else {
                weights_ready_0.block(sec_stream);
            }

            {
                torch::NoGradGuard no_grad;
                sec_grad_scale_.copy_(grad_scale_, true);
                flat_sec_params_comm_.copy_(flat_pri_params_comm_, true);
            }

            const torch::Tensor pri_inds = mb_inds.slice(0, 0, pri_mb_size_);
            const torch::Tensor sec_inds = mb_inds.slice(0, pri_mb_size_, mb_size);

            torch::index_select_out(stage_mb_obs_, b_obs, 0, pri_inds);
            torch::index_select_out(stage_mb_actions_, b_actions, 0, pri_inds);
            torch::index_select_out(stage_mb_action_masks_, b_action_masks, 0, pri_inds);
            torch::index_select_out(stage_mb_old_log_probs_, b_log_probs, 0, pri_inds);
            torch::index_select_out(stage_mb_advantages_, b_advantages, 0, pri_inds);
            torch::index_select_out(stage_mb_returns_, b_returns, 0, pri_inds);

            torch::index_select_out(sec_mb_obs_, b_obs, 0, sec_inds);
            torch::index_select_out(sec_mb_actions_, b_actions, 0, sec_inds);
            torch::index_select_out(sec_mb_action_masks_, b_action_masks, 0, sec_inds);
            torch::index_select_out(sec_mb_old_log_probs_, b_log_probs, 0, sec_inds);
            torch::index_select_out(sec_mb_advantages_, b_advantages, 0, sec_inds);
            torch::index_select_out(sec_mb_returns_, b_returns, 0, sec_inds);

            inputs_ready_1.record(sec_stream);
        }

        inputs_ready_1.block(at::cuda::getCurrentCUDAStream(device_.index()));
        static_mb_obs_.copy_(stage_mb_obs_, true);
        static_mb_actions_.copy_(stage_mb_actions_, true);
        static_mb_action_masks_.copy_(stage_mb_action_masks_, true);
        static_mb_old_log_probs_.copy_(stage_mb_old_log_probs_, true);
        static_mb_advantages_.copy_(stage_mb_advantages_, true);
        static_mb_returns_.copy_(stage_mb_returns_, true);
    } else if (offloaded) {
        {
            c10::cuda::OptionalCUDAGuard buf_guard(buf_dev.is_cuda() ? std::optional<c10::Device>(buf_dev) : std::nullopt);
            torch::index_select_out(stage_mb_obs_, b_obs, 0, mb_inds);
            torch::index_select_out(stage_mb_actions_, b_actions, 0, mb_inds);
            torch::index_select_out(stage_mb_action_masks_, b_action_masks, 0, mb_inds);
            torch::index_select_out(stage_mb_old_log_probs_, b_log_probs, 0, mb_inds);
            torch::index_select_out(stage_mb_advantages_, b_advantages, 0, mb_inds);
            torch::index_select_out(stage_mb_returns_, b_returns, 0, mb_inds);
        }
        static_mb_obs_.copy_(stage_mb_obs_, false);
        static_mb_actions_.copy_(stage_mb_actions_, false);
        static_mb_action_masks_.copy_(stage_mb_action_masks_, false);
        static_mb_old_log_probs_.copy_(stage_mb_old_log_probs_, false);
        static_mb_advantages_.copy_(stage_mb_advantages_, false);
        static_mb_returns_.copy_(stage_mb_returns_, false);
    } else {
        torch::index_select_out(static_mb_obs_, b_obs, 0, mb_inds);
        torch::index_select_out(static_mb_actions_, b_actions, 0, mb_inds);
        torch::index_select_out(static_mb_action_masks_, b_action_masks, 0, mb_inds);
        torch::index_select_out(static_mb_old_log_probs_, b_log_probs, 0, mb_inds);
        torch::index_select_out(static_mb_advantages_, b_advantages, 0, mb_inds);
        torch::index_select_out(static_mb_returns_, b_returns, 0, mb_inds);
    }
}

void PPOTrainer::capture_active_graphs(bool capture_dual) {
    {
        at::cuda::CUDAStream capture_stream = at::cuda::getStreamFromPool();
        at::cuda::CUDAEvent inputs_ready;
        inputs_ready.record(at::cuda::getCurrentCUDAStream(device_.index()));
        inputs_ready.block(capture_stream);

        at::cuda::CUDAStreamGuard stream_guard(capture_stream);
        for (int i = 0; i < 3; i++) {
            execute_minibatch_graph_logic();
        }
        capture_stream.synchronize();
        c10::cuda::CUDACachingAllocator::emptyCache();

        graph_.capture_begin();
        execute_minibatch_graph_logic();
        graph_.capture_end();
        capture_stream.synchronize();
    }

    if (capture_dual) {
        {
            c10::cuda::OptionalCUDAGuard sec_guard(sec_device_);
            at::cuda::CUDAStream capture_stream_1 = at::cuda::getStreamFromPool();
            at::cuda::CUDAEvent sec_ready;
            sec_ready.record(at::cuda::getCurrentCUDAStream(sec_device_.index()));
            sec_ready.block(capture_stream_1);

            at::cuda::CUDAStreamGuard stream_guard_1(capture_stream_1);
            for (int i = 0; i < 3; i++) {
                execute_sec_minibatch_graph_logic();
            }
            capture_stream_1.synchronize();
            c10::cuda::CUDACachingAllocator::emptyCache();

            sec_graph_.capture_begin();
            execute_sec_minibatch_graph_logic();
            sec_graph_.capture_end();
            capture_stream_1.synchronize();
        }

        {
            {
                torch::NoGradGuard no_grad;
                flat_stage_grads_comm_.copy_(flat_sec_grads_comm_, false);
            }
            at::cuda::CUDAStream step_stream = at::cuda::getStreamFromPool();
            at::cuda::CUDAEvent step_ready;
            step_ready.record(at::cuda::getCurrentCUDAStream(device_.index()));
            step_ready.block(step_stream);

            at::cuda::CUDAStreamGuard step_guard(step_stream);
            for (int i = 0; i < 3; i++) {
                reduce_and_step_graph_logic();
            }
            step_stream.synchronize();
            c10::cuda::CUDACachingAllocator::emptyCache();

            step_graph_.capture_begin();
            reduce_and_step_graph_logic();
            step_graph_.capture_end();
            step_stream.synchronize();
        }
    }
}

std::unordered_map<std::string, float> PPOTrainer::train_step(const RolloutBuffer& buffer) {
    c10::cuda::OptionalCUDAGuard train_guard(device_.is_cuda() ? std::optional<c10::Device>(device_) : std::nullopt);
    actor_critic_->train();
    if (dual_gpu_train_) {
        sec_actor_critic_->train();
    }

    const torch::Device buf_dev = buffer.device();
    const bool offloaded = (buf_dev != device_);

    // Flatten and normalize on the buffer's device so offloaded buffers stay off cuda:0.
    const int64_t total_batch_size = buffer.obs_.size(0) * buffer.obs_.size(1);
    torch::Tensor b_obs, b_actions, b_action_masks, b_log_probs, b_advantages, b_returns;
    float explained_variance_val = 0.0f;
    {
        c10::cuda::OptionalCUDAGuard buf_guard(buf_dev.is_cuda() ? std::optional<c10::Device>(buf_dev) : std::nullopt);
        b_obs = buffer.obs_.view({ total_batch_size, -1 });
        b_actions = buffer.actions_.view({ total_batch_size });
        b_action_masks = buffer.action_masks_.view({ total_batch_size, -1 });
        b_log_probs = buffer.log_probs_.view({ total_batch_size });
        b_advantages = buffer.advantages_.view({ total_batch_size });
        b_returns = buffer.returns_.view({ total_batch_size });

        const torch::Tensor explained_variance =
            1.0f - (b_returns - buffer.values_.view({ total_batch_size })).var() / (b_returns.var() + 1e-8f);
        explained_variance_val = explained_variance.item<float>();

        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8f);

        if (!batch_indices_.defined() || batch_indices_.size(0) != total_batch_size || batch_indices_.device() != buf_dev) {
            batch_indices_ = torch::empty({ total_batch_size }, torch::TensorOptions().device(buf_dev).dtype(torch::kInt64));
        }
    }

    // Prepare metrics on the training device.
    torch::Tensor total_policy_loss_tsr = torch::zeros({1}, torch::TensorOptions().device(device_));
    torch::Tensor total_value_loss_tsr = torch::zeros({1}, torch::TensorOptions().device(device_));
    torch::Tensor total_entropy_tsr = torch::zeros({1}, torch::TensorOptions().device(device_));
    torch::Tensor total_normalized_entropy_tsr = torch::zeros({1}, torch::TensorOptions().device(device_));
    torch::Tensor total_approx_kl_tsr = torch::zeros({1}, torch::TensorOptions().device(device_));
    torch::Tensor total_clip_fraction_tsr = torch::zeros({1}, torch::TensorOptions().device(device_));

    int updates = 0;
    at::cuda::CUDAEvent step_done_0;
    bool has_pending_step_event = false;

    // PPO Epoch loop.
    for (int epoch = 0; epoch < config_.epochs; ++epoch) {
        {
            c10::cuda::OptionalCUDAGuard buf_guard(buf_dev.is_cuda() ? std::optional<c10::Device>(buf_dev) : std::nullopt);
            torch::randperm_out(batch_indices_, total_batch_size);
        }

        for (int64_t start = 0; start < total_batch_size; start += config_.mini_batch_size) {
            const int64_t end = std::min(start + config_.mini_batch_size, total_batch_size);
            const torch::Tensor mb_inds = batch_indices_.slice(0, start, end);
            const int64_t mb_size = mb_inds.size(0);

            if (!graph_captured_) {
                setup_mb_buffers(mb_size, b_obs.size(1), b_action_masks.size(1), buf_dev);

                // Save weights, optimizer state & GradScaler state so warmup/race leaves zero drift.
                std::vector<torch::Tensor> train_state = params_;
                for (const auto& [key, tensor] : optimizer_state()) {
                    train_state.push_back(tensor);
                }
                train_state.push_back(grad_scale_);
                train_state.push_back(growth_tracker_);
                train_state.push_back(lr_scale_);
                std::vector<torch::Tensor> backups;
                {
                    torch::NoGradGuard no_grad;
                    for (const auto& t : train_state) {
                        backups.push_back(t.clone());
                    }
                }

                const auto restore_state = [&] {
                    {
                        torch::NoGradGuard no_grad;
                        for (size_t i = 0; i < train_state.size(); ++i) {
                            train_state[i].copy_(backups[i]);
                        }
                        flat_pri_grads_.zero_();
                        if (dual_gpu_train_) {
                            pack_primary_params_comm(false);
                            at::cuda::getCurrentCUDAStream(device_.index()).synchronize();

                            c10::cuda::OptionalCUDAGuard sec_guard(sec_device_);
                            flat_sec_grads_.zero_();
                            sec_grad_scale_.copy_(grad_scale_, false);
                            flat_sec_params_comm_.copy_(flat_pri_params_comm_, false);
                            flat_sec_params_.copy_(flat_sec_params_comm_, false);
                            torch::_foreach_copy_(sec_params_, sec_param_views_, false);
                        }
                    }
                    at::cuda::getCurrentCUDAStream(device_.index()).synchronize();
                    if (dual_gpu_train_) {
                        c10::cuda::OptionalCUDAGuard sec_guard(sec_device_);
                        at::cuda::getCurrentCUDAStream(sec_device_.index()).synchronize();
                    }
                };

                if (dual_gpu_train_ && device_.is_cuda()) {
                    constexpr int kBenchIters = 4;

                    // 1) Measure captured Dual-GPU steady-state step time (including cross-PCIe weight/batch/grad transfers).
                    copy_minibatch_inputs(mb_inds, b_obs, b_actions, b_action_masks, b_log_probs, b_advantages, b_returns, buf_dev, false, nullptr);
                    capture_active_graphs(true);

                    at::cuda::CUDAEvent bench_step_done;
                    const auto run_dual_iter = [&](bool pending) {
                        copy_minibatch_inputs(mb_inds, b_obs, b_actions, b_action_masks, b_log_probs, b_advantages, b_returns, buf_dev, pending, &bench_step_done);
                        graph_.replay();
                        at::cuda::CUDAEvent sec_done;
                        {
                            c10::cuda::OptionalCUDAGuard sec_guard(sec_device_);
                            sec_graph_.replay();
                            sec_done.record(at::cuda::getCurrentCUDAStream(sec_device_.index()));
                        }
                        const auto pri_stream = at::cuda::getCurrentCUDAStream(device_.index());
                        sec_done.block(pri_stream);
                        {
                            torch::NoGradGuard no_grad;
                            flat_stage_grads_comm_.copy_(flat_sec_grads_comm_, true);
                        }
                        step_graph_.replay();
                        bench_step_done.record(pri_stream);
                    };
                    run_dual_iter(false);
                    at::cuda::getCurrentCUDAStream(device_.index()).synchronize();
                    {
                        c10::cuda::OptionalCUDAGuard sec_guard(sec_device_);
                        at::cuda::getCurrentCUDAStream(sec_device_.index()).synchronize();
                    }
                    const auto dual_t0 = std::chrono::high_resolution_clock::now();
                    for (int it = 0; it < kBenchIters; ++it) {
                        run_dual_iter(true);
                    }
                    at::cuda::getCurrentCUDAStream(device_.index()).synchronize();
                    {
                        c10::cuda::OptionalCUDAGuard sec_guard(sec_device_);
                        at::cuda::getCurrentCUDAStream(sec_device_.index()).synchronize();
                    }
                    const double dual_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - dual_t0).count() / kBenchIters;

                    graph_.reset();
                    sec_graph_.reset();
                    step_graph_.reset();
                    clear_mb_buffers();
                    c10::cuda::CUDACachingAllocator::emptyCache();
                    {
                        c10::cuda::OptionalCUDAGuard sec_guard(sec_device_);
                        c10::cuda::CUDACachingAllocator::emptyCache();
                    }
                    restore_state();

                    // 2) Measure captured Single-GPU step time on cuda:0 (zero cross-GPU PCIe communication).
                    double single_ms = std::numeric_limits<double>::infinity();
                    dual_gpu_train_ = false;
                    try {
                        setup_mb_buffers(mb_size, b_obs.size(1), b_action_masks.size(1), buf_dev);
                        copy_minibatch_inputs(mb_inds, b_obs, b_actions, b_action_masks, b_log_probs, b_advantages, b_returns, buf_dev, false, nullptr);
                        capture_active_graphs(false);

                        copy_minibatch_inputs(mb_inds, b_obs, b_actions, b_action_masks, b_log_probs, b_advantages, b_returns, buf_dev, false, nullptr);
                        graph_.replay();
                        at::cuda::getCurrentCUDAStream(device_.index()).synchronize();

                        const auto single_t0 = std::chrono::high_resolution_clock::now();
                        for (int it = 0; it < kBenchIters; ++it) {
                            copy_minibatch_inputs(mb_inds, b_obs, b_actions, b_action_masks, b_log_probs, b_advantages, b_returns, buf_dev, false, nullptr);
                            graph_.replay();
                        }
                        at::cuda::getCurrentCUDAStream(device_.index()).synchronize();
                        single_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - single_t0).count() / kBenchIters;
                    } catch (const c10::Error&) {
                        graph_.reset();
                        clear_mb_buffers();
                        c10::cuda::CUDACachingAllocator::emptyCache();
                        single_ms = std::numeric_limits<double>::infinity();
                    }

                    std::cout << std::fixed << std::setprecision(1)
                              << "[Trainer] Startup race (" << mb_size << " mb): Single-GPU ";
                    if (std::isfinite(single_ms)) {
                        std::cout << single_ms << " ms";
                    } else {
                        std::cout << "OOM";
                    }
                    std::cout << " vs Dual-GPU " << dual_ms << " ms -> using "
                              << (single_ms <= dual_ms ? ("Single-GPU (" + device_.str() + ")") : ("Dual-GPU (" + device_.str() + " + " + sec_device_.str() + ")"))
                              << "\n" << std::defaultfloat;

                    if (single_ms <= dual_ms) {
                        flat_sec_grads_ = torch::Tensor();
                        flat_sec_params_ = torch::Tensor();
                        flat_sec_grads_comm_ = torch::Tensor();
                        flat_sec_params_comm_ = torch::Tensor();
                        flat_stage_grads_ = torch::Tensor();
                        flat_pri_params_ = torch::Tensor();
                        flat_stage_grads_comm_ = torch::Tensor();
                        flat_pri_params_comm_ = torch::Tensor();
                        sec_grad_scale_ = torch::Tensor();
                        sec_params_.clear();
                        sec_grads_.clear();
                        stage_grads_.clear();
                        pri_param_views_.clear();
                        sec_param_views_.clear();
                        stage_flat_grad_vec_.clear();
                        sec_actor_critic_ = ActorCritic{nullptr};
                        {
                            c10::cuda::OptionalCUDAGuard sec_guard(sec_device_);
                            c10::cuda::CUDACachingAllocator::emptyCache();
                        }
                    } else {
                        graph_.reset();
                        clear_mb_buffers();
                        c10::cuda::CUDACachingAllocator::emptyCache();
                        dual_gpu_train_ = true;
                        restore_state();
                        setup_mb_buffers(mb_size, b_obs.size(1), b_action_masks.size(1), buf_dev);
                        copy_minibatch_inputs(mb_inds, b_obs, b_actions, b_action_masks, b_log_probs, b_advantages, b_returns, buf_dev, false, nullptr);
                        capture_active_graphs(true);
                    }
                } else {
                    copy_minibatch_inputs(mb_inds, b_obs, b_actions, b_action_masks, b_log_probs, b_advantages, b_returns, buf_dev, false, nullptr);
                    capture_active_graphs(dual_gpu_train_);
                }

                restore_state();
                copy_minibatch_inputs(mb_inds, b_obs, b_actions, b_action_masks, b_log_probs, b_advantages, b_returns, buf_dev, false, nullptr);
                graph_captured_ = true;
            } else {
                TORCH_CHECK(mb_size == pri_mb_size_ + sec_mb_size_, "A minibatch has ", mb_size,
                            " rows, but the captured training graph uses ", pri_mb_size_ + sec_mb_size_,
                            ". The steps per update must divide evenly by mini_batch_size.");
                copy_minibatch_inputs(mb_inds, b_obs, b_actions, b_action_masks, b_log_probs, b_advantages, b_returns, buf_dev, has_pending_step_event, &step_done_0);
            }


            if (dual_gpu_train_) {
                // Launch GPU 0 and GPU 1 forward+backward graphs simultaneously.
                graph_.replay();
                at::cuda::CUDAEvent sec_done;
                {
                    c10::cuda::OptionalCUDAGuard sec_guard(sec_device_);
                    sec_graph_.replay();
                    sec_done.record(at::cuda::getCurrentCUDAStream(sec_device_.index()));
                }

                const auto pri_stream = at::cuda::getCurrentCUDAStream(device_.index());
                sec_done.block(pri_stream);
                {
                    torch::NoGradGuard no_grad;
                    flat_stage_grads_comm_.copy_(flat_sec_grads_comm_, /*non_blocking=*/true);
                }
                step_graph_.replay();

                const float total_mb = static_cast<float>(mb_size);
                const float w0 = static_cast<float>(pri_mb_size_) / total_mb;
                const float w1 = static_cast<float>(sec_mb_size_) / total_mb;
                total_policy_loss_tsr += w0 * static_policy_loss_ + w1 * sec_policy_loss_.to(device_, true);
                total_value_loss_tsr += w0 * static_value_loss_ + w1 * sec_value_loss_.to(device_, true);
                total_entropy_tsr += w0 * static_entropy_ + w1 * sec_entropy_.to(device_, true);
                total_normalized_entropy_tsr += w0 * static_normalized_entropy_ + w1 * sec_normalized_entropy_.to(device_, true);
                total_approx_kl_tsr += w0 * static_approx_kl_ + w1 * sec_approx_kl_.to(device_, true);
                total_clip_fraction_tsr += w0 * static_clip_fraction_ + w1 * sec_clip_fraction_.to(device_, true);

                step_done_0.record(pri_stream);
                has_pending_step_event = true;
            } else {
                graph_.replay();

                total_policy_loss_tsr += static_policy_loss_;
                total_value_loss_tsr += static_value_loss_;
                total_entropy_tsr += static_entropy_;
                total_normalized_entropy_tsr += static_normalized_entropy_;
                total_approx_kl_tsr += static_approx_kl_;
                total_clip_fraction_tsr += static_clip_fraction_;
            }

            updates++;
        }
    }

    return {
        {"policy_loss", total_policy_loss_tsr.item<float>() / std::max(1, updates)},
        {"value_loss", total_value_loss_tsr.item<float>() / std::max(1, updates)},
        {"entropy", total_entropy_tsr.item<float>() / std::max(1, updates)},
        {"normalized_entropy", total_normalized_entropy_tsr.item<float>() / std::max(1, updates)},
        {"approx_kl", total_approx_kl_tsr.item<float>() / std::max(1, updates)},
        {"clip_fraction", total_clip_fraction_tsr.item<float>() / std::max(1, updates)},
        {"explained_variance", explained_variance_val},
        {"lr_scale", lr_scale_value_}
    };
}

} // namespace buta_ppo::rl