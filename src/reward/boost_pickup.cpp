// buta-ppo/src/reward/boost_pickup.cpp
#include "reward_manager.hpp"
#include "rewards.hpp"
#include "env/rocketsim_env.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace buta_ppo::reward {

/**
 * @brief Rewards boost pickups by sqrt(cur/100) - sqrt(prev/100), multiplying small-pad pickups
 *        by `small_pad_scale` (default 1.12x = +12% relative to big pads).
 */
class BoostPickupReward : public RewardFunction {
    float small_pad_scale_;
    bool small_picked_this_tick_ = false;
    bool big_picked_this_tick_ = false;

public:
    explicit BoostPickupReward(float small_pad_scale = 1.12f)
        : small_pad_scale_(small_pad_scale) {}

    void reset(const ffi::ArenaState& /*initial_state*/) override {
        small_picked_this_tick_ = false;
        big_picked_this_tick_ = false;
    }

    void pre_tick(
        const std::vector<env::AgentMeta>& /*agents*/,
        const ffi::ArenaState& current_state,
        const ffi::ArenaState& previous_state
    ) override {
        small_picked_this_tick_ = false;
        big_picked_this_tick_ = false;
        for (size_t idx = 0; idx < 28; ++idx) {
            if (previous_state.boost_pads.small[idx] <= 0.0f && current_state.boost_pads.small[idx] > 0.0f) {
                small_picked_this_tick_ = true;
                break;
            }
        }
        for (size_t idx = 0; idx < 6; ++idx) {
            if (previous_state.boost_pads.big[idx] <= 0.0f && current_state.boost_pads.big[idx] > 0.0f) {
                big_picked_this_tick_ = true;
                break;
            }
        }
    }

    float get_reward(const env::AgentMeta& agent, const ffi::ArenaState& state, const ffi::ArenaState& prev_state) override {
        if (agent.car_id >= 8) return 0.0f;
        const auto& car = state.cars[agent.car_id];
        const auto& prev_car = prev_state.cars[agent.car_id];
        if (car.is_demoed || prev_car.is_demoed || !state.events.car_got_boost[agent.car_id]) {
            return 0.0f;
        }
        if (car.boost <= prev_car.boost) {
            return 0.0f;
        }

        const float prev_frac = std::clamp(prev_car.boost / 100.0f, 0.0f, 1.0f);
        const float cur_frac = std::clamp(car.boost / 100.0f, 0.0f, 1.0f);
        const float sqrt_gain = std::sqrt(cur_frac) - std::sqrt(prev_frac);

        // Distinguish small pads vs big pads if both were picked up on the same tick.
        const float boost_delta = car.boost - prev_car.boost;
        bool is_small = false;
        if (small_picked_this_tick_ && !big_picked_this_tick_) {
            is_small = true;
        } else if (small_picked_this_tick_ && big_picked_this_tick_) {
            is_small = (boost_delta <= 12.01f && car.boost < 99.9f);
        } else if (!small_picked_this_tick_ && !big_picked_this_tick_) {
            is_small = (boost_delta <= 12.01f && car.boost < 99.9f);
        }

        return sqrt_gain * (is_small ? small_pad_scale_ : 1.0f);
    }

    [[nodiscard]] std::unique_ptr<RewardFunction> clone() const override {
        return std::make_unique<BoostPickupReward>(*this);
    }
};

std::unique_ptr<RewardFunction> create_boost_pickup_reward(float small_pad_scale) {
    return std::make_unique<BoostPickupReward>(small_pad_scale);
}

} // namespace buta_ppo::reward
