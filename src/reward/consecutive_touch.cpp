// buta-ppo/src/reward/consecutive_touch.cpp
#include "reward_manager.hpp"
#include "rewards.hpp"
#include "env/rocketsim_env.hpp"

#include <array>
#include <memory>
#include <vector>

namespace buta_ppo::reward {

/**
 * @brief Rewards ball touches with full weight on a car's initial hit and scaled-down weight on consecutive hits
 *        by the same car before another car touches the ball.
 */
class ConsecutiveTouchReward : public RewardFunction {
    float consecutive_scale_;
    int last_touch_car_ = -1;
    std::array<float, 8> tick_rewards_{};

public:
    explicit ConsecutiveTouchReward(float consecutive_scale = 0.10f)
        : consecutive_scale_(consecutive_scale) {}

    void reset(const ffi::ArenaState& /*initial_state*/) override {
        last_touch_car_ = -1;
        tick_rewards_.fill(0.0f);
    }

    void pre_tick(
        const std::vector<env::AgentMeta>& agents,
        const ffi::ArenaState& current_state,
        const ffi::ArenaState& /*previous_state*/
    ) override {
        tick_rewards_.fill(0.0f);

        int next_last_touch = last_touch_car_;
        for (const auto& agent : agents) {
            const uint32_t id = agent.car_id;
            if (id < 8 && current_state.events.car_hit_ball[id]) {
                const bool same_car = (static_cast<int>(id) == last_touch_car_);
                tick_rewards_[id] = same_car ? consecutive_scale_ : 1.0f;
                // On simultaneous multi-car hits, transfer ownership away from the prior toucher if possible.
                if (next_last_touch == last_touch_car_ || !same_car) {
                    next_last_touch = static_cast<int>(id);
                }
            }
        }
        last_touch_car_ = next_last_touch;
    }

    float get_reward(const env::AgentMeta& agent, const ffi::ArenaState& /*state*/, const ffi::ArenaState& /*prev_state*/) override {
        return agent.car_id < 8 ? tick_rewards_[agent.car_id] : 0.0f;
    }

    [[nodiscard]] std::unique_ptr<RewardFunction> clone() const override {
        return std::make_unique<ConsecutiveTouchReward>(*this);
    }
};

std::unique_ptr<RewardFunction> create_consecutive_touch_reward(float consecutive_scale) {
    return std::make_unique<ConsecutiveTouchReward>(consecutive_scale);
}

} // namespace buta_ppo::reward
