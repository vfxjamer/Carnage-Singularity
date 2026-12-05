// buta-ppo/src/reward/touch_ball_tick_decay.cpp
#include "reward_manager.hpp"
#include "rewards.hpp"
#include "env/rocketsim_env.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace buta_ppo::reward {

/**
 * @brief Rewards ball touches with full 1.0 on a car's first touch and
 *        clamp(ticks_since_last_touch / full_recovery_ticks, 0, 1) thereafter (Carnage TouchBallTickDecayReward).
 */
class TouchBallTickDecayReward : public RewardFunction {
    float full_recovery_ticks_;
    std::array<bool, 8> has_touched_{};
    std::array<uint64_t, 8> last_touch_tick_{};
    std::array<float, 8> tick_rewards_{};

public:
    explicit TouchBallTickDecayReward(float full_recovery_ticks = 120.0f)
        : full_recovery_ticks_(std::max(1.0f, full_recovery_ticks)) {}

    void reset(const ffi::ArenaState& /*initial_state*/) override {
        has_touched_.fill(false);
        last_touch_tick_.fill(0);
        tick_rewards_.fill(0.0f);
    }

    void pre_tick(
        const std::vector<env::AgentMeta>& agents,
        const ffi::ArenaState& current_state,
        const ffi::ArenaState& /*previous_state*/
    ) override {
        tick_rewards_.fill(0.0f);

        for (const auto& agent : agents) {
            const uint32_t id = agent.car_id;
            if (id >= 8 || !current_state.events.car_hit_ball[id]) {
                continue;
            }

            const uint64_t now = current_state.tick_count;
            if (!has_touched_[id] || now < last_touch_tick_[id]) {
                has_touched_[id] = true;
                last_touch_tick_[id] = now;
                tick_rewards_[id] = 1.0f;
                continue;
            }

            const uint64_t elapsed = now - last_touch_tick_[id];
            last_touch_tick_[id] = now;
            tick_rewards_[id] = std::clamp(static_cast<float>(elapsed) / full_recovery_ticks_, 0.0f, 1.0f);
        }
    }

    float get_reward(const env::AgentMeta& agent, const ffi::ArenaState& /*state*/, const ffi::ArenaState& /*prev_state*/) override {
        return agent.car_id < 8 ? tick_rewards_[agent.car_id] : 0.0f;
    }

    [[nodiscard]] std::unique_ptr<RewardFunction> clone() const override {
        return std::make_unique<TouchBallTickDecayReward>(*this);
    }
};

std::unique_ptr<RewardFunction> create_touch_ball_tick_decay_reward(float full_recovery_ticks) {
    return std::make_unique<TouchBallTickDecayReward>(full_recovery_ticks);
}

} // namespace buta_ppo::reward
