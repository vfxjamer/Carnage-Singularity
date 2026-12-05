// buta-ppo/src/reward/grounded_idle.cpp
#include "reward_manager.hpp"
#include "rewards.hpp"
#include "env/rocketsim_env.hpp"

#include <array>
#include <memory>
#include <vector>

namespace buta_ppo::reward {

/**
 * @brief Penalizes (-1.0 raw) staying nearly stationary on the ground/wall (< 100 uu/s, not reversing)
 *        for at least `min_idle_ticks` consecutive ticks (default 16 ticks = 2 action steps at tick_skip 8).
 */
class GroundedIdlePenalty : public RewardFunction {
    int min_idle_ticks_;
    std::array<int, 8> idle_streak_{};

public:
    explicit GroundedIdlePenalty(int min_idle_ticks = 16)
        : min_idle_ticks_(min_idle_ticks) {}

    void reset(const ffi::ArenaState& /*initial_state*/) override {
        idle_streak_.fill(0);
    }

    void pre_tick(
        const std::vector<env::AgentMeta>& agents,
        const ffi::ArenaState& current_state,
        const ffi::ArenaState& previous_state
    ) override {
        for (const auto& agent : agents) {
            const uint32_t id = agent.car_id;
            if (id >= 8) continue;

            const auto& car = current_state.cars[id];
            const auto& prev_car = previous_state.cars[id];
            constexpr float AIRBORNE_Z = 85.0f;
            if (car.is_demoed || prev_car.is_demoed || (!car.is_on_ground && car.phys.pos[2] >= AIRBORNE_Z)) {
                idle_streak_[id] = 0;
                continue;
            }

            const float* v = car.phys.vel;
            const float* fwd = car.phys.rot_mat[0];
            const float speed_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            const float fwd_speed = fwd[0] * v[0] + fwd[1] * v[1] + fwd[2] * v[2];
            constexpr float MAX_IDLE_SPEED = 100.0f;
            constexpr float REVERSE_FWD_SPEED = -10.0f;

            if (speed_sq >= MAX_IDLE_SPEED * MAX_IDLE_SPEED || fwd_speed < REVERSE_FWD_SPEED) {
                idle_streak_[id] = 0;
            } else {
                ++idle_streak_[id];
            }
        }
    }

    float get_reward(const env::AgentMeta& agent, const ffi::ArenaState& /*state*/, const ffi::ArenaState& /*prev_state*/) override {
        if (agent.car_id >= 8) return 0.0f;
        return idle_streak_[agent.car_id] >= min_idle_ticks_ ? -1.0f : 0.0f;
    }

    [[nodiscard]] std::unique_ptr<RewardFunction> clone() const override {
        return std::make_unique<GroundedIdlePenalty>(*this);
    }
};

std::unique_ptr<RewardFunction> create_grounded_idle_reward(int min_idle_ticks) {
    return std::make_unique<GroundedIdlePenalty>(min_idle_ticks);
}

} // namespace buta_ppo::reward
