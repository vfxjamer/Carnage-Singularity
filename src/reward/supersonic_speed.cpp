// buta-ppo/src/reward/supersonic_speed.cpp
#include "reward_manager.hpp"
#include "rewards.hpp"
#include "env/rocketsim_env.hpp"

#include <memory>

namespace buta_ppo::reward {

/**
 * @brief Rewards the car for maintaining supersonic velocity (>= 2200 uu/s).
 */
class SupersonicSpeedReward : public RewardFunction {
public:
    float get_reward(const env::AgentMeta& agent, const ffi::ArenaState& state, const ffi::ArenaState& /*prev_state*/) override {
        if (agent.car_id >= 8) return 0.0f;
        const auto& car = state.cars[agent.car_id];
        if (car.is_demoed) return 0.0f;

        const float* v = car.phys.vel;
        constexpr float SUPERSONIC_THRESHOLD = 2200.0f;
        const bool supersonic = car.is_supersonic || (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] >= SUPERSONIC_THRESHOLD * SUPERSONIC_THRESHOLD);
        return supersonic ? 1.0f : 0.0f;
    }

    [[nodiscard]] std::unique_ptr<RewardFunction> clone() const override {
        return std::make_unique<SupersonicSpeedReward>(*this);
    }
};

std::unique_ptr<RewardFunction> create_supersonic_speed_reward() {
    return std::make_unique<SupersonicSpeedReward>();
}

} // namespace buta_ppo::reward
