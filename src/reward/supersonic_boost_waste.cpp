// buta-ppo/src/reward/supersonic_boost_waste.cpp
#include "reward_manager.hpp"
#include "rewards.hpp"
#include "env/rocketsim_env.hpp"

#include <memory>

namespace buta_ppo::reward {

/**
 * @brief Penalizes (-1.0 raw) spending boost on the ground while already supersonic on both previous and current ticks.
 */
class SupersonicBoostWastePenalty : public RewardFunction {
    static bool is_supersonic(const ffi::CarState& car) {
        const float* v = car.phys.vel;
        constexpr float SUPERSONIC_THRESHOLD = 2200.0f;
        return car.is_supersonic || (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] >= SUPERSONIC_THRESHOLD * SUPERSONIC_THRESHOLD);
    }

public:
    float get_reward(const env::AgentMeta& agent, const ffi::ArenaState& state, const ffi::ArenaState& prev_state) override {
        if (agent.car_id >= 8) return 0.0f;
        const auto& car = state.cars[agent.car_id];
        const auto& prev_car = prev_state.cars[agent.car_id];
        if (car.is_demoed || prev_car.is_demoed || !car.is_on_ground) {
            return 0.0f;
        }
        if (!is_supersonic(prev_car) || !is_supersonic(car)) {
            return 0.0f;
        }

        const float boost_spent = prev_car.boost - car.boost;
        constexpr float MAX_SINGLE_TICK_DRAIN = 5.0f;
        return (boost_spent > 0.0f && boost_spent <= MAX_SINGLE_TICK_DRAIN) ? -1.0f : 0.0f;
    }

    [[nodiscard]] std::unique_ptr<RewardFunction> clone() const override {
        return std::make_unique<SupersonicBoostWastePenalty>(*this);
    }
};

std::unique_ptr<RewardFunction> create_supersonic_boost_waste_reward() {
    return std::make_unique<SupersonicBoostWastePenalty>();
}

} // namespace buta_ppo::reward
