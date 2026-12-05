// buta-ppo/src/reward/save_boost.cpp
#include "reward_manager.hpp"
#include "rewards.hpp"
#include "env/rocketsim_env.hpp"

#include <algorithm>
#include <cmath>
#include <memory>

namespace buta_ppo::reward {

/**
 * @brief Rewards preserving boost via clamp((boost / 100)^exponent, 0, 1), matching SaveBoostReward(0.5).
 */
class SaveBoostReward : public RewardFunction {
    float exponent_;

public:
    explicit SaveBoostReward(float exponent = 0.5f)
        : exponent_(exponent) {}

    float get_reward(const env::AgentMeta& agent, const ffi::ArenaState& state, const ffi::ArenaState& /*prev_state*/) override {
        if (agent.car_id >= 8) return 0.0f;
        const auto& car = state.cars[agent.car_id];
        if (car.is_demoed) return 0.0f;

        const float frac = std::clamp(car.boost / 100.0f, 0.0f, 1.0f);
        return std::clamp(std::pow(frac, exponent_), 0.0f, 1.0f);
    }

    [[nodiscard]] std::unique_ptr<RewardFunction> clone() const override {
        return std::make_unique<SaveBoostReward>(*this);
    }
};

std::unique_ptr<RewardFunction> create_save_boost_reward(float exponent) {
    return std::make_unique<SaveBoostReward>(exponent);
}

} // namespace buta_ppo::reward
