// buta-ppo/src/reward/air_reward.cpp
#include "reward_manager.hpp"
#include "rewards.hpp"
#include "env/rocketsim_env.hpp"

#include <memory>

namespace buta_ppo::reward {

/**
 * @brief Rewards the bot for genuinely being airborne above floor/turtle height (z > 85 uu, not on ground, not demoed).
 */
class AirReward : public RewardFunction {
    static constexpr float MIN_AIRBORNE_Z = 85.0f;

public:
    float get_reward(const env::AgentMeta& agent, const ffi::ArenaState& state, const ffi::ArenaState& /*prev_state*/) override {
        const auto& car = state.cars[agent.car_id];
        return (!car.is_on_ground && !car.is_demoed && car.phys.pos[2] > MIN_AIRBORNE_Z) ? 1.0f : 0.0f;
    }

    [[nodiscard]] std::unique_ptr<RewardFunction> clone() const override {
        return std::make_unique<AirReward>(*this);
    }
};

std::unique_ptr<RewardFunction> create_air_reward() {
    return std::make_unique<AirReward>();
}

} // namespace buta_ppo::reward
