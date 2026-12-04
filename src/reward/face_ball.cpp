// buta-ppo/src/reward/face_ball.cpp
#include "reward_manager.hpp"
#include "rewards.hpp"
#include "env/rocketsim_env.hpp"

#include <cmath>
#include <memory>

namespace buta_ppo::reward {

/**
 * @brief Rewards facing toward the ball using the dot product of the car's forward vector and ball direction.
 */
class FaceBallReward : public RewardFunction {
public:
    float get_reward(const env::AgentMeta& agent, const ffi::ArenaState& state, const ffi::ArenaState& /*prev_state*/) override {
        const auto& car = state.cars[agent.car_id];
        if (car.is_demoed) return 0.0f;

        const auto& car_phys = car.phys;
        const auto& ball_phys = state.ball.phys;

        const float dx = ball_phys.pos[0] - car_phys.pos[0];
        const float dy = ball_phys.pos[1] - car_phys.pos[1];
        const float dz = ball_phys.pos[2] - car_phys.pos[2];
        const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (dist < 0.001f) return 0.0f;

        // PhysState::rot_mat row 0 stores the car's forward unit vector in world coordinates.
        const float* forward = car_phys.rot_mat[0];
        return (forward[0] * dx + forward[1] * dy + forward[2] * dz) / dist;
    }

    [[nodiscard]] std::unique_ptr<RewardFunction> clone() const override {
        return std::make_unique<FaceBallReward>(*this);
    }
};

std::unique_ptr<RewardFunction> create_face_ball_reward() {
    return std::make_unique<FaceBallReward>();
}

} // namespace buta_ppo::reward
