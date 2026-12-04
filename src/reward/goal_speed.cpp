// buta-ppo/src/reward/goal_speed.cpp
#include "reward_manager.hpp"
#include "rewards.hpp"

#include <algorithm>
#include <cmath>
#include <memory>

namespace buta_ppo::reward {

/**
 * @brief Rewards the scoring team linearly interpolated by ball speed at goal time
 *        between 0 kph (0.0) and max_speed_kph (1.0; default 216 kph = 6000 uu/s).
 */
class GoalSpeedReward : public TeamRewardFunction {
    float max_speed_kph_;

public:
    explicit GoalSpeedReward(float max_speed_kph = 216.0f)
        : max_speed_kph_(max_speed_kph) {}

    float get_team_reward(ffi::Team team, const ffi::ArenaState& state, const ffi::ArenaState& /*prev_state*/) override {
        if (!state.events.is_ball_scored) {
            return 0.0f;
        }
        const ffi::Team scoring_team = state.ball.phys.pos[1] > 0.0f ? ffi::Team::Blue : ffi::Team::Orange;
        if (team != scoring_team) {
            return 0.0f;
        }

        const float* v = state.ball.phys.vel;
        const float speed_uu = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        constexpr float UU_TO_KPH = 0.036f;
        const float speed_kph = speed_uu * UU_TO_KPH;
        return std::clamp(speed_kph / max_speed_kph_, 0.0f, 1.0f);
    }

    [[nodiscard]] std::unique_ptr<RewardFunction> clone() const override {
        return std::make_unique<GoalSpeedReward>(*this);
    }
};

std::unique_ptr<RewardFunction> create_goal_speed_reward(float max_speed_kph) {
    return std::make_unique<GoalSpeedReward>(max_speed_kph);
}

} // namespace buta_ppo::reward
