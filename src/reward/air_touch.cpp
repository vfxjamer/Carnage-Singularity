// buta-ppo/src/reward/air_touch.cpp
#include "reward_manager.hpp"
#include "rewards.hpp"
#include "env/rocketsim_env.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <vector>

namespace buta_ppo::reward {

/**
 * @brief Rewards mid-air touches above the goal crossbar (z > 642.775 uu) using
 *        min(min(air_time, max_air_time) / max_air_time, ball_z / CEILING_Z) to penalize low-airtime
 *        wall shots. Pays 1.0x on the episode's first qualifying touch and `subsequent_scale` (5/15) after.
 */
class AirTouchReward : public RewardFunction {
    static constexpr float GOAL_CROSSBAR_Z = 642.775f;
    static constexpr float CEILING_Z = 2044.0f;
    static constexpr float DT = 1.0f / 120.0f;

    float max_air_time_;
    float subsequent_scale_;
    std::array<float, 8> air_time_{};
    std::array<bool, 8> had_first_touch_{};

public:
    AirTouchReward(float max_air_time = 1.75f, float subsequent_scale = 5.0f / 15.0f)
        : max_air_time_(max_air_time), subsequent_scale_(subsequent_scale) {}

    void reset(const ffi::ArenaState& initial_state) override {
        air_time_.fill(0.0f);
        had_first_touch_.fill(false);
        for (uint32_t i = 0; i < std::min<uint32_t>(initial_state.num_cars, 8); ++i) {
            if (!initial_state.cars[i].is_on_ground && !initial_state.cars[i].is_demoed) {
                air_time_[i] = std::max(0.0f, initial_state.cars[i].air_time_since_jump);
            }
        }
    }

    void pre_tick(
        const std::vector<env::AgentMeta>& agents,
        const ffi::ArenaState& current_state,
        const ffi::ArenaState& /*previous_state*/
    ) override {
        for (const auto& agent : agents) {
            const uint32_t id = agent.car_id;
            if (id >= 8) continue;
            const auto& car = current_state.cars[id];
            if (car.is_demoed || car.is_on_ground) {
                air_time_[id] = 0.0f;
            } else {
                air_time_[id] = std::max(air_time_[id] + DT, car.air_time_since_jump);
            }
        }
    }

    float get_reward(const env::AgentMeta& agent, const ffi::ArenaState& state, const ffi::ArenaState& /*prev_state*/) override {
        const uint32_t id = agent.car_id;
        if (id >= 8) return 0.0f;

        const auto& car = state.cars[id];
        if (car.is_demoed || car.is_on_ground || !state.events.car_hit_ball[id]) {
            return 0.0f;
        }

        const float ball_z = state.ball.phys.pos[2];
        if (ball_z <= GOAL_CROSSBAR_Z) {
            return 0.0f;
        }

        const float air_frac = std::clamp(air_time_[id] / max_air_time_, 0.0f, 1.0f);
        const float height_frac = std::clamp(ball_z / CEILING_Z, 0.0f, 1.0f);
        const float quality = std::min(air_frac, height_frac);
        if (quality <= 0.0f) {
            return 0.0f;
        }

        const float scale = had_first_touch_[id] ? subsequent_scale_ : 1.0f;
        had_first_touch_[id] = true;
        return quality * scale;
    }

    [[nodiscard]] std::unique_ptr<RewardFunction> clone() const override {
        return std::make_unique<AirTouchReward>(*this);
    }
};

std::unique_ptr<RewardFunction> create_air_touch_reward(float max_air_time, float subsequent_scale) {
    return std::make_unique<AirTouchReward>(max_air_time, subsequent_scale);
}

} // namespace buta_ppo::reward
