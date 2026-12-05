// buta-ppo/src/reward/wavedash.cpp
#include "reward_manager.hpp"
#include "rewards.hpp"
#include "env/rocketsim_env.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace buta_ppo::reward {

namespace {

constexpr float DT = 1.0f / 120.0f;
constexpr float SUPERSONIC_THRESHOLD = 2200.0f;
constexpr int PEAK_COMBO = 5;
constexpr int MAX_REWARDED_COMBO = 6;
constexpr float MIN_MULTIPLIER = 1.0f;
constexpr float MAX_MULTIPLIER = 4.0f;
constexpr float POST_CAP_MULTIPLIER = 0.002f;
constexpr float STATIONARY_SCALE = 0.05f;
constexpr float MIN_MEANINGFUL_SPEED_GAIN = 150.0f;
constexpr float SAME_STEP_MIN_FLIP_GAIN = 250.0f;
constexpr float PEAK_SPEED_GAIN = 450.0f;
constexpr float MIN_SPEED_GAIN_SCALE = 0.35f;
constexpr float MIN_TRAVEL_DISTANCE = 200.0f;
constexpr uint64_t MAX_COMBO_GAP_TICKS = 108ULL; // 0.9s at 120 Hz.
constexpr float MAX_GROUND_PAUSE_SEC = 0.40f;
constexpr float MAX_FLIP_AGE_SEC = 0.30f;
constexpr float MIN_CHAIN_SPEED = 300.0f;
constexpr float FLAT_FLOOR_NORMAL_Z_MIN = 0.96f;
constexpr float FLAT_FLOOR_MAX_Z = 45.0f;
constexpr float WALL_MIN_Z = 25.0f;
constexpr float WALL_MAX_Z = 2044.0f - 150.0f;
constexpr float WALL_OR_CURVE_NORMAL_Z_MIN = -0.65f;

inline float vec_len(const float v[3]) {
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

inline float pos_dist(const float a[3], const float b[3]) {
    const float dx = a[0] - b[0];
    const float dy = a[1] - b[1];
    const float dz = a[2] - b[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

inline bool is_supersonic(const ffi::CarState& car) {
    return car.is_supersonic || vec_len(car.phys.vel) >= SUPERSONIC_THRESHOLD;
}

inline float combo_multiplier(int combo_count) {
    if (combo_count <= 0) return 0.0f;
    if (combo_count > MAX_REWARDED_COMBO) return POST_CAP_MULTIPLIER;
    const float step = (MAX_MULTIPLIER - MIN_MULTIPLIER) / static_cast<float>(PEAK_COMBO - 1);
    return std::min(MAX_MULTIPLIER, MIN_MULTIPLIER + step * static_cast<float>(combo_count - 1));
}

/**
 * @brief Shared combo base for floor ("WaveDash") and curve/wall ("WallWaveDash") wavedash rewards,
 *        matching Carnage-Lite's ComboDashRewardBase at 120 Hz physics ticks.
 */
class ComboDashRewardBase : public RewardFunction {
protected:
    struct ComboState {
        int count = 0;
        uint64_t last_dash_tick = 0;
        float ground_time_since_dash = 0.0f;
        float flip_age = 0.0f;
        bool boosted_in_dash = false;
        bool has_pre_dash_sample = false;
        float pre_dash_speed = 0.0f;
        float pre_dash_pos[3]{};
    };

    std::array<ComboState, 8> combos_{};
    std::array<float, 8> tick_rewards_{};

    [[nodiscard]] virtual bool accepts_dash(const ffi::CarState& car, bool used_boost) const = 0;

    static void clear_combo_chain(ComboState& combo) {
        combo.count = 0;
        combo.last_dash_tick = 0;
        combo.ground_time_since_dash = 0.0f;
    }

    static void record_pre_dash_sample(ComboState& combo, const ffi::CarState& car) {
        if (!car.is_on_ground || car.is_demoed) return;
        combo.pre_dash_speed = vec_len(car.phys.vel);
        combo.pre_dash_pos[0] = car.phys.pos[0];
        combo.pre_dash_pos[1] = car.phys.pos[1];
        combo.pre_dash_pos[2] = car.phys.pos[2];
        combo.has_pre_dash_sample = true;
    }

    static bool was_bumped(uint32_t car_id, const ffi::ArenaState& curr, const ffi::ArenaState& prev) {
        const uint32_t n = std::min<uint32_t>(std::max(curr.num_cars, prev.num_cars), 8);
        for (uint32_t other = 0; other < n; ++other) {
            if (other == car_id) continue;
            if (curr.events.car_bumped_car[other][car_id].bumped ||
                prev.events.car_bumped_car[other][car_id].bumped) {
                return true;
            }
        }
        return false;
    }

public:
    void reset(const ffi::ArenaState& initial_state) override {
        combos_.fill(ComboState{});
        tick_rewards_.fill(0.0f);
        for (uint32_t i = 0; i < std::min<uint32_t>(initial_state.num_cars, 8); ++i) {
            record_pre_dash_sample(combos_[i], initial_state.cars[i]);
        }
    }

    void pre_tick(
        const std::vector<env::AgentMeta>& agents,
        const ffi::ArenaState& current_state,
        const ffi::ArenaState& previous_state
    ) override {
        tick_rewards_.fill(0.0f);

        for (const auto& agent : agents) {
            const uint32_t id = agent.car_id;
            if (id >= 8) continue;

            const auto& car = current_state.cars[id];
            const auto& prev = previous_state.cars[id];
            ComboState& combo = combos_[id];

            if (car.is_demoed || prev.is_demoed || current_state.tick_count < combo.last_dash_tick) {
                combo = ComboState{};
                record_pre_dash_sample(combo, car);
                continue;
            }

            if (is_supersonic(prev)) {
                combo = ComboState{};
                continue;
            }

            const float prev_flip_age = combo.flip_age;
            if (!car.is_on_ground && car.is_flipping) {
                combo.flip_age += DT;
            } else if (!car.is_flipping) {
                combo.flip_age = 0.0f;
            }

            const float boost_drain = prev.boost - car.boost;
            const bool boost_draining_now = (boost_drain > 1e-4f && boost_drain <= 5.0f);
            if (!car.is_on_ground || !prev.is_on_ground) {
                if (boost_draining_now) {
                    combo.boosted_in_dash = true;
                }
            }

            if (combo.count > 0) {
                const bool expired_gap = (current_state.tick_count - combo.last_dash_tick) > MAX_COMBO_GAP_TICKS;
                const bool expired_ground = combo.ground_time_since_dash > MAX_GROUND_PAUSE_SEC;
                const bool too_slow = vec_len(car.phys.vel) < MIN_CHAIN_SPEED;
                if (expired_gap || expired_ground || too_slow) {
                    clear_combo_chain(combo);
                }
            }

            const float landing_speed = vec_len(car.phys.vel);
            const float prev_speed = vec_len(prev.phys.vel);
            const bool landed_from_air = car.is_on_ground && !prev.is_on_ground;
            const bool cross_step_flip = prev.is_flipping && prev_flip_age <= MAX_FLIP_AGE_SEC;
            const bool same_step_flip = !prev.is_flipping
                && prev.has_flip_or_jump
                && (car.has_flipped || !car.has_flip_or_jump)
                && !was_bumped(id, current_state, previous_state)
                && (landing_speed - prev_speed) >= SAME_STEP_MIN_FLIP_GAIN;

            if (landed_from_air && (cross_step_flip || same_step_flip)) {
                const bool used_boost = combo.boosted_in_dash || boost_draining_now;
                combo.boosted_in_dash = false;

                const float ref_speed = combo.has_pre_dash_sample ? combo.pre_dash_speed : prev_speed;
                const float speed_gain = landing_speed - ref_speed;
                const float travel_dist = combo.has_pre_dash_sample
                    ? pos_dist(car.phys.pos, combo.pre_dash_pos)
                    : MIN_TRAVEL_DISTANCE;

                record_pre_dash_sample(combo, car);

                if (!accepts_dash(car, used_boost)) {
                    clear_combo_chain(combo);
                    continue;
                }

                if (speed_gain < MIN_MEANINGFUL_SPEED_GAIN || travel_dist < MIN_TRAVEL_DISTANCE) {
                    clear_combo_chain(combo);
                    tick_rewards_[id] = STATIONARY_SCALE;
                    continue;
                }

                combo.count++;
                combo.last_dash_tick = current_state.tick_count;
                combo.ground_time_since_dash = 0.0f;
                const float speed_scale = std::clamp(speed_gain / PEAK_SPEED_GAIN, MIN_SPEED_GAIN_SCALE, 1.0f);
                tick_rewards_[id] = combo_multiplier(combo.count) * speed_scale;

                if (is_supersonic(car)) {
                    clear_combo_chain(combo);
                }
                continue;
            }

            if (landed_from_air) {
                combo.boosted_in_dash = false;
            }

            if (is_supersonic(car)) {
                combo = ComboState{};
                continue;
            }

            if (car.is_on_ground) {
                combo.boosted_in_dash = false;
                record_pre_dash_sample(combo, car);
                if (combo.count > 0) {
                    combo.ground_time_since_dash += DT;
                }
            }
        }
    }

    float get_reward(const env::AgentMeta& agent, const ffi::ArenaState& /*state*/, const ffi::ArenaState& /*prev_state*/) override {
        return agent.car_id < 8 ? tick_rewards_[agent.car_id] : 0.0f;
    }
};

class WaveDashReward final : public ComboDashRewardBase {
protected:
    bool accepts_dash(const ffi::CarState& car, bool /*used_boost*/) const override {
        // PhysState::rot_mat row 2 is the car's up vector in world coordinates.
        return car.phys.rot_mat[2][2] >= FLAT_FLOOR_NORMAL_Z_MIN && car.phys.pos[2] <= FLAT_FLOOR_MAX_Z;
    }

public:
    [[nodiscard]] std::unique_ptr<RewardFunction> clone() const override {
        return std::make_unique<WaveDashReward>(*this);
    }
};

class WallWaveDashReward final : public ComboDashRewardBase {
protected:
    bool accepts_dash(const ffi::CarState& car, bool used_boost) const override {
        const float up_z = car.phys.rot_mat[2][2];
        const bool on_curve_or_wall = up_z < FLAT_FLOOR_NORMAL_Z_MIN
            && up_z >= WALL_OR_CURVE_NORMAL_Z_MIN
            && car.phys.pos[2] > WALL_MIN_Z
            && car.phys.pos[2] < WALL_MAX_Z;
        return on_curve_or_wall && !used_boost;
    }

public:
    [[nodiscard]] std::unique_ptr<RewardFunction> clone() const override {
        return std::make_unique<WallWaveDashReward>(*this);
    }
};

} // namespace

std::unique_ptr<RewardFunction> create_wave_dash_reward() {
    return std::make_unique<WaveDashReward>();
}

std::unique_ptr<RewardFunction> create_wall_wave_dash_reward() {
    return std::make_unique<WallWaveDashReward>();
}

} // namespace buta_ppo::reward
