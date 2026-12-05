// buta-ppo/src/reward/rewards.hpp
#pragma once

#include "reward_manager.hpp"

#include <memory>

namespace buta_ppo::reward {

std::unique_ptr<RewardFunction> create_touch_ball_reward();
std::unique_ptr<RewardFunction> create_velocity_to_ball_reward();
std::unique_ptr<RewardFunction> create_goal_reward();
std::unique_ptr<RewardFunction> create_velocity_ball_to_goal_reward();
std::unique_ptr<RewardFunction> create_face_ball_reward();
std::unique_ptr<RewardFunction> create_air_reward();
std::unique_ptr<RewardFunction> create_consecutive_touch_reward(float consecutive_scale = 0.10f);
std::unique_ptr<RewardFunction> create_goal_speed_reward(float max_speed_kph = 216.0f);
std::unique_ptr<RewardFunction> create_boost_pickup_reward(float small_pad_scale = 1.12f);
std::unique_ptr<RewardFunction> create_supersonic_speed_reward();
std::unique_ptr<RewardFunction> create_supersonic_boost_waste_reward();
std::unique_ptr<RewardFunction> create_grounded_idle_reward(int min_idle_ticks = 16);
std::unique_ptr<RewardFunction> create_air_touch_reward(float max_air_time = 1.75f, float subsequent_scale = 5.0f / 15.0f);
std::unique_ptr<RewardFunction> create_save_boost_reward(float exponent = 0.5f);
std::unique_ptr<RewardFunction> create_touch_ball_tick_decay_reward(float full_recovery_ticks = 120.0f);
std::unique_ptr<RewardFunction> create_wave_dash_reward();
std::unique_ptr<RewardFunction> create_wall_wave_dash_reward();

} // namespace buta_ppo::reward
