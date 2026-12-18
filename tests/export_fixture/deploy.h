// A small deploy.h in the format mc_mjlab's scripts/export_policy.py writes, for the
// compile-time checks in exported.h. FIXTURE_BREAK selects one rule to break:
// 1 unknown source, 2 frame_dim, 3 residual offset, 4 action order, 5 effort limit.
#pragma once

#include "export_types.h"

#ifndef FIXTURE_BREAK
#define FIXTURE_BREAK 0
#endif

namespace residual_policy::exported
{
inline constexpr int format_version = 4;
inline constexpr char task[] = "Fixture";
inline constexpr int iteration = 0;
inline constexpr char checkpoint_sha256[] = "";
inline constexpr char deploy_json_sha256[] = "";
inline constexpr double policy_dt = 0.02;
inline constexpr char mc_rtc_module[] = "Fixture";
inline constexpr char root_body[] = "pelvis";
inline constexpr char model_file[] = "policy.onnx";
inline constexpr char model_sha256[] = "";
inline constexpr std::optional<double> minimum_root_height = std::nullopt;
inline constexpr std::optional<double> maximum_base_tilt_deg = 45.0;

inline constexpr const char *joint_pos_joints[] = {"a", "b"};
inline constexpr double joint_pos_values[] = {0.1, -0.25};
inline constexpr const char *joint_torque_joints[] = {"a", "b"};
#if FIXTURE_BREAK == 5
inline constexpr double joint_torque_values[] = {88.0, 0.0};
#else
inline constexpr double joint_torque_values[] = {88.0, 139.0};
#endif
#if FIXTURE_BREAK == 4
inline constexpr const char *actions_joints[] = {"b", "a"};
#else
inline constexpr const char *actions_joints[] = {"a", "b"};
#endif
inline constexpr Term terms[] = {
  {"base_lin_vel", Source::real_root_lin_vel_b, 1, 3, {}, {}, {}, nullptr, {}},
  {"base_ang_vel", Source::imu_angular_velocity, 5, 3, {}, {}, {}, nullptr, {}},
  {"heading_error", Source::imu_heading_change, 1, 1, {}, {}, {}, nullptr, {}},
#if FIXTURE_BREAK == 1
  {"joint_pos", Source::real_root_acceleration, 1, 2, joint_pos_joints, joint_pos_values, {}, nullptr, {}},
#elif FIXTURE_BREAK == 2
  {"joint_pos", Source::encoder_pos_rel, 1, 3, joint_pos_joints, joint_pos_values, {}, nullptr, {}},
#else
  {"joint_pos", Source::encoder_pos_rel, 1, 2, joint_pos_joints, joint_pos_values, {}, nullptr, {}},
#endif
  {"joint_torque", Source::joint_torque_fraction, 1, 2, joint_torque_joints, joint_torque_values, {}, nullptr, {}},
  {"actions", Source::executed_residual, 5, 2, actions_joints, {}, {}, nullptr, {}},
  {"left_foot_lin_vel", Source::real_site_lin_vel, 5, 3, {}, {}, {}, "left_ankle_roll_link", {{0.035, 0.0, -0.03}, {1.0, 0.0, 0.0, 0.0}}},
};

inline constexpr const char *residual_joints[] = {"a", "b"};
inline constexpr double residual_scale[] = {0.05, 0.09};
#if FIXTURE_BREAK == 3
inline constexpr double residual_offset[] = {0.0, 0.01};
#else
inline constexpr double residual_offset[] = {0.0, 0.0};
#endif
inline constexpr double residual_clip_lower[] = {-0.05, -0.09};
inline constexpr double residual_clip_upper[] = {0.05, 0.09};
inline constexpr double residual_position_lower[] = {-1.0, -2.0};
inline constexpr double residual_position_upper[] = {1.0, 2.0};
inline constexpr ResidualMap residual = {ResidualMode::joint_position, residual_joints, residual_scale, residual_offset, residual_clip_lower, residual_clip_upper, residual_position_lower, residual_position_upper};

inline constexpr Provenance provenance = {"Controller", "module", 0.002, {}, {}};
} // namespace residual_policy::exported
