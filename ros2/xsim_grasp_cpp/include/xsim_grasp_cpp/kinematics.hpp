#pragma once

#include <array>
#include <string>
#include <vector>

namespace xsim_grasp_cpp {

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<std::array<double, 3>, 3>;
using Quat = std::array<double, 4>;  // (w, x, y, z)
using Vec7 = std::array<double, 7>;
using Vec9 = std::array<double, 9>;

struct FkState {
  std::array<Vec3, 11> body_pos{};
  std::array<Mat3, 11> body_rot{};
  std::array<Vec3, 9> joint_anchor{};
  std::array<Vec3, 9> joint_axis{};
  Vec3 tcp_pos{};
  Mat3 tcp_rot{};
};

struct IkParams {
  int max_iter = 300;
  double pos_tol = 1e-5;
  double rot_tol = 1e-4;
  double damping = 1e-2;
  double max_step = 0.2;
  double rot_weight = 0.5;
  double nullspace_gain = 0.1;
  double limit_margin = 1e-3;
};

struct IkResult {
  Vec9 q{};
  bool converged = false;
  int iterations = 0;
  double pos_err = 0.0;
  double rot_err = 0.0;
};

struct GraspTrajectory {
  bool ok = false;
  std::string failed_at;
  double control_dt = 0.02;
  std::vector<Vec9> q_targets;
};

constexpr Vec9 kHomeQ = {0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853, 0.04, 0.04};
constexpr Vec3 kTcpOffset = {0.0, 0.0, 0.1034};

Mat3 quat_to_mat(const Quat& q);
Mat3 axis_angle_to_mat(const Vec3& axis, double angle);
Mat3 rot_z(double angle);
Mat3 mat_mul(const Mat3& a, const Mat3& b);
Vec3 mat_vec(const Mat3& a, const Vec3& v);
double rotation_angle(const Mat3& ra, const Mat3& rb);
Vec3 mat_to_rotvec(const Mat3& r);
double wrap_grasp_yaw(double cube_yaw);

FkState forward_kinematics(const Vec9& q);

// Returns 6x7 geometric Jacobian (row-major: 6 rows [linear x,y,z; angular x,y,z] x 7 arm joints)
std::array<std::array<double, 7>, 6> tcp_jacobian(const FkState& fk);

IkResult solve_ik(
    const Vec3& target_pos,
    const Mat3& target_rot,
    const Vec9& q0,
    const Vec9& q_rest = kHomeQ,
    const IkParams& params = IkParams{});

GraspTrajectory plan_grasp_cpp(double x, double y, double cube_yaw, const IkParams& params = IkParams{});

}  // namespace xsim_grasp_cpp
