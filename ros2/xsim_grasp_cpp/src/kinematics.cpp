#include "xsim_grasp_cpp/kinematics.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace xsim_grasp_cpp {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct BodyDef {
  int parent;
  Vec3 pos;
  Quat quat;
  int joint_idx;  // -1 if fixed
  bool is_hinge;
  Vec3 joint_axis;
  double lower;
  double upper;
};

// Exact constants from assets/franka_emika_panda/panda.xml (Menagerie @ eea4c74)
constexpr std::array<BodyDef, 11> kBodies = {{
    {-1, {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0}, -1, true, {0.0, 0.0, 1.0}, 0.0, 0.0},
    {0, {0.0, 0.0, 0.333}, {1.0, 0.0, 0.0, 0.0}, 0, true, {0.0, 0.0, 1.0}, -2.8973, 2.8973},
    {1, {0.0, 0.0, 0.0}, {0.7071067811865475, -0.7071067811865475, 0.0, 0.0}, 1, true, {0.0, 0.0, 1.0}, -1.7628, 1.7628},
    {2, {0.0, -0.316, 0.0}, {0.7071067811865475, 0.7071067811865475, 0.0, 0.0}, 2, true, {0.0, 0.0, 1.0}, -2.8973, 2.8973},
    {3, {0.0825, 0.0, 0.0}, {0.7071067811865475, 0.7071067811865475, 0.0, 0.0}, 3, true, {0.0, 0.0, 1.0}, -3.0718, -0.0698},
    {4, {-0.0825, 0.384, 0.0}, {0.7071067811865475, -0.7071067811865475, 0.0, 0.0}, 4, true, {0.0, 0.0, 1.0}, -2.8973, 2.8973},
    {5, {0.0, 0.0, 0.0}, {0.7071067811865475, 0.7071067811865475, 0.0, 0.0}, 5, true, {0.0, 0.0, 1.0}, -0.0175, 3.7525},
    {6, {0.088, 0.0, 0.0}, {0.7071067811865475, 0.7071067811865475, 0.0, 0.0}, 6, true, {0.0, 0.0, 1.0}, -2.8973, 2.8973},
    {7, {0.0, 0.0, 0.107}, {0.9238795391929064, 0.0, 0.0, -0.38268341623423263}, -1, true, {0.0, 0.0, 1.0}, 0.0, 0.0},
    {8, {0.0, 0.0, 0.0584}, {1.0, 0.0, 0.0, 0.0}, 7, false, {0.0, 1.0, 0.0}, 0.0, 0.04},
    {8, {0.0, 0.0, 0.0584}, {0.0, 0.0, 0.0, 1.0}, 8, false, {0.0, 1.0, 0.0}, 0.0, 0.04},
}};

constexpr int kHandBodyIdx = 8;

constexpr Mat3 kEye3 = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
constexpr Mat3 kGraspRot0 = {{{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, -1.0}}};

inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

inline double norm3(const Vec3& v) {
  return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

inline Vec3 vec_sub(const Vec3& a, const Vec3& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

inline Vec3 vec_add(const Vec3& a, const Vec3& b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

Mat3 transpose3(const Mat3& m) {
  Mat3 r{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      r[i][j] = m[j][i];
  return r;
}

template <int N>
std::array<double, N> solve_linear(std::array<std::array<double, N>, N> A, std::array<double, N> b) {
  for (int col = 0; col < N; ++col) {
    int piv = col;
    double best = std::abs(A[col][col]);
    for (int row = col + 1; row < N; ++row) {
      if (std::abs(A[row][col]) > best) {
        best = std::abs(A[row][col]);
        piv = row;
      }
    }
    if (piv != col) {
      std::swap(A[col], A[piv]);
      std::swap(b[col], b[piv]);
    }
    double diag = A[col][col];
    if (std::abs(diag) < 1e-15) {
      diag = 1e-15;
    }
    for (int row = col + 1; row < N; ++row) {
      double f = A[row][col] / diag;
      for (int k = col; k < N; ++k) {
        A[row][k] -= f * A[col][k];
      }
      b[row] -= f * b[col];
    }
  }
  std::array<double, N> x{};
  for (int i = N - 1; i >= 0; --i) {
    double s = b[i];
    for (int j = i + 1; j < N; ++j) {
      s -= A[i][j] * x[j];
    }
    x[i] = s / A[i][i];
  }
  return x;
}

inline double min_jerk(double s) {
  s = std::clamp(s, 0.0, 1.0);
  return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);
}

}  // namespace

Mat3 quat_to_mat(const Quat& q) {
  double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  double w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n;
  return {{
      {1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)},
      {2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)},
      {2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)},
  }};
}

Mat3 axis_angle_to_mat(const Vec3& axis, double angle) {
  double n = norm3(axis);
  double ax = axis[0] / n, ay = axis[1] / n, az = axis[2] / n;
  double c = std::cos(angle), s = std::sin(angle), omc = 1.0 - c;
  return {{
      {c + ax * ax * omc, ax * ay * omc - az * s, ax * az * omc + ay * s},
      {ay * ax * omc + az * s, c + ay * ay * omc, ay * az * omc - ax * s},
      {az * ax * omc - ay * s, az * ay * omc + ax * s, c + az * az * omc},
  }};
}

Mat3 rot_z(double angle) {
  double c = std::cos(angle), s = std::sin(angle);
  return {{{c, -s, 0.0}, {s, c, 0.0}, {0.0, 0.0, 1.0}}};
}

Mat3 mat_mul(const Mat3& a, const Mat3& b) {
  Mat3 r{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
        r[i][j] += a[i][k] * b[k][j];
  return r;
}

Vec3 mat_vec(const Mat3& a, const Vec3& v) {
  return {
      a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
      a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
      a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
  };
}

double rotation_angle(const Mat3& ra, const Mat3& rb) {
  Mat3 rd = mat_mul(transpose3(ra), rb);
  Vec3 v = {0.5 * (rd[2][1] - rd[1][2]), 0.5 * (rd[0][2] - rd[2][0]), 0.5 * (rd[1][0] - rd[0][1])};
  double s = norm3(v);
  double c = 0.5 * (rd[0][0] + rd[1][1] + rd[2][2] - 1.0);
  return std::atan2(s, c);
}

Vec3 mat_to_rotvec(const Mat3& r) {
  Vec3 v = {0.5 * (r[2][1] - r[1][2]), 0.5 * (r[0][2] - r[2][0]), 0.5 * (r[1][0] - r[0][1])};
  double s = norm3(v);
  double c = 0.5 * (r[0][0] + r[1][1] + r[2][2] - 1.0);
  double angle = std::atan2(s, c);
  if (s > 1e-9) {
    return {v[0] / s * angle, v[1] / s * angle, v[2] / s * angle};
  }
  if (c > 0.0) {
    return v;
  }
  std::array<double, 3> diag = {0.5 * (r[0][0] + 1.0), 0.5 * (r[1][1] + 1.0), 0.5 * (r[2][2] + 1.0)};
  int idx = 0;
  if (diag[1] > diag[0]) idx = 1;
  if (diag[2] > diag[idx]) idx = 2;
  Vec3 axis = {
      0.5 * (r[0][idx] + (idx == 0 ? 1.0 : 0.0)),
      0.5 * (r[1][idx] + (idx == 1 ? 1.0 : 0.0)),
      0.5 * (r[2][idx] + (idx == 2 ? 1.0 : 0.0)),
  };
  double an = norm3(axis);
  return {axis[0] / an * angle, axis[1] / an * angle, axis[2] / an * angle};
}

double wrap_grasp_yaw(double cube_yaw) {
  double q = kPi / 2.0;
  double m = std::fmod(cube_yaw + q / 2.0, q);
  if (m < 0.0) m += q;
  return m - q / 2.0;
}

FkState forward_kinematics(const Vec9& q) {
  FkState fk{};
  for (std::size_t i = 0; i < kBodies.size(); ++i) {
    const auto& b = kBodies[i];
    Mat3 Rp = (b.parent < 0) ? kEye3 : fk.body_rot[b.parent];
    Vec3 pp = (b.parent < 0) ? Vec3{0.0, 0.0, 0.0} : fk.body_pos[b.parent];
    Mat3 R = mat_mul(Rp, quat_to_mat(b.quat));
    Vec3 p = vec_add(pp, mat_vec(Rp, b.pos));
    if (b.joint_idx >= 0) {
      int j = b.joint_idx;
      Vec3 a = mat_vec(R, b.joint_axis);
      fk.joint_anchor[j] = p;
      fk.joint_axis[j] = a;
      if (b.is_hinge) {
        R = mat_mul(R, axis_angle_to_mat(b.joint_axis, q[j]));
      } else {
        p = vec_add(p, {a[0] * q[j], a[1] * q[j], a[2] * q[j]});
      }
    }
    fk.body_pos[i] = p;
    fk.body_rot[i] = R;
  }
  fk.tcp_rot = fk.body_rot[kHandBodyIdx];
  fk.tcp_pos = vec_add(fk.body_pos[kHandBodyIdx], mat_vec(fk.tcp_rot, kTcpOffset));
  return fk;
}

std::array<std::array<double, 7>, 6> tcp_jacobian(const FkState& fk) {
  std::array<std::array<double, 7>, 6> J{};
  for (int j = 0; j < 7; ++j) {
    const Vec3& a = fk.joint_axis[j];
    Vec3 jp = cross(a, vec_sub(fk.tcp_pos, fk.joint_anchor[j]));
    J[0][j] = jp[0];
    J[1][j] = jp[1];
    J[2][j] = jp[2];
    J[3][j] = a[0];
    J[4][j] = a[1];
    J[5][j] = a[2];
  }
  return J;
}

IkResult solve_ik(
    const Vec3& target_pos,
    const Mat3& target_rot,
    const Vec9& q0,
    const Vec9& q_rest,
    const IkParams& params) {
  Vec9 q = q0;
  std::array<double, 7> lo{}, hi{};
  for (int j = 0; j < 7; ++j) {
    lo[j] = kBodies[j + 1].lower + params.limit_margin;
    hi[j] = kBodies[j + 1].upper - params.limit_margin;
    q[j] = std::clamp(q[j], lo[j], hi[j]);
  }
  const double lam2 = params.damping * params.damping;
  double pos_err = 0.0;
  double rot_err = 0.0;

  for (int it = 0; it <= params.max_iter; ++it) {
    FkState fk = forward_kinematics(q);
    Vec3 e_pos = vec_sub(target_pos, fk.tcp_pos);
    Vec3 e_rot = mat_to_rotvec(mat_mul(target_rot, transpose3(fk.tcp_rot)));
    pos_err = norm3(e_pos);
    rot_err = rotation_angle(fk.tcp_rot, target_rot);
    if (pos_err < params.pos_tol && rot_err < params.rot_tol) {
      return {q, true, it, pos_err, rot_err};
    }
    if (it == params.max_iter) {
      break;
    }

    auto J_raw = tcp_jacobian(fk);
    std::array<std::array<double, 7>, 6> J{};
    std::array<double, 6> e{};
    for (int r = 0; r < 3; ++r) {
      e[r] = e_pos[r];
      e[r + 3] = params.rot_weight * e_rot[r];
      for (int c = 0; c < 7; ++c) {
        J[r][c] = J_raw[r][c];
        J[r + 3][c] = params.rot_weight * J_raw[r + 3][c];
      }
    }

    // Damped least-squares: dq = J^T (J J^T + lam^2 I)^-1 e
    std::array<std::array<double, 6>, 6> JJt{};
    for (int r = 0; r < 6; ++r) {
      for (int c = 0; c < 6; ++c) {
        double s = 0.0;
        for (int k = 0; k < 7; ++k) s += J[r][k] * J[c][k];
        JJt[r][c] = s + (r == c ? lam2 : 0.0);
      }
    }
    auto y = solve_linear<6>(JJt, e);
    Vec7 dq{};
    for (int c = 0; c < 7; ++c) {
      double s = 0.0;
      for (int r = 0; r < 6; ++r) s += J[r][c] * y[r];
      dq[c] = s;
    }

    if (params.nullspace_gain > 0.0) {
      // Damped null-space projection matching (I - J^T (J J^T + 1e-12 I)^-1 J)
      std::array<std::array<double, 6>, 6> JJt_ns{};
      for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) {
          double s = 0.0;
          for (int k = 0; k < 7; ++k) s += J[r][k] * J[c][k];
          JJt_ns[r][c] = s + (r == c ? 1e-12 : 0.0);
        }
      }
      std::array<double, 6> J_bias{};
      Vec7 bias{};
      for (int c = 0; c < 7; ++c) bias[c] = params.nullspace_gain * (q_rest[c] - q[c]);
      for (int r = 0; r < 6; ++r) {
        double s = 0.0;
        for (int c = 0; c < 7; ++c) s += J[r][c] * bias[c];
        J_bias[r] = s;
      }
      auto z = solve_linear<6>(JJt_ns, J_bias);
      for (int c = 0; c < 7; ++c) {
        double proj = 0.0;
        for (int r = 0; r < 6; ++r) proj += J[r][c] * z[r];
        dq[c] += (bias[c] - proj);
      }
    }

    double max_dq = 0.0;
    for (double v : dq) max_dq = std::max(max_dq, std::abs(v));
    if (max_dq > params.max_step) {
      double scale = params.max_step / max_dq;
      for (double& v : dq) v *= scale;
    }
    for (int j = 0; j < 7; ++j) {
      q[j] = std::clamp(q[j] + dq[j], lo[j], hi[j]);
    }
  }
  return {q, false, params.max_iter, pos_err, rot_err};
}

GraspTrajectory plan_grasp_cpp(double x, double y, double cube_yaw, const IkParams& params) {
  GraspTrajectory out;
  const double yaw = wrap_grasp_yaw(cube_yaw);
  const Mat3 R = mat_mul(rot_z(yaw), kGraspRot0);
  const double z0 = 0.025;
  const Vec3 p_pre = {x, y, z0 + 0.10};
  const Vec3 p_grasp = {x, y, z0};
  const Vec3 p_lift = {x, y, z0 + 0.15};

  Vec9 home = kHomeQ;
  home[7] = 0.04;
  home[8] = 0.04;

  auto r_pre = solve_ik(p_pre, R, home, kHomeQ, params);
  if (!r_pre.converged) {
    out.failed_at = "pregrasp";
    return out;
  }
  auto r_grasp = solve_ik(p_grasp, R, r_pre.q, kHomeQ, params);
  if (!r_grasp.converged) {
    out.failed_at = "grasp";
    return out;
  }
  auto r_lift = solve_ik(p_lift, R, r_grasp.q, kHomeQ, params);
  if (!r_lift.converged) {
    out.failed_at = "lift";
    return out;
  }

  constexpr int n_settle = 10;   // 0.2 s / 0.02
  constexpr int n_pre = 100;     // 2.0 s
  constexpr int n_descend = 50;  // 1.0 s
  constexpr int n_close = 40;    // 0.8 s
  constexpr int n_lift = 60;     // 1.2 s
  constexpr int n_hold = 50;     // 1.0 s

  for (int i = 0; i < n_settle; ++i) out.q_targets.push_back(home);
  for (int i = 1; i <= n_pre; ++i) {
    double s = min_jerk(static_cast<double>(i) / n_pre);
    Vec9 q = home;
    for (int j = 0; j < 9; ++j) q[j] = home[j] + s * (r_pre.q[j] - home[j]);
    out.q_targets.push_back(q);
  }

  Vec9 q_cur = r_pre.q;
  for (int i = 1; i <= n_descend; ++i) {
    double s = min_jerk(static_cast<double>(i) / n_descend);
    Vec3 p = {
        p_pre[0] + s * (p_grasp[0] - p_pre[0]),
        p_pre[1] + s * (p_grasp[1] - p_pre[1]),
        p_pre[2] + s * (p_grasp[2] - p_pre[2]),
    };
    auto r = solve_ik(p, R, q_cur, kHomeQ, params);
    if (!r.converged) {
      out.q_targets.clear();
      out.failed_at = "descend";
      return out;
    }
    q_cur = r.q;
    out.q_targets.push_back(q_cur);
  }

  Vec9 q_at_grasp = out.q_targets.back();
  for (int i = 1; i <= n_close; ++i) {
    double s = min_jerk(static_cast<double>(i) / n_close);
    Vec9 q = q_at_grasp;
    q[7] = 0.04 * (1.0 - s);
    q[8] = 0.04 * (1.0 - s);
    out.q_targets.push_back(q);
  }

  q_cur = out.q_targets.back();
  for (int i = 1; i <= n_lift; ++i) {
    double s = min_jerk(static_cast<double>(i) / n_lift);
    Vec3 p = {
        p_grasp[0] + s * (p_lift[0] - p_grasp[0]),
        p_grasp[1] + s * (p_lift[1] - p_grasp[1]),
        p_grasp[2] + s * (p_lift[2] - p_grasp[2]),
    };
    auto r = solve_ik(p, R, q_cur, kHomeQ, params);
    if (!r.converged) {
      out.q_targets.clear();
      out.failed_at = "lift";
      return out;
    }
    q_cur = r.q;
    q_cur[7] = 0.0;
    q_cur[8] = 0.0;
    out.q_targets.push_back(q_cur);
  }

  Vec9 q_last = out.q_targets.back();
  for (int i = 0; i < n_hold; ++i) out.q_targets.push_back(q_last);

  out.ok = true;
  return out;
}

}  // namespace xsim_grasp_cpp
