#include <cmath>
#include <gtest/gtest.h>

#include "xsim_grasp_cpp/kinematics.hpp"

namespace {

using namespace xsim_grasp_cpp;

TEST(KinematicsParity, HomeFkMatchesPythonMjcfTree) {
  auto fk = forward_kinematics(kHomeQ);
  // Reference from xsim_bench.kinematics.KinematicTree.forward(HOME_Q)
  EXPECT_NEAR(fk.tcp_pos[0], 0.5544994780317356, 1e-12);
  EXPECT_NEAR(fk.tcp_pos[1], 1.4528324554783616e-16, 1e-12);
  EXPECT_NEAR(fk.tcp_pos[2], 0.521102429487589, 1e-12);
}

TEST(KinematicsParity, JacobianMatchesFiniteDifference) {
  Vec9 q = {0.2, -0.4, 0.3, -1.8, 0.1, 1.4, -0.5, 0.04, 0.04};
  auto fk = forward_kinematics(q);
  auto J = tcp_jacobian(fk);
  constexpr double eps = 1e-7;
  for (int j = 0; j < 7; ++j) {
    Vec9 qp = q, qm = q;
    qp[j] += eps;
    qm[j] -= eps;
    auto fkp = forward_kinematics(qp);
    auto fkm = forward_kinematics(qm);
    for (int r = 0; r < 3; ++r) {
      double fd = (fkp.tcp_pos[r] - fkm.tcp_pos[r]) / (2.0 * eps);
      EXPECT_NEAR(J[r][j], fd, 1e-6);
    }
  }
}

TEST(KinematicsParity, DlsIkConvergesAndPlansGrasp) {
  const Mat3 grasp_rot0 = {{{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, -1.0}}};
  Mat3 target_R = mat_mul(rot_z(0.25), grasp_rot0);
  Vec3 target_p = {0.50, -0.10, 0.025};
  auto res = solve_ik(target_p, target_R, kHomeQ);
  ASSERT_TRUE(res.converged);
  EXPECT_LT(res.pos_err, 1e-5);
  EXPECT_LT(res.rot_err, 1e-4);

  auto fk = forward_kinematics(res.q);
  for (int r = 0; r < 3; ++r) {
    EXPECT_NEAR(fk.tcp_pos[r], target_p[r], 1e-5);
  }

  auto plan = plan_grasp_cpp(0.50, 0.00, 0.30);
  ASSERT_TRUE(plan.ok);
  EXPECT_EQ(plan.q_targets.size(), 310u);
}

}  // namespace
