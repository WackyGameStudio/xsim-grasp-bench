#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#include "xsim_grasp_cpp/kinematics.hpp"

int main(int argc, char** argv) {
  int n = (argc > 1) ? std::max(1, std::atoi(argv[1])) : 1000;
  std::mt19937_64 rng(0);
  std::uniform_real_distribution<double> dx(0.35, 0.65);
  std::uniform_real_distribution<double> dy(-0.25, 0.25);
  std::uniform_real_distribution<double> dyaw(-0.7853981633974483, 0.7853981633974483);

  std::vector<double> latencies_us;
  latencies_us.reserve(n);
  int converged = 0;

  // Warmup
  auto warm = xsim_grasp_cpp::solve_ik(
      {0.5, 0.0, 0.025}, xsim_grasp_cpp::mat_mul(xsim_grasp_cpp::rot_z(0.0), {{{0, 1, 0}, {1, 0, 0}, {0, 0, -1}}}),
      xsim_grasp_cpp::kHomeQ);
  (void)warm;

  const xsim_grasp_cpp::Mat3 grasp_rot0 = {{{0.0, 1.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 0.0, -1.0}}};
  for (int i = 0; i < n; ++i) {
    double x = dx(rng);
    double y = dy(rng);
    double yaw = dyaw(rng);
    auto R = xsim_grasp_cpp::mat_mul(xsim_grasp_cpp::rot_z(yaw), grasp_rot0);
    auto t0 = std::chrono::steady_clock::now();
    auto res = xsim_grasp_cpp::solve_ik({x, y, 0.025}, R, xsim_grasp_cpp::kHomeQ);
    double dt_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    latencies_us.push_back(dt_us);
    if (res.converged) ++converged;
  }

  std::sort(latencies_us.begin(), latencies_us.end());
  double mean_us = std::accumulate(latencies_us.begin(), latencies_us.end(), 0.0) / latencies_us.size();
  auto pct = [&](double p) {
    std::size_t idx = static_cast<std::size_t>(std::min<double>(latencies_us.size() - 1, p * latencies_us.size()));
    return latencies_us[idx];
  };
  double throughput_hz = 1e6 / mean_us;

  std::cout << "{\n"
            << "  \"impl\": \"cpp20\",\n"
            << "  \"n\": " << n << ",\n"
            << "  \"converged\": " << converged << ",\n"
            << "  \"mean_us\": " << mean_us << ",\n"
            << "  \"p50_us\": " << pct(0.50) << ",\n"
            << "  \"p95_us\": " << pct(0.95) << ",\n"
            << "  \"p99_us\": " << pct(0.99) << ",\n"
            << "  \"max_us\": " << latencies_us.back() << ",\n"
            << "  \"throughput_hz\": " << throughput_hz << "\n"
            << "}\n";
  return 0;
}
