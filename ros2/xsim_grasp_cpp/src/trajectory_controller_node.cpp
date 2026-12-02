#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "control_msgs/action/follow_joint_trajectory.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "trajectory_msgs/msg/joint_trajectory.hpp"

#include "xsim_grasp_cpp/kinematics.hpp"

namespace {

using FollowJointTrajectory = control_msgs::action::FollowJointTrajectory;

const std::vector<std::string> kJointNames = {
    "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7", "finger_joint1", "finger_joint2",
};

double yaw_from_quat(double w, double x, double y, double z) {
  double siny_cosp = 2.0 * (w * z + x * y);
  double cosy_cosp = 1.0 - 2.0 * (y * y + z * z);
  return std::atan2(siny_cosp, cosy_cosp);
}

class TrajectoryControllerNode : public rclcpp::Node {
 public:
  TrajectoryControllerNode() : Node("trajectory_controller_node") {
    this->declare_parameter<bool>("auto_dispatch", true);
    this->declare_parameter<double>("control_rate_hz", 200.0);

    client_ = rclcpp_action::create_client<FollowJointTrajectory>(
        this, "/panda_arm_controller/follow_joint_trajectory");

    pose_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
        "/detected_object_pose",
        10,
        [this](const geometry_msgs::msg::PoseStamped::SharedPtr msg) { on_pose(msg); });

    double hz = this->get_parameter("control_rate_hz").as_double();
    auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::duration<double>(1.0 / std::max(10.0, hz)));
    expected_period_us_ = 1e6 / std::max(10.0, hz);
    last_tick_ = std::chrono::steady_clock::now();
    timer_ = this->create_wall_timer(period, [this]() { on_timer(); });

    RCLCPP_INFO(this->get_logger(), "C++20 TrajectoryControllerNode ready (rate=%.0f Hz)", hz);
  }

 private:
  void on_timer() {
    auto now = std::chrono::steady_clock::now();
    double dt_us = std::chrono::duration<double, std::micro>(now - last_tick_).count();
    last_tick_ = now;
    double jitter_us = std::abs(dt_us - expected_period_us_);
    std::lock_guard<std::mutex> lk(mu_);
    jitter_samples_us_.push_back(jitter_us);
    if (jitter_samples_us_.size() > 2000) {
      jitter_samples_us_.erase(jitter_samples_us_.begin());
    }
  }

  void on_pose(const geometry_msgs::msg::PoseStamped::SharedPtr& msg) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (dispatched_) {
        return;
      }
      dispatched_ = true;
    }

    double x = msg->pose.position.x;
    double y = msg->pose.position.y;
    double yaw = yaw_from_quat(
        msg->pose.orientation.w, msg->pose.orientation.x, msg->pose.orientation.y, msg->pose.orientation.z);

    auto t0 = std::chrono::steady_clock::now();
    auto plan = xsim_grasp_cpp::plan_grasp_cpp(x, y, yaw);
    double solve_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (!plan.ok) {
      RCLCPP_ERROR(this->get_logger(), "C++ plan_grasp_cpp failed at %s", plan.failed_at.c_str());
      return;
    }

    RCLCPP_INFO(
        this->get_logger(),
        "Planned %zu waypoints in %.3f ms (x=%.4f, y=%.4f, yaw=%.3f)",
        plan.q_targets.size(),
        solve_ms,
        x,
        y,
        yaw);

    if (!this->get_parameter("auto_dispatch").as_bool()) {
      return;
    }
    if (!client_->wait_for_action_server(std::chrono::seconds(5))) {
      RCLCPP_ERROR(this->get_logger(), "FollowJointTrajectory action server unavailable");
      return;
    }

    FollowJointTrajectory::Goal goal;
    goal.trajectory.joint_names = kJointNames;
    goal.trajectory.points.reserve(plan.q_targets.size());
    for (std::size_t idx = 0; idx < plan.q_targets.size(); ++idx) {
      trajectory_msgs::msg::JointTrajectoryPoint pt;
      pt.positions.assign(plan.q_targets[idx].begin(), plan.q_targets[idx].end());
      double t = static_cast<double>(idx + 1) * plan.control_dt;
      int32_t sec = static_cast<int32_t>(t);
      uint32_t nsec = static_cast<uint32_t>((t - sec) * 1e9);
      pt.time_from_start.sec = sec;
      pt.time_from_start.nanosec = nsec;
      goal.trajectory.points.push_back(std::move(pt));
    }

    auto opts = rclcpp_action::Client<FollowJointTrajectory>::SendGoalOptions();
    opts.result_callback = [this](const auto& res) {
      RCLCPP_INFO(
          this->get_logger(),
          "FollowJointTrajectory completed: code=%d result=%s",
          res.result->error_code,
          res.result->error_string.c_str());
    };
    client_->async_send_goal(goal, opts);
  }

  rclcpp_action::Client<FollowJointTrajectory>::SharedPtr client_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::chrono::steady_clock::time_point last_tick_;
  double expected_period_us_ = 5000.0;
  std::mutex mu_;
  bool dispatched_ = false;
  std::vector<double> jitter_samples_us_;
};

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<TrajectoryControllerNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
