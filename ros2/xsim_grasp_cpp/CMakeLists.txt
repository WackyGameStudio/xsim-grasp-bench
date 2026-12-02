cmake_minimum_required(VERSION 3.16)
project(xsim_grasp_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-O3 -Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(control_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)

add_library(xsim_kinematics STATIC
  src/kinematics.cpp
)
target_include_directories(xsim_kinematics PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

add_executable(trajectory_controller_node
  src/trajectory_controller_node.cpp
)
target_link_libraries(trajectory_controller_node xsim_kinematics)
ament_target_dependencies(trajectory_controller_node
  rclcpp
  rclcpp_action
  control_msgs
  geometry_msgs
  trajectory_msgs
)

add_executable(benchmark_ik
  src/benchmark_ik.cpp
)
target_link_libraries(benchmark_ik xsim_kinematics)

install(TARGETS xsim_kinematics
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(TARGETS trajectory_controller_node benchmark_ik
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_kinematics_parity test/test_kinematics_parity.cpp)
  target_link_libraries(test_kinematics_parity xsim_kinematics)
endif()

ament_package()
