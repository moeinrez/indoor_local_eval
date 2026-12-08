
cmake_minimum_required(VERSION 3.8)
project(odom_eval)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(rcl_interfaces REQUIRED)

# Wheel encoder odometry node
add_executable(wheel_odometry_node
  src/wheel_odometry_node.cpp
)

# Data collector node
add_executable(data_collector_node
  src/data_collector_node.cpp
)

# Motion controller node
add_executable(motion_controller_node
  src/motion_controller_node.cpp
)

# Scenario manager node
add_executable(scenario_manager_node
  src/scenario_manager_node.cpp
)

# Yaw EKF node
add_executable(yaw_ekf_node
  src/yaw_ekf_node.cpp
)

# Dependencies
ament_target_dependencies(wheel_odometry_node
  rclcpp
  sensor_msgs
  nav_msgs
  geometry_msgs
  tf2
  tf2_ros
  std_srvs
)

ament_target_dependencies(data_collector_node
  rclcpp
  geometry_msgs
  nav_msgs
  std_srvs
)

ament_target_dependencies(motion_controller_node
  rclcpp
  geometry_msgs
  std_srvs
)

ament_target_dependencies(scenario_manager_node
  rclcpp
  std_srvs
  ament_index_cpp
  rcl_interfaces
)

ament_target_dependencies(yaw_ekf_node
  rclcpp
  sensor_msgs
  nav_msgs
  tf2
)

# YAML parser library
target_link_libraries(scenario_manager_node
  yaml-cpp
)

# Install executables
install(TARGETS
  wheel_odometry_node
  data_collector_node
  motion_controller_node
  scenario_manager_node
  yaw_ekf_node
  DESTINATION lib/${PROJECT_NAME}
)

# Install configuration files
install(DIRECTORY
  config
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)

  # Skip copyright linter
  set(ament_cmake_copyright_FOUND TRUE)

  # Skip cpplint
  set(ament_cmake_cpplint_FOUND TRUE)

  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
