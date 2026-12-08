cmake_minimum_required(VERSION 3.8)

project(amr_groundtruth)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# The localizer is numerical Eigen code and is far too slow without optimization
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(Eigen3 REQUIRED)

find_package(PCL REQUIRED COMPONENTS
  common
  io
  filters
  search
  kdtree
  features
  sample_consensus
  segmentation
)

# ROS-independent pose estimation, shared by the nodes and the tests
add_library(landmark_localizer STATIC
  src/landmark_localizer.cpp
  src/geometric_detector.cpp
  src/circle_fit.cpp
  src/depth_image_detector.cpp
)
target_compile_features(landmark_localizer PUBLIC cxx_std_17)
target_include_directories(landmark_localizer PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(landmark_localizer PUBLIC Eigen3::Eigen)

add_executable(background_capture_node
  src/background_capture_node.cpp
)

add_executable(background_subtraction_node
  src/background_subtraction_node.cpp
)

add_executable(clustering_node
  src/clustering_node.cpp
)

add_executable(cylinder_detection_node
  src/cylinder_detection_node.cpp
)

add_executable(pose_evaluation_node
  src/pose_evaluation_node.cpp
)

foreach(target
  background_capture_node
  background_subtraction_node
  clustering_node
  cylinder_detection_node
  pose_evaluation_node
)
  ament_target_dependencies(${target}
    rclcpp
    sensor_msgs
    geometry_msgs
    std_msgs
    pcl_conversions
  )

  target_include_directories(${target} PRIVATE
    ${PCL_INCLUDE_DIRS}
  )

  target_link_libraries(${target}
    ${PCL_LIBRARIES}
  )

  target_compile_definitions(${target} PRIVATE
    ${PCL_DEFINITIONS}
  )
endforeach()

ament_target_dependencies(cylinder_detection_node tf2 tf2_ros)
target_link_libraries(cylinder_detection_node landmark_localizer)
target_link_libraries(pose_evaluation_node landmark_localizer)

install(TARGETS
  background_capture_node
  background_subtraction_node
  clustering_node
  cylinder_detection_node
  pose_evaluation_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()

  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_landmark_localizer test/test_landmark_localizer.cpp)
  target_link_libraries(test_landmark_localizer landmark_localizer)
endif()

ament_package()