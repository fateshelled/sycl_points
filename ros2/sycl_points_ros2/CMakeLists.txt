cmake_minimum_required(VERSION 3.15)

# SYCL implementation selection (must be set before project())
# Options: IntelDPCPP, AdaptiveCpp
set(SYCL_IMPL "IntelDPCPP" CACHE STRING "SYCL implementation to use (IntelDPCPP or AdaptiveCpp)")
set_property(CACHE SYCL_IMPL PROPERTY STRINGS "IntelDPCPP" "AdaptiveCpp")

# Set SYCL compiler before project()
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/SYCLCompiler.cmake")

project(sycl_points_ros2 LANGUAGES CXX)

# Initialize SYCL environment after compiler identification
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/SYCLSetup.cmake")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build." FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

find_package(ament_cmake_auto REQUIRED)
find_package(Eigen3 REQUIRED)

# ROS 2
ament_auto_find_build_dependencies()

# Do not link these packages to all component libraries.
# tf2_ros exports tf2_ros::static_transform_broadcaster_node in the same export
# set as tf2_ros::tf2_ros. rosbag2_transport contains the Player and Recorder
# components. The class loader gives the plugin factories to the loader that
# starts the load. Thus, a component library that links a component library
# makes the load of the other component fail. Link the packages to each target
# directly instead.
list(REMOVE_ITEM ${PROJECT_NAME}_FOUND_BUILD_DEPENDS tf2_ros rosbag2_transport)

ament_auto_add_library(lidar_odometry SHARED
  src/lidar_odometry_base_node.cpp
  src/lidar_odometry_bag_eval_node.cpp
  src/lidar_odometry_node.cpp
  src/lidar_inertial_odometry_base_node.cpp
  src/lidar_inertial_odometry_bag_eval_node.cpp
  src/lidar_inertial_odometry_node.cpp
  src/graph_odometry_base_node.cpp
  src/graph_odometry_node.cpp
  src/graph_odometry_bag_eval_node.cpp
  NO_TARGET_LINK_LIBRARIES
)

target_include_directories(lidar_odometry PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(lidar_odometry
  Eigen3::Eigen
  tf2_ros::tf2_ros
  rosbag2_transport::rosbag2_transport
)

apply_sycl_settings(lidar_odometry)

ament_auto_add_library(prior_map_localization SHARED src/prior_map_localization_node.cpp
  NO_TARGET_LINK_LIBRARIES)
target_link_libraries(prior_map_localization Eigen3::Eigen tf2_ros::tf2_ros)
apply_sycl_settings(prior_map_localization)

ament_auto_add_library(global_mapping SHARED src/global_mapping_node.cpp
  NO_TARGET_LINK_LIBRARIES)
target_link_libraries(global_mapping Eigen3::Eigen tf2_ros::tf2_ros)
apply_sycl_settings(global_mapping)

rclcpp_components_register_node(
  global_mapping
  PLUGIN "sycl_points::ros2::GlobalMappingNode"
  EXECUTABLE global_mapping_node
  EXECUTOR MultiThreadedExecutor
)

rclcpp_components_register_node(
  prior_map_localization
  PLUGIN "sycl_points::ros2::PriorMapLocalizationNode"
  EXECUTABLE prior_map_localization_node
  EXECUTOR MultiThreadedExecutor
)

rclcpp_components_register_node(
  lidar_odometry
  PLUGIN "sycl_points::ros2::LiDAROdometryNode"
  EXECUTABLE lidar_odometry_node
)

rclcpp_components_register_node(
  lidar_odometry
  PLUGIN "sycl_points::ros2::LiDAROdometryBagEvalNode"
  EXECUTABLE lidar_odometry_bag_eval_node
)

rclcpp_components_register_node(
  lidar_odometry
  PLUGIN "sycl_points::ros2::LidarInertialOdometryNode"
  EXECUTABLE lidar_inertial_odometry_node
)

rclcpp_components_register_node(
  lidar_odometry
  PLUGIN "sycl_points::ros2::LidarInertialOdometryBagEvalNode"
  EXECUTABLE lidar_inertial_odometry_bag_eval_node
)

rclcpp_components_register_node(
  lidar_odometry
  PLUGIN "sycl_points::ros2::GraphOdometryNode"
  EXECUTABLE graph_odometry_node
)

rclcpp_components_register_node(
  lidar_odometry
  PLUGIN "sycl_points::ros2::GraphOdometryBagEvalNode"
  EXECUTABLE graph_odometry_bag_eval_node
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_point_cloud_timestamps test/test_point_cloud_timestamps.cpp)
  if(TARGET test_point_cloud_timestamps)
    ament_target_dependencies(test_point_cloud_timestamps sensor_msgs sycl_points)
    target_link_libraries(test_point_cloud_timestamps Eigen3::Eigen)
    apply_sycl_settings(test_point_cloud_timestamps)
  endif()

  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_auto_package(
  INSTALL_TO_SHARE
  launch
  config
  rviz2
  USE_SCOPED_HEADER_INSTALL_DIR
)
