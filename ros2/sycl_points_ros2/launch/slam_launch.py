import os
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EqualsSubstitution, LaunchConfiguration
from launch_ros.actions import LoadComposableNodes
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue


def declare_params_from_yaml(yaml_path: str, target_node="global_mapping"):
    launch_args = []
    node_args = {}
    with open(yaml_path, "r") as f:
        all_params = yaml.safe_load(f)

    for node_name in all_params.keys():
        if node_name == target_node:
            node_params: dict = all_params[node_name]["ros__parameters"]
            for name, value in node_params.items():
                if isinstance(value, float):
                    value_str = repr(value)
                else:
                    value_str = str(value)
                launch_args.append(
                    DeclareLaunchArgument(name, default_value=value_str, description="")
                )
                node_args[name] = ParameterValue(
                    LaunchConfiguration(name), value_type=type(value)
                )
            break
    return launch_args, node_args


def generate_launch_description():
    package_name = "sycl_points_ros2"
    node_name = "global_mapping"
    package_dir = get_package_share_directory(package_name)
    param_yaml = os.path.join(package_dir, "config", "slam.yaml")
    launch_args, backend_params = declare_params_from_yaml(param_yaml, node_name)

    launch_dir = Path(__file__).parent
    frontend = LaunchConfiguration("frontend")
    frontends = {
        "lo": "lidar_odometry_launch.py",
        "lio": "lidar_inertial_odometry_launch.py",
    }
    launch_args.extend(
        [
            DeclareLaunchArgument(
                "frontend", default_value="lo", choices=list(frontends)
            ),
            DeclareLaunchArgument(
                "frontend/log_level",
                default_value="warn",
                description="Frontend node log level.",
            ),
            DeclareLaunchArgument(
                "rviz2_config",
                default_value=os.path.join(package_dir, "rviz2", "rviz2_slam.rviz"),
                description="Path to RViz2 configuration file.",
            ),
        ]
    )
    odometry_launches = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(launch_dir / filename)),
            launch_arguments=[
                ("log_level", LaunchConfiguration("frontend/log_level")),
                ("rviz2_config", LaunchConfiguration("rviz2_config")),
            ],
            condition=IfCondition(EqualsSubstitution(frontend, name)),
        )
        for name, filename in frontends.items()
    ]

    shared_parameter_types = {
        "lidar_frame_id": str,
        "odom_frame_id": str,
        # Fallbacks used when backend/sycl/device_* are left empty.
        "sycl/device_vendor": str,
        "sycl/device_type": str,
        "use_sim_time": bool,
    }
    for name, value_type in shared_parameter_types.items():
        backend_params[name] = ParameterValue(
            LaunchConfiguration(name), value_type=value_type
        )
    backend_params["backend/frontend"] = ParameterValue(frontend, value_type=str)
    mapping = LoadComposableNodes(
        target_container="/sycl_points_container",
        composable_node_descriptions=[
            ComposableNode(
                package=package_name,
                plugin="sycl_points::ros2::GlobalMappingNode",
                name=node_name,
                parameters=[backend_params],
                extra_arguments=[{"use_intra_process_comms": True}],
            )
        ],
    )
    return LaunchDescription(launch_args + odometry_launches + [mapping])
