from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EqualsSubstitution, LaunchConfiguration
from launch_ros.actions import LoadComposableNodes
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    launch_dir = Path(__file__).parent
    frontend = LaunchConfiguration("frontend")
    frontends = {
        "lo": "lidar_odometry_launch.py",
        "lio": "lidar_inertial_odometry_launch.py",
    }
    launch_args = [
        DeclareLaunchArgument("frontend", default_value="lo", choices=list(frontends)),
        DeclareLaunchArgument(
            "frontend/log_level",
            default_value="warn",
            description="Frontend node log level.",
        ),
        DeclareLaunchArgument(
            "backend/topic",
            default_value="",
            description="MappingScan topic. An empty value uses the frontend default.",
        ),
        DeclareLaunchArgument(
            "backend/output_directory",
            default_value="",
            description="Mapping output directory. An empty value disables saving.",
        ),
        DeclareLaunchArgument("backend/publish_map", default_value="true"),
        DeclareLaunchArgument(
            "backend/save_global_map",
            default_value="true",
            description=(
                "Save the merged global map as global_map.pcd. "
                "An empty backend/output_directory disables saving."
            ),
        ),
        DeclareLaunchArgument(
            "backend/output_voxel_size",
            default_value="0.1",
            description="Voxel size of the published and saved global map. Zero disables downsampling.",
        ),
        DeclareLaunchArgument("backend/require_deskewed", default_value="false"),
        DeclareLaunchArgument("backend/submap/voxel_size", default_value="0.1"),
        DeclareLaunchArgument(
            "backend/submap/initial_capacity", default_value="1920001"
        ),
        DeclareLaunchArgument(
            "backend/submap/restart_load_factor", default_value="0.5"
        ),
        DeclareLaunchArgument("backend/submap/overlap_frames", default_value="10"),
    ]
    odometry_launches = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(launch_dir / filename)),
            launch_arguments=[
                ("log_level", LaunchConfiguration("frontend/log_level")),
            ],
            condition=IfCondition(EqualsSubstitution(frontend, name)),
        )
        for name, filename in frontends.items()
    ]

    parameter_types = {
        "backend/topic": str,
        "backend/output_directory": str,
        "backend/publish_map": bool,
        "backend/save_global_map": bool,
        "backend/output_voxel_size": float,
        "backend/require_deskewed": bool,
        "backend/submap/voxel_size": float,
        "backend/submap/initial_capacity": int,
        "backend/submap/restart_load_factor": float,
        "backend/submap/overlap_frames": int,
        "lidar_frame_id": str,
        "odom_frame_id": str,
        "sycl/device_vendor": str,
        "sycl/device_type": str,
        "use_sim_time": bool,
    }
    backend_params = {
        name: ParameterValue(LaunchConfiguration(name), value_type=value_type)
        for name, value_type in parameter_types.items()
    }
    backend_params["backend/frontend"] = ParameterValue(frontend, value_type=str)
    mapping = LoadComposableNodes(
        target_container="/sycl_points_container",
        composable_node_descriptions=[
            ComposableNode(
                package="sycl_points_ros2",
                plugin="sycl_points::ros2::GlobalMappingNode",
                name="global_mapping",
                parameters=[backend_params],
                extra_arguments=[{"use_intra_process_comms": True}],
            )
        ],
    )
    return LaunchDescription(launch_args + odometry_launches + [mapping])
