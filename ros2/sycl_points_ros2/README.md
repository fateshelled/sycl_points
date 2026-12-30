# sycl_points_ros2

This package has ROS 2 nodes for five modes: LiDAR odometry (LO), LiDAR-inertial odometry (LIO), sliding-window graph odometry, SLAM (LO/LIO frontend + global mapping backend with loop closure), and prior map localization. \
The nodes use SYCL for acceleration. The odometry modes support live topics and offline rosbag evaluation.

- [sycl\_points\_ros2](#sycl_points_ros2)
  - [Prerequisites](#prerequisites)
  - [Build](#build)
  - [Choose A Mode](#choose-a-mode)
  - [SLAM](#slam)
    - [Loop Closure](#loop-closure)
    - [Pose-Graph Optimization and Gravity Priors](#pose-graph-optimization-and-gravity-priors)
    - [Topics, TF, and Map Output](#topics-tf-and-map-output)
  - [Prior Map Localization](#prior-map-localization)
  - [Save The Submap On Exit](#save-the-submap-on-exit)
  - [Live Quick Start](#live-quick-start)
    - [Live Rosbag Playback](#live-rosbag-playback)
  - [Input Requirements](#input-requirements)
    - [Point Clouds](#point-clouds)
    - [IMU](#imu)
  - [ROS Topics And Frames](#ros-topics-and-frames)
    - [Publications](#publications)
    - [Mapping input from LO and LIO](#mapping-input-from-lo-and-lio)
  - [Offline Bag Evaluation](#offline-bag-evaluation)
  - [Configuration](#configuration)
    - [Deskew Selection](#deskew-selection)

## Prerequisites

- ROS 2 (the examples use Jazzy), C++20, Eigen, and Intel oneAPI DPC++ or AdaptiveCpp.
- A SYCL device with unified shared memory: an Intel CPU or GPU, or an NVIDIA GPU.
  This project has not tested AMD GPUs and does not support them.

For installation and device selection, see the repository [README](../../README.md). \
For the two compiler implementations, see [AdaptiveCpp setup](../../docs/install_adaptive_cpp.md) and [DPC++ NVIDIA limitations](../../docs/install_dpcpp_nvidia.md).

## Build

Clone the repository into a ROS 2 workspace. \
To use DPC++ (the default), build the package with these commands:

```bash
source /opt/intel/oneapi/setvars.sh
source /opt/ros/jazzy/setup.bash

cd ~/ros2_ws
colcon build --symlink-install \
  --packages-up-to sycl_points_ros2 \
  --cmake-args -DSYCL_IMPL=IntelDPCPP
```

To use AdaptiveCpp instead, build the package with these commands.  \
Do not source oneAPI:

```bash
source /opt/ros/jazzy/setup.bash

cd ~/ros2_ws
colcon build --symlink-install \
  --packages-up-to sycl_points_ros2 \
  --cmake-args -DSYCL_IMPL=AdaptiveCpp
```

The `--packages-up-to` option also builds `sycl_points`. \
If you change the SYCL implementation or AdaptiveCpp targets, use a new build directory or clear the CMake cache for the package. \
Before you run a node, source the workspace:

```bash
source ~/ros2_ws/install/setup.bash
```

## Choose A Mode

| Mode | Live executable | Launch file | IMU use |
| ---- | --------------- | ----------- | --- |
| LO | `lidar_odometry_node` | `lidar_odometry_launch.py` | Only if `imu/enable=true` |
| LIO | `lidar_inertial_odometry_node` | `lidar_inertial_odometry_launch.py` | Must have IMU data |
| Graph | `graph_odometry_node` | `graph_odometry_launch.py` | Must have IMU data |
| SLAM | `global_mapping_node` (+ LO or LIO frontend) | `slam_launch.py` | Depends on frontend (`lo` or `lio`); LIO also provides gravity priors |
| Localization | `prior_map_localization_node` | `prior_map_localization_launch.py` | No; uses an odometry source |

For graph mode, set `imu/enable`, `imu/initial_alignment/enable`, and `imu/deskew/enable` to `true`. \
Set `motion_prediction/mode=IMU_SE3` as well.

SLAM mode launches an LO or LIO frontend together with `global_mapping_node` for submap-based pose-graph mapping and loop closure. See [SLAM](#slam).

Localization uses the odometry and submaps from an LO, LIO, or graph node. See [Prior Map Localization](#prior-map-localization).

The odometry modes also provide ROS 2 components and bag-evaluation nodes.

## SLAM

`slam_launch.py` runs an LO (`frontend:=lo`, default) or LIO (`frontend:=lio`) frontend together with `global_mapping_node` (`sycl_points::ros2::GlobalMappingNode`) inside `/sycl_points_container` with intra-process communication. \
The backend builds `OccupancyGridMap` submaps split adaptively by travel distance (`backend/submap/restart_range_ratio`, `restart_min_distance`, `restart_max_distance`), cumulative rotation (`restart_max_rotation_deg`), or voxel count (`restart_load_capacity`), with overlapping frames (`backend/submap/overlap_frames`) for adjacent alignment. \
It creates adjacent and k-hop GICP submap constraints, performs asynchronous loop closure, jointly optimizes the SE(3) pose graph, and broadcasts the corrected `map` -> `odom` transform alongside the assembled global map and pose graph markers.

```bash
# LO frontend (default)
ros2 launch sycl_points_ros2 slam_launch.py \
  points_topic:=/lidar/points

# LIO frontend (with IMU deskew and gravity priors)
ros2 launch sycl_points_ros2 slam_launch.py \
  frontend:=lio \
  points_topic:=/lidar/points \
  imu_topic:=/imu/data

# Save submaps and the merged global_map.pcd
ros2 launch sycl_points_ros2 slam_launch.py \
  frontend:=lio \
  points_topic:=/lidar/points \
  imu_topic:=/imu/data \
  backend/output_directory:=/path/to/output
```

By default, the frontend log level is set to `warn` (`frontend/log_level:=warn`). \
In-process rosbag playback (for example, `rosbag/play:=true`) is also available; see [Live Rosbag Playback](#live-rosbag-playback).

### Loop Closure

Loop-closure detection is enabled by default (`backend/loop/enable: true`) and runs as a ROS 2 timer-driven background task (`backend/loop/processing_period_ms`).

- **Candidate filtering**: past submaps are filtered by submap index gap (`backend/loop/min_submap_gap`), cumulative travel distance (`backend/loop/min_travel_distance`), Euclidean search radius (`backend/loop/search_radius`), suppression radius around verified loop pairs (`backend/loop/suppression_gap`), and per-submap limits (`backend/loop/max_candidates_per_submap`, `backend/loop/max_loops_per_submap`).
- **Two-stage verification**:
  1. Multi-resolution voxel occupancy Branch-and-Bound search (`backend/loop/branch_and_bound/*`) with time slicing (`time_slice_ms`), timeout (`enable_timeout`, `timeout_ms`), and early termination (`optimality_gap_ratio`).
  2. Pairwise GICP verification sharing the solver settings under `backend/registration/*`, gated by `backend/loop/inlier_ratio_threshold`, `backend/loop/max_translation_change`, and `backend/loop/max_rotation_change_deg`.
- **SYCL device sharing**: by default, the loop timer shares the backend SYCL device and context for zero-copy sharing of submap registration clouds. If large Branch-and-Bound scoring batches increase backend scan latency, lower `backend/loop/branch_and_bound/score_batch_size` or move the loop timer to another device (for example, `backend/loop/sycl/device_type:=cpu`). Using a separate SYCL context disables zero-copy sharing and keeps a copy for loop detection.
- **Shutdown**: with `backend/loop/wait_on_shutdown: true` (the default), queued loop queries finish before the final pose-graph optimization and map save.

### Pose-Graph Optimization and Gravity Priors

The backend optimizes all submap poses jointly (with submap 0 fixed) using sparse Levenberg-Marquardt (`backend/graph/*`). \
Loop-closure edges support robust kernels via `backend/graph/robust_loss` (`none`, `huber`, or `cauchy`) and `backend/graph/robust_scale`. \
When using the LIO frontend, per-submap IMU gravity-direction priors derived from `MappingScan` gravity observations are applied when `backend/graph/gravity_prior/enable` is `true` (configured via `sigma_rad`, `huber_delta_rad`, and `min_observations`).

### Topics, TF, and Map Output

The backend subscribes to `backend/topic` (when empty, defaults to `sycl_lo/mapping_scan` or `sycl_lio/mapping_scan` according to `frontend`).

| Topic | Type | Content |
| ----- | ---- | ------- |
| `sycl_map/global_map` | `sensor_msgs/msg/PointCloud2` | Merged global map (when `backend/publish_map=true` and subscribed; transient_local/reliable) |
| `sycl_map/pose_graph` | `visualization_msgs/msg/MarkerArray` | Pose graph markers (when `backend/publish_pose_graph=true`; transient_local/reliable): `submap_nodes` (blue=finalized, white=active), `edges_1hop` (green), `edges_khop` (cyan), `edges_fallback` (orange), `edges_loop` (red) |

- **TF**: broadcasts dynamic `backend/map_frame_id` (default `map`) -> `odom_frame_id` (default `odom`) at `backend/tf_publish_period_ms`.
- **Persistence**: when `backend/output_directory` is set, submap PCD/JSON files are written periodically (`backend/submap/write_period_ms`) into a per-session subdirectory, and `global_map.pcd` is saved on shutdown or session reset when `backend/save_global_map=true`.

See [config/slam.yaml](config/slam.yaml) for all SLAM parameters and defaults.

## Prior Map Localization

The `prior_map_localization_node` estimates the base-link pose in a prior map from LO, LIO, or graph odometry. \
It publishes the corrected `map` -> `odom` transform and the pose on `localization/pose`.

```bash
ros2 launch sycl_points_ros2 prior_map_localization_launch.py \
  map/path:=/path/to/prior_map.pcd \
  odom_topic:=sycl_lio/odom \
  submap_topic:=sycl_lio/submap
```

`map/path` is mandatory. The other arguments default to the LIO topics. \
The node reads PCD or PLY files and applies `map_file_pose` to the map points.

When `branch_and_bound/enable=true` (the YAML default), a multi-resolution voxel branch-and-bound search estimates the initial pose and the pose after tracking loss. \
Registration then refines this pose against the local prior map. \
The search triggers and ranges are in [config/prior_map_localization.yaml](config/prior_map_localization.yaml). \
The full prior map is on `localization/prior_map` for visualization. \
The translation search has a rounding margin of one `min_resolution` voxel. As a result, the pose can be below the minimum translation by this width.

## Save The Submap On Exit

For each odometry mode, live or bag evaluation, use these parameters:

```yaml
submap/save_on_exit: true
submap/output_path: "/path/to/submap.pcd" # .pcd or .ply
submap/output_binary: true
```

On normal shutdown, including Ctrl+C, the node saves all points that remain in its internal map in the odom frame. \
The `submap/max_distance_range` parameter does not limit this output. The node cannot recover removed voxels or raw scans. \
In graph mode, the output does not include scans that are still in the optimization window.

PCD and PLY files contain RGB, intensity, and covariance when these data are available. \
Covariance has six fields: `cov_xx`, `cov_xy`, `cov_xz`, `cov_yy`, `cov_yz`, and `cov_zz`. \
The readers use these fields to make the symmetric 3x3 matrix.

The node default for `submap/save_on_exit` is `false`. For launch defaults, examine the YAML file for each odometry mode. \
The node creates parent directories. It resolves relative paths from the process working directory and overwrites existing files. \
It does not save empty maps. After a crash or SIGKILL, a save is not guaranteed. \
For bag evaluation, the node saves the map when the node is destroyed, not only when it finishes reading the bag.

## Live Quick Start

```bash
ros2 launch sycl_points_ros2 lidar_odometry_launch.py
ros2 launch sycl_points_ros2 lidar_inertial_odometry_launch.py \
  points_topic:=/lidar/points imu_topic:=/imu/data
ros2 launch sycl_points_ros2 graph_odometry_launch.py \
  points_topic:=/lidar/points imu_topic:=/imu/data
```

The first scan can take more time because the SYCL runtime can JIT-compile device kernels when it first uses them. \
Startup time depends on the backend and device.

These are common launch defaults: `points_topic=points`, `imu_topic=imu/data`,
`odom_frame_id=odom`, `base_link_id=base_link`, `lidar_frame_id=os_sensor`,
`rviz2=true`, `use_sim_time=false`. You can use a launch argument with the same name to override a YAML parameter. \
For example, use `sycl/device_type:=gpu`. Direct execution without a parameter file uses different defaults. \
To use the same settings each time, use launch files.

### Live Rosbag Playback

From any live launch, start the in-process rosbag player:

```bash
ros2 launch sycl_points_ros2 lidar_inertial_odometry_launch.py \
  rosbag/play:=true \
  rosbag/uri:=/data/run_01 \
  rosbag/start_offset/sec:=5 \
  use_sim_time:=true
```

The default for `rosbag/play` is `false`, and the default for `rosbag/start_offset/sec` is `0`. \
If the bag conflicts with the static TF from the launch file, use `rosbag/exclude_topics:=/tf_static`. \
Odometry estimation does not use TF.

## Input Requirements

### Point Clouds

The `points_topic` topic must carry `sensor_msgs/msg/PointCloud2` messages that are not empty:

| Field | Type | Notes |
| ----- | ---- | ----- |
| `x`, `y`, `z` | All `FLOAT32` or all `FLOAT64` | Required |
| `rgb` / `rgba` | `FLOAT32` / `UINT32` | Requires `input/convert_rgb=true` |
| `intensity` | `FLOAT32` / `UINT16` | Requires `input/convert_intensity=true` |
| `reflectivity` | `UINT16` | Preferred when `input/use_reflectivity_as_intensity=true` |
| `t`, `time`, `timestamp`, `offset_time` | `UINT32` / `FLOAT32` / `FLOAT64` | Per-point time |

For Ouster enhanced reflectivity, the input must have raw `intensity`, `ambient: UINT16`, and `ring: UINT8` or `UINT16`. \
Set `input/convert_intensity=true`. \
Set `input/use_reflectivity_as_intensity=false`. \
Set `scan/enhanced_reflectivity/enable=true`.

The node converts per-point time to milliseconds relative to the message timestamp:

| Type                         | Interpretation                     |
| ---------------------------- | ---------------------------------- |
| `UINT32`                     | Nanoseconds relative to scan start |
| `FLOAT32`                    | Seconds relative to scan start     |
| `FLOAT64` greater than `1e8` | Absolute Unix seconds              |
| Other non-negative `FLOAT64` | Seconds relative to scan start     |

For deskew, the input must have per-point time. \
LIO and graph mode wait for IMU coverage of the frame. If the points have time values, they wait for coverage of the full scan.

### IMU

The `imu_topic` topic must carry `sensor_msgs/msg/Imu` messages. \
The node uses only the timestamp, angular velocity, and linear acceleration. It does not use orientation or the frame ID. \
For your sensor, set `T_imu_to_lidar/*` and `imu/accel_unit`. \
LO uses IMU only if `imu/enable=true`. LIO and graph mode must have IMU data.

## ROS Topics And Frames

The odometry modes subscribe to `points_topic`. LIO and graph mode also subscribe to `imu_topic`. \
LO subscribes to `imu_topic` only if `imu/enable=true`. \
For subscription QoS, set `points_qos/*` and `imu_qos/*`.  \
The YAML defaults use best-effort QoS with keep-last depths of 10 and 100.

### Publications

The odometry nodes publish these topics. Replace `<prefix>` with `sycl_lo` for LO, `sycl_lio` for LIO, or `sycl_go` for graph mode:

| Topic                    | Type                            | Content                                          |
| ------------------------ | ------------------------------- | ------------------------------------------------ |
| `<prefix>/preprocessed`  | `sensor_msgs/msg/PointCloud2`   | Preprocessed scan in the input message frame     |
| `<prefix>/submap`        | `sensor_msgs/msg/PointCloud2`   | Registration submap relabeled to `odom_frame_id` |
| `<prefix>/odom`          | `nav_msgs/msg/Odometry`         | Current base-link pose                           |
| `<prefix>/keyframe/pose` | `nav_msgs/msg/Odometry`         | Accepted keyframe base-link pose                 |
| `<prefix>/pose`          | `geometry_msgs/msg/PoseStamped` | Current base-link pose                           |

The nodes publish debug clouds only when a subscriber is present. LO also publishes scan covariance markers (`vis/covariance_markers/scan/topic_name`). \
The launch file publishes static `base_link_id -> lidar_frame_id` TF. The node publishes dynamic `odom_frame_id -> base_link_id` TF. \
Estimation uses LiDAR poses. Base-link outputs apply `T_base_link_to_lidar`. The nodes do **not** transform incoming clouds with TF. \
Offline evaluators publish no topics or TF. They write TUM poses and log statistics. \
For the localization outputs, see [Prior Map Localization](#prior-map-localization).

### Mapping input from LO and LIO

The live LO and LIO nodes publish `sycl_lo/mapping_scan` and `sycl_lio/mapping_scan`, respectively,
as `sycl_points_msgs/msg/MappingScan`. Each message bundles a scan and its accepted **LiDAR** pose;
unlike `<prefix>/odom`, this pose is not converted to `base_link`. Set `mapping/output/enable: false`
in the YAML or as a launch argument to disable the publisher (enabled by default). Serialization is
skipped when no subscriber is present. The publisher keeps one message in its queue; when the mapper
falls behind, skipped scans appear as `sequence` gaps.

- `cloud.header`: input scan reference timestamp and LiDAR frame. When `deskewed=true`, points
  are expressed in the scan-start LiDAR frame; otherwise each point retains its capture-time
  sensor coordinates and must not be treated as a motion-compensated scan.
- `lidar_pose.header`: the same timestamp, in `odom_frame_id`; the pose maps LiDAR points into odom.
- `sequence`: increasing per-node counter for accepted frames, including frames before a subscriber joins
  and LO frames whose mapping output was skipped after failed IMU/CV deskew. A gap indicates an
  omitted mapping scan, but not every rejected or LIO IMU-only frame is counted.
- `deskewed`: whether motion compensation succeeded for the output points. If false, a single
  `lidar_pose` cannot place every point at the correct capture-time pose; a mapper must treat the
  cloud as uncompensated or obtain per-point motion information before integrating it.
- `has_gravity`: `true` when dynamically compensated IMU gravity information is available (LIO),
  and `false` otherwise (LO).
- `gravity_up`: unit gravity-up vector in the LiDAR frame (valid when `has_gravity=true`).
- `gravity_sigma_rad`: effective angular standard deviation of `gravity_up` in radians (valid when
  `has_gravity=true`).

The first accepted scan is included; rejected and LIO IMU-only frames are not. LO applies its
constant-velocity deskew to the unsampled scan when velocity update is enabled and IMU deskew is off;
LIO (and IMU-deskew-enabled LO) deskew the input scan in place before publishing. With deskew disabled, the
input scan is published with `deskewed=false`. LO scans whose IMU/CV deskew fails are not exported.
Point count is not reduced by the registration prefilter or
random sampling. This is **not** the `<prefix>/preprocessed` debug cloud.

The mapping cloud contains geometry and the supported converted color/intensity/time fields, but
**does not contain per-point covariances**: the PointCloud2 conversion does not serialize them, and
the frontend computes covariances on its downsampled registration cloud. A high-resolution mapper
should compute covariances on the mapping cloud before voxel log-space aggregation. It must also
apply its own point filtering; the unsampled mapping cloud has not passed the registration prefilter.
Each frontend has its own output topic and only one should be used for a given mapping session.

## Offline Bag Evaluation

Bag evaluators read messages directly. You do not have to use `ros2 bag play`:

```bash
ros2 launch sycl_points_ros2 lidar_odometry_bag_eval_launch.py \
  rosbag/uri:=/data/run_01 \
  points_topic:=/lidar/points

ros2 launch sycl_points_ros2 lidar_inertial_odometry_bag_eval_launch.py \
  rosbag/uri:=/data/run_01 \
  points_topic:=/lidar/points \
  imu_topic:=/imu/data

ros2 launch sycl_points_ros2 graph_odometry_bag_eval_launch.py \
  rosbag/uri:=/data/run_01 \
  points_topic:=/lidar/points \
  imu_topic:=/imu/data
```

The default output files are `sycl_lo_odom.tum`, `sycl_lio_odom.tum`, and `sycl_go_odom.tum`. \
To change the path, set `eval/output_tum`. To include the first pose, set `eval/write_first_frame` to `true` (the default). \
Each TUM row contains the base-link pose:

```text
timestamp tx ty tz qx qy qz qw
```

The default for `rosbag/start_offset/sec` is `0.0`. Evaluation runs once. \
With `eval/exit_on_end=false`, the process remains active after evaluation. \
Graph mode keeps clouds in a buffer until it has IMU coverage. The `eval/max_pending_point_clouds` limit defaults to `10000`. \
If frames are dropped or incomplete, the output can be partial. Examine the logs for errors. \
The exit status alone does not show that evaluation succeeded.

## Configuration

These files contain launch defaults and all parameters:

- [config/lidar_odometry.yaml](config/lidar_odometry.yaml)
- [config/lidar_inertial_odometry.yaml](config/lidar_inertial_odometry.yaml)
- [config/graph_odometry.yaml](config/graph_odometry.yaml)
- [config/slam.yaml](config/slam.yaml)
- [config/prior_map_localization.yaml](config/prior_map_localization.yaml)

For `sycl/device_vendor`, use `default`, `intel`, `nvidia`, or `amd`. With AdaptiveCpp, you can also use `omp`. \
For `sycl/device_type`, use `cpu` or `gpu`. If a device is not available, startup fails. \
For runtime device filters, see the repository [README](../../README.md).

### Deskew Selection

- `registration/velocity_update/enable`: registration-based deskew for sequential scans with time values. For random-scan sensors, this feature can give no improvement.
- `imu/deskew/enable`: IMU-based deskew before registration. To use it, the input must have per-point time and IMU coverage.
  Set this parameter to `true` in graph mode. Its default is `true` in LIO.
