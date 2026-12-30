# sycl_points_ros2

This package provides ROS 2 nodes for five modes: LiDAR odometry (LO), LiDAR-inertial odometry (LIO), sliding-window graph odometry, SLAM (LO/LIO frontend + global mapping backend with loop closure), and prior map localization.
All modes use SYCL for acceleration. The odometry modes support both live topics and offline rosbag evaluation.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Build](#build)
- [Choose A Mode](#choose-a-mode)
- [Live Quick Start](#live-quick-start)
  - [Live Rosbag Playback](#live-rosbag-playback)
- [SLAM](#slam)
  - [Loop Closure](#loop-closure)
  - [Pose-Graph Optimization and Gravity Priors](#pose-graph-optimization-and-gravity-priors)
  - [Topics, TF, and Map Output](#topics-tf-and-map-output)
- [Prior Map Localization](#prior-map-localization)
- [Offline Bag Evaluation](#offline-bag-evaluation)
- [Input Requirements](#input-requirements)
  - [Point Clouds](#point-clouds)
  - [IMU](#imu)
- [ROS Topics And Frames](#ros-topics-and-frames)
  - [Publications](#publications)
  - [Mapping input from LO and LIO](#mapping-input-from-lo-and-lio)
- [Configuration](#configuration)
  - [Deskew Selection](#deskew-selection)
  - [Save The Submap On Exit](#save-the-submap-on-exit)

## Prerequisites

- ROS 2 (examples use Jazzy), C++20, Eigen, and Intel oneAPI DPC++ or AdaptiveCpp.
- A SYCL device with unified shared memory: an Intel CPU or GPU, or an NVIDIA GPU. AMD GPUs are not tested or supported.

For installation and device selection, see the repository [README](../../README.md).
For compiler-specific notes, see [AdaptiveCpp setup](../../docs/install_adaptive_cpp.md) and [DPC++ NVIDIA limitations](../../docs/install_dpcpp_nvidia.md).

## Build

Clone the repository into a ROS 2 workspace. To build with DPC++ (the default):

```bash
source /opt/intel/oneapi/setvars.sh
source /opt/ros/jazzy/setup.bash

cd ~/ros2_ws
colcon build --symlink-install \
  --packages-up-to sycl_points_ros2 \
  --cmake-args -DSYCL_IMPL=IntelDPCPP
```

To build with AdaptiveCpp instead (do **not** source oneAPI):

```bash
source /opt/ros/jazzy/setup.bash

cd ~/ros2_ws
colcon build --symlink-install \
  --packages-up-to sycl_points_ros2 \
  --cmake-args -DSYCL_IMPL=AdaptiveCpp
```

`--packages-up-to` also builds `sycl_points`. If you change the SYCL implementation or AdaptiveCpp targets, use a new build directory or clear the package's CMake cache.
Before running any node, source the workspace:

```bash
source ~/ros2_ws/install/setup.bash
```

## Choose A Mode

| Mode | Live executable | Launch file | IMU use |
| ---- | --------------- | ----------- | ------- |
| LO | `lidar_odometry_node` | `lidar_odometry_launch.py` | Only if `imu/enable=true` |
| LIO | `lidar_inertial_odometry_node` | `lidar_inertial_odometry_launch.py` | Required |
| Graph | `graph_odometry_node` | `graph_odometry_launch.py` | Required |
| SLAM | `global_mapping_node` (+ LO or LIO frontend) | `slam_launch.py` | Depends on `frontend` (`lo` or `lio`); LIO also provides gravity priors |
| Localization | `prior_map_localization_node` | `prior_map_localization_launch.py` | No; uses an odometry source |

- **Graph**: set `imu/enable`, `imu/initial_alignment/enable`, and `imu/deskew/enable` to `true`, and `motion_prediction/mode=IMU_SE3`.
- **SLAM**: pairs an LO or LIO frontend with `global_mapping_node` for pose-graph mapping and loop closure. See [SLAM](#slam).
- **Localization**: uses odometry and submaps from an LO, LIO, or graph node. See [Prior Map Localization](#prior-map-localization).
- The odometry modes also provide ROS 2 components and offline bag-evaluation nodes.

## Live Quick Start

```bash
ros2 launch sycl_points_ros2 lidar_odometry_launch.py
ros2 launch sycl_points_ros2 lidar_inertial_odometry_launch.py \
  points_topic:=/lidar/points imu_topic:=/imu/data
ros2 launch sycl_points_ros2 graph_odometry_launch.py \
  points_topic:=/lidar/points imu_topic:=/imu/data
```

The first scan may take longer while the SYCL runtime JIT-compiles device kernels; startup time depends on the backend and device.

Common launch defaults are `points_topic=points`, `imu_topic=imu/data`, `odom_frame_id=odom`, `base_link_id=base_link`, `lidar_frame_id=os_sensor`, `rviz2=true`, and `use_sim_time=false`.
Override any YAML parameter with a launch argument of the same name (for example, `sycl/device_type:=gpu`).
Direct executable runs without a parameter file use different defaults, so prefer launch files for consistent settings.

### Live Rosbag Playback

From any live launch (including SLAM), you can start the in-process rosbag player:

```bash
ros2 launch sycl_points_ros2 lidar_inertial_odometry_launch.py \
  rosbag/play:=true \
  rosbag/uri:=/data/run_01 \
  rosbag/start_offset/sec:=5 \
  use_sim_time:=true
```

Defaults are `rosbag/play=false` and `rosbag/start_offset/sec=0`.
If the bag conflicts with the launch file's static TF, pass `rosbag/exclude_topics:=/tf_static`. Odometry estimation does not use TF.

## SLAM

`slam_launch.py` runs an LO (`frontend:=lo`, default) or LIO (`frontend:=lio`) frontend together with `global_mapping_node` (`sycl_points::ros2::GlobalMappingNode`) inside `/sycl_points_container` with intra-process communication.
The backend builds `OccupancyGridMap` submaps split adaptively by travel distance (`backend/submap/restart_range_ratio`, `restart_min_distance`, `restart_max_distance`), cumulative rotation (`restart_max_rotation_deg`), or voxel count (`restart_load_capacity`), with overlapping frames (`backend/submap/overlap_frames`) for adjacent alignment.
It creates adjacent and k-hop GICP submap constraints, performs asynchronous loop closure, jointly optimizes the SE(3) pose graph, and broadcasts the corrected `map` -> `odom` TF along with the merged global map and pose graph markers.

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

By default, the frontend log level is set to `warn` (`frontend/log_level:=warn`).
In-process rosbag playback (for example, `rosbag/play:=true`) is also supported; see [Live Rosbag Playback](#live-rosbag-playback).

### Loop Closure

Loop-closure detection is enabled by default (`backend/loop/enable: true`) and runs as a ROS 2 timer-driven background task (`backend/loop/processing_period_ms`).

- **Candidate filtering**: past submaps are filtered by submap index gap (`backend/loop/min_submap_gap`), cumulative travel distance (`backend/loop/min_travel_distance`), Euclidean search radius (`backend/loop/search_radius`), suppression radius around verified loop pairs (`backend/loop/suppression_gap`), and per-submap limits (`backend/loop/max_candidates_per_submap`, `backend/loop/max_loops_per_submap`).
- **Two-stage verification**:
  1. Multi-resolution voxel occupancy Branch-and-Bound search (`backend/loop/branch_and_bound/*`) with time slicing (`time_slice_ms`), timeout (`enable_timeout`, `timeout_ms`), and early termination (`optimality_gap_ratio`).
  2. Pairwise GICP verification sharing the solver settings under `backend/registration/*`, gated by `backend/loop/inlier_ratio_threshold`, `backend/loop/max_translation_change`, and `backend/loop/max_rotation_change_deg`.
- **SYCL device sharing**: by default, the loop timer shares the backend SYCL device and context for zero-copy sharing of submap registration clouds. If large Branch-and-Bound scoring batches increase backend scan latency, lower `backend/loop/branch_and_bound/score_batch_size` or move the loop timer to another device (for example, `backend/loop/sycl/device_type:=cpu`). Using a separate SYCL context disables zero-copy sharing and keeps a copy for loop detection.
- **Shutdown**: with `backend/loop/wait_on_shutdown: true` (the default), queued loop queries finish before the final pose-graph optimization and map save.

### Pose-Graph Optimization and Gravity Priors

The backend optimizes all submap poses jointly (with submap 0 fixed) using sparse Levenberg-Marquardt (`backend/graph/*`).
Loop-closure edges support robust kernels via `backend/graph/robust_loss` (`none`, `huber`, or `cauchy`) and `backend/graph/robust_scale`.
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

The `prior_map_localization_node` estimates the base-link pose in a prior map from LO, LIO, or graph odometry.
It publishes the corrected `map` -> `odom` TF and the pose on `localization/pose`.

```bash
ros2 launch sycl_points_ros2 prior_map_localization_launch.py \
  map/path:=/path/to/prior_map.pcd \
  odom_topic:=sycl_lio/odom \
  submap_topic:=sycl_lio/submap
```

`map/path` is required; the other arguments default to the LIO topics.
The node reads PCD or PLY files and applies `map_file_pose` to the map points.

When `branch_and_bound/enable=true` (the YAML default), a multi-resolution voxel branch-and-bound search estimates the initial pose and recovers after tracking loss, and registration then refines the pose against the local prior map.
Search triggers and ranges are in [config/prior_map_localization.yaml](config/prior_map_localization.yaml).
The full prior map is published on `localization/prior_map` for visualization.
The translation search has a rounding margin of one `min_resolution` voxel, so the estimated pose can fall below the minimum translation bound by that width.

## Offline Bag Evaluation

Bag evaluators read messages directly without `ros2 bag play`:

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

Default output files are `sycl_lo_odom.tum`, `sycl_lio_odom.tum`, and `sycl_go_odom.tum` (override with `eval/output_tum`).
Set `eval/write_first_frame` to `true` (default) to include the first pose. Each TUM row contains the base-link pose:

```text
timestamp tx ty tz qx qy qz qw
```

The default for `rosbag/start_offset/sec` is `0.0`. Evaluation runs once; set `eval/exit_on_end=false` to keep the process alive afterward.
Graph mode buffers clouds until IMU coverage is available (`eval/max_pending_point_clouds`, default `10000`).
If frames are dropped or incomplete, the output may be partial—check the logs for errors, as exit status alone does not confirm success.

## Input Requirements

### Point Clouds

`points_topic` must carry non-empty `sensor_msgs/msg/PointCloud2` messages:

| Field | Type | Notes |
| ----- | ---- | ----- |
| `x`, `y`, `z` | All `FLOAT32` or all `FLOAT64` | Required |
| `rgb` / `rgba` | `FLOAT32` / `UINT32` | Requires `input/convert_rgb=true` |
| `intensity` | `FLOAT32` / `UINT16` | Requires `input/convert_intensity=true` |
| `reflectivity` | `UINT16` | Preferred when `input/use_reflectivity_as_intensity=true` |
| `t`, `time`, `timestamp`, `offset_time` | `UINT32` / `FLOAT32` / `FLOAT64` | Per-point time |

For Ouster enhanced reflectivity, provide raw `intensity`, `ambient: UINT16`, and `ring: UINT8` or `UINT16`, and set `input/convert_intensity=true`, `input/use_reflectivity_as_intensity=false`, and `scan/enhanced_reflectivity/enable=true`.

Per-point timestamps are converted to milliseconds relative to the message timestamp:

| Type                         | Interpretation                     |
| ---------------------------- | ---------------------------------- |
| `UINT32`                     | Nanoseconds relative to scan start |
| `FLOAT32`                    | Seconds relative to scan start     |
| `FLOAT64` greater than `1e8` | Absolute Unix seconds              |
| Other non-negative `FLOAT64` | Seconds relative to scan start     |

Deskew requires per-point timestamps. LIO and graph mode wait for IMU coverage of each frame (and the full scan when per-point timestamps are present).

### IMU

`imu_topic` must carry `sensor_msgs/msg/Imu` messages.
Only the timestamp, angular velocity, and linear acceleration are used (orientation and frame ID are ignored).
Configure `T_imu_to_lidar/*` and `imu/accel_unit` for your sensor.
LO uses IMU only when `imu/enable=true`; LIO and graph mode require IMU data.

## ROS Topics And Frames

The odometry modes subscribe to `points_topic`. LIO and graph mode also subscribe to `imu_topic`, while LO subscribes only when `imu/enable=true`.
Subscription QoS is configured with `points_qos/*` and `imu_qos/*` (YAML defaults: best-effort, keep-last depths of 10 and 100).

### Publications

Replace `<prefix>` with `sycl_lo` (LO), `sycl_lio` (LIO), or `sycl_go` (graph mode):

| Topic                    | Type                            | Content                                          |
| ------------------------ | ------------------------------- | ------------------------------------------------ |
| `<prefix>/preprocessed`  | `sensor_msgs/msg/PointCloud2`   | Preprocessed scan in the input message frame     |
| `<prefix>/submap`        | `sensor_msgs/msg/PointCloud2`   | Registration submap relabeled to `odom_frame_id` |
| `<prefix>/odom`          | `nav_msgs/msg/Odometry`         | Current base-link pose                           |
| `<prefix>/keyframe/pose` | `nav_msgs/msg/Odometry`         | Accepted keyframe base-link pose                 |
| `<prefix>/pose`          | `geometry_msgs/msg/PoseStamped` | Current base-link pose                           |

Debug clouds are published only when subscribed. LO also publishes scan covariance markers (`vis/covariance_markers/scan/topic_name`).
The launch file broadcasts static `base_link_id -> lidar_frame_id` TF, and the node broadcasts dynamic `odom_frame_id -> base_link_id` TF.
Estimation runs in the LiDAR frame; base-link outputs apply `T_base_link_to_lidar`. Incoming clouds are **not** transformed using TF.
Offline evaluators publish no topics or TF.
For SLAM outputs, see [Topics, TF, and Map Output](#topics-tf-and-map-output).
For localization outputs, see [Prior Map Localization](#prior-map-localization).

### Mapping input from LO and LIO

Live LO and LIO nodes publish `sycl_lo/mapping_scan` and `sycl_lio/mapping_scan` as `sycl_points_msgs/msg/MappingScan`.
Each message bundles an accepted scan with its **LiDAR** pose (not converted to `base_link`).
Set `mapping/output/enable: false` in the YAML or as a launch argument to disable publishing (enabled by default).
Serialization is skipped when no subscriber is present. The publisher queue holds one message, so if a mapper falls behind, skipped scans appear as `sequence` gaps.

- `cloud.header`: input scan reference timestamp and LiDAR frame. When `deskewed=true`, points are in the scan-start LiDAR frame; otherwise each point retains its capture-time sensor coordinates and must not be treated as motion-compensated.
- `lidar_pose.header`: same timestamp in `odom_frame_id`; maps LiDAR points into `odom`.
- `sequence`: monotonically increasing per-node counter for accepted frames, including frames before a subscriber joins and LO frames skipped after failed IMU/CV deskew. A gap indicates an omitted mapping scan, though not every rejected or LIO IMU-only frame is counted.
- `deskewed`: whether motion compensation succeeded. If `false`, a single `lidar_pose` cannot place every point at its capture-time pose; treat the cloud as uncompensated or apply per-point motion info before integrating.
- `has_gravity`: `true` when dynamically compensated IMU gravity information is available (LIO), and `false` otherwise (LO).
- `gravity_up`: unit gravity-up vector in the LiDAR frame (valid when `has_gravity=true`).
- `gravity_sigma_rad`: effective angular standard deviation of `gravity_up` in radians (valid when `has_gravity=true`).

The first accepted scan is included; rejected and LIO IMU-only frames are not.
LO applies constant-velocity deskew to the unsampled scan when velocity update is enabled and IMU deskew is off; LIO (and IMU-deskew-enabled LO) deskews the input scan in place before publishing.
When deskew is disabled, the input scan is published with `deskewed=false`. LO scans whose IMU/CV deskew fails are not exported.
Unlike `<prefix>/preprocessed`, the point count is not reduced by the registration prefilter or random sampling.

The mapping cloud carries geometry and supported color/intensity/time fields, but **no per-point covariances** (PointCloud2 conversion does not serialize them, and the frontend computes covariances on its downsampled registration cloud).
A high-resolution mapper must apply its own filtering and compute covariances before voxel log-space aggregation.
Each frontend has its own topic; use only one per mapping session.

## Configuration

Parameter files with launch defaults and full parameter lists:

- [config/lidar_odometry.yaml](config/lidar_odometry.yaml)
- [config/lidar_inertial_odometry.yaml](config/lidar_inertial_odometry.yaml)
- [config/graph_odometry.yaml](config/graph_odometry.yaml)
- [config/slam.yaml](config/slam.yaml)
- [config/prior_map_localization.yaml](config/prior_map_localization.yaml)

For `sycl/device_vendor`, use `default`, `intel`, `nvidia`, or `amd` (or `omp` with AdaptiveCpp).
For `sycl/device_type`, use `cpu` or `gpu`. Startup fails if no matching device is available.
For runtime device filters, see the repository [README](../../README.md).

### Deskew Selection

- `registration/velocity_update/enable`: registration-based deskew for sequential scans with timestamps. May not improve results on random-scan sensors.
- `imu/deskew/enable`: IMU-based deskew before registration. Requires per-point timestamps and IMU coverage. Set to `true` in graph mode (default `true` in LIO).

### Save The Submap On Exit

For each odometry mode (live or bag evaluation), configure:

```yaml
submap/save_on_exit: true
submap/output_path: "/path/to/submap.pcd" # .pcd or .ply
submap/output_binary: true
```

On normal shutdown (including Ctrl+C), the node writes all points remaining in its internal map in the `odom` frame.
`submap/max_distance_range` does not limit this output, and removed voxels or raw scans cannot be recovered.
In graph mode, scans still inside the optimization window are excluded.

PCD and PLY outputs include RGB, intensity, and covariance when available.
Covariance is stored as six fields (`cov_xx`, `cov_xy`, `cov_xz`, `cov_yy`, `cov_yz`, `cov_zz`), which readers reconstruct into the symmetric 3x3 matrix.

The node default for `submap/save_on_exit` is `false`; check each mode's YAML file for its launch default.
The node creates parent directories, resolves relative paths from the working directory, overwrites existing files, and skips empty maps.
Saving is not guaranteed after a crash or `SIGKILL`. In bag evaluation, the map is saved when the node is destroyed rather than immediately when reading finishes.
