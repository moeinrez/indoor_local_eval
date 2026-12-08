# amr_groundtruth

A stationary LiDAR watches the AMR and estimates its planar pose `(x, y, yaw)` in the world frame. The AMR carries two cylindrical landmarks of known size and known mounting position. The estimate is meant to act as an external ground truth for the robot's own odometry and localization. In simulation it is compared with the Gazebo ground truth.

```
 stationary LiDAR ──► /gz_lidar/points
                          │
                          ▼
              background_subtraction_node ◄── background.pcd  (made once by background_capture_node)
                          │  /gz_lidar/obstacles   (only points that are new in the scene)
                          ▼
                cylinder_detection_node  ──►  /gz_lidar/amr_pose   (PoseWithCovarianceStamped)
                          │                   /gz_lidar/amr_yaw
                          │                   /gz_lidar/landmark_{a,b}[_center]
                          ▼
                 pose_evaluation_node ◄── /robot/ground_truth   (Gazebo)
                          │
                          ▼
                 /gz_lidar/pose_error + CSV + RMSE summary
```

## Contents

1. [Nodes](#1-nodes)
2. [The algorithm](#2-the-algorithm)
3. [Parameters](#3-parameters)
4. [Quick start](#4-quick-start)
5. [Topics](#5-topics)
6. [Tests](#6-tests)
7. [Limitations](#7-limitations)

---

## 1. Nodes

| Node                          | Role                                                                                              | In launch file |
| ----------------------------- | ------------------------------------------------------------------------------------------------- | :------------: |
| `background_capture_node`     | Averages N empty-scene scans into `background.pcd`. Run once, with the robot absent.              | no             |
| `background_subtraction_node` | Removes everything that was already in the background and publishes the remaining points.         | yes            |
| `cylinder_detection_node`     | Finds the two landmarks in the remaining points and estimates the robot pose. Uses `LandmarkLocalizer`. | yes       |
| `pose_evaluation_node`        | Compares the estimate with the ground truth: error topic, CSV file, RMSE, 95th percentile.        | yes (`evaluate:=true`) |
| `clustering_node`             | Generic Euclidean clustering with cluster centroids. A debugging tool, **not** part of the pose pipeline. | no |

The pose estimation itself lives in a ROS-independent static library, `landmark_localizer` (`include/amr_groundtruth/landmark_localizer.hpp`, `src/landmark_localizer.cpp`). It takes a vector of 3D points and the sensor position, which makes it unit-testable without ROS.

---

## 2. The algorithm

The method has three stages: **background subtraction**, **landmark detection**, and **model-based pose fitting**. The key idea is that the geometry of the robot is known exactly, so no cylinder shape has to be *discovered*. Only the three pose numbers are estimated, and each LiDAR ray is checked against the range it should have measured.

### 2.1 Robot and landmark geometry

The robot carries two vertical cylinders on its top. Values come from `robot_description/src/description/robot.urdf`.

| Landmark | Radius  | Length  | Position in `base_link` (x, y) | Top above the ground |
| -------- | ------- | ------- | ------------------------------ | -------------------- |
| A        | 0.10 m  | 0.20 m  | (+0.30, −0.20)                 | 0.5205 m             |
| B        | 0.05 m  | 0.40 m  | (−0.30, +0.20)                 | 0.7205 m             |

The cylinder bottoms sit 0.2705 m above `base_link`, which itself sits 0.05 m above the ground. The distance between the two axes is √(0.6² + 0.4²) ≈ 0.721 m.

The two cylinders differ in **radius and height**, so they can be told apart. A and B on their own are symmetric about the robot center, so without this the heading would be ambiguous by 180°. B is taller than A, and the node refuses to start if that is not the case.

### 2.2 Stage 1: background capture (`background_capture_node`)

The LiDAR output is a fixed grid (organized cloud), so point *i* always corresponds to the same ray direction. With the robot absent, the node accumulates `scan_count` scans (default 50) and stores the per-point mean of x, y, z and intensity. Rays that never returned a finite point are stored as NaN. The averaged cloud is saved as binary `background.pcd`. Averaging reduces the range noise of the reference by about √50.

### 2.3 Stage 2: background subtraction (`background_subtraction_node`)

For each incoming scan, the point at index *i* is compared with the background point at the same index. Because both lie on the same ray, only the **ranges** have to be compared:

```
keep point i   if   range_background(i) − range_current(i) > distance_threshold
keep point i   if   the background had no return on that ray and the current scan does
```

A new object can only make a ray *shorter*, never longer, so the test is one-sided. The threshold (default 0.10 m) is 5σ of the simulated range noise (σ = 0.02 m). The step is O(N) with no search, and it needs the scan and background to have the same size.

### 2.4 Stage 3: landmark detection and pose estimation (`LandmarkLocalizer::localize`)

Input: foreground points, transformed into the world frame with the static LiDAR transform from TF, plus the sensor origin.

**Step 1: height band.** Only points between `base_height + mount_height + floor_margin` and the top of the taller cylinder (+3 cm) are kept. This removes the chassis, which sits directly below the cylinders, and any foreground clutter outside the band.

**Step 2: XY clustering.** The remaining points are clustered by Euclidean distance in the XY plane (`cluster_tolerance`, default 0.10 m). The points are sorted by x so each neighbor search only inspects a narrow window. Clusters whose XY extent is too large for a landmark are discarded. If one cylinder partly hides the other, the hidden one shows up as two slivers, so **unions of two nearby clusters** are also kept as candidates, provided their total extent stays below 0.30 m.

**Step 3: single-cylinder fit for every candidate.** Each candidate is tested against both landmark models:

- It can be **A** if its highest point is not above the top of A (plus 1.5 cm tolerance).
- It can be **B** if it is narrow enough (extent < 0.27 m) *and* has returns above the top of A. This is the height cue that resolves the A/B identity.

The fit estimates the cylinder axis position `c = (cx, cy)` in the XY plane. Returns from the top face are discarded (those within 6 mm of the top), because only the side surface is modeled. The fit minimizes a robust cost over the rays (see 2.5), starting from the cluster mean pushed back from the sensor by 0.75 × radius, since the visible surface is in front of the axis. A fit is accepted only if its RMS residual is below `max_fit_rms` (4 cm).

**Step 4: choose the A/B pair.** Every accepted A-candidate is paired with every accepted B-candidate. Pairs that share a cluster are dropped, and pairs whose axis distance differs from the known 0.721 m by more than `separation_tolerance` (7 cm) are dropped. The best pair minimizes

```
score = (separation_error / 2 cm)² + (rms_A / 2 cm)² + (rms_B / 2 cm)² − 0.15 · (points_A + points_B)
```

so it prefers the pair that has the right spacing, fits well, and is supported by many points.

**Step 5: joint rigid fit of (x, y, yaw).** Instead of keeping two independent centers, the node fits the **robot pose** directly. The world positions of both landmarks are `p + R(yaw) · landmark.position`, so the two cylinders share three unknowns. An initial pose comes from `poseFromCenters`: the yaw is the angle between the world A→B vector and the body A→B vector, and the position follows from the midpoints. The points are then re-assigned to each landmark using the predicted position (radius + 10 cm / 7 cm margin), and the joint cost over all rays of both cylinders is minimized. The assignment is repeated with a tighter margin (5 cm) for the final refinement.

A weakly observed cylinder (one seen from a grazing angle or half hidden) can create several local minima in yaw. The fit is therefore started from **five headings** (initial yaw + {0, ±0.14, ±0.28} rad), rotating about the better observed cylinder. The lowest-cost solution wins. If another solution with a yaw more than 0.05 rad away has a cost within 4.5 of the best, the result is flagged `ambiguous` and the spread between the two solutions is added to the covariance.

### 2.5 The measurement model

This is the core of the method. Every ray *j* with unit direction **u** and measured range *r* is compared with the cylinder with axis `c` and radius `ρ`. In the XY plane, with `w = origin − c`:

```
a = |u_xy|²,   b = u_xy · w,   cc = |w|² − ρ²
predicted range  =  ( −b − sqrt(b² − a·cc) ) / a          (first intersection with the side surface)
```

Each ray gives two residuals:

1. **Range residual** `(r − predicted) / σ_range`. This handles the range noise directly. A point centroid would be biased, because every return lies on the near surface of the cylinder, but this residual is unbiased.
2. **Outside residual** `max(perpendicular_distance_to_axis − ρ, 0) / σ_lateral`. A ray that was measured on the cylinder must pass *through* its outline. This penalizes a candidate position that would put the ray outside the cylinder. `σ_lateral` is 4 mm.

A third, per-cylinder **silhouette residual** is added. The LiDAR beam directions are essentially noise free, so when the whole outline of a cylinder is visible, the middle of its azimuth span gives the axis *bearing* far more precisely than the noisy ranges. It is used only when the measured angular width matches the width expected from the radius and distance (within two beam spacings). A partly occluded outline would give a biased midpoint, so then the residual is zero. The expected noise is the beam quantization, `azimuth_resolution · distance / √12`.

The optimization is **Levenberg–Marquardt with a Huber loss** (threshold 1.5σ) and a numerical (central difference) Jacobian, with up to 40 iterations. The Huber loss limits the influence of stray points, for example edge returns from the cylinder boundary.

### 2.6 Uncertainty and validity

The published covariance is built from three parts:

1. **Fit covariance.** The inverse of the Gauss–Newton Hessian of the final solution, scaled by `max(1, χ² / dof)`, so a poor fit inflates the uncertainty.
2. **Ambiguity spread.** The squared differences between competing solutions from the multi-start (section 2.4, step 5).
3. **Column quantization.** The scan grid quantizes the lateral position of each outline. This error is common to all rows of a cylinder and does not average out, so a term `(σ_az · distance / √12)²` is added in the direction across the ray. It is also added to the yaw variance through the lever arm of the 0.72 m baseline.

A result is `valid` and published only if:

| Check                          | Parameter                |
| ------------------------------ | ------------------------ |
| Both cylinders found, with at least `min_points` rays each | `min_points` |
| Joint-fit RMS of A and B       | `max_fit_rms` (0.04 m)   |
| Position std `√(σx² + σy²)`    | `max_position_std` (0.05 m) |
| Yaw std                        | `max_yaw_std` (0.09 rad) |

Otherwise, a reason is logged (for example `landmark B not found`, `position poorly constrained`). Rejecting a frame is preferred to publishing a wrong pose.

### 2.7 Evaluation (`pose_evaluation_node`)

Gazebo ground truth is buffered for 10 s. Each estimate is compared with the ground truth **interpolated to the time stamp of the estimate**. Interpolation is skipped if the two nearest ground-truth samples are more than 0.10 s apart or if the robot teleported between them (more than 5 cm or 0.1 rad). The node publishes `(error_x, error_y, error_yaw)`, writes a CSV (time, estimate, truth, errors, standard deviations) and prints every 5 s: RMSE, 95th percentile, maximum, mean bias and yaw RMSE.

---

## 3. Parameters

All defaults are in `config/localization.yaml`. The most important:

| Parameter                              | Default   | Meaning                                                       |
| -------------------------------------- | --------- | ------------------------------------------------------------- |
| `distance_threshold` (subtraction)     | 0.10 m    | Range drop that counts as a new object.                       |
| `landmark_{a,b}_{radius,length,x,y}`   | see 2.1   | Landmark geometry in `base_link`. B must be the taller one.   |
| `mount_height`, `base_height`          | 0.2705, 0.05 m | Cylinder bottom above `base_link`, `base_link` above ground. |
| `range_noise`                          | 0.02 m    | Range σ of the LiDAR; scales the range residual.              |
| `azimuth_resolution`                   | 0.0030795 rad | Horizontal beam spacing. `0` turns the silhouette residual off. |
| `floor_margin`                         | 0.015 m   | Height cut above the cylinder bottoms.                        |
| `cluster_tolerance`                    | 0.10 m    | XY clustering distance.                                       |
| `min_points`                           | 4         | Minimum rays per landmark.                                    |
| `separation_tolerance`                 | 0.07 m    | Allowed error in the A–B axis distance.                       |
| `max_fit_rms`, `max_position_std`, `max_yaw_std` | 0.04 m, 0.05 m, 0.09 rad | Validity gates. |

Launch arguments (`localization.launch.py`): `params_file`, `background_file`, `lidar_x/y/z/roll/pitch/yaw`, `lidar_frame`, `evaluate`, `csv_file`. `lidar_x/y/z` is the pose of the **sensor** in the world (model spawn pose plus the sensor offset in `model.sdf`, here z = 0.6).

If the LiDAR, the robot, or the landmarks change, update `range_noise`, `azimuth_resolution`, and the landmark parameters, then capture a new background.

---

## 4. Quick start

### 4.0 Stop old runs and build

Press Ctrl+C in all old terminals, then:

```bash
pkill -f amr_groundtruth     # stops any old node left running in the background
cd ~/amr_ws
colcon build --packages-select amr_groundtruth --symlink-install
source install/setup.bash
```

### 4.1 Start Gazebo without the robot (Terminal 1)

```bash
ros2 launch robot_description gazebo.launch.py spawn_robot:=false
```

### 4.2 Spawn the LiDAR (Terminal 2)

```bash
ros2 run ros_gz_sim create -world empty -name stationary_lidar -x -3.0 -y 0.0 -z 0.5 \
  -file ~/amr_ws/src/amr_production/robot_description/models/stationary_lidar/model.sdf
```

### 4.3 Capture the background (Terminal 2)

The robot must not be in the scene yet.

```bash
ros2 run amr_groundtruth background_capture_node --ros-args -p scan_count:=50
```

Wait for `Background saved`, then press Ctrl+C. Repeat whenever the LiDAR pose or the scene changes.

### 4.4 Spawn the robot (Terminal 2)

```bash
ros2 run ros_gz_sim create -world empty -name robot -topic /robot_description -x 0.0 -y 0.0 -z 0.2
```

### 4.5 Run the nodes

Use **A** or **B**, not both.

**A. All nodes with one command (Terminal 2)**

```bash
ros2 launch amr_groundtruth localization.launch.py
```

**B. Node by node (one terminal each)**

LiDAR position (sensor height is 0.6):

```bash
ros2 run tf2_ros static_transform_publisher --x -3.0 --y 0.0 --z 0.6 \
  --frame-id world --child-frame-id stationary_lidar/lidar_link/stationary_gpu_lidar
```

```bash
ros2 run amr_groundtruth background_subtraction_node   # background subtraction
ros2 run amr_groundtruth cylinder_detection_node       # cylinder detection and pose
ros2 run amr_groundtruth pose_evaluation_node          # compare with ground truth
```

### 4.6 See the result (new terminal)

```bash
ros2 topic echo /gz_lidar/amr_pose --field pose.pose      # estimated pose
ros2 topic echo /robot/ground_truth --field transform     # true pose
ros2 topic echo /gz_lidar/pose_error --field vector       # x, y [m], yaw [rad]
```

The evaluation node also prints the RMSE every 5 seconds and writes `~/amr_ws/pose_evaluation.csv`.

### 4.7 Drive the robot (new terminal)

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/cmd_vel_out
```

Press `k` to stop the robot. Keep it in front of the LiDAR, about 2 to 6 m away.

### Summary

| Step | What              | Command                                                             |
| ---- | ----------------- | ------------------------------------------------------------------- |
| 1    | Gazebo            | `ros2 launch robot_description gazebo.launch.py spawn_robot:=false` |
| 2    | LiDAR             | `ros2 run ros_gz_sim create ... stationary_lidar`                   |
| 3    | Background (once) | `ros2 run amr_groundtruth background_capture_node`                  |
| 4    | Robot             | `ros2 run ros_gz_sim create ... robot`                              |
| 5    | Localization      | `ros2 launch amr_groundtruth localization.launch.py`                |
| 6    | Result            | `ros2 topic echo /gz_lidar/amr_pose`                                |
| 7    | Drive             | `ros2 run teleop_twist_keyboard teleop_twist_keyboard ...`          |

---

## 5. Topics

| Topic                                               | Type                                                     | Direction | Node                                             |
| --------------------------------------------------- | -------------------------------------------------------- | --------- | ------------------------------------------------ |
| `/gz_lidar/points`                                  | `sensor_msgs/PointCloud2`                                | in        | capture, subtraction                             |
| `/gz_lidar/obstacles`                               | `sensor_msgs/PointCloud2`                                | out → in  | subtraction → detection                          |
| `/gz_lidar/amr_pose`                                | `geometry_msgs/PoseWithCovarianceStamped`                | out       | detection (frame `world`)                        |
| `/gz_lidar/amr_yaw`                                 | `std_msgs/Float64`                                       | out       | detection                                        |
| `/gz_lidar/landmark_a`, `_b`                        | `sensor_msgs/PointCloud2`                                | out       | detection (points of each landmark)              |
| `/gz_lidar/landmark_a_center`, `_b_center`          | `geometry_msgs/PointStamped`                             | out       | detection (axis mid-height, in the sensor frame) |
| `/robot/ground_truth`                               | `geometry_msgs/TransformStamped`                         | in        | evaluation                                       |
| `/gz_lidar/pose_error`                              | `geometry_msgs/Vector3Stamped` (x, y [m], z = yaw [rad]) | out       | evaluation                                       |
| `/gz_lidar/clusters`, `/gz_lidar/cluster_centroids` | `PointCloud2`, `PoseArray`                               | out       | clustering_node (optional)                       |

In the published pose, z is fixed to `base_height`, and z, roll and pitch get a small constant variance (1e-4) because the floor is assumed flat, not measured.

---

## 6. Tests

`test/test_landmark_localizer.cpp` (GoogleTest) generates synthetic scans of the two cylinders with the angular grid of the simulated LiDAR and 2 cm range noise, then checks:

- `poseFromCenters` recovers an exact rigid transform.
- Over 100 random poses (2 to 5 m away, any heading), at least 95 are solved, with median position error < 6 mm, 95th percentile < 20 mm, median heading error < 0.5° and 95th percentile < 1.7°.
- One cylinder directly in front of the other: the result is either rejected or accurate, never confidently wrong.
- A single cylinder, or empty input, is rejected.

```bash
colcon test --packages-select amr_groundtruth
colcon test-result --verbose
```

---

## 7. Limitations

- **Static scene and static sensor.** The background is a fixed file, so moving the LiDAR or the environment requires a new capture. Any other new object in the LiDAR view appears in the foreground and may be mistaken for a landmark candidate (it is rejected only if it fails the size, height, fit and separation gates).
- **Both landmarks must be visible.** If one is fully hidden, no pose is produced.
- **Planar motion.** Only `x, y, yaw` are estimated. Height, roll and pitch are assumed.
- **Landmark in front of the other.** When the two cylinders line up with the sensor, yaw becomes weakly observable. The node flags the result as `ambiguous` or rejects it.
- **Parameters are tied to the simulated sensor.** For a real LiDAR, measure `range_noise` and `azimuth_resolution`, and check that the background has the same point count as the live scan (the subtraction relies on an organized cloud with a fixed ray grid).
- `clustering_node` is not used by the pose pipeline.
