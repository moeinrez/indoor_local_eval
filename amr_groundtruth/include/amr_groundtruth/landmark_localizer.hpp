#ifndef AMR_GROUNDTRUTH__LANDMARK_LOCALIZER_HPP_
#define AMR_GROUNDTRUTH__LANDMARK_LOCALIZER_HPP_

#include <Eigen/Core>

#include <limits>
#include <string>
#include <vector>

namespace amr_groundtruth
{

// A vertical cylinder rigidly mounted on the robot.
struct Landmark
{
  double radius;             // m
  double length;             // m
  Eigen::Vector2d position;  // axis position in base_link (x, y)
};

struct LocalizerParams
{
  // Robot geometry. Defaults match robot_description/src/description/robot.urdf.
  Landmark landmark_a{0.10, 0.20, {0.30, -0.20}};
  Landmark landmark_b{0.05, 0.40, {-0.30, 0.20}};
  double mount_height = 0.2705;  // cylinder bottom above base_link
  double base_height = 0.05;     // base_link above the world ground plane

  // Sensor model.
  double range_noise = 0.02;             // 1 sigma along the ray, m
  double azimuth_resolution = 0.0030795;  // rad between columns; 0 disables
                                          // the silhouette constraint
  double lateral_sigma = 0.004;           // slack for rays leaving the outline

  // Segmentation and gating.
  double floor_margin = 0.015;          // cut above the cylinder bottoms, m
  double cluster_tolerance = 0.10;      // XY Euclidean clustering, m
  int min_points = 4;                   // per landmark
  double separation_tolerance = 0.07;   // error in the A-B distance, m
  double max_fit_rms = 0.04;            // m
  double max_position_std = 0.05;       // m
  double max_yaw_std = 0.09;            // rad
};

struct LandmarkObservation
{
  Eigen::Vector2d center = Eigen::Vector2d::Zero();  // world XY of the axis
  std::vector<int> indices;                          // into the input points
  double rms = 0.0;                                  // fit residual, m
};

struct LocalizationResult
{
  bool valid = false;
  std::string reason;                                    // set when invalid
  Eigen::Vector3d pose = Eigen::Vector3d::Zero();        // x, y, yaw (world)
  Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();  // of x, y, yaw
  bool ambiguous = false;  // a second, nearly as good, solution exists
  double plate_z = std::numeric_limits<double>::quiet_NaN();  // world height of the cylinder bases
  LandmarkObservation a;
  LandmarkObservation b;
};

// Estimates the planar robot pose from one foreground (background-subtracted)
// scan of the two cylindrical landmarks.
//
// The radii, heights and mounting positions are known, so only the pose is
// estimated. Each LiDAR ray is compared with the range it should have measured
// on the candidate cylinder, which handles range noise without the surface bias
// of a point centroid.
class LandmarkLocalizer
{
public:
  explicit LandmarkLocalizer(const LocalizerParams & params);

  // points and sensor_origin are expressed in the world frame (Z up).
  LocalizationResult localize(
    const std::vector<Eigen::Vector3d> & points,
    const Eigen::Vector3d & sensor_origin) const;

  const LocalizerParams & params() const {return params_;}

private:
  LocalizerParams params_;
};

// Rigid 2D pose (x, y, yaw) that maps the two body-frame landmark positions
// onto the two measured world-frame centres.
Eigen::Vector3d poseFromCenters(
  const Eigen::Vector2d & world_a, const Eigen::Vector2d & world_b,
  const Eigen::Vector2d & body_a, const Eigen::Vector2d & body_b);

double normalizeAngle(double angle);

}  // namespace amr_groundtruth

#endif  // AMR_GROUNDTRUTH__LANDMARK_LOCALIZER_HPP_
