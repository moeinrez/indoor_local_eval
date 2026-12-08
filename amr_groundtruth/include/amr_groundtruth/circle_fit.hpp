#ifndef AMR_GROUNDTRUTH__CIRCLE_FIT_HPP_
#define AMR_GROUNDTRUTH__CIRCLE_FIT_HPP_

#include <Eigen/Core>

#include <random>
#include <vector>

namespace amr_groundtruth
{

struct Circle
{
  Eigen::Vector2d center;
  double rms;
  std::vector<int> inliers;  // indices into the point vector
};

// Gauss-Newton refinement of the centre of a circle with known radius.
Eigen::Vector2d refineCenter(
  const std::vector<Eigen::Vector3d> & points, const std::vector<int> & indices,
  Eigen::Vector2d center, double radius);

// RANSAC segmentation of a circle of known radius out of the given points.
// The visible surface faces the sensor, so the axis is the farther solution.
bool segmentCircle(
  const std::vector<Eigen::Vector3d> & points, const std::vector<int> & indices,
  const Eigen::Vector2d & sensor, double radius, double tolerance, int min_points,
  std::mt19937 & random, Circle & circle);

}  // namespace amr_groundtruth

#endif  // AMR_GROUNDTRUTH__CIRCLE_FIT_HPP_
