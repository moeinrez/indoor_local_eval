#include "amr_groundtruth/circle_fit.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <utility>

namespace amr_groundtruth
{
namespace
{
constexpr int kRansacIterations = 200;
}

// Gauss-Newton refinement of the centre of a circle with known radius.
Eigen::Vector2d refineCenter(
  const std::vector<Eigen::Vector3d> & points, const std::vector<int> & indices,
  Eigen::Vector2d center, double radius)
{
  for (int iteration = 0; iteration < 15; ++iteration) {
    Eigen::Matrix2d JtJ = Eigen::Matrix2d::Zero();
    Eigen::Vector2d Jtf = Eigen::Vector2d::Zero();
    for (const int index : indices) {
      const Eigen::Vector2d d = center - points[index].head<2>();
      const double norm = d.norm();
      if (norm < 1e-6) {
        continue;
      }
      const Eigen::Vector2d j = d / norm;
      JtJ += j * j.transpose();
      Jtf += j * (norm - radius);
    }
    if (JtJ.determinant() < 1e-9) {
      break;
    }
    const Eigen::Vector2d step = JtJ.ldlt().solve(-Jtf);
    center += step;
    if (step.norm() < 1e-6) {
      break;
    }
  }
  return center;
}

// RANSAC segmentation of a circle of known radius out of the given points.
bool segmentCircle(
  const std::vector<Eigen::Vector3d> & points, const std::vector<int> & indices,
  const Eigen::Vector2d & sensor, double radius, double tolerance, int min_points,
  std::mt19937 & random, Circle & circle)
{
  if (static_cast<int>(indices.size()) < min_points) {
    return false;
  }

  const auto inliersOf = [&](const Eigen::Vector2d & c) {
      std::vector<int> result;
      for (const int index : indices) {
        if (std::abs((points[index].head<2>() - c).norm() - radius) < tolerance) {
          result.push_back(index);
        }
      }
      return result;
    };

  std::uniform_int_distribution<size_t> pick(0, indices.size() - 1);
  std::vector<int> best;
  Eigen::Vector2d best_center = Eigen::Vector2d::Zero();

  for (int it = 0; it < kRansacIterations; ++it) {
    const Eigen::Vector2d p = points[indices[pick(random)]].head<2>();
    const Eigen::Vector2d q = points[indices[pick(random)]].head<2>();
    const double d = (q - p).norm();
    if (d < 1e-3 || d > 2.0 * radius) {
      continue;
    }
    const Eigen::Vector2d mid = 0.5 * (p + q);
    const double h = std::sqrt(std::max(radius * radius - 0.25 * d * d, 0.0));
    const Eigen::Vector2d normal(-(q - p).y() / d, (q - p).x() / d);
    // The visible surface faces the sensor, so the axis is the farther solution.
    const Eigen::Vector2d c1 = mid + h * normal;
    const Eigen::Vector2d c2 = mid - h * normal;
    const Eigen::Vector2d c = (c1 - sensor).norm() > (c2 - sensor).norm() ? c1 : c2;

    std::vector<int> inliers = inliersOf(c);
    if (inliers.size() > best.size()) {
      best = std::move(inliers);
      best_center = c;
    }
  }

  if (static_cast<int>(best.size()) < min_points) {
    return false;
  }

  circle.center = refineCenter(points, best, best_center, radius);
  circle.inliers = inliersOf(circle.center);
  if (static_cast<int>(circle.inliers.size()) < min_points) {
    return false;
  }
  double sum = 0.0;
  for (const int index : circle.inliers) {
    const double r = (points[index].head<2>() - circle.center).norm() - radius;
    sum += r * r;
  }
  circle.rms = std::sqrt(sum / static_cast<double>(circle.inliers.size()));
  return true;
}

}  // namespace amr_groundtruth
