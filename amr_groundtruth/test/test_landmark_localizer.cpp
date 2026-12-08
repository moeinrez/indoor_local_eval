#include <gtest/gtest.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "amr_groundtruth/landmark_localizer.hpp"

using amr_groundtruth::Landmark;
using amr_groundtruth::LandmarkLocalizer;
using amr_groundtruth::LocalizerParams;
using amr_groundtruth::normalizeAngle;

namespace
{

const Eigen::Vector3d kSensor(-3.0, 0.0, 0.6);

// Range along a ray to a finite vertical cylinder (side surface and top face).
double intersect(
  const Eigen::Vector3d & u, const Eigen::Vector2d & center, double radius,
  double bottom, double top)
{
  double best = INFINITY;
  const Eigen::Vector2d d = u.head<2>();
  const Eigen::Vector2d w = kSensor.head<2>() - center;
  const double a = d.squaredNorm();
  const double b = d.dot(w);
  const double disc = b * b - a * (w.squaredNorm() - radius * radius);
  if (disc >= 0.0) {
    const double t = (-b - std::sqrt(disc)) / a;
    const double z = kSensor.z() + t * u.z();
    if (t > 0.0 && z >= bottom && z <= top) {
      best = t;
    }
  }
  if (u.z() < 0.0) {
    const double t = (top - kSensor.z()) / u.z();
    if (t > 0.0 && (w + t * d).norm() <= radius) {
      best = std::min(best, t);
    }
  }
  return best;
}

// Foreground scan of both landmarks with the angular grid of the simulated LiDAR.
std::vector<Eigen::Vector3d> scan(
  const LocalizerParams & p, const Eigen::Vector3d & pose, double noise, std::mt19937 & rng)
{
  std::normal_distribution<double> gaussian(0.0, 1.0);
  std::vector<Eigen::Vector3d> points;
  const double bottom = p.base_height + p.mount_height;

  for (int row = 0; row < 60; ++row) {
    const double elevation = -0.673696 + row * 1.347392 / 59.0;
    for (int column = 0; column < 400; ++column) {
      const double azimuth = -0.614355 + column * 1.22871 / 399.0;
      const Eigen::Vector3d u(
        std::cos(elevation) * std::cos(azimuth),
        std::cos(elevation) * std::sin(azimuth),
        std::sin(elevation));
      double range = INFINITY;
      for (const Landmark * l : {&p.landmark_a, &p.landmark_b}) {
        const Eigen::Vector2d center =
          pose.head<2>() + Eigen::Rotation2Dd(pose.z()) * l->position;
        range = std::min(range, intersect(u, center, l->radius, bottom, bottom + l->length));
      }
      if (std::isfinite(range)) {
        points.push_back(kSensor + (range + noise * gaussian(rng)) * u);
      }
    }
  }
  return points;
}

}  // namespace

TEST(PoseFromCenters, RecoversRigidTransform)
{
  const Eigen::Vector2d a(0.3, -0.2);
  const Eigen::Vector2d b(-0.3, 0.2);
  const Eigen::Vector3d truth(1.2, -0.7, 2.9);
  const Eigen::Rotation2Dd rotation(truth.z());
  const auto pose = amr_groundtruth::poseFromCenters(
    truth.head<2>() + rotation * a, truth.head<2>() + rotation * b, a, b);
  EXPECT_LT((pose - truth).norm(), 1e-9);
}

TEST(LandmarkLocalizer, AccurateOnNoisyScans)
{
  const LocalizerParams params;
  const LandmarkLocalizer localizer(params);
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> unit(0.0, 1.0);

  const int trials = 100;
  int solved = 0;
  std::vector<double> position, heading;
  for (int i = 0; i < trials; ++i) {
    const double distance = 2.0 + 3.0 * unit(rng);
    const double bearing = -0.4 + 0.8 * unit(rng);
    const Eigen::Vector3d truth(
      kSensor.x() + distance * std::cos(bearing),
      distance * std::sin(bearing),
      -M_PI + 2.0 * M_PI * unit(rng));
    const auto result = localizer.localize(scan(params, truth, 0.02, rng), kSensor);
    if (!result.valid) {
      continue;
    }
    ++solved;
    position.push_back((result.pose.head<2>() - truth.head<2>()).norm());
    heading.push_back(std::abs(normalizeAngle(result.pose.z() - truth.z())));
  }

  ASSERT_GE(solved, 95);
  std::sort(position.begin(), position.end());
  std::sort(heading.begin(), heading.end());
  EXPECT_LT(position[position.size() / 2], 0.006);
  EXPECT_LT(position[position.size() * 95 / 100], 0.020);
  EXPECT_LT(heading[heading.size() / 2], 0.0087);       // 0.5 deg
  EXPECT_LT(heading[heading.size() * 95 / 100], 0.030);  // 1.7 deg
}

TEST(LandmarkLocalizer, HandlesOneLandmarkInFrontOfTheOther)
{
  const LocalizerParams params;
  const LandmarkLocalizer localizer(params);
  std::mt19937 rng(11);
  const Eigen::Vector2d baseline = params.landmark_b.position - params.landmark_a.position;
  const double body_angle = std::atan2(baseline.y(), baseline.x());

  for (const double flip : {0.0, M_PI}) {
    const Eigen::Vector3d truth(0.0, 0.0, normalizeAngle(flip - body_angle));
    const auto result = localizer.localize(scan(params, truth, 0.02, rng), kSensor);
    // Rejecting is acceptable here, reporting a wrong pose as certain is not.
    if (result.valid) {
      EXPECT_LT((result.pose.head<2>() - truth.head<2>()).norm(), 0.04);
      EXPECT_LT(std::abs(normalizeAngle(result.pose.z() - truth.z())), 0.07);
    }
  }
}

TEST(LandmarkLocalizer, RejectsASingleCylinder)
{
  LocalizerParams params;
  const LandmarkLocalizer localizer(params);
  std::mt19937 rng(3);
  auto only_a = params;
  only_a.landmark_b.position = {-40.0, 40.0};  // far outside the field of view
  const auto points = scan(only_a, {0.0, 0.0, 0.3}, 0.02, rng);
  EXPECT_FALSE(localizer.localize(points, kSensor).valid);
}

TEST(LandmarkLocalizer, RejectsEmptyInput)
{
  const LandmarkLocalizer localizer{LocalizerParams{}};
  EXPECT_FALSE(localizer.localize({}, kSensor).valid);
}
