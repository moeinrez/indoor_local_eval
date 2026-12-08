#include "amr_groundtruth/geometric_detector.hpp"

#include "amr_groundtruth/circle_fit.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <utility>

namespace amr_groundtruth
{
namespace
{

constexpr double kExtentSlack = 0.10;      // allowed XY width beyond the diameter
constexpr double kMinInlierFraction = 0.6;
constexpr double kPositionFloor = 0.01;    // systematic position error, m
constexpr int kMaxCirclesPerCluster = 3;

std::vector<std::vector<int>> clusterXY(
  const std::vector<Eigen::Vector3d> & points, std::vector<int> selected, double tolerance)
{
  std::sort(
    selected.begin(), selected.end(),
    [&points](int l, int r) {return points[l].x() < points[r].x();});

  std::vector<bool> visited(selected.size(), false);
  std::vector<std::vector<int>> clusters;

  for (size_t seed = 0; seed < selected.size(); ++seed) {
    if (visited[seed]) {
      continue;
    }
    visited[seed] = true;
    std::vector<size_t> stack{seed};
    std::vector<int> cluster;
    while (!stack.empty()) {
      const size_t current = stack.back();
      stack.pop_back();
      cluster.push_back(selected[current]);
      const Eigen::Vector2d p = points[selected[current]].head<2>();
      for (const int direction : {-1, 1}) {
        for (long k = static_cast<long>(current) + direction;
          k >= 0 && k < static_cast<long>(selected.size()); k += direction)
        {
          const Eigen::Vector2d q = points[selected[k]].head<2>();
          if (std::abs(q.x() - p.x()) > tolerance) {
            break;
          }
          if (!visited[k] && (q - p).norm() < tolerance) {
            visited[k] = true;
            stack.push_back(static_cast<size_t>(k));
          }
        }
      }
    }
    clusters.push_back(std::move(cluster));
  }
  return clusters;
}

double extentXY(const std::vector<Eigen::Vector3d> & points, const std::vector<int> & indices)
{
  Eigen::Vector2d low = Eigen::Vector2d::Constant(std::numeric_limits<double>::max());
  Eigen::Vector2d high = -low;
  for (const int index : indices) {
    low = low.cwiseMin(points[index].head<2>());
    high = high.cwiseMax(points[index].head<2>());
  }
  return (high - low).maxCoeff();
}

constexpr double kPlaneTolerance = 0.015;   // chassis top plane inlier band, m
constexpr double kMaxPlaneTilt = 0.6;       // rad, the top plate is roughly horizontal
constexpr double kMinProtrusion = 0.04;     // height above the plate that counts, m
constexpr int kMinBlobPoints = 50;
constexpr double kMaxBlobExtent = 1.6;     // robot blob incl. neighbours, m
constexpr double kMaxPlateHeight = 0.6;    // chassis top above the floor, m
constexpr double kMinPlateSize = 0.25;     // chassis top extent, m
constexpr double kMaxPlateSize = 1.4;
constexpr double kPlateMargin = 0.10;      // cylinders must stand on the plate
constexpr double kFloorMargin = 0.05;      // m above the floor plane
constexpr double kMaxObjectHeight = 1.0;   // the robot with its cylinders is lower
constexpr int kPlaneIterations = 300;

// RANSAC plane through the largest roughly horizontal surface of a blob (the
// chassis top). Returns false when there is none.
bool fitTopPlane(
  const std::vector<Eigen::Vector3d> & points, const std::vector<int> & blob,
  std::mt19937 & random, Eigen::Vector3d & normal, Eigen::Vector3d & origin)
{
  std::uniform_int_distribution<size_t> pick(0, blob.size() - 1);
  std::vector<int> best;
  for (int it = 0; it < kPlaneIterations; ++it) {
    const Eigen::Vector3d p0 = points[blob[pick(random)]];
    const Eigen::Vector3d p1 = points[blob[pick(random)]];
    const Eigen::Vector3d p2 = points[blob[pick(random)]];
    Eigen::Vector3d n = (p1 - p0).cross(p2 - p0);
    if (n.norm() < 1e-6) {
      continue;
    }
    n.normalize();
    if (n.z() < 0.0) {
      n = -n;
    }
    if (std::acos(std::min(1.0, n.z())) > kMaxPlaneTilt) {
      continue;
    }
    std::vector<int> inliers;
    for (const int index : blob) {
      if (std::abs((points[index] - p0).dot(n)) < kPlaneTolerance) {
        inliers.push_back(index);
      }
    }
    if (inliers.size() > best.size()) {
      best = std::move(inliers);
    }
  }
  if (best.size() < 20) {
    return false;
  }

  origin = Eigen::Vector3d::Zero();
  for (const int index : best) {
    origin += points[index];
  }
  origin /= static_cast<double>(best.size());
  Eigen::Matrix3d scatter = Eigen::Matrix3d::Zero();
  for (const int index : best) {
    const Eigen::Vector3d d = points[index] - origin;
    scatter += d * d.transpose();
  }
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(scatter);
  normal = solver.eigenvectors().col(0);  // smallest eigenvalue
  if (normal.z() < 0.0) {
    normal = -normal;
  }
  return true;
}

// Removes the floor without any background map: the floor is the largest
// roughly horizontal plane among the lowest points of the scan.
std::vector<int> removeFloor(
  const std::vector<Eigen::Vector3d> & points, const std::vector<int> & all,
  std::mt19937 & random, bool & found, Eigen::Vector3d & floor_normal,
  Eigen::Vector3d & floor_origin)
{
  found = false;
  if (all.size() < 100) {
    return all;
  }
  std::vector<double> z;
  for (const int index : all) {
    z.push_back(points[index].z());
  }
  std::sort(z.begin(), z.end());
  const double low = z[z.size() / 50];
  std::vector<int> candidates;
  for (const int index : all) {
    if (points[index].z() < low + 0.3) {
      candidates.push_back(index);
    }
  }
  Eigen::Vector3d normal, origin;
  if (candidates.size() < 100 || !fitTopPlane(points, candidates, random, normal, origin)) {
    return all;
  }
  found = true;
  floor_normal = normal;
  floor_origin = origin;
  std::vector<int> kept;
  for (const int index : all) {
    const double h = (points[index] - origin).dot(normal);
    if (h > kFloorMargin && h < kMaxObjectHeight) {
      kept.push_back(index);
    }
  }
  return kept;
}

}  // namespace

GeometricDetector::GeometricDetector(const LocalizerParams & params)
: params_(params)
{
}

LocalizationResult GeometricDetector::detect(
  const std::vector<Eigen::Vector3d> & points, const Eigen::Vector3d & sensor_origin) const
{
  LocalizationResult result;
  const Landmark & la = params_.landmark_a;
  const Landmark & lb = params_.landmark_b;
  const double separation = (la.position - lb.position).norm();
  // Either landmark may be the tall one; they are told apart by height only.
  const bool a_is_tall = la.length > lb.length;
  const Landmark & tall = a_is_tall ? la : lb;
  const Landmark & shrt = a_is_tall ? lb : la;
  const double split = 0.5 * (la.length + lb.length);

  std::vector<int> all;
  for (size_t i = 0; i < points.size(); ++i) {
    if (points[i].allFinite()) {
      all.push_back(static_cast<int>(i));
    }
  }

  std::mt19937 random(42);
  bool have_floor = false;
  Eigen::Vector3d floor_normal = Eigen::Vector3d::UnitZ(), floor_origin = Eigen::Vector3d::Zero();
  all = removeFloor(points, all, random, have_floor, floor_normal, floor_origin);
  std::vector<Eigen::Vector3d> aligned(points.size(), Eigen::Vector3d::Zero());

  struct Pair
  {
    Circle a, b;
    Eigen::Vector2d center_a, center_b;  // world XY
    double score;
  };
  bool have = false;
  Pair best{};
  std::string why = "no robot blob found";
  double closest_distance = 0.0;

  // 1. Segment the foreground into blobs. The robot is one of them.
  const double blob_tolerance = std::max(params_.cluster_tolerance, 0.12);
  for (const auto & blob : clusterXY(points, all, blob_tolerance)) {
    if (static_cast<int>(blob.size()) < kMinBlobPoints ||
      extentXY(points, blob) < 0.25 || extentXY(points, blob) > kMaxBlobExtent)
    {
      continue;  // too small, or a table / wall / group of objects
    }

    // 2. Chassis top plane. Everything below is measured relative to it, so the
    //    result does not depend on the sensor mounting or on the floor height.
    Eigen::Vector3d normal, plate;
    if (!fitTopPlane(points, blob, random, normal, plate)) {
      why = "no chassis top plane";
      continue;
    }
    const Eigen::Quaterniond level =
      Eigen::Quaterniond::FromTwoVectors(normal, Eigen::Vector3d::UnitZ());

    std::vector<double> height(blob.size());
    for (size_t k = 0; k < blob.size(); ++k) {
      aligned[blob[k]] = level * (points[blob[k]] - plate);
      height[k] = aligned[blob[k]].z();
    }
    // The chassis top must be low and robot-sized (rejects table tops).
    if (have_floor && (plate - floor_origin).dot(floor_normal) > kMaxPlateHeight) {
      why = "top plane too high for the robot (table?)";
      continue;
    }
    Eigen::Vector2d plate_low = Eigen::Vector2d::Constant(1e9), plate_high = -plate_low;
    int plate_points = 0;
    for (const int index : blob) {
      if (std::abs(aligned[index].z()) < kPlaneTolerance) {
        plate_low = plate_low.cwiseMin(aligned[index].head<2>());
        plate_high = plate_high.cwiseMax(aligned[index].head<2>());
        ++plate_points;
      }
    }
    const double plate_size = plate_points > 0 ? (plate_high - plate_low).maxCoeff() : 0.0;
    if (plate_size < kMinPlateSize || plate_size > kMaxPlateSize) {
      why = "top plane is not robot-sized";
      continue;
    }
    const Eigen::Vector3d sensor_aligned = level * (sensor_origin - plate);
    const Eigen::Vector2d sensor = sensor_aligned.head<2>();

    // 3. Points standing above the plate, grouped into upright objects.
    std::vector<int> standing;
    for (size_t k = 0; k < blob.size(); ++k) {
      if (height[k] > kMinProtrusion && height[k] < tall.length + 0.05) {
        standing.push_back(blob[k]);
      }
    }

    std::vector<Circle> cands_a, cands_b;  // short, tall
    int n_clusters = 0, n_nocircle = 0, n_poor = 0;
    double max_top = 0.0;
    const double tolerance = std::max(0.03, 2.0 * params_.range_noise);

    // Each upright cluster is searched for a circle of either cylinder radius.
    // A circle is a cylinder only if its side points rise from the plate up to
    // that cylinder's known length, which also separates the two cylinders and
    // rejects other objects that happen to be in the same blob.
    for (const auto & cluster : clusterXY(aligned, standing, params_.cluster_tolerance)) {
      if (static_cast<int>(cluster.size()) < params_.min_points) {
        continue;
      }
      ++n_clusters;
      const bool compact = extentXY(aligned, cluster) <= 2.0 * tall.radius + kExtentSlack ||
        extentXY(aligned, cluster) <= 2.0 * shrt.radius + kExtentSlack;

      for (const Landmark * landmark : {&shrt, &tall}) {
        std::vector<int> side;
        for (const int index : cluster) {
          if (aligned[index].z() < landmark->length - 0.015) {
            side.push_back(index);
          }
        }
        for (int n = 0; n < kMaxCirclesPerCluster; ++n) {
          Circle circle;
          if (!segmentCircle(
              aligned, side, sensor, landmark->radius, tolerance, params_.min_points,
              random, circle))
          {
            if (n == 0) {
              ++n_nocircle;
            }
            break;
          }
          std::vector<double> h;
          for (const int index : circle.inliers) {
            h.push_back(aligned[index].z());
          }
          std::sort(h.begin(), h.end());
          const double top = h[static_cast<size_t>(0.95 * static_cast<double>(h.size() - 1))];
          max_top = std::max(max_top, top);
          const double fraction =
            static_cast<double>(circle.inliers.size()) / static_cast<double>(side.size());
          const bool reaches_top = top > landmark->length - 0.07;
          const double bottom = h[static_cast<size_t>(0.05 * static_cast<double>(h.size() - 1))];
          const bool on_plate = bottom < 0.5 * landmark->length &&
            circle.center.x() > plate_low.x() - kPlateMargin &&
            circle.center.x() < plate_high.x() + kPlateMargin &&
            circle.center.y() > plate_low.y() - kPlateMargin &&
            circle.center.y() < plate_high.y() + kPlateMargin;
          const bool good = circle.rms < params_.max_fit_rms && reaches_top && on_plate &&
            (!compact || fraction >= kMinInlierFraction);
          if (good) {
            (landmark == &tall ? cands_b : cands_a).push_back(circle);
          } else {
            ++n_poor;
          }
          std::vector<int> rest;
          for (const int index : side) {
            if (std::find(circle.inliers.begin(), circle.inliers.end(), index) ==
              circle.inliers.end())
            {
              rest.push_back(index);
            }
          }
          side = std::move(rest);
        }
      }
    }
    if (cands_a.empty() || cands_b.empty()) {
      char text[160];
      std::snprintf(
        text, sizeof(text),
        "%s [blob %zu pts, standing %zu, clusters %d, no circle %d, rejected %d, max height %.2f]",
        cands_b.empty() ? "tall cylinder not found" : "short cylinder not found",
        blob.size(), standing.size(), n_clusters, n_nocircle, n_poor, max_top);
      why = text;
      continue;
    }

    // Axis position in the original frame: back-transform the base centre.
    const auto toWorld = [&](const Eigen::Vector2d & c) {
        const Eigen::Vector3d p = level.conjugate() * Eigen::Vector3d(c.x(), c.y(), 0.0) + plate;
        return Eigen::Vector2d(p.x(), p.y());
      };

    // 4. Pair with the known A-B distance.
    for (const Circle & a : cands_a) {
      for (const Circle & b : cands_b) {
        const Eigen::Vector2d wa = toWorld(a.center);
        const Eigen::Vector2d wb = toWorld(b.center);
        const double distance = (wa - wb).norm();
        const double error = std::abs(distance - separation);
        closest_distance = distance;
        if (error > params_.separation_tolerance) {
          why = "A-B distance mismatch";
          continue;
        }
        const double score = std::pow(error / 0.02, 2) + std::pow(a.rms / 0.02, 2) +
          std::pow(b.rms / 0.02, 2) -
          0.01 * static_cast<double>(a.inliers.size() + b.inliers.size());
        if (!have || score < best.score) {
          have = true;
          best = {a, b, wa, wb, score};
        }
      }
    }
  }

  if (!have) {
    char text[200];
    std::snprintf(
      text, sizeof(text), "%s (expected A-B %.3f m, last measured %.3f m)",
      why.c_str(), separation, closest_distance);
    result.reason = text;
    return result;
  }

  // 5. Pose: base_link is the midpoint of the A-B line.
  // best.a is the short cylinder, best.b the tall one: map them to A and B.
  const auto & obs_short = best.a;
  const auto & obs_tall = best.b;
  const Eigen::Vector2d & c_short = best.center_a;
  const Eigen::Vector2d & c_tall = best.center_b;
  const Eigen::Vector2d & center_of_a = a_is_tall ? c_tall : c_short;
  const Eigen::Vector2d & center_of_b = a_is_tall ? c_short : c_tall;
  result.a = {center_of_a, a_is_tall ? obs_tall.inliers : obs_short.inliers,
    a_is_tall ? obs_tall.rms : obs_short.rms};
  result.b = {center_of_b, a_is_tall ? obs_short.inliers : obs_tall.inliers,
    a_is_tall ? obs_short.rms : obs_tall.rms};
  result.pose = poseFromCenters(center_of_a, center_of_b, la.position, lb.position);

  const double n2 = params_.range_noise * params_.range_noise;
  const double var_a = n2 / static_cast<double>(best.a.inliers.size()) +
    kPositionFloor * kPositionFloor;
  const double var_b = n2 / static_cast<double>(best.b.inliers.size()) +
    kPositionFloor * kPositionFloor;
  const double baseline = (best.center_b - best.center_a).norm();
  result.covariance = Eigen::Matrix3d::Zero();
  result.covariance(0, 0) = result.covariance(1, 1) = 0.25 * (var_a + var_b);
  result.covariance(2, 2) = (var_a + var_b) / (baseline * baseline);

  if (std::sqrt(result.covariance(0, 0) + result.covariance(1, 1)) > params_.max_position_std) {
    result.reason = "position poorly constrained";
  } else if (std::sqrt(result.covariance(2, 2)) > params_.max_yaw_std) {
    result.reason = "yaw poorly constrained";
  } else {
    result.valid = true;
  }
  return result;
}

}  // namespace amr_groundtruth
