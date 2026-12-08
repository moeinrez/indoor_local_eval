#include "amr_groundtruth/landmark_localizer.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <utility>

namespace amr_groundtruth
{
namespace
{

constexpr double kHuber = 1.5;            // in units of sigma
constexpr double kCapMargin = 0.006;      // ignore returns from the top face, m
constexpr double kTopTolerance = 0.015;   // m
constexpr double kMaxExtentA = 0.34;      // XY bounding box incl. noise, m
constexpr double kMaxExtentB = 0.27;      // m
constexpr double kMaxMergedExtent = 0.30;  // two halves of an occluded cylinder
constexpr double kPointCountReward = 0.15;

struct Ray
{
  Eigen::Vector3d direction;  // unit vector from the sensor
  double range;               // measured
};

// All rays assigned to one landmark.
struct RaySet
{
  const Landmark * landmark;
  std::vector<Ray> rays;
};

struct Solution
{
  Eigen::VectorXd x;
  double cost = std::numeric_limits<double>::infinity();
  Eigen::MatrixXd hessian;
  double chi_square = 0.0;
  int residuals = 0;
};

using ResidualFunction =
  std::function<void (const Eigen::VectorXd &, Eigen::VectorXd &)>;

double huberCost(const Eigen::VectorXd & r)
{
  double cost = 0.0;
  for (Eigen::Index i = 0; i < r.size(); ++i) {
    const double a = std::abs(r[i]);
    cost += a <= kHuber ? 0.5 * a * a : kHuber * (a - 0.5 * kHuber);
  }
  return cost;
}

// Levenberg-Marquardt with a Huber loss and a numerical Jacobian.
Solution minimize(const ResidualFunction & function, const Eigen::VectorXd & start)
{
  const Eigen::Index n = start.size();
  Solution solution;
  solution.x = start;

  Eigen::VectorXd r;
  function(solution.x, r);
  solution.cost = huberCost(r);
  double lambda = 1e-3;

  for (int iteration = 0; iteration < 40; ++iteration) {
    Eigen::MatrixXd jacobian(r.size(), n);
    for (Eigen::Index k = 0; k < n; ++k) {
      const double h = 1e-6;
      Eigen::VectorXd forward = solution.x;
      Eigen::VectorXd backward = solution.x;
      forward[k] += h;
      backward[k] -= h;
      Eigen::VectorXd rf, rb;
      function(forward, rf);
      function(backward, rb);
      jacobian.col(k) = (rf - rb) / (2.0 * h);
    }

    Eigen::VectorXd weight(r.size());
    for (Eigen::Index i = 0; i < r.size(); ++i) {
      weight[i] = std::abs(r[i]) <= kHuber ? 1.0 : kHuber / std::abs(r[i]);
    }

    const Eigen::MatrixXd hessian = jacobian.transpose() * weight.asDiagonal() * jacobian;
    const Eigen::VectorXd gradient = jacobian.transpose() * weight.cwiseProduct(r);
    solution.hessian = hessian;

    bool improved = false;
    double step_norm = 0.0;
    while (lambda < 1e8) {
      Eigen::MatrixXd damped = hessian;
      damped.diagonal() += lambda * (hessian.diagonal().array() + 1.0).matrix();
      const Eigen::VectorXd step = damped.ldlt().solve(-gradient);
      Eigen::VectorXd candidate_r;
      function(solution.x + step, candidate_r);
      const double candidate_cost = huberCost(candidate_r);
      if (candidate_cost < solution.cost) {
        solution.x += step;
        solution.cost = candidate_cost;
        r = candidate_r;
        step_norm = step.norm();
        lambda = std::max(lambda * 0.3, 1e-6);
        improved = true;
        break;
      }
      lambda *= 8.0;
    }
    if (!improved || step_norm < 1e-7) {
      break;
    }
  }

  solution.chi_square = 0.0;
  for (Eigen::Index i = 0; i < r.size(); ++i) {
    solution.chi_square += std::min(r[i] * r[i], 25.0);
  }
  solution.residuals = static_cast<int>(r.size());
  return solution;
}

// Residuals of one ray against a vertical cylinder with its axis at center:
// [0] measured minus predicted range, [1] how far the ray passes outside it.
std::pair<double, double> rayResiduals(
  const Ray & ray, const Eigen::Vector2d & origin, const Eigen::Vector2d & center,
  double radius, const LocalizerParams & params)
{
  const Eigen::Vector2d u = ray.direction.head<2>();
  const Eigen::Vector2d w = origin - center;
  const double a = u.squaredNorm();
  const double b = u.dot(w);
  const double c = w.squaredNorm() - radius * radius;
  const double discriminant = std::max(b * b - a * c, 0.0);
  const double predicted = (-b - std::sqrt(discriminant)) / a;
  const double perpendicular = std::abs(u.x() * w.y() - u.y() * w.x()) / std::sqrt(a);

  return {
    (ray.range - predicted) / params.range_noise,
    std::max(perpendicular - radius, 0.0) / params.lateral_sigma};
}

// The ray directions are essentially noise free, so when the whole outline of a
// cylinder is visible, the middle of its azimuth span gives the bearing of the
// axis far more precisely than the noisy ranges do.
double silhouetteResidual(
  const RaySet & set, const Eigen::Vector2d & origin, const Eigen::Vector2d & center,
  const LocalizerParams & params)
{
  const double step = params.azimuth_resolution;
  if (step <= 0.0 || set.rays.empty()) {
    return 0.0;
  }

  const double reference = std::atan2(
    set.rays.front().direction.y(), set.rays.front().direction.x());
  double low = 0.0;
  double high = 0.0;
  for (const Ray & ray : set.rays) {
    const double offset = normalizeAngle(
      std::atan2(ray.direction.y(), ray.direction.x()) - reference);
    low = std::min(low, offset);
    high = std::max(high, offset);
  }

  const Eigen::Vector2d v = center - origin;
  const double distance = v.norm();
  const double expected_width =
    2.0 * std::asin(std::min(0.99, set.landmark->radius / distance));

  // Partly occluded or contaminated outline: the midpoint would be biased.
  if (std::abs(high - low + step - expected_width) > 2.0 * step) {
    return 0.0;
  }

  const double middle = reference + 0.5 * (low + high);
  const double sigma = std::max(step * distance / std::sqrt(12.0), 0.0015);
  return normalizeAngle(std::atan2(v.y(), v.x()) - middle) * distance / sigma;
}

void appendResiduals(
  const RaySet & set, const Eigen::Vector2d & origin, const Eigen::Vector2d & center,
  const LocalizerParams & params, Eigen::VectorXd & r, Eigen::Index & row)
{
  for (const Ray & ray : set.rays) {
    const auto residual = rayResiduals(ray, origin, center, set.landmark->radius, params);
    r[row++] = residual.first;
    r[row++] = residual.second;
  }
  r[row++] = silhouetteResidual(set, origin, center, params);
}

double fitRms(
  const RaySet & set, const Eigen::Vector2d & origin, const Eigen::Vector2d & center,
  const LocalizerParams & params)
{
  double sum = 0.0;
  for (const Ray & ray : set.rays) {
    const auto residual = rayResiduals(ray, origin, center, set.landmark->radius, params);
    sum += std::min(residual.first * residual.first, 25.0) +
      std::min(residual.second * residual.second, 25.0);
  }
  return std::sqrt(sum / static_cast<double>(set.rays.size())) * params.range_noise;
}

double topHeight(const Landmark & landmark, const LocalizerParams & params)
{
  return params.base_height + params.mount_height + landmark.length;
}

// Converts the points that can lie on the side surface of a landmark into rays.
RaySet makeRaySet(
  const std::vector<Eigen::Vector3d> & points, const std::vector<int> & indices,
  const Eigen::Vector3d & sensor, const Landmark & landmark, const LocalizerParams & params)
{
  RaySet set{&landmark, {}};
  const double limit = topHeight(landmark, params) - kCapMargin;
  for (const int index : indices) {
    if (points[index].z() >= limit) {
      continue;
    }
    const Eigen::Vector3d v = points[index] - sensor;
    const double range = v.norm();
    if (range > 1e-3 && v.head<2>().norm() > 1e-3) {
      set.rays.push_back({v / range, range});
    }
  }
  return set;
}

std::vector<std::vector<int>> clusterXY(
  const std::vector<Eigen::Vector3d> & points, const std::vector<int> & selected,
  double tolerance)
{
  std::vector<int> order = selected;
  std::sort(
    order.begin(), order.end(),
    [&points](int l, int r) {return points[l].x() < points[r].x();});

  std::vector<bool> visited(order.size(), false);
  std::vector<std::vector<int>> clusters;

  for (size_t seed = 0; seed < order.size(); ++seed) {
    if (visited[seed]) {
      continue;
    }
    visited[seed] = true;
    std::vector<size_t> stack{seed};
    std::vector<int> cluster;

    while (!stack.empty()) {
      const size_t current = stack.back();
      stack.pop_back();
      cluster.push_back(order[current]);
      const Eigen::Vector2d p = points[order[current]].head<2>();

      // Points are sorted by x, so only a narrow window has to be searched.
      for (const int direction : {-1, 1}) {
        for (long k = static_cast<long>(current) + direction;
          k >= 0 && k < static_cast<long>(order.size()); k += direction)
        {
          const Eigen::Vector2d q = points[order[k]].head<2>();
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

double maxHeight(const std::vector<Eigen::Vector3d> & points, const std::vector<int> & indices)
{
  double height = -std::numeric_limits<double>::max();
  for (const int index : indices) {
    height = std::max(height, points[index].z());
  }
  return height;
}

bool fitSingle(
  const std::vector<Eigen::Vector3d> & points, const std::vector<int> & indices,
  const Eigen::Vector3d & sensor, const Landmark & landmark, const LocalizerParams & params,
  LandmarkObservation & observation)
{
  const RaySet set = makeRaySet(points, indices, sensor, landmark, params);
  if (static_cast<int>(set.rays.size()) < params.min_points) {
    return false;
  }

  const Eigen::Vector2d origin = sensor.head<2>();
  Eigen::Vector2d mean = Eigen::Vector2d::Zero();
  for (const int index : indices) {
    mean += points[index].head<2>();
  }
  mean /= static_cast<double>(indices.size());
  // The visible surface lies in front of the axis.
  const Eigen::Vector2d start = mean + (mean - origin).normalized() * 0.75 * landmark.radius;

  const ResidualFunction function =
    [&](const Eigen::VectorXd & x, Eigen::VectorXd & r) {
      r.resize(static_cast<Eigen::Index>(2 * set.rays.size() + 1));
      Eigen::Index row = 0;
      appendResiduals(set, origin, x.head<2>(), params, r, row);
    };

  const Solution solution = minimize(function, start);
  observation.center = solution.x.head<2>();
  observation.indices = indices;
  observation.rms = fitRms(set, origin, observation.center, params);
  return observation.rms < params.max_fit_rms;
}

Eigen::Vector2d landmarkInWorld(const Eigen::Vector3d & pose, const Landmark & landmark)
{
  return pose.head<2>() + Eigen::Rotation2Dd(pose.z()) * landmark.position;
}

std::vector<int> pointsNear(
  const std::vector<Eigen::Vector3d> & points, const std::vector<int> & selected,
  const Eigen::Vector2d & center, double radius, double max_z)
{
  std::vector<int> result;
  for (const int index : selected) {
    if (points[index].z() < max_z && (points[index].head<2>() - center).norm() < radius) {
      result.push_back(index);
    }
  }
  return result;
}

}  // namespace

double normalizeAngle(double angle)
{
  return std::remainder(angle, 2.0 * M_PI);
}

Eigen::Vector3d poseFromCenters(
  const Eigen::Vector2d & world_a, const Eigen::Vector2d & world_b,
  const Eigen::Vector2d & body_a, const Eigen::Vector2d & body_b)
{
  const Eigen::Vector2d world = world_b - world_a;
  const Eigen::Vector2d body = body_b - body_a;
  const double yaw = normalizeAngle(
    std::atan2(world.y(), world.x()) - std::atan2(body.y(), body.x()));
  const Eigen::Vector2d translation =
    0.5 * (world_a + world_b) - Eigen::Rotation2Dd(yaw) * (0.5 * (body_a + body_b));
  return {translation.x(), translation.y(), yaw};
}

LandmarkLocalizer::LandmarkLocalizer(const LocalizerParams & params)
: params_(params)
{
}

LocalizationResult LandmarkLocalizer::localize(
  const std::vector<Eigen::Vector3d> & points,
  const Eigen::Vector3d & sensor_origin) const
{
  LocalizationResult result;
  const Landmark & la = params_.landmark_a;
  const Landmark & lb = params_.landmark_b;
  const Eigen::Vector2d origin = sensor_origin.head<2>();
  const double separation = (la.position - lb.position).norm();

  // 1. Keep only the height band occupied by the cylinders. This removes the
  //    chassis, which sits directly below them.
  const double floor_z = params_.base_height + params_.mount_height + params_.floor_margin;
  const double ceiling_z = std::max(topHeight(la, params_), topHeight(lb, params_)) + 0.03;
  std::vector<int> band;
  for (size_t i = 0; i < points.size(); ++i) {
    if (points[i].allFinite() && points[i].z() > floor_z && points[i].z() < ceiling_z) {
      band.push_back(static_cast<int>(i));
    }
  }
  if (static_cast<int>(band.size()) < 2 * params_.min_points) {
    result.reason = "too few points in the landmark height band";
    return result;
  }

  // 2. Cluster in XY. A cylinder partly hidden behind the other one appears as
  //    two slivers, so unions of nearby clusters are candidates as well.
  const auto clusters = clusterXY(points, band, params_.cluster_tolerance);
  std::vector<std::vector<int>> candidates;
  std::vector<std::vector<size_t>> members;
  for (size_t i = 0; i < clusters.size(); ++i) {
    if (extentXY(points, clusters[i]) > kMaxExtentA) {
      continue;
    }
    if (static_cast<int>(clusters[i].size()) >= params_.min_points) {
      candidates.push_back(clusters[i]);
      members.push_back({i});
    }
    for (size_t j = i + 1; j < clusters.size(); ++j) {
      std::vector<int> merged = clusters[i];
      merged.insert(merged.end(), clusters[j].begin(), clusters[j].end());
      if (static_cast<int>(merged.size()) >= params_.min_points &&
        extentXY(points, merged) < kMaxMergedExtent)
      {
        candidates.push_back(std::move(merged));
        members.push_back({i, j});
      }
    }
  }

  // 3. Test every candidate against both known cylinders.
  const double top_a = topHeight(la, params_);
  std::vector<std::pair<size_t, LandmarkObservation>> as_a, as_b;
  for (size_t i = 0; i < candidates.size(); ++i) {
    const double height = maxHeight(points, candidates[i]);
    const double extent = extentXY(points, candidates[i]);
    LandmarkObservation observation;
    if (height < top_a + kTopTolerance &&
      fitSingle(points, candidates[i], sensor_origin, la, params_, observation))
    {
      as_a.emplace_back(i, observation);
    }
    // B is the taller cylinder and must show returns above the top of A.
    if (extent < kMaxExtentB && height > top_a + 0.005 &&
      fitSingle(points, candidates[i], sensor_origin, lb, params_, observation))
    {
      as_b.emplace_back(i, observation);
    }
  }

  // 4. Pick the pair that best matches the known distance between the landmarks.
  const std::pair<size_t, LandmarkObservation> * best_a = nullptr;
  const std::pair<size_t, LandmarkObservation> * best_b = nullptr;
  double best_score = std::numeric_limits<double>::infinity();
  for (const auto & a : as_a) {
    for (const auto & b : as_b) {
      bool overlap = false;
      for (const size_t m : members[a.first]) {
        overlap = overlap ||
          std::find(members[b.first].begin(), members[b.first].end(), m) !=
          members[b.first].end();
      }
      const double error = std::abs((a.second.center - b.second.center).norm() - separation);
      if (overlap || error > params_.separation_tolerance) {
        continue;
      }
      const double score =
        std::pow(error / 0.02, 2) + std::pow(a.second.rms / 0.02, 2) +
        std::pow(b.second.rms / 0.02, 2) - kPointCountReward *
        static_cast<double>(a.second.indices.size() + b.second.indices.size());
      if (score < best_score) {
        best_score = score;
        best_a = &a;
        best_b = &b;
      }
    }
  }
  if (best_a == nullptr) {
    result.reason = as_a.empty() ? "landmark A not found" :
      as_b.empty() ? "landmark B not found" : "no pair with the expected separation";
    return result;
  }

  // 5. Joint rigid fit of (x, y, yaw) to the rays of both cylinders.
  const Eigen::Vector3d initial = poseFromCenters(
    best_a->second.center, best_b->second.center, la.position, lb.position);

  std::vector<int> indices_a;
  std::vector<int> indices_b;
  RaySet set_a{&la, {}};
  RaySet set_b{&lb, {}};
  const auto assign = [&](const Eigen::Vector3d & pose, double margin_a, double margin_b) {
      indices_a = pointsNear(
        points, band, landmarkInWorld(pose, la), la.radius + margin_a, top_a + 0.03);
      indices_b = pointsNear(
        points, band, landmarkInWorld(pose, lb), lb.radius + margin_b, ceiling_z);
      set_a = makeRaySet(points, indices_a, sensor_origin, la, params_);
      set_b = makeRaySet(points, indices_b, sensor_origin, lb, params_);
    };

  const ResidualFunction joint =
    [&](const Eigen::VectorXd & x, Eigen::VectorXd & r) {
      r.resize(static_cast<Eigen::Index>(2 * (set_a.rays.size() + set_b.rays.size()) + 2));
      Eigen::Index row = 0;
      const Eigen::Vector3d pose = x.head<3>();
      appendResiduals(set_a, origin, landmarkInWorld(pose, la), params_, r, row);
      appendResiduals(set_b, origin, landmarkInWorld(pose, lb), params_, r, row);
    };

  // A weakly observed cylinder can create several local minima, so the fit is
  // started from several headings, pivoting about the better observed cylinder.
  assign(initial, 0.10, 0.07);
  const Landmark & pivot = set_a.rays.size() > set_b.rays.size() ? la : lb;
  const Eigen::Vector2d pivot_world = landmarkInWorld(initial, pivot);

  std::vector<Solution> solutions;
  for (const double offset : {0.0, -0.14, 0.14, -0.28, 0.28}) {
    const double yaw = initial.z() + offset;
    const Eigen::Vector2d translation = pivot_world - Eigen::Rotation2Dd(yaw) * pivot.position;
    solutions.push_back(minimize(joint, Eigen::Vector3d(translation.x(), translation.y(), yaw)));
  }
  const Solution first = *std::min_element(
    solutions.begin(), solutions.end(),
    [](const Solution & l, const Solution & r) {return l.cost < r.cost;});

  Eigen::Matrix3d spread = Eigen::Matrix3d::Zero();
  for (const Solution & other : solutions) {
    const double yaw_gap = normalizeAngle(other.x[2] - first.x[2]);
    if (std::abs(yaw_gap) > 0.05 && other.cost - first.cost < 4.5) {
      result.ambiguous = true;
      spread(0, 0) = std::max(spread(0, 0), std::pow(other.x[0] - first.x[0], 2));
      spread(1, 1) = std::max(spread(1, 1), std::pow(other.x[1] - first.x[1], 2));
      spread(2, 2) = std::max(spread(2, 2), yaw_gap * yaw_gap);
    }
  }

  assign(first.x.head<3>(), 0.05, 0.05);
  if (static_cast<int>(set_a.rays.size()) < params_.min_points ||
    static_cast<int>(set_b.rays.size()) < params_.min_points)
  {
    result.reason = "too few rays support the joint fit";
    return result;
  }
  const Solution refined = minimize(joint, first.x);

  result.pose = refined.x.head<3>();
  result.pose.z() = normalizeAngle(result.pose.z());
  result.a = {landmarkInWorld(result.pose, la), indices_a, 0.0};
  result.b = {landmarkInWorld(result.pose, lb), indices_b, 0.0};
  result.a.rms = fitRms(set_a, origin, result.a.center, params_);
  result.b.rms = fitRms(set_b, origin, result.b.center, params_);

  const Eigen::Matrix3d information =
    refined.hessian.topLeftCorner<3, 3>() + 1e-9 * Eigen::Matrix3d::Identity();
  const double scale = std::max(
    1.0, refined.chi_square / std::max(1, refined.residuals / 2 - 3));
  result.covariance = information.inverse() * scale + spread;

  // The columns of the scan grid quantize the lateral position of each outline.
  // That error is shared by all rows, so it does not average out in the fit.
  const Eigen::Vector2d baseline = (result.b.center - result.a.center).normalized();
  const Eigen::Vector2d across(-baseline.y(), baseline.x());
  for (const LandmarkObservation * observation : {&result.a, &result.b}) {
    const Eigen::Vector2d ray = observation->center - origin;
    const double sigma = params_.azimuth_resolution * ray.norm() / std::sqrt(12.0);
    const Eigen::Vector2d lateral = Eigen::Vector2d(-ray.y(), ray.x()).normalized();
    result.covariance.topLeftCorner<2, 2>() +=
      0.25 * sigma * sigma * lateral * lateral.transpose();
    result.covariance(2, 2) += std::pow(sigma * lateral.dot(across) / separation, 2);
  }

  if (result.a.rms > params_.max_fit_rms || result.b.rms > params_.max_fit_rms) {
    result.reason = "joint fit residual too large";
  } else if (std::sqrt(result.covariance(0, 0) + result.covariance(1, 1)) >
    params_.max_position_std)
  {
    result.reason = "position poorly constrained";
  } else if (std::sqrt(result.covariance(2, 2)) > params_.max_yaw_std) {
    result.reason = "yaw poorly constrained";
  } else {
    result.valid = true;
  }
  return result;
}

}  // namespace amr_groundtruth
