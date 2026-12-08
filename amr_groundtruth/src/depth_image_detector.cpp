#include "amr_groundtruth/depth_image_detector.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <queue>
#include <random>
#include <string>

#include "amr_groundtruth/circle_fit.hpp"

namespace amr_groundtruth
{
namespace
{

constexpr double kMinRange = 0.3;
constexpr double kMinVisibleWidth = 0.35;  // share of the diameter that must be visible
constexpr double kPositionFloor = 0.01;
constexpr size_t kMaxPixels = 2000000;
constexpr float kFar = std::numeric_limits<float>::infinity();

struct Image
{
  int width = 0;
  int height = 0;
  std::vector<float> depth;     // range, 0 = empty
  float at(int x, int y) const {return depth[static_cast<size_t>(y) * width + x];}
};

using Mask = std::vector<unsigned char>;

// Separable rectangular dilation / erosion.
Mask morph(const Mask & in, int w, int h, int kw, int kh, bool dilate)
{
  const unsigned char hit = dilate ? 1 : 0;
  const auto pass = [&](const Mask & src, bool horizontal, int k) {
      Mask out(src.size(), dilate ? 0 : 1);
      const int r = k / 2;
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          bool found = false;
          for (int d = -r; d <= r && !found; ++d) {
            const int xx = horizontal ? x + d : x;
            const int yy = horizontal ? y : y + d;
            unsigned char v = dilate ? 0 : 1;  // outside: background
            if (xx >= 0 && xx < w && yy >= 0 && yy < h) {
              v = src[static_cast<size_t>(yy) * w + xx];
            }
            found = (v == hit);
          }
          out[static_cast<size_t>(y) * w + x] = found ? hit : (dilate ? 0 : 1);
        }
      }
      return out;
    };
  Mask result = in;
  if (kw > 1) {
    result = pass(result, true, kw);
  }
  if (kh > 1) {
    result = pass(result, false, kh);
  }
  return result;
}

struct Candidate
{
  bool tall;
  Eigen::Vector2d center;  // coarse world XY of the axis
  double base_z;           // world height of the bottom of the contour
  double height;           // measured length
};

}  // namespace

DepthImageDetector::DepthImageDetector(const LocalizerParams & params, const ImageParams & image)
: params_(params), image_(image)
{
}

LocalizationResult DepthImageDetector::detect(
  const std::vector<Eigen::Vector3d> & points, const Eigen::Vector3d & sensor_origin) const
{
  LocalizationResult result;
  const Landmark & la = params_.landmark_a;
  const Landmark & lb = params_.landmark_b;
  const bool a_is_tall = la.length > lb.length;
  const Landmark & tall = a_is_tall ? la : lb;
  const Landmark & shrt = a_is_tall ? lb : la;
  const double separation = (la.position - lb.position).norm();
  const double res = image_.resolution_deg * M_PI / 180.0;

  // 1. Spherical projection of the levelled points.
  struct Ray
  {
    double az, el, rho, range;
  };
  std::vector<Ray> rays(points.size());
  std::vector<char> usable(points.size(), 0);
  double sx = 0.0, sy = 0.0;
  size_t count = 0;
  for (size_t i = 0; i < points.size(); ++i) {
    const Eigen::Vector3d v = points[i] - sensor_origin;
    const double range = v.norm();
    const double rho = v.head<2>().norm();
    if (!points[i].allFinite() || range < kMinRange || rho < 1e-3) {
      continue;
    }
    rays[i] = {std::atan2(v.y(), v.x()), std::asin(v.z() / range), rho, range};
    usable[i] = 1;
    sx += std::cos(rays[i].az);
    sy += std::sin(rays[i].az);
    ++count;
  }
  if (count < 30) {
    result.reason = "too few points";
    return result;
  }
  const double az0 = std::atan2(sy, sx);
  double az_min = 1e9, az_max = -1e9, el_min = 1e9, el_max = -1e9;
  for (size_t i = 0; i < points.size(); ++i) {
    if (!usable[i]) {
      continue;
    }
    rays[i].az = std::remainder(rays[i].az - az0, 2.0 * M_PI);
    az_min = std::min(az_min, rays[i].az);
    az_max = std::max(az_max, rays[i].az);
    el_min = std::min(el_min, rays[i].el);
    el_max = std::max(el_max, rays[i].el);
  }
  Image image;
  image.width = static_cast<int>((az_max - az_min) / res) + 1;
  image.height = static_cast<int>((el_max - el_min) / res) + 1;
  if (static_cast<size_t>(image.width) * image.height > kMaxPixels) {
    result.reason = "depth image too large (raise resolution_deg)";
    return result;
  }
  image.depth.assign(static_cast<size_t>(image.width) * image.height, 0.0f);
  for (size_t i = 0; i < points.size(); ++i) {
    if (!usable[i]) {
      continue;
    }
    const int x = static_cast<int>((rays[i].az - az_min) / res);
    const int y = static_cast<int>((rays[i].el - el_min) / res);
    float & cell = image.depth[static_cast<size_t>(y) * image.width + x];
    const float range = static_cast<float>(rays[i].range);
    if (cell == 0.0f || range < cell) {
      cell = range;
    }
  }
  const int W = image.width;
  const int H = image.height;
  const auto elevation = [&](double row) {return el_min + row * res;};

  // 2. Fill small holes. A pixel is only filled when it lies between two valid
  //    pixels of similar depth (left/right or up/down), so objects do not grow.
  for (int pass = 0; pass < 2; ++pass) {
    std::vector<float> filled = image.depth;
    for (int y = 1; y < H - 1; ++y) {
      for (int x = 1; x < W - 1; ++x) {
        if (image.at(x, y) != 0.0f) {
          continue;
        }
        const float l = image.at(x - 1, y), r = image.at(x + 1, y);
        const float u = image.at(x, y - 1), d = image.at(x, y + 1);
        float value = 0.0f;
        if (l > 0.0f && r > 0.0f && std::abs(l - r) < 0.10f) {
          value = std::min(l, r);
        } else if (u > 0.0f && d > 0.0f && std::abs(u - d) < 0.10f) {
          value = std::min(u, d);
        }
        if (value > 0.0f) {
          filled[static_cast<size_t>(y) * W + x] = value;
        }
      }
    }
    image.depth.swap(filled);
  }

  // 3. Pixels clearly closer than both flanks (a vertical stripe).
  const double r_max = std::max(tall.radius, shrt.radius);
  Mask stripe(static_cast<size_t>(W) * H, 0);
  for (int y = 0; y < H; ++y) {
    const double cos_el = std::cos(elevation(y + 0.5));
    for (int x = 0; x < W; ++x) {
      const float d = image.at(x, y);
      if (d <= 0.0f) {
        continue;
      }
      const double rho = d * cos_el;
      const int flank = static_cast<int>(std::ceil(
          std::asin(std::min(0.99, r_max / rho)) / res)) + 2;
      const auto side = [&](int center) {
          float nearest = kFar;
          for (int k = 0; k < 3; ++k) {
            const int xx = center + (center < x ? -k : k);
            if (xx >= 0 && xx < W) {
              const float v = image.at(xx, y);
              if (v > 0.0f) {
                nearest = std::min(nearest, v);
              }
            }
          }
          return nearest;
        };
      const float left = side(x - flank);
      const float right = side(x + flank);
      if (d < std::min(left, right) - static_cast<float>(image_.depth_margin)) {
        stripe[static_cast<size_t>(y) * W + x] = 1;
      }
    }
  }

  // 4. Morphology: close gaps along the stripe, then drop short fragments.
  Mask closed = morph(morph(stripe, W, H, 3, image_.close_height_px, true), W, H, 3,
      image_.close_height_px, false);
  Mask opened = morph(morph(closed, W, H, 1, image_.open_height_px, false), W, H, 1,
      image_.open_height_px, true);

  // 5. Contours (connected components) with the expected size at their depth.
  std::vector<Candidate> cands;
  int n_components = 0, n_size_rejected = 0;
  std::vector<char> seen(opened.size(), 0);
  for (int sy0 = 0; sy0 < H; ++sy0) {
    for (int sx0 = 0; sx0 < W; ++sx0) {
      const size_t start = static_cast<size_t>(sy0) * W + sx0;
      if (!opened[start] || seen[start]) {
        continue;
      }
      std::vector<int> pixels;
      std::queue<int> queue;
      queue.push(static_cast<int>(start));
      seen[start] = 1;
      int x0 = W, x1 = 0, y0 = H, y1 = 0;
      while (!queue.empty()) {
        const int p = queue.front();
        queue.pop();
        pixels.push_back(p);
        const int px = p % W, py = p / W;
        x0 = std::min(x0, px);
        x1 = std::max(x1, px);
        y0 = std::min(y0, py);
        y1 = std::max(y1, py);
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            const int xx = px + dx, yy = py + dy;
            if (xx < 0 || xx >= W || yy < 0 || yy >= H) {
              continue;
            }
            const size_t q = static_cast<size_t>(yy) * W + xx;
            // Only pixels at a similar depth belong to the same object, so a
            // cylinder next to (or behind) another one stays separate.
            const float d0 = image.depth[p], d1 = image.depth[q];
            const bool similar = d0 <= 0.0f || d1 <= 0.0f ||
              std::abs(d0 - d1) < image_.depth_margin;
            if (opened[q] && !seen[q] && similar) {
              seen[q] = 1;
              queue.push(static_cast<int>(q));
            }
          }
        }
      }
      ++n_components;

      const int bw = x1 - x0 + 1, bh = y1 - y0 + 1;
      if (static_cast<int>(pixels.size()) < 6 ||
        static_cast<double>(pixels.size()) / (bw * bh) < image_.min_fill)
      {
        continue;
      }
      std::vector<float> depths;
      for (const int p : pixels) {
        if (image.depth[p] > 0.0f) {
          depths.push_back(image.depth[p]);
        }
      }
      if (depths.empty()) {
        continue;
      }
      std::nth_element(depths.begin(), depths.begin() + depths.size() / 2, depths.end());
      const double range = depths[depths.size() / 2];
      const double el_c = elevation(0.5 * (y0 + y1 + 1));
      const double rho = range * std::cos(el_c);
      const double width = rho * bw * res;
      const double el_bottom = elevation(y0);
      const double el_top = elevation(y1 + 1);
      const double height = rho * (std::tan(el_top) - std::tan(el_bottom));

      if (std::getenv("AMR_DEBUG_COMPONENTS")) {
        const double az_deg = (az0 + az_min + 0.5 * (x0 + x1 + 1) * res) * 180.0 / M_PI;
        std::fprintf(stderr, "COMP az=%.1f range=%.2f rho=%.2f w=%.3f h=%.3f px=%dx%d area=%zu\n",
          az_deg, range, rho, width, height, bw, bh, pixels.size());
      }
      // Which cylinder does this contour match best?
      int match = -1;
      double best_error = 1e9;
      for (int k = 0; k < 2; ++k) {
        const Landmark & l = k == 0 ? shrt : tall;
        const double w_tol = image_.size_tolerance * 2.0 * l.radius + 2.0 * rho * res;
        const double h_tol = image_.size_tolerance * l.length + 2.0 * rho * res;
        // A cylinder may be partly hidden behind the other one, so it can be
        // narrower than its diameter, but not wider.
        const double too_wide = (width - 2.0 * l.radius) / w_tol;
        const double too_thin = (kMinVisibleWidth * 2.0 * l.radius - width) / w_tol;
        const double ew = too_wide > 0.0 ? too_wide : std::max(0.0, too_thin);
        const double eh = std::abs(height - l.length) / h_tol;
        if (ew <= 1.0 && eh <= 1.0 && ew + eh < best_error) {
          best_error = ew + eh;
          match = k;
        }
      }
      if (match < 0) {
        ++n_size_rejected;
        continue;
      }
      const Landmark & l = match == 0 ? shrt : tall;
      const double az_c = az0 + az_min + 0.5 * (x0 + x1 + 1) * res;
      Candidate c;
      c.tall = match == 1;
      c.center = sensor_origin.head<2>() +
        (rho + l.radius) * Eigen::Vector2d(std::cos(az_c), std::sin(az_c));
      c.base_z = sensor_origin.z() + rho * std::tan(el_bottom);
      c.height = height;
      cands.push_back(c);
    }
  }

  std::vector<const Candidate *> tall_c, short_c;
  for (const Candidate & c : cands) {
    (c.tall ? tall_c : short_c).push_back(&c);
  }
  if (std::getenv("AMR_DEBUG_CANDIDATES")) {
    for (const Candidate & c : cands) {
      std::fprintf(stderr, "CAND %s x=%.2f y=%.2f h=%.2f base=%.2f\n", c.tall ? "T" : "S",
        c.center.x(), c.center.y(), c.height, c.base_z);
    }
    std::fprintf(stderr, "----\n");
  }
  char text[420];
  if (tall_c.empty() || short_c.empty()) {
    std::snprintf(
      text, sizeof(text),
      "%s cylinder contour not found [image %dx%d, contours %d, size rejected %d, tall %zu short %zu]",
      tall_c.empty() ? "tall" : "short", W, H, n_components, n_size_rejected, tall_c.size(),
      short_c.size());
    result.reason = text;
    return result;
  }

  // 6. Pair, then refine the metric positions with circle fits.
  std::mt19937 random(42);
  const double tolerance = std::max(0.03, 2.0 * params_.range_noise);
  struct Pair
  {
    Circle t, s;
    double score;
    double plate_z;
  };
  bool have = false;
  Pair best{};
  double closest = 0.0;
  int n_far = 0, n_base = 0, n_plate = 0, n_refine = 0, n_sep = 0;
  double last_dz = 0.0, last_sep = 0.0;
  const auto refine = [&](const Candidate & c, const Landmark & l, Circle & circle) {
      std::vector<int> near;
      const double reach = l.radius + image_.refine_margin;
      for (size_t i = 0; i < points.size(); ++i) {
        const Eigen::Vector3d & p = points[i];
        if (p.z() > c.base_z + 0.02 && p.z() < c.base_z + l.length - 0.015 &&
          (p.head<2>() - c.center).norm() < reach + l.radius)
        {
          near.push_back(static_cast<int>(i));
        }
      }
      return segmentCircle(
        points, near, sensor_origin.head<2>(), l.radius, tolerance, params_.min_points, random,
        circle) && circle.rms < params_.max_fit_rms;
    };
  for (const Candidate * t : tall_c) {
    for (const Candidate * s : short_c) {
      const double d = (t->center - s->center).norm();
      closest = d;
      if (std::abs(d - separation) > image_.pair_tolerance) {
        ++n_far;
        continue;
      }
      last_dz = t->base_z - s->base_z;
      if (std::abs(last_dz) > image_.base_tolerance) {
        ++n_base;
        continue;
      }
      // A real pair stands on the chassis: a flat patch of points must exist
      // at the cylinders' base height around the middle of the A-B line.
      {
        const Eigen::Vector2d mid = 0.5 * (t->center + s->center);
        const double base = 0.5 * (t->base_z + s->base_z);
        int support = 0;
        for (const Eigen::Vector3d & p : points) {
          if (std::abs(p.z() - base) < image_.plate_tolerance &&
            (p.head<2>() - mid).norm() < image_.plate_radius)
          {
            ++support;
          }
        }
        if (support < image_.plate_min_points) {
          ++n_plate;
          continue;
        }
      }
      Pair pair;
      if (!refine(*t, tall, pair.t) || !refine(*s, shrt, pair.s)) {
        ++n_refine;
        continue;
      }
      const double error = std::abs((pair.t.center - pair.s.center).norm() - separation);
      last_sep = (pair.t.center - pair.s.center).norm();
      if (error > params_.separation_tolerance) {
        ++n_sep;
        continue;
      }
      pair.plate_z = 0.5 * (t->base_z + s->base_z);
      pair.score = std::pow(error / 0.02, 2) + std::pow(pair.t.rms / 0.02, 2) +
        std::pow(pair.s.rms / 0.02, 2) -
        0.01 * static_cast<double>(pair.t.inliers.size() + pair.s.inliers.size());
      if (!have || pair.score < best.score) {
        have = true;
        best = pair;
      }
    }
  }
  if (!have) {
    std::snprintf(
      text, sizeof(text),
      "no tall/short pair: expected A-B %.3f m, coarse %.3f m, refined %.3f m, base dz %.2f m "
      "[tall %zu short %zu | wrong distance %d, base height %d, no plate %d, circle fit %d, refined distance %d]",
      separation, closest, last_sep, last_dz, tall_c.size(), short_c.size(), n_far, n_base,
      n_plate, n_refine, n_sep);
    result.reason = text;
    return result;
  }

  // 7. Pose: base_link is the midpoint of the A-B line.
  const Circle & obs_a = a_is_tall ? best.t : best.s;
  const Circle & obs_b = a_is_tall ? best.s : best.t;
  result.a = {obs_a.center, obs_a.inliers, obs_a.rms};
  result.b = {obs_b.center, obs_b.inliers, obs_b.rms};
  result.pose = poseFromCenters(obs_a.center, obs_b.center, la.position, lb.position);
  result.plate_z = best.plate_z;

  const double n2 = params_.range_noise * params_.range_noise;
  const double var_a = n2 / static_cast<double>(obs_a.inliers.size()) +
    kPositionFloor * kPositionFloor;
  const double var_b = n2 / static_cast<double>(obs_b.inliers.size()) +
    kPositionFloor * kPositionFloor;
  const double baseline = (obs_b.center - obs_a.center).norm();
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

LocalizationResult DepthImageDetector::track(
  const std::vector<Eigen::Vector3d> & points, const Eigen::Vector3d & sensor_origin,
  const Eigen::Vector3d & predicted_pose, double plate_z) const
{
  LocalizationResult result;
  const Landmark & la = params_.landmark_a;
  const Landmark & lb = params_.landmark_b;
  const Eigen::Rotation2Dd rotation(predicted_pose.z());
  const double tolerance = std::max(0.03, 2.0 * params_.range_noise);
  std::mt19937 random(42);

  Circle fit[2];
  const Landmark * landmark[2] = {&la, &lb};
  for (int k = 0; k < 2; ++k) {
    const Landmark & l = *landmark[k];
    const Eigen::Vector2d expected = predicted_pose.head<2>() + rotation * l.position;
    std::vector<int> near;
    for (size_t i = 0; i < points.size(); ++i) {
      const Eigen::Vector3d & p = points[i];
      if (p.z() > plate_z + 0.02 && p.z() < plate_z + l.length - 0.015 &&
        (p.head<2>() - expected).norm() < l.radius + image_.track_reach)
      {
        near.push_back(static_cast<int>(i));
      }
    }
    if (!segmentCircle(
        points, near, sensor_origin.head<2>(), l.radius, tolerance, params_.min_points, random,
        fit[k]) || fit[k].rms >= params_.max_fit_rms ||
      (fit[k].center - expected).norm() > image_.track_max_shift)
    {
      result.reason = k == 0 ? "tracking: cylinder A not at the predicted position" :
        "tracking: cylinder B not at the predicted position";
      return result;
    }
  }

  result.a = {fit[0].center, fit[0].inliers, fit[0].rms};
  result.b = {fit[1].center, fit[1].inliers, fit[1].rms};
  result.pose = poseFromCenters(fit[0].center, fit[1].center, la.position, lb.position);
  result.plate_z = plate_z;

  const double n2 = params_.range_noise * params_.range_noise;
  const double var_a = n2 / static_cast<double>(fit[0].inliers.size()) +
    kPositionFloor * kPositionFloor;
  const double var_b = n2 / static_cast<double>(fit[1].inliers.size()) +
    kPositionFloor * kPositionFloor;
  const double baseline = (fit[1].center - fit[0].center).norm();
  result.covariance = Eigen::Matrix3d::Zero();
  result.covariance(0, 0) = result.covariance(1, 1) = 0.25 * (var_a + var_b);
  result.covariance(2, 2) = (var_a + var_b) / (baseline * baseline);
  result.valid = std::abs(baseline - (la.position - lb.position).norm()) <
    params_.separation_tolerance;
  if (!result.valid) {
    result.reason = "tracking: fitted A-B distance mismatch";
  }
  return result;
}

}  // namespace amr_groundtruth
