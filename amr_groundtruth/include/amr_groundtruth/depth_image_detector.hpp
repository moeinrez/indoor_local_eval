#ifndef AMR_GROUNDTRUTH__DEPTH_IMAGE_DETECTOR_HPP_
#define AMR_GROUNDTRUTH__DEPTH_IMAGE_DETECTOR_HPP_

#include <Eigen/Core>

#include <vector>

#include "amr_groundtruth/landmark_localizer.hpp"

namespace amr_groundtruth
{

struct ImageParams
{
  double resolution_deg = 0.25;   // angular size of one pixel
  double depth_margin = 0.12;     // m, a stripe must be this much closer than its flanks
  double size_tolerance = 0.4;    // relative tolerance on width and height
  double min_fill = 0.35;         // contour area / bounding box area
  int close_height_px = 9;        // morphological closing, vertical kernel
  int open_height_px = 5;         // morphological opening, vertical kernel
  double base_tolerance = 0.10;   // m, both cylinders must start at the same height
  double pair_tolerance = 0.15;   // m, coarse A-B distance test on the image candidates
  double refine_margin = 0.08;    // m, points around a candidate used for the circle fit
  double plate_tolerance = 0.06;  // m, height band of the chassis top under the cylinders
  double plate_radius = 0.6;      // m, around the middle of the A-B line
  double track_reach = 0.12;      // m, search radius around a predicted cylinder axis
  double track_max_shift = 0.10;  // m, a fitted axis may move this far from the prediction
  int plate_min_points = 25;      // points needed on the chassis top (0 disables the check)
};

// Depth-image detector for the two upright cylinders.
//
// 1. The (world-levelled) points are projected into an azimuth/elevation depth
//    image, so image columns are vertical in the world whatever the mounting.
// 2. Pixels clearly closer than both horizontal flanks form vertical stripes.
//    Morphological closing and opening clean them; connected components give
//    contours.
// 3. The expected size is known: at horizontal range rho a cylinder of radius r
//    spans 2 asin(r / rho) in azimuth and its length in elevation. Contours are
//    kept only if width and height match one of the two cylinders; the height
//    tells the tall one from the short one.
// 4. A tall and a short candidate with the known distance and a common base
//    height form a pair. The metric position of each is refined by a RANSAC /
//    Gauss-Newton circle fit with the known radius on the original points.
// 5. base_link is the midpoint of the A-B line, yaw is the direction of that line.
class DepthImageDetector
{
public:
  DepthImageDetector(const LocalizerParams & params, const ImageParams & image);

  LocalizationResult detect(
    const std::vector<Eigen::Vector3d> & points,
    const Eigen::Vector3d & sensor_origin) const;

  // Tracking step: fit both cylinders directly at the positions predicted from
  // the current pose. No contours are needed, so it also works when a thin
  // cylinder is too sparse in one frame to form a contour.
  LocalizationResult track(
    const std::vector<Eigen::Vector3d> & points, const Eigen::Vector3d & sensor_origin,
    const Eigen::Vector3d & predicted_pose, double plate_z) const;

  const LocalizerParams & params() const {return params_;}

private:
  LocalizerParams params_;
  ImageParams image_;
};

}  // namespace amr_groundtruth

#endif  // AMR_GROUNDTRUTH__DEPTH_IMAGE_DETECTOR_HPP_
