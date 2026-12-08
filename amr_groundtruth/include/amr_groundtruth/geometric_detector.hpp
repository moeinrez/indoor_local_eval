#ifndef AMR_GROUNDTRUTH__GEOMETRIC_DETECTOR_HPP_
#define AMR_GROUNDTRUTH__GEOMETRIC_DETECTOR_HPP_

#include <Eigen/Core>

#include <vector>

#include "amr_groundtruth/landmark_localizer.hpp"

namespace amr_groundtruth
{

// Geometry-based detector for the two upright cylinders on top of the robot.
//
// Independent of the sensor mounting and of the floor height:
// 1. Segmentation: the foreground is split into blobs (Euclidean clustering).
// 2. In each blob a RANSAC plane gives the chassis top. The blob is levelled to
//    that plane, so heights are measured above the plate.
// 3. Points standing above the plate are clustered; their height tells the tall
//    cylinder B from the short one A. Each is segmented with a RANSAC circle of
//    the known radius.
// 4. The A-B centre distance must match the known distance. base_link is the
//    midpoint of the A-B line and the yaw is the direction of that line.
//
// Reuses LocalizerParams / LocalizationResult. Points are in the world frame.
class GeometricDetector
{
public:
  explicit GeometricDetector(const LocalizerParams & params);

  LocalizationResult detect(
    const std::vector<Eigen::Vector3d> & points,
    const Eigen::Vector3d & sensor_origin) const;

  const LocalizerParams & params() const {return params_;}

private:
  LocalizerParams params_;
};

}  // namespace amr_groundtruth

#endif  // AMR_GROUNDTRUTH__GEOMETRIC_DETECTOR_HPP_
