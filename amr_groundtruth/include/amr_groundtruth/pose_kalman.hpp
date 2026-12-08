#ifndef AMR_GROUNDTRUTH__POSE_KALMAN_HPP_
#define AMR_GROUNDTRUTH__POSE_KALMAN_HPP_

#include <Eigen/Dense>

#include <cmath>

namespace amr_groundtruth
{

// Constant-velocity Kalman filter for the planar pose.
// State: [x, y, yaw, vx, vy, yaw_rate]. Measurement: [x, y, yaw].
class PoseKalman
{
public:
  using Vec6 = Eigen::Matrix<double, 6, 1>;
  using Mat6 = Eigen::Matrix<double, 6, 6>;

  double accel_sigma = 1.0;       // m/s^2, process noise on the velocity
  double yaw_accel_sigma = 2.0;   // rad/s^2

  bool initialized() const {return initialized_;}

  void reset(const Eigen::Vector3d & pose, const Eigen::Matrix3d & covariance)
  {
    x_.setZero();
    x_.head<3>() = pose;
    P_.setZero();
    P_.topLeftCorner<3, 3>() = covariance;
    P_(3, 3) = P_(4, 4) = 1.0;
    P_(5, 5) = 1.0;
    initialized_ = true;
  }

  void predict(double dt)
  {
    if (!initialized_ || dt <= 0.0) {
      return;
    }
    Mat6 F = Mat6::Identity();
    F(0, 3) = F(1, 4) = F(2, 5) = dt;

    const double q_pos = accel_sigma * accel_sigma;
    const double q_yaw = yaw_accel_sigma * yaw_accel_sigma;
    Mat6 Q = Mat6::Zero();
    for (int i = 0; i < 2; ++i) {
      Q(i, i) = 0.25 * dt * dt * dt * dt * q_pos;
      Q(i, i + 3) = Q(i + 3, i) = 0.5 * dt * dt * dt * q_pos;
      Q(i + 3, i + 3) = dt * dt * q_pos;
    }
    Q(2, 2) = 0.25 * dt * dt * dt * dt * q_yaw;
    Q(2, 5) = Q(5, 2) = 0.5 * dt * dt * dt * q_yaw;
    Q(5, 5) = dt * dt * q_yaw;

    x_ = F * x_;
    x_[2] = wrap(x_[2]);
    P_ = F * P_ * F.transpose() + Q;
  }

  // Squared Mahalanobis distance of a measurement from the prediction.
  double mahalanobis2(const Eigen::Vector3d & z, const Eigen::Matrix3d & R) const
  {
    const Eigen::Vector3d y = innovation(z);
    const Eigen::Matrix3d S = P_.topLeftCorner<3, 3>() + R;
    return y.dot(S.ldlt().solve(y));
  }

  void update(const Eigen::Vector3d & z, const Eigen::Matrix3d & R)
  {
    Eigen::Matrix<double, 3, 6> H = Eigen::Matrix<double, 3, 6>::Zero();
    H.leftCols<3>() = Eigen::Matrix3d::Identity();
    const Eigen::Matrix3d S = H * P_ * H.transpose() + R;
    const Eigen::Matrix<double, 6, 3> K = P_ * H.transpose() * S.inverse();
    x_ += K * innovation(z);
    x_[2] = wrap(x_[2]);
    const Mat6 I_KH = Mat6::Identity() - K * H;
    P_ = I_KH * P_ * I_KH.transpose() + K * R * K.transpose();  // Joseph form
  }

  Eigen::Vector3d pose() const {return x_.head<3>();}
  Eigen::Matrix3d poseCovariance() const {return P_.topLeftCorner<3, 3>();}
  Eigen::Vector3d velocity() const {return x_.tail<3>();}

private:
  static double wrap(double a) {return std::remainder(a, 2.0 * M_PI);}

  Eigen::Vector3d innovation(const Eigen::Vector3d & z) const
  {
    Eigen::Vector3d y = z - x_.head<3>();
    y[2] = wrap(y[2]);
    return y;
  }

  bool initialized_ = false;
  Vec6 x_ = Vec6::Zero();
  Mat6 P_ = Mat6::Identity();
};

}  // namespace amr_groundtruth

#endif  // AMR_GROUNDTRUTH__POSE_KALMAN_HPP_
