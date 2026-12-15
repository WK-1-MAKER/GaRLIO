#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <limits>

namespace garlio {
struct InfluenceShares {
  double lidar = std::numeric_limits<double>::quiet_NaN();
  double radar = std::numeric_limits<double>::quiet_NaN();
};

struct UpdateAttribution {
  InfluenceShares position;
  InfluenceShares attitude;
};

inline InfluenceShares influenceShares(double lidar, double radar) {
  const double total = lidar + radar;
  if (total == 0.0 || !std::isfinite(total)) return {};
  return {lidar / total, radar / total};
}

// Recompute one sensor's first linearized update using the full prior, including
// state cross-covariances. Each innovation and Jacobian row is weighted once.
inline Eigen::VectorXd maskedUpdate(const Eigen::MatrixXd& prior_information,
                                    const Eigen::Ref<const Eigen::MatrixXd>& h,
                                    const Eigen::Ref<const Eigen::MatrixXd>& weighted_h,
                                    const Eigen::Ref<const Eigen::VectorXd>& weighted_innovation) {
  Eigen::MatrixXd information = prior_information;
  information.topLeftCorner(h.cols(), h.cols()).noalias() += weighted_h.transpose() * h;
  Eigen::VectorXd rhs = Eigen::VectorXd::Zero(information.rows());
  rhs.head(h.cols()).noalias() = h.transpose() * weighted_innovation;
  return information.partialPivLu().solve(rhs);
}

inline UpdateAttribution poseAttribution(
    const Eigen::Vector3d& joint_p, const Eigen::Matrix3d& joint_r,
    const Eigen::Vector3d& lidar_p, const Eigen::Matrix3d& lidar_r,
    const Eigen::Vector3d& radar_p, const Eigen::Matrix3d& radar_r) {
  const auto angle = [&](const Eigen::Matrix3d& rotation) {
    return Eigen::AngleAxisd(joint_r * rotation.transpose()).angle();
  };
  return {influenceShares((joint_p - radar_p).stableNorm(), (joint_p - lidar_p).stableNorm()),
          influenceShares(angle(radar_r), angle(lidar_r))};
}
}  // namespace garlio
