#include <gtest/gtest.h>
#include <pcl_conversions/pcl_conversions.h>

#include <radar_ego_velocity_estimator.h>
#include <rio_utils/radar_point_cloud.h>

#include <cmath>

namespace
{
sensor_msgs::PointCloud2 makeRadarFrame(const ros::Time& stamp)
{
  pcl::PointCloud<RadarPointCloudType> cloud;
  const rio::Vector3 velocity(4.2, 0.3, -0.2);
  for (int i = 0; i < 80; ++i)
  {
    const double azimuth = (-45.0 + 10.0 * (i % 10)) * M_PI / 180.0;
    const double elevation = (-14.0 + 4.0 * (i / 10)) * M_PI / 180.0;
    const rio::Vector3 direction(std::cos(elevation) * std::cos(azimuth),
                                std::cos(elevation) * std::sin(azimuth),
                                std::sin(elevation));
    RadarPointCloudType point{};
    point.x = 20.0 * direction.x();
    point.y = 20.0 * direction.y();
    point.z = 20.0 * direction.z();
    point.intensity = 30.0;
    point.doppler = -direction.dot(velocity);
    if (i == 0) point.doppler += 8.0;  // A moving target challenges random hypotheses.
    cloud.push_back(point);
  }
  sensor_msgs::PointCloud2 message;
  pcl::toROSMsg(cloud, message);
  message.header.stamp = stamp;
  message.header.frame_id = "radar";
  return message;
}

struct Estimate
{
  bool success;
  rio::Vector3 velocity;
  rio::Vector3 sigma;
  sensor_msgs::PointCloud2 inliers;
  sensor_msgs::PointCloud2 outliers;
};

Estimate estimate(rio::RadarEgoVelocityEstimator& estimator, const sensor_msgs::PointCloud2& message)
{
  Estimate result;
  result.success = estimator.estimate(message, result.velocity, result.sigma, result.inliers, result.outliers);
  return result;
}

void expectSamePoints(const sensor_msgs::PointCloud2& expected, const sensor_msgs::PointCloud2& actual)
{
  pcl::PointCloud<RadarPointCloudType> expected_points, actual_points;
  pcl::fromROSMsg(expected, expected_points);
  pcl::fromROSMsg(actual, actual_points);
  ASSERT_EQ(expected_points.size(), actual_points.size());
  for (std::size_t i = 0; i < expected_points.size(); ++i)
  {
    EXPECT_EQ(expected_points[i].x, actual_points[i].x);
    EXPECT_EQ(expected_points[i].y, actual_points[i].y);
    EXPECT_EQ(expected_points[i].z, actual_points[i].z);
    EXPECT_EQ(expected_points[i].intensity, actual_points[i].intensity);
    EXPECT_EQ(expected_points[i].doppler, actual_points[i].doppler);
  }
}

void expectSameEstimate(const Estimate& expected, const Estimate& actual)
{
  ASSERT_TRUE(expected.success);
  ASSERT_TRUE(actual.success);
  ASSERT_TRUE(expected.velocity.allFinite());
  ASSERT_TRUE(expected.sigma.allFinite());
  for (int axis = 0; axis < 3; ++axis)
  {
    EXPECT_EQ(expected.velocity(axis), actual.velocity(axis));
    EXPECT_EQ(expected.sigma(axis), actual.sigma(axis));
  }
  expectSamePoints(expected.inliers, actual.inliers);
  expectSamePoints(expected.outliers, actual.outliers);
}

TEST(RadarVelocityRepeatability, SameFrameHasIdenticalResults)
{
  const auto message = makeRadarFrame(ros::Time(1700000000, 123456789));
  rio::RadarEgoVelocityEstimator estimator;
  const auto expected = estimate(estimator, message);
  ASSERT_TRUE(expected.success);
  for (int repeat = 0; repeat < 64; ++repeat)
  {
    SCOPED_TRACE(repeat);
    expectSameEstimate(expected, estimate(estimator, message));
    if (::testing::Test::HasFailure()) break;
  }
}

TEST(RadarVelocityRepeatability, ResultsDoNotDependOnPreviouslyProcessedFramesOrInstance)
{
  const auto message = makeRadarFrame(ros::Time(1700000000, 123456789));
  rio::RadarEgoVelocityEstimator estimator;
  const auto expected = estimate(estimator, message);
  for (int repeat = 0; repeat < 64; ++repeat)
  {
    SCOPED_TRACE(repeat);
    auto other = message;
    other.header.stamp = ros::Time(1700000001, 123456789 + repeat);
    estimate(estimator, other);
    rio::RadarEgoVelocityEstimator fresh_estimator;
    expectSameEstimate(expected, estimate(fresh_estimator, message));
    expectSameEstimate(expected, estimate(estimator, message));
    if (::testing::Test::HasFailure()) break;
  }
}
}  // namespace

int main(int argc, char** argv)
{
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
