#include <memory>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "geometry_msgs/msg/pose_array.hpp"

#include "pcl/point_cloud.h"
#include "pcl/point_types.h"
#include "pcl/search/kdtree.h"
#include "pcl/segmentation/extract_clusters.h"
#include "pcl/common/centroid.h"

#include "pcl_conversions/pcl_conversions.h"

class ClusteringNode : public rclcpp::Node
{
public:
    ClusteringNode()
        : Node("clustering_node")
    {
        input_topic_ = declare_parameter<std::string>(
            "input_topic", "/gz_lidar/obstacles");

        output_topic_ = declare_parameter<std::string>(
            "output_topic", "/gz_lidar/clusters");

        centroid_topic_ = declare_parameter<std::string>(
            "centroid_topic", "/gz_lidar/cluster_centroids");

        cluster_tolerance_ = declare_parameter<double>(
            "cluster_tolerance", 0.15);

        min_cluster_size_ = declare_parameter<int>(
            "min_cluster_size", 10);

        max_cluster_size_ = declare_parameter<int>(
            "max_cluster_size", 23040);

        cloud_publisher_ =
            create_publisher<sensor_msgs::msg::PointCloud2>(
                output_topic_, 10);

        centroid_publisher_ =
            create_publisher<geometry_msgs::msg::PoseArray>(
                centroid_topic_, 10);

        cloud_subscription_ =
            create_subscription<sensor_msgs::msg::PointCloud2>(
                input_topic_,
                rclcpp::SensorDataQoS(),
                std::bind(
                    &ClusteringNode::cloudCallback,
                    this,
                    std::placeholders::_1));

        RCLCPP_INFO(
            get_logger(),
            "Clustering node started. Input: %s",
            input_topic_.c_str());

        RCLCPP_INFO(
            get_logger(),
            "Cluster tolerance: %.3f m",
            cluster_tolerance_);
    }

private:
    void cloudCallback(
        const sensor_msgs::msg::PointCloud2::SharedPtr msg)
    {
        pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(
            new pcl::PointCloud<pcl::PointXYZI>);

        pcl::fromROSMsg(*msg, *cloud);

        auto clustered_cloud =
            pcl::PointCloud<pcl::PointXYZI>::Ptr(
                new pcl::PointCloud<pcl::PointXYZI>);

        geometry_msgs::msg::PoseArray centroids;
        centroids.header = msg->header;

        if (cloud->empty()) {
            publishResults(clustered_cloud, centroids, msg->header);
            return;
        }

        pcl::search::KdTree<pcl::PointXYZI>::Ptr tree(
            new pcl::search::KdTree<pcl::PointXYZI>);

        tree->setInputCloud(cloud);

        std::vector<pcl::PointIndices> cluster_indices;

        pcl::EuclideanClusterExtraction<pcl::PointXYZI> extraction;

        extraction.setClusterTolerance(cluster_tolerance_);
        extraction.setMinClusterSize(min_cluster_size_);
        extraction.setMaxClusterSize(max_cluster_size_);
        extraction.setSearchMethod(tree);
        extraction.setInputCloud(cloud);
        extraction.extract(cluster_indices);

        int cluster_id = 0;

        for (const auto &indices : cluster_indices) {
            Eigen::Vector4f centroid;

            pcl::compute3DCentroid(
                *cloud,
                indices.indices,
                centroid);

            geometry_msgs::msg::Pose pose;

            pose.position.x = centroid[0];
            pose.position.y = centroid[1];
            pose.position.z = centroid[2];
            pose.orientation.w = 1.0;

            centroids.poses.push_back(pose);

            for (const int index : indices.indices) {
                pcl::PointXYZI point = cloud->points[index];

                point.intensity = static_cast<float>(cluster_id);

                clustered_cloud->points.push_back(point);
            }

            RCLCPP_INFO(
                get_logger(),
                "Cluster %d: %zu points | Center: [%.3f, %.3f, %.3f]",
                cluster_id,
                indices.indices.size(),
                centroid[0],
                centroid[1],
                centroid[2]);

            cluster_id++;
        }

        clustered_cloud->width =
            static_cast<uint32_t>(clustered_cloud->points.size());

        clustered_cloud->height = 1;
        clustered_cloud->is_dense = false;

        publishResults(clustered_cloud, centroids, msg->header);

        RCLCPP_INFO(
            get_logger(),
            "Input: %zu points | Clusters: %zu",
            cloud->size(),
            cluster_indices.size());
    }

    void publishResults(
        const pcl::PointCloud<pcl::PointXYZI>::Ptr &cloud,
        geometry_msgs::msg::PoseArray &centroids,
        const std_msgs::msg::Header &header)
    {
        sensor_msgs::msg::PointCloud2 output;

        pcl::toROSMsg(*cloud, output);
        output.header = header;

        cloud_publisher_->publish(output);
        centroid_publisher_->publish(centroids);
    }

    std::string input_topic_;
    std::string output_topic_;
    std::string centroid_topic_;

    double cluster_tolerance_;
    int min_cluster_size_;
    int max_cluster_size_;

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr
        cloud_subscription_;

    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr
        cloud_publisher_;

    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr
        centroid_publisher_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);

    rclcpp::spin(std::make_shared<ClusteringNode>());

    rclcpp::shutdown();

    return 0;
}

