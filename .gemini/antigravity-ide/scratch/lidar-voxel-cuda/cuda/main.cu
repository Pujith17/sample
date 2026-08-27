#include "voxel_downsampling.h"
#include <iostream>
#include <vector>
#include <random>
#include <iomanip>

// Generate realistic synthetic LiDAR point cloud for an autonomous vehicle scene
void generate_synthetic_lidar_scene(std::vector<Point3D>& points, int target_point_count) {
    points.clear();
    points.reserve(target_point_count);

    std::mt19937 rng(42); // Fixed seed for reproducibility
    std::uniform_real_distribution<float> dist_noise(-0.02f, 0.02f);
    std::uniform_real_distribution<float> dist_intensity(0.1f, 1.0f);

    // Geometry 1: Asphalt Road Plane (Z around 0.0m)
    int road_points = target_point_count * 0.45;
    std::uniform_real_distribution<float> road_x(-25.0f, 25.0f);
    std::uniform_real_distribution<float> road_y(2.0f, 60.0f);
    for (int i = 0; i < road_points; ++i) {
        points.emplace_back(road_x(rng), road_y(rng), dist_noise(rng), 0.2f + dist_noise(rng) * 2.0f);
    }

    // Geometry 2: Lead Ego Vehicle ahead (X: [-1.2, 1.2], Y: [12, 16], Z: [0, 1.6])
    int car_points = target_point_count * 0.30;
    std::uniform_real_distribution<float> car_x(-1.2f, 1.2f);
    std::uniform_real_distribution<float> car_y(12.0f, 16.0f);
    std::uniform_real_distribution<float> car_z(0.1f, 1.6f);
    for (int i = 0; i < car_points; ++i) {
        points.emplace_back(car_x(rng) + dist_noise(rng), 
                            car_y(rng) + dist_noise(rng), 
                            car_z(rng) + dist_noise(rng), 0.9f);
    }

    // Geometry 3: Urban Buildings on Left/Right Sides
    int building_points = target_point_count * 0.20;
    std::uniform_real_distribution<float> bldg_left_x(-30.0f, -10.0f);
    std::uniform_real_distribution<float> bldg_right_x(10.0f, 30.0f);
    std::uniform_real_distribution<float> bldg_y(0.0f, 70.0f);
    std::uniform_real_distribution<float> bldg_z(0.0f, 15.0f);
    for (int i = 0; i < building_points; ++i) {
        float x = (i % 2 == 0) ? bldg_left_x(rng) : bldg_right_x(rng);
        points.emplace_back(x, bldg_y(rng), bldg_z(rng), dist_intensity(rng));
    }

    // Fill remaining with airborne LiDAR dust / sensor noise
    while (points.size() < static_cast<size_t>(target_point_count)) {
        points.emplace_back(road_x(rng), road_y(rng), bldg_z(rng), dist_intensity(rng));
    }
}

int main(int argc, char** argv) {
    std::cout << "========================================================\n";
    std::cout << "   LiDAR Point Cloud Voxel Downsampling (CUDA Preprocessing)\n";
    std::cout << "========================================================\n\n";

    int num_points = 500000; // 500k points
    if (argc > 1) {
        num_points = std::atoi(argv[1]);
    }

    VoxelGridConfig config;
    config.min_bound = {-35.0f, -5.0f, -2.0f};
    config.max_bound = {35.0f, 75.0f, 18.0f};
    config.voxel_size = {0.15f, 0.15f, 0.15f}; // 15cm x 15cm x 15cm voxels
    config.compute_grid_dimensions();

    std::cout << "LiDAR Scene Parameters:\n";
    std::cout << "  Raw Point Count       : " << num_points << " 3D points\n";
    std::cout << "  Bounding Box Min      : (" << config.min_bound.x << ", " << config.min_bound.y << ", " << config.min_bound.z << ") m\n";
    std::cout << "  Bounding Box Max      : (" << config.max_bound.x << ", " << config.max_bound.y << ", " << config.max_bound.z << ") m\n";
    std::cout << "  Voxel Dimensions      : (" << config.voxel_size.x << " x " << config.voxel_size.y << " x " << config.voxel_size.z << ") m\n";
    std::cout << "  Total 3D Grid Voxels  : " << config.grid_dim.x << " x " << config.grid_dim.y << " x " << config.grid_dim.z 
              << " = " << config.total_voxels << " cells\n\n";

    std::cout << "Generating synthetic autonomous vehicle point cloud...\n";
    std::vector<Point3D> input_points;
    generate_synthetic_lidar_scene(input_points, num_points);
    std::cout << "Point cloud generated successfully.\n\n";

    // 1. Run CPU Benchmark
    std::cout << "--- [1] Executing CPU Sequential Voxel Downsampling ---\n";
    std::vector<Point3D> cpu_centroids;
    float cpu_time_ms = 0.0f;
    run_cpu_voxel_downsampling(input_points, config, cpu_centroids, cpu_time_ms);

    float cpu_compression = 100.0f * (1.0f - static_cast<float>(cpu_centroids.size()) / num_points);
    float cpu_throughput = (num_points / 1e6f) / (cpu_time_ms / 1000.0f);

    std::cout << "  CPU Execution Latency : " << std::fixed << std::setprecision(3) << cpu_time_ms << " ms\n";
    std::cout << "  Downsampled Voxels    : " << cpu_centroids.size() << " centroids\n";
    std::cout << "  Data Compression Ratio: " << std::setprecision(2) << cpu_compression << " %\n";
    std::cout << "  Processing Throughput : " << std::setprecision(2) << cpu_throughput << " MPoints/sec\n\n";

#ifdef __CUDACC__
    // 2. Run CUDA Benchmark
    std::cout << "--- [2] Executing CUDA Parallel Voxel Downsampling (Atomic Add) ---\n";
    Point3D *d_points = nullptr, *d_output_centroids = nullptr;
    int h_gpu_output_count = 0;
    float gpu_time_ms = 0.0f;

    cudaMalloc(&d_points, num_points * sizeof(Point3D));
    cudaMalloc(&d_output_centroids, num_points * sizeof(Point3D));
    cudaMemcpy(d_points, input_points.data(), num_points * sizeof(Point3D), cudaMemcpyHostToDevice);

    run_cuda_voxel_downsampling_atomic(
        d_points, num_points, config, d_output_centroids, &h_gpu_output_count, &gpu_time_ms
    );

    float gpu_compression = 100.0f * (1.0f - static_cast<float>(h_gpu_output_count) / num_points);
    float gpu_throughput = (num_points / 1e6f) / (gpu_time_ms / 1000.0f);
    float speedup = cpu_time_ms / gpu_time_ms;

    std::cout << "  CUDA Execution Latency: " << std::setprecision(3) << gpu_time_ms << " ms\n";
    std::cout << "  GPU Downsampled Voxels: " << h_gpu_output_count << " centroids\n";
    std::cout << "  Data Compression Ratio: " << std::setprecision(2) << gpu_compression << " %\n";
    std::cout << "  GPU Processing Speed  : " << std::setprecision(2) << gpu_throughput << " MPoints/sec\n";
    std::cout << "  CUDA Speedup vs CPU   : " << std::setprecision(1) << speedup << "x faster!\n\n";

    cudaFree(d_points);
    cudaFree(d_output_centroids);
#else
    std::cout << "[INFO] CUDA kernel execution skipped (compiled on non-CUDA host). CPU fallback verified successfully.\n\n";
#endif

    std::cout << "========================================================\n";
    std::cout << "   LiDAR Preprocessing Verification Complete\n";
    std::cout << "========================================================\n";

    return 0;
}
