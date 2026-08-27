#ifndef VOXEL_DOWNSAMPLING_H
#define VOXEL_DOWNSAMPLING_H

#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

// 3D Point structure aligned for CUDA memory efficiency
struct Point3D {
    float x, y, z;
    float intensity; // LiDAR laser reflectance (0.0 to 1.0)

    Point3D() : x(0.0f), y(0.0f), z(0.0f), intensity(0.0f) {}
    Point3D(float _x, float _y, float _z, float _i = 1.0f) 
        : x(_x), y(_y), z(_z), intensity(_i) {}
};

struct Dim3D {
    int x, y, z;
};

struct Vector3D {
    float x, y, z;
};

// Voxel Grid Configuration parameters
struct VoxelGridConfig {
    Vector3D min_bound;
    Vector3D max_bound;
    Vector3D voxel_size;
    Vector3D inv_voxel_size;
    Dim3D grid_dim;
    size_t total_voxels;

    void compute_grid_dimensions() {
        grid_dim.x = static_cast<int>(std::ceil((max_bound.x - min_bound.x) / voxel_size.x));
        grid_dim.y = static_cast<int>(std::ceil((max_bound.y - min_bound.y) / voxel_size.y));
        grid_dim.z = static_cast<int>(std::ceil((max_bound.z - min_bound.z) / voxel_size.z));
        
        inv_voxel_size.x = 1.0f / voxel_size.x;
        inv_voxel_size.y = 1.0f / voxel_size.y;
        inv_voxel_size.z = 1.0f / voxel_size.z;

        total_voxels = static_cast<size_t>(grid_dim.x) * grid_dim.y * grid_dim.z;
    }
};

// CUDA Kernel Interface Functions
#ifdef __CUDACC__
extern "C" {
    void run_cuda_voxel_downsampling_atomic(
        const Point3D* d_points,
        int num_points,
        const VoxelGridConfig& config,
        Point3D* d_output_centroids,
        int* h_output_count,
        float* execution_time_ms
    );

    void run_cuda_voxel_downsampling_sort(
        const Point3D* d_points,
        int num_points,
        const VoxelGridConfig& config,
        Point3D* d_output_centroids,
        int* h_output_count,
        float* execution_time_ms
    );
}
#endif

// CPU Reference Implementation for Verification & Benchmarking
void run_cpu_voxel_downsampling(
    const std::vector<Point3D>& input_points,
    const VoxelGridConfig& config,
    std::vector<Point3D>& output_centroids,
    float& execution_time_ms
);

#endif // VOXEL_DOWNSAMPLING_H
