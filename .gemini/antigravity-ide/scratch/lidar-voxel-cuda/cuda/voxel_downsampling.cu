#include "voxel_downsampling.h"
#include <unordered_map>
#include <iostream>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// CUDA Kernel 1: Parallel Point-to-Voxel Assignment with Lock-Free Atomic Accumulation
__global__ void voxel_grid_accumulate_kernel(
    const Point3D* __restrict__ points,
    const int num_points,
    float* __restrict__ voxel_sum_x,
    float* __restrict__ voxel_sum_y,
    float* __restrict__ voxel_sum_z,
    float* __restrict__ voxel_sum_intensity,
    int* __restrict__ voxel_count,
    VoxelGridConfig config
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    Point3D p = points[idx];

    // Spatial bounds validation
    if (p.x < config.min_bound.x || p.x >= config.max_bound.x ||
        p.y < config.min_bound.y || p.y >= config.max_bound.y ||
        p.z < config.min_bound.z || p.z >= config.max_bound.z) {
        return;
    }

    // Discrete 3D Grid Coordinate Calculation
    int gx = __float2int_rd((p.x - config.min_bound.x) * config.inv_voxel_size.x);
    int gy = __float2int_rd((p.y - config.min_bound.y) * config.inv_voxel_size.y);
    int gz = __float2int_rd((p.z - config.min_bound.z) * config.inv_voxel_size.z);

    // 1D Linear Spatial Hash Index
    size_t voxel_idx = static_cast<size_t>(gx) + 
                       static_cast<size_t>(gy) * config.grid_dim.x + 
                       static_cast<size_t>(gz) * (config.grid_dim.x * config.grid_dim.y);

    // Atomic additions across concurrent threads targeting the same voxel cell
    atomicAdd(&voxel_sum_x[voxel_idx], p.x);
    atomicAdd(&voxel_sum_y[voxel_idx], p.y);
    atomicAdd(&voxel_sum_z[voxel_idx], p.z);
    atomicAdd(&voxel_sum_intensity[voxel_idx], p.intensity);
    atomicAdd(&voxel_count[voxel_idx], 1);
}

// CUDA Kernel 2: Centroid Extraction & Output Compaction
__global__ void voxel_centroid_extract_kernel(
    const float* __restrict__ voxel_sum_x,
    const float* __restrict__ voxel_sum_y,
    const float* __restrict__ voxel_sum_z,
    const float* __restrict__ voxel_sum_intensity,
    const int* __restrict__ voxel_count,
    const size_t total_voxels,
    Point3D* __restrict__ output_centroids,
    int* __restrict__ output_counter
) {
    size_t voxel_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (voxel_idx >= total_voxels) return;

    int count = voxel_count[voxel_idx];
    if (count > 0) {
        float inv_count = 1.0f / static_cast<float>(count);

        Point3D centroid;
        centroid.x = voxel_sum_x[voxel_idx] * inv_count;
        centroid.y = voxel_sum_y[voxel_idx] * inv_count;
        centroid.z = voxel_sum_z[voxel_idx] * inv_count;
        centroid.intensity = voxel_sum_intensity[voxel_idx] * inv_count;

        // Atomically increment output counter and assign centroid
        int out_idx = atomicAdd(output_counter, 1);
        output_centroids[out_idx] = centroid;
    }
}

// CUDA Host Launcher Implementation using Atomic Operations
extern "C" void run_cuda_voxel_downsampling_atomic(
    const Point3D* d_points,
    int num_points,
    const VoxelGridConfig& config,
    Point3D* d_output_centroids,
    int* h_output_count,
    float* execution_time_ms
) {
    size_t total_voxels = config.total_voxels;

    // Allocate GPU accumulation buffers
    float *d_voxel_sum_x, *d_voxel_sum_y, *d_voxel_sum_z, *d_voxel_sum_intensity;
    int *d_voxel_count, *d_output_counter;

    cudaMalloc(&d_voxel_sum_x, total_voxels * sizeof(float));
    cudaMalloc(&d_voxel_sum_y, total_voxels * sizeof(float));
    cudaMalloc(&d_voxel_sum_z, total_voxels * sizeof(float));
    cudaMalloc(&d_voxel_sum_intensity, total_voxels * sizeof(float));
    cudaMalloc(&d_voxel_count, total_voxels * sizeof(int));
    cudaMalloc(&d_output_counter, sizeof(int));

    cudaMemset(d_voxel_sum_x, 0, total_voxels * sizeof(float));
    cudaMemset(d_voxel_sum_y, 0, total_voxels * sizeof(float));
    cudaMemset(d_voxel_sum_z, 0, total_voxels * sizeof(float));
    cudaMemset(d_voxel_sum_intensity, 0, total_voxels * sizeof(float));
    cudaMemset(d_voxel_count, 0, total_voxels * sizeof(int));
    cudaMemset(d_output_counter, 0, sizeof(int));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    // Launch Accumulation Kernel
    int threads_per_block = 256;
    int blocks_per_grid = (num_points + threads_per_block - 1) / threads_per_block;
    voxel_grid_accumulate_kernel<<<blocks_per_grid, threads_per_block>>>(
        d_points, num_points, d_voxel_sum_x, d_voxel_sum_y, d_voxel_sum_z,
        d_voxel_sum_intensity, d_voxel_count, config
    );

    // Launch Centroid Extraction Kernel
    int centroid_blocks = (total_voxels + threads_per_block - 1) / threads_per_block;
    voxel_centroid_extract_kernel<<<centroid_blocks, threads_per_block>>>(
        d_voxel_sum_x, d_voxel_sum_y, d_voxel_sum_z, d_voxel_sum_intensity,
        d_voxel_count, total_voxels, d_output_centroids, d_output_counter
    );

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(execution_time_ms, start, stop);

    cudaMemcpy(h_output_count, d_output_counter, sizeof(int), cudaMemcpyDeviceToHost);

    // Free temporary GPU memory
    cudaFree(d_voxel_sum_x);
    cudaFree(d_voxel_sum_y);
    cudaFree(d_voxel_sum_z);
    cudaFree(d_voxel_sum_intensity);
    cudaFree(d_voxel_count);
    cudaFree(d_output_counter);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}
#endif

// CPU Reference Implementation for validation and cross-platform simulation
void run_cpu_voxel_downsampling(
    const std::vector<Point3D>& input_points,
    const VoxelGridConfig& config,
    std::vector<Point3D>& output_centroids,
    float& execution_time_ms
) {
    auto start_time = std::chrono::high_resolution_clock::now();

    struct AccCell {
        double sum_x = 0.0;
        double sum_y = 0.0;
        double sum_z = 0.0;
        double sum_intensity = 0.0;
        int count = 0;
    };

    std::unordered_map<size_t, AccCell> voxel_grid;
    voxel_grid.reserve(input_points.size() / 4);

    for (const auto& p : input_points) {
        if (p.x < config.min_bound.x || p.x >= config.max_bound.x ||
            p.y < config.min_bound.y || p.y >= config.max_bound.y ||
            p.z < config.min_bound.z || p.z >= config.max_bound.z) {
            continue;
        }

        int gx = static_cast<int>(std::floor((p.x - config.min_bound.x) * config.inv_voxel_size.x));
        int gy = static_cast<int>(std::floor((p.y - config.min_bound.y) * config.inv_voxel_size.y));
        int gz = static_cast<int>(std::floor((p.z - config.min_bound.z) * config.inv_voxel_size.z));

        size_t hash_idx = static_cast<size_t>(gx) + 
                          static_cast<size_t>(gy) * config.grid_dim.x + 
                          static_cast<size_t>(gz) * (config.grid_dim.x * config.grid_dim.y);

        auto& cell = voxel_grid[hash_idx];
        cell.sum_x += p.x;
        cell.sum_y += p.y;
        cell.sum_z += p.z;
        cell.sum_intensity += p.intensity;
        cell.count += 1;
    }

    output_centroids.clear();
    output_centroids.reserve(voxel_grid.size());

    for (const auto& kv : voxel_grid) {
        const auto& cell = kv.second;
        if (cell.count > 0) {
            double inv_c = 1.0 / cell.count;
            output_centroids.emplace_back(
                static_cast<float>(cell.sum_x * inv_c),
                static_cast<float>(cell.sum_y * inv_c),
                static_cast<float>(cell.sum_z * inv_c),
                static_cast<float>(cell.sum_intensity * inv_c)
            );
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    execution_time_ms = std::chrono::duration<float, std::milli>(end_time - start_time).count();
}
