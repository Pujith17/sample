# Makefile for LiDAR Point Cloud Voxel Downsampling (CUDA & CPU compilation)

CXX = g++
NVCC = nvcc

CXXFLAGS = -O3 -std=c++17 -Wall -x c++
NVCCFLAGS = -O3 -std=c++17 -arch=sm_80 -x cu

TARGET_CPU = lidar_voxel_cpu
TARGET_CUDA = lidar_voxel_cuda

SRCS = main.cu voxel_downsampling.cu

all: cpu

cpu: $(SRCS)
	$(CXX) $(CXXFLAGS) -DCPU_ONLY $(SRCS) -o $(TARGET_CPU)

cuda: $(SRCS)
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $(TARGET_CUDA)

clean:
	rm -f $(TARGET_CPU) $(TARGET_CUDA) *.o

.PHONY: all cpu cuda clean
