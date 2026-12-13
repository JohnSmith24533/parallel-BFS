# make            CPU versions (V0-V4) and unit tests
# make cuda       bfs_cuda: the same driver plus the GPU versions
# make mpi        bfs_mpi: MPI + OpenMP version
# make verify | verify-cuda | verify-mpi   correctness gates, run before any benchmark
CXX      ?= g++
CC       ?= gcc
NVCC     ?= /opt/nvidia/cuda/bin/nvcc
# /opt/openmpi has no InfiniBand transport here; HPC-X (Open MPI 4.1 + UCX) does.
HPCX     ?= /opt/nvidia/hpc_sdk/Linux_x86_64/26.3/comm_libs/13.1/hpcx/hpcx-2.25.1
MPICXX   ?= OMPI_CXX=$(CXX) OPAL_PREFIX=$(HPCX)/ompi $(HPCX)/ompi/bin/mpicxx
CXXFLAGS ?= -O3 -march=native -g -std=c++20 -Wall -Wextra
CFLAGS   ?= -O3 -march=native -g -std=gnu99 -w
NVFLAGS  ?= -O3 -std=c++20 -arch=sm_70 -Wno-deprecated-gpu-targets
G500     := third_party/graph500
CPPFLAGS += -Iinclude -I$(G500)

HDR  := $(wildcard include/*.hpp)
BASE := $(addprefix build/,generator.o csr.o validation.o golden.o \
          g500_graph_generator.o g500_make_graph.o g500_splittable_mrg.o g500_utils.o)
CPU  := $(addprefix build/,bfs_serial.o bfs_omp.o bfs_local.o bfs_edge.o bfs_direction.o)
GPU  := build/bfs_cuda.o build/algorithms_cuda.o
CUDA_LINK = -L$(dir $(NVCC))../lib64 -lcudart_static -ldl -lrt -lpthread

all: bfs test_validation
cuda: bfs_cuda test_validation_cuda
mpi: bfs_mpi

bfs: build/main.o build/algorithms.o $(CPU) $(BASE)
	$(CXX) $(CXXFLAGS) -fopenmp $^ -o $@
test_validation: build/test_validation.o build/algorithms.o $(CPU) $(BASE)
	$(CXX) $(CXXFLAGS) -fopenmp $^ -o $@
bfs_cuda: build/main.o $(GPU) $(CPU) $(BASE)
	$(CXX) $(CXXFLAGS) -fopenmp $^ -o $@ $(CUDA_LINK)
test_validation_cuda: build/test_validation.o $(GPU) $(CPU) $(BASE)
	$(CXX) $(CXXFLAGS) -fopenmp $^ -o $@ $(CUDA_LINK)
bfs_mpi: build/main_mpi.o build/bfs_mpi.o $(BASE)
	$(MPICXX) $(CXXFLAGS) -fopenmp $^ -o $@

build/%_mpi.o: src/%_mpi.cpp $(HDR) | build
	$(MPICXX) $(CXXFLAGS) $(CPPFLAGS) -fopenmp -c $< -o $@
build/%.o: src/%.cpp $(HDR) | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -fopenmp -c $< -o $@
build/%.o: tests/%.cpp $(HDR) | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -fopenmp -c $< -o $@
build/algorithms_cuda.o: src/algorithms.cpp $(HDR) | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -DWITH_CUDA -fopenmp -c $< -o $@
build/bfs_cuda.o: src/bfs_cuda.cu $(HDR) | build
	$(NVCC) $(NVFLAGS) -Iinclude -Xcompiler -fopenmp -c $< -o $@
# The generator is built without OpenMP; generator.cpp parallelises over edge ranges.
build/g500_%.o: $(G500)/%.c | build
	$(CC) $(CFLAGS) -I$(G500) -c $< -o $@
build:
	mkdir -p $@

golden: bfs
	python3 tests/golden_ref.py
verify: all
	scripts/verify.sh cpu
verify-cuda: cuda
	scripts/verify.sh cuda
verify-mpi: mpi
	scripts/verify.sh mpi
clean:
	rm -rf build bfs test_validation bfs_cuda test_validation_cuda bfs_mpi

.PHONY: all cuda mpi golden verify verify-cuda verify-mpi clean
