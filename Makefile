CXX      ?= g++
CC       ?= gcc
CXXFLAGS ?= -O3 -march=native -g -std=c++20 -Wall -Wextra
CFLAGS   ?= -O3 -march=native -g -std=gnu99 -w
G500     := third_party/graph500
CPPFLAGS += -Iinclude -I$(G500)

LIB := $(addprefix build/,generator.o csr.o bfs_serial.o algorithms.o validation.o \
         g500_graph_generator.o g500_make_graph.o g500_splittable_mrg.o g500_utils.o)

all: bfs test_validation

bfs: build/main.o $(LIB)
	$(CXX) $(CXXFLAGS) -fopenmp $^ -o $@
test_validation: build/test_validation.o $(LIB)
	$(CXX) $(CXXFLAGS) -fopenmp $^ -o $@

build/%.o: src/%.cpp include/graph.hpp include/bfs.hpp include/benchmark.hpp | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -fopenmp -c $< -o $@
build/%.o: tests/%.cpp include/graph.hpp include/bfs.hpp include/benchmark.hpp | build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -fopenmp -c $< -o $@
# The generator is built without OpenMP; generator.cpp parallelises over edge ranges.
build/g500_%.o: $(G500)/%.c | build
	$(CC) $(CFLAGS) -I$(G500) -c $< -o $@
build:
	mkdir -p $@

golden: bfs
	scripts/make_golden.sh
verify: all
	scripts/verify.sh
clean:
	rm -rf build bfs test_validation

.PHONY: all golden verify clean
