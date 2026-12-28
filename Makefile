CXX       ?= g++
NVCC      ?= nvcc
CUDA_ARCH ?= sm_87

CXXFLAGS  := -std=c++17 -O3 -Wall -Wextra -Iinclude
NVCCFLAGS := -std=c++17 -O3 -arch=$(CUDA_ARCH) -Iinclude -Xcompiler "-Wall -Wextra"

BUILD_DIR := build
BIN_DIR   := bin

BENCH_BIN := $(BIN_DIR)/polygrid_bench
TEST_BIN  := $(BIN_DIR)/test_determinism

.PHONY: all test bench ncu linecount proof clean

all: test $(BENCH_BIN)

$(BUILD_DIR) $(BIN_DIR):
	@mkdir -p $@

$(TEST_BIN): src/test_determinism.cpp include/polygrid_types.hpp include/polygrid_index.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) src/test_determinism.cpp -o $@

test: $(TEST_BIN)
	./$(TEST_BIN)

$(BUILD_DIR)/cpu_reference.o: src/cpu_reference.cpp include/wave_metrics.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/bench_runner.o: src/bench_runner.cpp include/wave_metrics.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/kernel_cart.o: src/kernel_cart.cu include/wave_metrics.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/kernel_poly.o: src/kernel_poly.cu include/wave_metrics.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BENCH_BIN): $(BUILD_DIR)/bench_runner.o $(BUILD_DIR)/cpu_reference.o \
              $(BUILD_DIR)/kernel_cart.o $(BUILD_DIR)/kernel_poly.o | $(BIN_DIR)
	$(NVCC) -arch=$(CUDA_ARCH) $^ -o $@

bench: $(BENCH_BIN)
	./$(BENCH_BIN)

ncu: $(BENCH_BIN)
	ncu --metrics lts__t_bytes.sum,lts__t_sector_hit_rate.pct,sm__warps_active.avg.pct_of_peak_sustained_active \
	    ./$(BENCH_BIN) --quick

proof:
	lean proofs/PolyGridProof.lean

linecount:
	@wc -l include/*.hpp src/*.cpp src/*.cu proofs/*.lean
	@err=0; for f in include/*.hpp src/*.cpp src/*.cu proofs/*.lean; do \
	  c=$$(wc -l < "$$f"); \
	  if [ "$$c" -gt 215 ]; then printf "FAIL: %s has %d lines (>215)\n" "$$f" "$$c"; err=1; fi; \
	done; \
	if [ "$$err" -eq 0 ]; then echo "[PASS] All source and proof files <= 215 lines"; fi; exit $$err

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR)
