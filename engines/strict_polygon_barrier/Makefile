BUILD_DIR ?= build
JOBS ?= $(shell nproc)

.PHONY: all build test clean

all: build

build:
	cmake -S . -B "$(BUILD_DIR)" -DCMAKE_BUILD_TYPE=Release
	cmake --build "$(BUILD_DIR)" --parallel $(JOBS)

test: build
	ctest --test-dir "$(BUILD_DIR)" --output-on-failure

clean:
	cmake --build "$(BUILD_DIR)" --target clean
