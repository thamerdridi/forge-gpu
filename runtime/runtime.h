// C ABI between the Rust host and the C++ CUDA runtime.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FORGE_GPU_SCHEMA_VERSION 2
#define FORGE_GPU_OK 0
#define FORGE_GPU_ERROR 1

typedef struct ForgeGpuModule ForgeGpuModule;

// One batch of cases. Rust keeps every buffer alive until the launch returns.
typedef struct ForgeGpuBatch {
    uint32_t schema_version;
    uint32_t case_count;
    uint32_t calldata_stride;
    uint32_t memory_capacity;
    uint32_t result_size;
    uint32_t world_size;
    const uint8_t* world;
    const uint8_t* calldata;
    const uint32_t* calldata_sizes;
    uint8_t* results;
} ForgeGpuBatch;

#ifdef __cplusplus
static_assert(sizeof(ForgeGpuBatch) == 56);
#endif

int forge_gpu_module_create(const char* source, ForgeGpuModule** module, char* error, size_t error_capacity);
int forge_gpu_module_launch(ForgeGpuModule* module, const ForgeGpuBatch* batch, char* error, size_t error_capacity);
void forge_gpu_module_destroy(ForgeGpuModule* module);

#ifdef __cplusplus
}
#endif
