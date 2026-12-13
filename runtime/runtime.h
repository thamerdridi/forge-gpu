// C ABI between the Rust host and the C++ CUDA runtime.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FORGE_GPU_SCHEMA_VERSION 3
#define FORGE_GPU_OK 0
#define FORGE_GPU_ERROR 1
// A device allocation failed. Nothing ran, so the same cases can run again in smaller batches.
#define FORGE_GPU_OUT_OF_MEMORY 2

typedef struct ForgeGpuModule ForgeGpuModule;

// One batch of cases. Rust keeps every buffer alive until the launch returns. The launch writes
// one status byte per case into statuses, and up to case_count records into records, in any
// order. A record starts with the case index in the batch.
typedef struct ForgeGpuBatch {
    uint32_t schema_version;
    uint32_t case_count;
    uint32_t calldata_stride;
    uint32_t memory_capacity;
    uint32_t record_size;
    uint32_t world_size;
    // Nonzero to write a record for every case, also for passes and rejects.
    uint32_t record_all;
    const uint8_t* world;
    const uint8_t* calldata;
    const uint32_t* calldata_sizes;
    uint8_t* statuses;
    uint8_t* records;
    uint32_t* record_count;
} ForgeGpuBatch;

#ifdef __cplusplus
static_assert(sizeof(ForgeGpuBatch) == 80);
#endif

// Writes the compilation target, for example "sm_86 nvrtc-12.0 --std=c++17". A cubin built for one
// target string is valid for every device and toolkit with the same string.
int forge_gpu_target(char* target, size_t target_capacity, char* error, size_t error_capacity);
// Writes the name of device 0 and the CUDA driver version.
int forge_gpu_device(char* name, size_t name_capacity, int* driver_version, char* error, size_t error_capacity);
// Compiles source to a cubin. Release the cubin with forge_gpu_free.
int forge_gpu_compile(const char* source, uint8_t** cubin, size_t* cubin_size, char* error, size_t error_capacity);
void forge_gpu_free(uint8_t* cubin);
int forge_gpu_module_load(const uint8_t* cubin, size_t cubin_size, ForgeGpuModule** module, char* error,
                          size_t error_capacity);
// Free device memory, and the device bytes of the shared state of one case.
int forge_gpu_module_memory(ForgeGpuModule* module, size_t* free_bytes, uint32_t* case_size, char* error,
                            size_t error_capacity);
int forge_gpu_module_launch(ForgeGpuModule* module, const ForgeGpuBatch* batch, char* error, size_t error_capacity);
void forge_gpu_module_destroy(ForgeGpuModule* module);

#ifdef __cplusplus
}
#endif
