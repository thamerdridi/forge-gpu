#include "runtime.h"

#include <cuda.h>
#include <nvrtc.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct ForgeGpuModule {
    CUdevice device = 0;
    CUcontext context = nullptr;
    CUmodule module = nullptr;
    CUfunction kernel = nullptr;
    uint32_t case_size = 0;

    ~ForgeGpuModule() {
        if (module) cuModuleUnload(module);
        if (context) cuDevicePrimaryCtxRelease(device);
    }
};

namespace {

struct OutOfMemory : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void check(CUresult result, const char* call) {
    if (result == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorString(result, &message);
    std::string text = std::string(call) + ": " + (message ? message : "unknown CUDA error");
    if (result == CUDA_ERROR_OUT_OF_MEMORY) throw OutOfMemory(text);
    throw std::runtime_error(text);
}

void check(nvrtcResult result, const char* call) {
    if (result != NVRTC_SUCCESS) throw std::runtime_error(std::string(call) + ": " + nvrtcGetErrorString(result));
}

#define CHECK(call) check(call, #call)

int fail(const std::exception& exception, char* error, size_t capacity) {
    if (capacity > 0) {
        std::strncpy(error, exception.what(), capacity - 1);
        error[capacity - 1] = '\0';
    }
    return FORGE_GPU_ERROR;
}

// Covers MAXIMUM_DEPTH nested frames in evm.cuh.
constexpr size_t STACK_SIZE = 24 * 1024;

struct Program {
    nvrtcProgram handle = nullptr;
    ~Program() { nvrtcDestroyProgram(&handle); }
};

struct DeviceBuffer {
    CUdeviceptr pointer = 0;
    explicit DeviceBuffer(size_t size) { CHECK(cuMemAlloc(&pointer, std::max<size_t>(size, 1))); }
    ~DeviceBuffer() { cuMemFree(pointer); }
};

const char* const COMPILE_OPTION = "--std=c++17";

std::string architecture() {
    CHECK(cuInit(0));
    CUdevice device = 0;
    CHECK(cuDeviceGet(&device, 0));
    int major = 0;
    int minor = 0;
    CHECK(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
    CHECK(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
    return "sm_" + std::to_string(major) + std::to_string(minor);
}

}  // namespace

extern "C" int forge_gpu_target(char* target, size_t target_capacity, char* error, size_t error_capacity) {
    try {
        int major = 0;
        int minor = 0;
        CHECK(nvrtcVersion(&major, &minor));
        std::string value =
            architecture() + " nvrtc-" + std::to_string(major) + "." + std::to_string(minor) + " " + COMPILE_OPTION;
        if (value.size() >= target_capacity) throw std::runtime_error("target buffer too small");
        std::memcpy(target, value.c_str(), value.size() + 1);
        return FORGE_GPU_OK;
    } catch (const std::exception& exception) {
        return fail(exception, error, error_capacity);
    }
}

extern "C" int forge_gpu_device(char* name, size_t name_capacity, int* driver_version, char* error,
                                size_t error_capacity) {
    try {
        CHECK(cuInit(0));
        CUdevice device = 0;
        CHECK(cuDeviceGet(&device, 0));
        CHECK(cuDeviceGetName(name, int(name_capacity), device));
        CHECK(cuDriverGetVersion(driver_version));
        return FORGE_GPU_OK;
    } catch (const std::exception& exception) {
        return fail(exception, error, error_capacity);
    }
}

extern "C" int forge_gpu_compile(const char* source, uint8_t** cubin, size_t* cubin_size, char* error,
                                 size_t error_capacity) {
    try {
        Program program;
        CHECK(nvrtcCreateProgram(&program.handle, source, "forge_gpu.cu", 0, nullptr, nullptr));
        std::string gpu_architecture = "--gpu-architecture=" + architecture();
        const char* options[] = {gpu_architecture.c_str(), COMPILE_OPTION};
        if (nvrtcCompileProgram(program.handle, 2, options) != NVRTC_SUCCESS) {
            size_t log_size = 0;
            CHECK(nvrtcGetProgramLogSize(program.handle, &log_size));
            std::string log(log_size, '\0');
            CHECK(nvrtcGetProgramLog(program.handle, log.data()));
            throw std::runtime_error("NVRTC compilation failed:\n" + log);
        }
        CHECK(nvrtcGetCUBINSize(program.handle, cubin_size));
        std::unique_ptr<uint8_t[]> bytes(new uint8_t[*cubin_size]);
        CHECK(nvrtcGetCUBIN(program.handle, reinterpret_cast<char*>(bytes.get())));
        *cubin = bytes.release();
        return FORGE_GPU_OK;
    } catch (const std::exception& exception) {
        return fail(exception, error, error_capacity);
    }
}

extern "C" void forge_gpu_free(uint8_t* cubin) { delete[] cubin; }

extern "C" int forge_gpu_module_load(const uint8_t* cubin, size_t cubin_size, ForgeGpuModule** out, char* error,
                                     size_t error_capacity) {
    try {
        CHECK(cuInit(0));
        auto module = std::make_unique<ForgeGpuModule>();
        CHECK(cuDeviceGet(&module->device, 0));
        CHECK(cuDevicePrimaryCtxRetain(&module->context, module->device));
        CHECK(cuCtxSetCurrent(module->context));
        // cuModuleLoadData reads the ELF header for the size, so check the buffer holds one.
        if (cubin_size < 64) throw std::runtime_error("truncated cubin");
        CHECK(cuModuleLoadData(&module->module, cubin));
        CHECK(cuModuleGetFunction(&module->kernel, module->module, "forge_gpu_kernel"));
        CUdeviceptr case_size = 0;
        size_t case_size_bytes = 0;
        CHECK(cuModuleGetGlobal(&case_size, &case_size_bytes, module->module, "forge_gpu_case_size"));
        CHECK(cuMemcpyDtoH(&module->case_size, case_size, sizeof(uint32_t)));
        // Nested calls recurse through run_contract, so the compiler cannot bound the stack.
        CHECK(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, STACK_SIZE));
        *out = module.release();
        return FORGE_GPU_OK;
    } catch (const std::exception& exception) {
        return fail(exception, error, error_capacity);
    }
}

extern "C" int forge_gpu_module_memory(ForgeGpuModule* module, size_t* free_bytes, uint32_t* case_size, char* error,
                                       size_t error_capacity) {
    try {
        CHECK(cuCtxSetCurrent(module->context));
        size_t total = 0;
        CHECK(cuMemGetInfo(free_bytes, &total));
        *case_size = module->case_size;
        return FORGE_GPU_OK;
    } catch (const std::exception& exception) {
        return fail(exception, error, error_capacity);
    }
}

extern "C" int forge_gpu_module_launch(ForgeGpuModule* module, const ForgeGpuBatch* batch, char* error,
                                       size_t error_capacity) {
    try {
        if (batch->schema_version != FORGE_GPU_SCHEMA_VERSION) throw std::runtime_error("unsupported batch schema");
        if (batch->case_count == 0) return FORGE_GPU_OK;
        CHECK(cuCtxSetCurrent(module->context));

        size_t count = batch->case_count;
        DeviceBuffer world(batch->world_size);
        CHECK(cuMemcpyHtoD(world.pointer, batch->world, batch->world_size));
        DeviceBuffer calldata(count * batch->calldata_stride);
        DeviceBuffer calldata_sizes(count * sizeof(uint32_t));
        DeviceBuffer cases(count * module->case_size);
        DeviceBuffer memory(count * batch->memory_capacity);
        DeviceBuffer statuses(count);
        DeviceBuffer records(count * batch->record_size);
        DeviceBuffer record_count(sizeof(uint32_t));
        CHECK(cuMemsetD32(record_count.pointer, 0, 1));
        if (batch->calldata_stride != 0) {
            CHECK(cuMemcpyHtoD(calldata.pointer, batch->calldata, count * batch->calldata_stride));
        }
        CHECK(cuMemcpyHtoD(calldata_sizes.pointer, batch->calldata_sizes, count * sizeof(uint32_t)));

        int minimum_grid = 0;
        int block = 0;
        CHECK(cuOccupancyMaxPotentialBlockSize(&minimum_grid, &block, module->kernel, nullptr, 0, 0));
        unsigned grid = (batch->case_count + block - 1) / block;
        uint32_t calldata_stride = batch->calldata_stride;
        uint32_t case_count = batch->case_count;
        uint32_t memory_capacity = batch->memory_capacity;
        uint32_t record_all = batch->record_all;
        void* arguments[] = {&world.pointer,   &calldata.pointer, &calldata_stride,      &calldata_sizes.pointer,
                             &case_count,      &cases.pointer,    &memory.pointer,       &memory_capacity,
                             &statuses.pointer, &records.pointer, &record_count.pointer, &record_all};
        CHECK(cuLaunchKernel(module->kernel, grid, 1, 1, block, 1, 1, 0, nullptr, arguments, nullptr));
        CHECK(cuCtxSynchronize());
        CHECK(cuMemcpyDtoH(batch->record_count, record_count.pointer, sizeof(uint32_t)));
        CHECK(cuMemcpyDtoH(batch->statuses, statuses.pointer, count));
        CHECK(cuMemcpyDtoH(batch->records, records.pointer, size_t(*batch->record_count) * batch->record_size));
        return FORGE_GPU_OK;
    } catch (const OutOfMemory& exception) {
        fail(exception, error, error_capacity);
        return FORGE_GPU_OUT_OF_MEMORY;
    } catch (const std::exception& exception) {
        return fail(exception, error, error_capacity);
    }
}

extern "C" void forge_gpu_module_destroy(ForgeGpuModule* module) { delete module; }
