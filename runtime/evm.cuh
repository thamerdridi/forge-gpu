// EVM semantics for generated Forge-GPU kernels. One thread runs one case.

typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;

// Limb 0 holds the least significant bits.
struct Word {
    u32 limb[8];
};

enum Status : u32 {
    STATUS_RETURN = 1,
    STATUS_REVERT = 2,
    STATUS_OVERFLOW = 3,
    STATUS_UNSUPPORTED = 4,
};

#define OUTPUT_CAPACITY 256

struct CaseResult {
    u32 status;
    u32 output_size;
    u8 output[OUTPUT_CAPACITY];
};

struct Context {
    const u8* calldata;
    u32 calldata_size;
    u8* memory;
    u32 memory_size;
    u32 memory_capacity;
    bool halted;
    u32 status;
    u32 output_offset;
    u32 output_size;
};

__device__ Word word(u32 l0, u32 l1, u32 l2, u32 l3, u32 l4, u32 l5, u32 l6, u32 l7) {
    Word result = {{l0, l1, l2, l3, l4, l5, l6, l7}};
    return result;
}

__device__ Word word_zero() { return word(0, 0, 0, 0, 0, 0, 0, 0); }

__device__ Word word_from_u32(u32 value) { return word(value, 0, 0, 0, 0, 0, 0, 0); }

__device__ bool is_zero(const Word& value) {
    u32 any = 0;
    for (int index = 0; index < 8; ++index) any |= value.limb[index];
    return any == 0;
}

__device__ bool is_equal(const Word& left, const Word& right) {
    u32 difference = 0;
    for (int index = 0; index < 8; ++index) difference |= left.limb[index] ^ right.limb[index];
    return difference == 0;
}

__device__ bool fits_u32(const Word& value) {
    u32 high = 0;
    for (int index = 1; index < 8; ++index) high |= value.limb[index];
    return high == 0;
}

__device__ bool less_than(const Word& left, const Word& right) {
    for (int index = 7; index >= 0; --index) {
        if (left.limb[index] != right.limb[index]) return left.limb[index] < right.limb[index];
    }
    return false;
}

__device__ bool signed_less_than(const Word& left, const Word& right) {
    u32 left_negative = left.limb[7] >> 31;
    u32 right_negative = right.limb[7] >> 31;
    if (left_negative != right_negative) return left_negative > right_negative;
    return less_than(left, right);
}

__device__ Word evm_add(Word left, Word right) {
    Word result;
    u64 carry = 0;
    for (int index = 0; index < 8; ++index) {
        u64 sum = (u64)left.limb[index] + right.limb[index] + carry;
        result.limb[index] = (u32)sum;
        carry = sum >> 32;
    }
    return result;
}

__device__ Word evm_sub(Word left, Word right) {
    Word result;
    u64 borrow = 0;
    for (int index = 0; index < 8; ++index) {
        u64 difference = (u64)left.limb[index] - right.limb[index] - borrow;
        result.limb[index] = (u32)difference;
        borrow = (difference >> 32) & 1;
    }
    return result;
}

__device__ Word evm_lt(Word left, Word right) { return word_from_u32(less_than(left, right)); }
__device__ Word evm_gt(Word left, Word right) { return word_from_u32(less_than(right, left)); }
__device__ Word evm_slt(Word left, Word right) { return word_from_u32(signed_less_than(left, right)); }
__device__ Word evm_sgt(Word left, Word right) { return word_from_u32(signed_less_than(right, left)); }
__device__ Word evm_eq(Word left, Word right) { return word_from_u32(is_equal(left, right)); }
__device__ Word evm_iszero(Word value) { return word_from_u32(is_zero(value)); }
__device__ Word evm_memoryguard(Word value) { return value; }

__device__ Word evm_and(Word left, Word right) {
    for (int index = 0; index < 8; ++index) left.limb[index] &= right.limb[index];
    return left;
}

__device__ Word evm_or(Word left, Word right) {
    for (int index = 0; index < 8; ++index) left.limb[index] |= right.limb[index];
    return left;
}

__device__ Word evm_xor(Word left, Word right) {
    for (int index = 0; index < 8; ++index) left.limb[index] ^= right.limb[index];
    return left;
}

__device__ Word evm_not(Word value) {
    for (int index = 0; index < 8; ++index) value.limb[index] = ~value.limb[index];
    return value;
}

__device__ Word evm_shl(Word shift, Word value) {
    Word result = word_zero();
    if (!fits_u32(shift) || shift.limb[0] >= 256) return result;
    int limbs = shift.limb[0] / 32;
    u32 bits = shift.limb[0] % 32;
    for (int index = 7; index >= limbs; --index) {
        result.limb[index] = value.limb[index - limbs] << bits;
        if (bits != 0 && index - limbs - 1 >= 0) result.limb[index] |= value.limb[index - limbs - 1] >> (32 - bits);
    }
    return result;
}

__device__ Word evm_shr(Word shift, Word value) {
    Word result = word_zero();
    if (!fits_u32(shift) || shift.limb[0] >= 256) return result;
    int limbs = shift.limb[0] / 32;
    u32 bits = shift.limb[0] % 32;
    for (int index = 0; index + limbs < 8; ++index) {
        result.limb[index] = value.limb[index + limbs] >> bits;
        if (bits != 0 && index + limbs + 1 < 8) result.limb[index] |= value.limb[index + limbs + 1] << (32 - bits);
    }
    return result;
}

__device__ void halt(Context& ctx, u32 status) {
    ctx.halted = true;
    ctx.status = status;
}

__device__ void evm_unsupported(Context& ctx) { halt(ctx, STATUS_UNSUPPORTED); }

// Expands memory to cover [offset, offset + size) and zeroes newly visible bytes.
__device__ bool memory_range(Context& ctx, const Word& offset, u32 size, u32& start) {
    u64 end = (u64)offset.limb[0] + size;
    if (!fits_u32(offset) || end > ctx.memory_capacity) {
        halt(ctx, STATUS_OVERFLOW);
        return false;
    }
    u32 rounded = (u32)((end + 31) / 32 * 32);
    for (u32 index = ctx.memory_size; index < rounded; ++index) ctx.memory[index] = 0;
    if (rounded > ctx.memory_size) ctx.memory_size = rounded;
    start = offset.limb[0];
    return true;
}

__device__ void evm_mstore(Context& ctx, Word offset, Word value) {
    u32 start;
    if (!memory_range(ctx, offset, 32, start)) return;
    for (int index = 0; index < 32; ++index) {
        ctx.memory[start + index] = (u8)(value.limb[7 - index / 4] >> (24 - 8 * (index % 4)));
    }
}

__device__ void evm_mload(Context& ctx, Word offset, Word& result) {
    u32 start;
    if (!memory_range(ctx, offset, 32, start)) return;
    result = word_zero();
    for (int index = 0; index < 32; ++index) {
        result.limb[7 - index / 4] |= (u32)ctx.memory[start + index] << (24 - 8 * (index % 4));
    }
}

__device__ void evm_calldataload(Context& ctx, Word offset, Word& result) {
    result = word_zero();
    if (!fits_u32(offset)) return;
    for (int index = 0; index < 32; ++index) {
        u64 position = (u64)offset.limb[0] + index;
        u32 byte = position < ctx.calldata_size ? ctx.calldata[position] : 0;
        result.limb[7 - index / 4] |= byte << (24 - 8 * (index % 4));
    }
}

__device__ void evm_calldatasize(Context& ctx, Word& result) { result = word_from_u32(ctx.calldata_size); }

__device__ void evm_callvalue(Context& ctx, Word& result) { result = word_zero(); }

__device__ void finish(Context& ctx, u32 status, const Word& offset, const Word& size) {
    if (!is_zero(size)) {
        u32 start;
        if (!fits_u32(size)) {
            halt(ctx, STATUS_OVERFLOW);
            return;
        }
        if (!memory_range(ctx, offset, size.limb[0], start)) return;
        ctx.output_offset = start;
        ctx.output_size = size.limb[0];
    }
    halt(ctx, status);
}

__device__ void evm_return(Context& ctx, Word offset, Word size) { finish(ctx, STATUS_RETURN, offset, size); }
__device__ void evm_revert(Context& ctx, Word offset, Word size) { finish(ctx, STATUS_REVERT, offset, size); }
__device__ void evm_stop(Context& ctx) { halt(ctx, STATUS_RETURN); }

__device__ void forge_gpu_test(Context& ctx);

extern "C" __global__ void forge_gpu_kernel(const u8* calldata, u32 calldata_stride, const u32* calldata_sizes,
                                            u32 case_count, u8* memory, u32 memory_capacity, CaseResult* results) {
    u32 index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= case_count) return;
    Context ctx;
    ctx.calldata = calldata + (u64)index * calldata_stride;
    ctx.calldata_size = calldata_sizes[index];
    ctx.memory = memory + (u64)index * memory_capacity;
    ctx.memory_size = 0;
    ctx.memory_capacity = memory_capacity;
    ctx.halted = false;
    ctx.status = STATUS_RETURN;
    ctx.output_offset = 0;
    ctx.output_size = 0;
    forge_gpu_test(ctx);
    CaseResult& result = results[index];
    if (ctx.output_size > OUTPUT_CAPACITY) ctx.status = STATUS_OVERFLOW;
    result.status = ctx.status;
    result.output_size = ctx.status == STATUS_OVERFLOW ? 0 : ctx.output_size;
    for (u32 offset = 0; offset < result.output_size; ++offset) {
        result.output[offset] = ctx.memory[ctx.output_offset + offset];
    }
}
