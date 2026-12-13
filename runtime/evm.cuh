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

__device__ bool is_negative(const Word& value) { return value.limb[7] >> 31; }

__device__ Word negate(const Word& value) { return evm_sub(word_zero(), value); }

__device__ Word absolute(const Word& value) { return is_negative(value) ? negate(value) : value; }

// Product of all limbs. The result has 16 limbs.
__device__ void multiply_wide(const Word& left, const Word& right, u32* product) {
    for (int index = 0; index < 16; ++index) product[index] = 0;
    for (int left_index = 0; left_index < 8; ++left_index) {
        u64 carry = 0;
        for (int right_index = 0; right_index < 8; ++right_index) {
            u64 sum = (u64)left.limb[left_index] * right.limb[right_index] + product[left_index + right_index] + carry;
            product[left_index + right_index] = (u32)sum;
            carry = sum >> 32;
        }
        product[left_index + 8] = (u32)carry;
    }
}

// Bit-serial long division of a numerator with `limbs` limbs by a nonzero divisor. The quotient
// keeps its low 256 bits, which is exact whenever the numerator has at most 8 limbs.
__device__ void divide(const u32* numerator, int limbs, const Word& divisor, Word& quotient, Word& remainder) {
    quotient = word_zero();
    remainder = word_zero();
    for (int bit = limbs * 32 - 1; bit >= 0; --bit) {
        u32 overflow = remainder.limb[7] >> 31;
        remainder = evm_shl(word_from_u32(1), remainder);
        remainder.limb[0] |= (numerator[bit / 32] >> (bit % 32)) & 1;
        if (overflow || !less_than(remainder, divisor)) {
            remainder = evm_sub(remainder, divisor);
            if (bit < 256) quotient.limb[bit / 32] |= 1u << (bit % 32);
        }
    }
}

__device__ Word evm_mul(Word left, Word right) {
    u32 product[16];
    multiply_wide(left, right, product);
    Word result;
    for (int index = 0; index < 8; ++index) result.limb[index] = product[index];
    return result;
}

__device__ Word evm_div(Word left, Word right) {
    Word quotient, remainder;
    if (is_zero(right)) return word_zero();
    divide(left.limb, 8, right, quotient, remainder);
    return quotient;
}

__device__ Word evm_mod(Word left, Word right) {
    Word quotient, remainder;
    if (is_zero(right)) return word_zero();
    divide(left.limb, 8, right, quotient, remainder);
    return remainder;
}

__device__ Word evm_sdiv(Word left, Word right) {
    if (is_zero(right)) return word_zero();
    Word quotient = evm_div(absolute(left), absolute(right));
    return is_negative(left) != is_negative(right) ? negate(quotient) : quotient;
}

__device__ Word evm_smod(Word left, Word right) {
    if (is_zero(right)) return word_zero();
    Word remainder = evm_mod(absolute(left), absolute(right));
    return is_negative(left) ? negate(remainder) : remainder;
}

__device__ Word evm_addmod(Word left, Word right, Word modulus) {
    if (is_zero(modulus)) return word_zero();
    u32 sum[9];
    u64 carry = 0;
    for (int index = 0; index < 8; ++index) {
        u64 value = (u64)left.limb[index] + right.limb[index] + carry;
        sum[index] = (u32)value;
        carry = value >> 32;
    }
    sum[8] = (u32)carry;
    Word quotient, remainder;
    divide(sum, 9, modulus, quotient, remainder);
    return remainder;
}

__device__ Word evm_mulmod(Word left, Word right, Word modulus) {
    if (is_zero(modulus)) return word_zero();
    u32 product[16];
    multiply_wide(left, right, product);
    Word quotient, remainder;
    divide(product, 16, modulus, quotient, remainder);
    return remainder;
}

__device__ Word evm_exp(Word base, Word exponent) {
    Word result = word_from_u32(1);
    for (int bit = 255; bit >= 0; --bit) {
        result = evm_mul(result, result);
        if ((exponent.limb[bit / 32] >> (bit % 32)) & 1) result = evm_mul(result, base);
    }
    return result;
}

__device__ Word evm_sar(Word shift, Word value) {
    bool negative = is_negative(value);
    if (!fits_u32(shift) || shift.limb[0] >= 256) return negative ? evm_not(word_zero()) : word_zero();
    Word result = evm_shr(shift, value);
    if (negative) result = evm_or(result, evm_not(evm_shr(shift, evm_not(word_zero()))));
    return result;
}

__device__ Word evm_signextend(Word size, Word value) {
    if (!fits_u32(size) || size.limb[0] >= 31) return value;
    u32 bit = size.limb[0] * 8 + 7;
    Word mask = evm_sub(evm_shl(word_from_u32(bit + 1), word_from_u32(1)), word_from_u32(1));
    bool negative = (value.limb[bit / 32] >> (bit % 32)) & 1;
    return negative ? evm_or(value, evm_not(mask)) : evm_and(value, mask);
}

__device__ Word evm_byte(Word index, Word value) {
    if (!fits_u32(index) || index.limb[0] >= 32) return word_zero();
    u32 position = 31 - index.limb[0];
    return word_from_u32((value.limb[position / 4] >> (8 * (position % 4))) & 0xff);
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
