// EVM semantics for generated Forge-GPU kernels. One thread runs one case.
// Large builtins are __noinline__: inlining them at every call site makes NVRTC compilation ten
// times slower.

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
    // An exceptional halt. It fails a nested call with empty output. At the top level Forge
    // reports the reason, so the case is replayed on the CPU.
    STATUS_INVALID = 5,
    // A top-level revert with MAGIC_ASSUME. Only the per-case status array uses it.
    STATUS_REJECT = 6,
};

#define OUTPUT_CAPACITY 256
#define STORAGE_CAPACITY 32
#define JOURNAL_CAPACITY 64
#define RETURNDATA_CAPACITY 1024
#define BALANCE_CAPACITY 8
// Each nested frame takes about 3 KB of the device stack, see STACK_SIZE in runtime.cpp.
#define MAXIMUM_DEPTH 4

struct CaseResult {
    u32 id;
    u32 status;
    u32 output_size;
    u8 output[OUTPUT_CAPACITY];
};
static_assert(sizeof(CaseResult) == 268);

struct Account {
    Word address;
    Word balance;
    Word nonce;
    Word code_hash;
    Word code_size;
};

struct StorageEntry {
    Word address;
    Word slot;
    Word value;
};

// The immutable post-setup world. Accounts sorted by address and storage sorted by address and
// slot follow the header.
struct World {
    Word address;
    Word caller;
    Word origin;
    Word timestamp;
    Word number;
    Word chain_id;
    Word base_fee;
    Word coinbase;
    Word gas_limit;
    Word prevrandao;
    Word gas_price;
    Word account_count;
    Word storage_count;
};

struct JournalEntry {
    u32 index;
    Word previous;
};

struct BalanceEntry {
    Word address;
    Word balance;
};

// A prank set by the frame at its depth. It applies to the calls of that frame.
struct Prank {
    bool active;
    bool single_call;
    bool used;
    Word prank_caller;
    Word new_caller;
};

// State shared by every call frame of one case.
struct Case {
    // Writes of this case. An entry hides the base value of its key, also when it holds zero.
    StorageEntry overlay[STORAGE_CAPACITY];
    u32 overlay_count;
    // Previous values of overlay entries changed inside a nested call, for rollback.
    JournalEntry journal[JOURNAL_CAPACITY];
    u32 journal_count;
    // Output of the last nested call. Only the frame that made the call reads it.
    u8 returndata[RETURNDATA_CAPACITY];
    // Cheatcode state. Like in Forge, a revert does not undo it.
    BalanceEntry balances[BALANCE_CAPACITY];
    u32 balance_count;
    Word timestamp;
    Prank pranks[MAXIMUM_DEPTH];
};

extern "C" __device__ u32 forge_gpu_case_size = sizeof(Case);

// One call frame. A nested frame uses the memory above the memory of its parent.
struct Context {
    const World* world;
    Case* state;
    Word address;
    Word caller;
    bool is_static;
    u32 depth;
    const u8* calldata;
    u32 calldata_size;
    u8* memory;
    u32 memory_size;
    u32 memory_capacity;
    u32 returndata_size;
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

__device__ __noinline__ Word evm_shl(Word shift, Word value) {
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

__device__ __noinline__ Word evm_shr(Word shift, Word value) {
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
__device__ __noinline__ void multiply_wide(const Word& left, const Word& right, u32* product) {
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
__device__ __noinline__ void divide(const u32* numerator, int limbs, const Word& divisor, Word& quotient, Word& remainder) {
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

__device__ __noinline__ Word evm_mul(Word left, Word right) {
    u32 product[16];
    multiply_wide(left, right, product);
    Word result;
    for (int index = 0; index < 8; ++index) result.limb[index] = product[index];
    return result;
}

__device__ __noinline__ Word evm_div(Word left, Word right) {
    Word quotient, remainder;
    if (is_zero(right)) return word_zero();
    divide(left.limb, 8, right, quotient, remainder);
    return quotient;
}

__device__ __noinline__ Word evm_mod(Word left, Word right) {
    Word quotient, remainder;
    if (is_zero(right)) return word_zero();
    divide(left.limb, 8, right, quotient, remainder);
    return remainder;
}

__device__ __noinline__ Word evm_sdiv(Word left, Word right) {
    if (is_zero(right)) return word_zero();
    Word quotient = evm_div(absolute(left), absolute(right));
    return is_negative(left) != is_negative(right) ? negate(quotient) : quotient;
}

__device__ __noinline__ Word evm_smod(Word left, Word right) {
    if (is_zero(right)) return word_zero();
    Word remainder = evm_mod(absolute(left), absolute(right));
    return is_negative(left) ? negate(remainder) : remainder;
}

__device__ __noinline__ Word evm_addmod(Word left, Word right, Word modulus) {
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

__device__ __noinline__ Word evm_mulmod(Word left, Word right, Word modulus) {
    if (is_zero(modulus)) return word_zero();
    u32 product[16];
    multiply_wide(left, right, product);
    Word quotient, remainder;
    divide(product, 16, modulus, quotient, remainder);
    return remainder;
}

__device__ __noinline__ Word evm_exp(Word base, Word exponent) {
    Word result = word_from_u32(1);
    for (int bit = 255; bit >= 0; --bit) {
        result = evm_mul(result, result);
        if ((exponent.limb[bit / 32] >> (bit % 32)) & 1) result = evm_mul(result, base);
    }
    return result;
}

__device__ __noinline__ Word evm_sar(Word shift, Word value) {
    bool negative = is_negative(value);
    if (!fits_u32(shift) || shift.limb[0] >= 256) return negative ? evm_not(word_zero()) : word_zero();
    Word result = evm_shr(shift, value);
    if (negative) result = evm_or(result, evm_not(evm_shr(shift, evm_not(word_zero()))));
    return result;
}

__device__ __noinline__ Word evm_signextend(Word size, Word value) {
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

// Expands memory to cover [offset, offset + size) and zeroes newly visible bytes. A zero-size
// access never expands memory, whatever its offset.
__device__ __noinline__ bool memory_range(Context& ctx, const Word& offset, u32 size, u32& start) {
    start = 0;
    if (size == 0) return true;
    u64 rounded = ((u64)offset.limb[0] + size + 31) / 32 * 32;
    if (!fits_u32(offset) || rounded > ctx.memory_capacity) {
        halt(ctx, STATUS_OVERFLOW);
        return false;
    }
    for (u32 index = ctx.memory_size; index < rounded; ++index) ctx.memory[index] = 0;
    if (rounded > ctx.memory_size) ctx.memory_size = (u32)rounded;
    start = offset.limb[0];
    return true;
}

// Reads a size operand. A size beyond the memory bound stops the case for CPU replay.
__device__ bool memory_size_operand(Context& ctx, const Word& size, u32& result) {
    result = size.limb[0];
    if (fits_u32(size)) return true;
    halt(ctx, STATUS_OVERFLOW);
    return false;
}

__device__ __noinline__ void evm_mstore(Context& ctx, Word offset, Word value) {
    u32 start;
    if (!memory_range(ctx, offset, 32, start)) return;
    for (int index = 0; index < 32; ++index) {
        ctx.memory[start + index] = (u8)(value.limb[7 - index / 4] >> (24 - 8 * (index % 4)));
    }
}

__device__ __noinline__ void evm_mload(Context& ctx, Word offset, Word& result) {
    u32 start;
    if (!memory_range(ctx, offset, 32, start)) return;
    result = word_zero();
    for (int index = 0; index < 32; ++index) {
        result.limb[7 - index / 4] |= (u32)ctx.memory[start + index] << (24 - 8 * (index % 4));
    }
}

__device__ __noinline__ void evm_calldataload(Context& ctx, Word offset, Word& result) {
    result = word_zero();
    if (!fits_u32(offset)) return;
    for (int index = 0; index < 32; ++index) {
        u64 position = (u64)offset.limb[0] + index;
        u32 byte = position < ctx.calldata_size ? ctx.calldata[position] : 0;
        result.limb[7 - index / 4] |= byte << (24 - 8 * (index % 4));
    }
}

__constant__ u64 KECCAK_ROUND_CONSTANTS[24] = {
    0x0000000000000001ull, 0x0000000000008082ull, 0x800000000000808aull, 0x8000000080008000ull,
    0x000000000000808bull, 0x0000000080000001ull, 0x8000000080008081ull, 0x8000000000008009ull,
    0x000000000000008aull, 0x0000000000000088ull, 0x0000000080008009ull, 0x000000008000000aull,
    0x000000008000808bull, 0x800000000000008bull, 0x8000000000008089ull, 0x8000000000008003ull,
    0x8000000000008002ull, 0x8000000000000080ull, 0x000000000000800aull, 0x800000008000000aull,
    0x8000000080008081ull, 0x8000000000008080ull, 0x0000000080000001ull, 0x8000000080008008ull};
__constant__ int KECCAK_ROTATIONS[24] = {1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14,
                                         27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44};
__constant__ int KECCAK_LANES[24] = {10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4,
                                     15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1};

__device__ u64 rotate_left(u64 value, int shift) { return (value << shift) | (value >> (64 - shift)); }

__device__ __noinline__ void keccak_permute(u64* state) {
    u64 columns[5];
    for (int round = 0; round < 24; ++round) {
        for (int column = 0; column < 5; ++column) {
            columns[column] = state[column] ^ state[column + 5] ^ state[column + 10] ^ state[column + 15] ^
                              state[column + 20];
        }
        for (int column = 0; column < 5; ++column) {
            u64 mixed = columns[(column + 4) % 5] ^ rotate_left(columns[(column + 1) % 5], 1);
            for (int row = 0; row < 25; row += 5) state[row + column] ^= mixed;
        }
        u64 carried = state[1];
        for (int index = 0; index < 24; ++index) {
            int lane = KECCAK_LANES[index];
            u64 previous = state[lane];
            state[lane] = rotate_left(carried, KECCAK_ROTATIONS[index]);
            carried = previous;
        }
        for (int row = 0; row < 25; row += 5) {
            for (int column = 0; column < 5; ++column) columns[column] = state[row + column];
            for (int column = 0; column < 5; ++column) {
                state[row + column] ^= ~columns[(column + 1) % 5] & columns[(column + 2) % 5];
            }
        }
        state[0] ^= KECCAK_ROUND_CONSTANTS[round];
    }
}

// Ethereum Keccak-256 with rate 136 and the original 0x01 padding.
__device__ __noinline__ Word keccak(const u8* data, u32 length) {
    u64 state[25] = {0};
    u32 offset = 0;
    for (; length - offset >= 136; offset += 136) {
        for (u32 index = 0; index < 136; ++index) state[index / 8] ^= (u64)data[offset + index] << (8 * (index % 8));
        keccak_permute(state);
    }
    u32 remaining = length - offset;
    for (u32 index = 0; index < remaining; ++index) state[index / 8] ^= (u64)data[offset + index] << (8 * (index % 8));
    state[remaining / 8] ^= 0x01ull << (8 * (remaining % 8));
    state[135 / 8] ^= 0x80ull << (8 * (135 % 8));
    keccak_permute(state);
    Word result = word_zero();
    for (int index = 0; index < 32; ++index) {
        u32 byte = (state[index / 8] >> (8 * (index % 8))) & 0xff;
        result.limb[7 - index / 4] |= byte << (24 - 8 * (index % 4));
    }
    return result;
}

__device__ __noinline__ void evm_keccak256(Context& ctx, Word offset, Word size, Word& result) {
    u32 length, start;
    if (!memory_size_operand(ctx, size, length) || !memory_range(ctx, offset, length, start)) return;
    result = keccak(ctx.memory + start, length);
}

__device__ void evm_mstore8(Context& ctx, Word offset, Word value) {
    u32 start;
    if (memory_range(ctx, offset, 1, start)) ctx.memory[start] = (u8)value.limb[0];
}

__device__ __noinline__ void evm_calldatacopy(Context& ctx, Word destination, Word offset, Word size) {
    u32 length, start;
    if (!memory_size_operand(ctx, size, length) || !memory_range(ctx, destination, length, start)) return;
    for (u32 index = 0; index < length; ++index) {
        u64 position = (u64)offset.limb[0] + index;
        ctx.memory[start + index] = fits_u32(offset) && position < ctx.calldata_size ? ctx.calldata[position] : 0;
    }
}

__device__ __noinline__ void evm_mcopy(Context& ctx, Word destination, Word source, Word size) {
    u32 length, target, origin;
    if (!memory_size_operand(ctx, size, length) || !memory_range(ctx, source, length, origin) ||
        !memory_range(ctx, destination, length, target)) {
        return;
    }
    if (target < origin) {
        for (u32 index = 0; index < length; ++index) ctx.memory[target + index] = ctx.memory[origin + index];
    } else {
        for (u32 index = length; index > 0; --index) ctx.memory[target + index - 1] = ctx.memory[origin + index - 1];
    }
}

__device__ void evm_calldatasize(Context& ctx, Word& result) { result = word_from_u32(ctx.calldata_size); }

__device__ void evm_callvalue(Context& ctx, Word& result) { result = word_zero(); }

__device__ __noinline__ void finish(Context& ctx, u32 status, const Word& offset, const Word& size) {
    u32 length, start;
    if (!memory_size_operand(ctx, size, length) || !memory_range(ctx, offset, length, start)) return;
    ctx.output_offset = start;
    ctx.output_size = length;
    halt(ctx, status);
}

__device__ void evm_return(Context& ctx, Word offset, Word size) { finish(ctx, STATUS_RETURN, offset, size); }
__device__ void evm_revert(Context& ctx, Word offset, Word size) { finish(ctx, STATUS_REVERT, offset, size); }
__device__ void evm_stop(Context& ctx) { halt(ctx, STATUS_RETURN); }

__device__ Word address_of(Word value) {
    value.limb[5] = value.limb[6] = value.limb[7] = 0;
    return value;
}

__device__ __noinline__ const Account* find_account(const Context& ctx, const Word& address) {
    const Account* accounts = (const Account*)(ctx.world + 1);
    u32 count = ctx.world->account_count.limb[0];
    u32 low = 0;
    u32 high = count;
    while (low < high) {
        u32 middle = (low + high) / 2;
        if (less_than(accounts[middle].address, address)) low = middle + 1;
        else high = middle;
    }
    return low < count && is_equal(accounts[low].address, address) ? &accounts[low] : nullptr;
}

__device__ __noinline__ Word base_storage(const Context& ctx, const Word& address, const Word& slot) {
    const StorageEntry* storage =
        (const StorageEntry*)((const Account*)(ctx.world + 1) + ctx.world->account_count.limb[0]);
    u32 count = ctx.world->storage_count.limb[0];
    u32 low = 0;
    u32 high = count;
    while (low < high) {
        u32 middle = (low + high) / 2;
        const StorageEntry& entry = storage[middle];
        bool before = less_than(entry.address, address) ||
                      (is_equal(entry.address, address) && less_than(entry.slot, slot));
        if (before) low = middle + 1;
        else high = middle;
    }
    bool found = low < count && is_equal(storage[low].address, address) && is_equal(storage[low].slot, slot);
    return found ? storage[low].value : word_zero();
}

__device__ __noinline__ int find_overlay(const Context& ctx, const Word& slot) {
    const Case& state = *ctx.state;
    for (u32 index = 0; index < state.overlay_count; ++index) {
        if (is_equal(state.overlay[index].address, ctx.address) && is_equal(state.overlay[index].slot, slot)) return index;
    }
    return -1;
}

__device__ __noinline__ void evm_sload(Context& ctx, Word slot, Word& result) {
    int index = find_overlay(ctx, slot);
    result = index >= 0 ? ctx.state->overlay[index].value : base_storage(ctx, ctx.address, slot);
}

// A new entry needs no journal entry: a rollback drops the entries above its checkpoint.
__device__ __noinline__ void evm_sstore(Context& ctx, Word slot, Word value) {
    if (ctx.is_static) {
        halt(ctx, STATUS_INVALID);
        return;
    }
    Case& state = *ctx.state;
    int index = find_overlay(ctx, slot);
    if (index < 0) {
        if (state.overlay_count == STORAGE_CAPACITY) {
            halt(ctx, STATUS_OVERFLOW);
            return;
        }
        index = state.overlay_count++;
        state.overlay[index].address = ctx.address;
        state.overlay[index].slot = slot;
    } else if (ctx.depth > 0) {
        if (state.journal_count == JOURNAL_CAPACITY) {
            halt(ctx, STATUS_OVERFLOW);
            return;
        }
        state.journal[state.journal_count++] = {(u32)index, state.overlay[index].value};
    }
    state.overlay[index].value = value;
}

__device__ __noinline__ void rollback(Case& state, u32 overlay_count, u32 journal_count) {
    while (state.journal_count > journal_count) {
        const JournalEntry& entry = state.journal[--state.journal_count];
        if (entry.index < overlay_count) state.overlay[entry.index].value = entry.previous;
    }
    state.overlay_count = overlay_count;
}

__device__ void evm_address(Context& ctx, Word& result) { result = ctx.address; }
__device__ void evm_caller(Context& ctx, Word& result) { result = ctx.caller; }
__device__ void evm_origin(Context& ctx, Word& result) { result = ctx.world->origin; }
__device__ void evm_timestamp(Context& ctx, Word& result) { result = ctx.state->timestamp; }
__device__ void evm_number(Context& ctx, Word& result) { result = ctx.world->number; }
__device__ void evm_chainid(Context& ctx, Word& result) { result = ctx.world->chain_id; }
__device__ void evm_basefee(Context& ctx, Word& result) { result = ctx.world->base_fee; }
__device__ void evm_coinbase(Context& ctx, Word& result) { result = ctx.world->coinbase; }
__device__ void evm_gaslimit(Context& ctx, Word& result) { result = ctx.world->gas_limit; }
__device__ void evm_prevrandao(Context& ctx, Word& result) { result = ctx.world->prevrandao; }
__device__ void evm_gasprice(Context& ctx, Word& result) { result = ctx.world->gas_price; }

__device__ __noinline__ BalanceEntry* find_balance(const Context& ctx, const Word& address) {
    Case& state = *ctx.state;
    for (u32 index = 0; index < state.balance_count; ++index) {
        if (is_equal(state.balances[index].address, address)) return &state.balances[index];
    }
    return nullptr;
}

__device__ __noinline__ Word account_balance(const Context& ctx, const Word& address, const Account* account) {
    const BalanceEntry* dealt = find_balance(ctx, address);
    return dealt ? dealt->balance : account ? account->balance : word_zero();
}

__device__ void evm_balance(Context& ctx, Word address, Word& result) {
    address = address_of(address);
    result = account_balance(ctx, address, find_account(ctx, address));
}

__device__ void evm_selfbalance(Context& ctx, Word& result) { evm_balance(ctx, ctx.address, result); }

__device__ void evm_extcodesize(Context& ctx, Word address, Word& result) {
    const Account* account = find_account(ctx, address_of(address));
    result = account ? account->code_size : word_zero();
}

// Zero for a missing or empty account (EIP-1052 with the EIP-161 definition of empty).
// An account created by vm.deal has the hash of empty code.
__device__ void evm_extcodehash(Context& ctx, Word address, Word& result) {
    address = address_of(address);
    const Account* account = find_account(ctx, address);
    bool empty = is_zero(account_balance(ctx, address, account)) &&
                 (!account || (is_zero(account->nonce) && is_zero(account->code_size)));
    const Word empty_code_hash =
        word(0x5d85a470u, 0x7bfad804u, 0xca82273bu, 0xe500b653u, 0xdcc703c0u, 0x927e7db2u, 0x86f7233cu, 0xc5d24601u);
    result = empty ? word_zero() : account ? account->code_hash : empty_code_hash;
}

__device__ void evm_pop(Context& ctx, Word value) {}

__device__ void evm_invalid(Context& ctx) { halt(ctx, STATUS_INVALID); }

__device__ __noinline__ void emit_log(Context& ctx, const Word& offset, const Word& size) {
    if (ctx.is_static) {
        halt(ctx, STATUS_INVALID);
        return;
    }
    u32 length, start;
    if (memory_size_operand(ctx, size, length)) memory_range(ctx, offset, length, start);
}

__device__ void evm_log0(Context& ctx, Word offset, Word size) { emit_log(ctx, offset, size); }
__device__ void evm_log1(Context& ctx, Word offset, Word size, Word) { emit_log(ctx, offset, size); }
__device__ void evm_log2(Context& ctx, Word offset, Word size, Word, Word) { emit_log(ctx, offset, size); }
__device__ void evm_log3(Context& ctx, Word offset, Word size, Word, Word, Word) { emit_log(ctx, offset, size); }
__device__ void evm_log4(Context& ctx, Word offset, Word size, Word, Word, Word, Word) { emit_log(ctx, offset, size); }

__device__ void evm_returndatasize(Context& ctx, Word& result) { result = word_from_u32(ctx.returndata_size); }

__device__ __noinline__ void evm_returndatacopy(Context& ctx, Word destination, Word offset, Word size) {
    u32 length, start;
    if (!memory_size_operand(ctx, size, length)) return;
    if (!fits_u32(offset) || (u64)offset.limb[0] + length > ctx.returndata_size) {
        halt(ctx, STATUS_INVALID);
        return;
    }
    if (!memory_range(ctx, destination, length, start)) return;
    for (u32 index = 0; index < length; ++index) ctx.memory[start + index] = ctx.state->returndata[offset.limb[0] + index];
}

// The deepest prank at or above the given depth, like `Cheatcodes::get_prank` in Forge.
__device__ Prank* find_prank(Case& state, u32 depth) {
    for (u32 index = depth + 1; index > 0; --index) {
        if (state.pranks[index - 1].active) return &state.pranks[index - 1];
    }
    return nullptr;
}

// Runs a supported cheatcode in the frame of the call to the cheatcode address. Forge reverts on
// misuse with its own message, so misuse goes to CPU replay.
__device__ __noinline__ void cheatcode(Context& ctx) {
    const u32 ASSUME = 0x4c63e562, PRANK = 0xca669fa7, START_PRANK = 0x06447d56, STOP_PRANK = 0x90c5013b,
              DEAL = 0xc88a5e6d, WARP = 0xe5d6bf02;
    Word selector, first, second;
    evm_calldataload(ctx, word_zero(), selector);
    evm_calldataload(ctx, word_from_u32(4), first);
    evm_calldataload(ctx, word_from_u32(36), second);
    u32 name = selector.limb[7];
    u32 arguments = name == STOP_PRANK ? 0 : name == DEAL ? 2 : 1;
    bool known = name == ASSUME || name == PRANK || name == START_PRANK || name == STOP_PRANK || name == DEAL || name == WARP;
    bool address_argument = name == PRANK || name == START_PRANK || name == DEAL;
    if (!known || ctx.calldata_size != 4 + 32 * arguments || (address_argument && !is_equal(address_of(first), first)) ||
        (name == ASSUME && less_than(word_from_u32(1), first))) {
        evm_unsupported(ctx);
        return;
    }
    Case& state = *ctx.state;
    u32 depth = ctx.depth - 1;
    if (name == ASSUME && is_zero(first)) {
        const char magic[] = "FOUNDRY::ASSUME";
        u32 start;
        if (!memory_range(ctx, word_zero(), 15, start)) return;
        for (u32 index = 0; index < 15; ++index) ctx.memory[index] = magic[index];
        ctx.output_offset = 0;
        ctx.output_size = 15;
        halt(ctx, STATUS_REVERT);
        return;
    }
    if (name == PRANK || name == START_PRANK) {
        bool single_call = name == PRANK;
        const Prank* current = find_prank(state, depth);
        if (current && (!current->used || current->single_call != single_call)) {
            evm_unsupported(ctx);
            return;
        }
        state.pranks[depth] = {true, single_call, false, ctx.caller, first};
    }
    if (name == STOP_PRANK) state.pranks[depth].active = false;
    if (name == WARP) state.timestamp = first;
    if (name == DEAL) {
        BalanceEntry* entry = find_balance(ctx, first);
        if (!entry) {
            if (state.balance_count == BALANCE_CAPACITY) {
                halt(ctx, STATUS_OVERFLOW);
                return;
            }
            entry = &state.balances[state.balance_count++];
            entry->address = first;
        }
        entry->balance = second;
    }
    halt(ctx, STATUS_RETURN);
}

// Runs the translated code of the contract at ctx.address. Returns false for an address without
// translated code.
__device__ bool run_contract(Context& ctx);

__device__ __noinline__ void message_call(Context& ctx, Word address, Word value, Word input_offset, Word input_size,
                             Word output_offset, Word output_size, bool is_static, Word& result) {
    u32 input_length, input_start, output_length, output_start;
    if (!memory_size_operand(ctx, input_size, input_length) || !memory_range(ctx, input_offset, input_length, input_start) ||
        !memory_size_operand(ctx, output_size, output_length) ||
        !memory_range(ctx, output_offset, output_length, output_start)) {
        return;
    }
    address = address_of(address);
    bool precompile = less_than(address, word_from_u32(0x12)) || is_equal(address, word_from_u32(0x100));
    if (!is_zero(value) || precompile || ctx.depth + 1 == MAXIMUM_DEPTH) {
        evm_unsupported(ctx);
        return;
    }
    Case& state = *ctx.state;
    Context child = {};
    child.world = ctx.world;
    child.state = ctx.state;
    child.address = address;
    child.caller = ctx.address;
    child.is_static = ctx.is_static || is_static;
    child.depth = ctx.depth + 1;
    child.calldata = ctx.memory + input_start;
    child.calldata_size = input_length;
    child.memory = ctx.memory + ctx.memory_size;
    child.memory_capacity = ctx.memory_capacity - ctx.memory_size;
    child.status = STATUS_RETURN;
    u32 overlay_count = state.overlay_count;
    u32 journal_count = state.journal_count;
    const Word cheatcode_address = word(0x5b1dd12du, 0x9d68f67fu, 0x626ff398u, 0xcfa91a80u, 0x7109709eu, 0, 0, 0);
    const Word console_address = word(0x2e6c6f67u, 0x736f6c65u, 0x636f6eu, 0, 0, 0, 0, 0);
    // Forge neither applies nor clears pranks on calls to the cheatcode and console addresses.
    bool pranked = !is_equal(address, cheatcode_address) && !is_equal(address, console_address);
    Prank& own = state.pranks[ctx.depth];
    if (pranked && own.active && is_equal(ctx.address, own.prank_caller)) {
        child.caller = own.new_caller;
        own.used = true;
    }
    if (is_equal(address, cheatcode_address)) {
        cheatcode(child);
    } else if (!run_contract(child)) {
        const Account* account = find_account(ctx, address);
        if (account && !is_zero(account->code_size)) evm_unsupported(child);
    }
    if (pranked && own.active && own.single_call) own.active = false;
    if (child.status != STATUS_RETURN && child.status != STATUS_REVERT && child.status != STATUS_INVALID) {
        halt(ctx, child.status);
        return;
    }
    u32 size = child.status == STATUS_INVALID ? 0 : child.output_size;
    if (size > RETURNDATA_CAPACITY) {
        halt(ctx, STATUS_OVERFLOW);
        return;
    }
    for (u32 index = 0; index < size; ++index) state.returndata[index] = child.memory[child.output_offset + index];
    ctx.returndata_size = size;
    if (child.status != STATUS_RETURN) rollback(state, overlay_count, journal_count);
    for (u32 index = 0; index < output_length && index < size; ++index) ctx.memory[output_start + index] = state.returndata[index];
    result = word_from_u32(child.status == STATUS_RETURN);
}

__device__ void evm_call(Context& ctx, Word address, Word value, Word input_offset, Word input_size, Word output_offset,
                         Word output_size, Word& result) {
    message_call(ctx, address, value, input_offset, input_size, output_offset, output_size, false, result);
}

__device__ void evm_staticcall(Context& ctx, Word address, Word input_offset, Word input_size, Word output_offset,
                               Word output_size, Word& result) {
    message_call(ctx, address, word_zero(), input_offset, input_size, output_offset, output_size, true, result);
}

__device__ void forge_gpu_test(Context& ctx);

// Writes one status per case. Writes a record only for a case that neither passed nor was rejected,
// or for every case when record_all is set. Records are in completion order.
extern "C" __global__ void forge_gpu_kernel(const World* world, const u8* calldata, u32 calldata_stride, const u32* calldata_sizes,
                                            u32 case_count, Case* cases, u8* memory, u32 memory_capacity, u8* statuses,
                                            CaseResult* records, u32* record_count, u32 record_all) {
    u32 index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= case_count) return;
    Context ctx = {};
    ctx.world = world;
    ctx.state = cases + index;
    ctx.state->overlay_count = 0;
    ctx.state->journal_count = 0;
    ctx.state->balance_count = 0;
    ctx.state->timestamp = world->timestamp;
    for (u32 depth = 0; depth < MAXIMUM_DEPTH; ++depth) ctx.state->pranks[depth].active = false;
    ctx.address = world->address;
    ctx.caller = world->caller;
    ctx.calldata = calldata + (u64)index * calldata_stride;
    ctx.calldata_size = calldata_sizes[index];
    ctx.memory = memory + (u64)index * memory_capacity;
    ctx.memory_capacity = memory_capacity;
    ctx.status = STATUS_RETURN;
    forge_gpu_test(ctx);
    if (ctx.output_size > OUTPUT_CAPACITY) ctx.status = STATUS_OVERFLOW;
    u32 output_size = ctx.status == STATUS_OVERFLOW ? 0 : ctx.output_size;
    const u8* output = ctx.memory + ctx.output_offset;
    const char magic[] = "FOUNDRY::ASSUME";
    bool rejected = ctx.status == STATUS_REVERT && output_size == 15;
    for (u32 offset = 0; rejected && offset < 15; ++offset) rejected = output[offset] == (u8)magic[offset];
    statuses[index] = rejected ? STATUS_REJECT : ctx.status;
    if (!record_all && (ctx.status == STATUS_RETURN || rejected)) return;
    CaseResult& record = records[atomicAdd(record_count, 1u)];
    record.id = index;
    record.status = ctx.status;
    record.output_size = output_size;
    for (u32 offset = 0; offset < output_size; ++offset) record.output[offset] = output[offset];
}
