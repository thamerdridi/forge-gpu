// SPDX-License-Identifier: Apache-2.0
pragma solidity 0.8.28;

/// Returns opcode results directly, so the GPU output can be compared byte for byte with the EVM.
contract OpcodesTest {
    function testFuzz_Arithmetic(uint256 a, uint256 b, uint256 c) public pure {
        assembly {
            mstore(0x00, mul(a, b))
            mstore(0x20, div(a, b))
            mstore(0x40, mod(a, b))
            mstore(0x60, sdiv(a, b))
            mstore(0x80, smod(a, b))
            mstore(0xa0, addmod(a, b, c))
            mstore(0xc0, mulmod(a, b, c))
            mstore(0xe0, exp(a, b))
            return(0x00, 0x100)
        }
    }

    function testFuzz_Bitwise(uint256 a, uint256 b, uint256 c) public pure {
        assembly {
            mstore(0x00, sar(a, b))
            mstore(0x20, signextend(a, b))
            mstore(0x40, byte(a, b))
            mstore(0x60, shl(a, b))
            mstore(0x80, shr(a, c))
            mstore(0xa0, sub(a, b))
            mstore(0xc0, add(add(slt(a, b), shl(1, sgt(a, c))), shl(2, lt(b, c))))
            mstore(0xe0, xor(a, not(or(b, and(a, c)))))
            return(0x00, 0x100)
        }
    }

    function testFuzz_Loop(uint256 a, uint256 b, uint256 c) public pure {
        uint256 accumulator = b;
        unchecked {
            for (uint256 index = 0; index < a % 64; ++index) {
                if (index == c % 8) continue;
                accumulator = accumulator * 31 + index;
                if (accumulator % 7 == 3) break;
            }
        }
        assembly {
            mstore(0x00, accumulator)
            return(0x00, 0x20)
        }
    }

    function testFuzz_Memory(uint256 a, uint256 b, uint256 c) public pure {
        assembly {
            mstore(0x00, a)
            mstore(0x20, b)
            mstore(0x40, c)
            mstore(0x60, xor(a, c))
            mstore(0x80, not(b))
            // Keccak padding boundaries and a zero-size hash far beyond the memory bound.
            mstore(0x300, keccak256(0x00, 135))
            mstore(0x320, keccak256(0x00, 136))
            mstore(0x340, keccak256(0x01, 137))
            mstore(0x360, keccak256(0x00, mod(a, 161)))
            mstore(0x380, keccak256(mod(b, 100000), 0))
            mstore8(add(0x20, mod(b, 32)), c)
            calldatacopy(0x200, mod(c, 0x80), 0x60)
            mcopy(add(0x10, mod(a, 0x40)), 0x00, 0x80)
            mcopy(0x00, add(0x08, mod(c, 0x20)), 0x40)
            mstore(0x3a0, mload(0x30))
            mstore(0x3c0, keccak256(0x00, 0x260))
            mstore(0x3e0, mload(0x200))
            return(0x300, 0x100)
        }
    }
}
