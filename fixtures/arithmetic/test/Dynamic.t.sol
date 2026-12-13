// SPDX-License-Identifier: Apache-2.0
pragma solidity 0.8.28;

contract DynamicTest {
    function testFuzz_Dynamic(bytes calldata data, uint256[] memory values) public pure {
        uint256 total;
        unchecked {
            for (uint256 index = 0; index < values.length; ++index) {
                total += values[index];
            }
        }
        bytes32 digest = keccak256(abi.encodePacked(data, total));
        assembly {
            mstore(0x00, digest)
            mstore(0x20, total)
            return(0x00, 0x40)
        }
    }
}
