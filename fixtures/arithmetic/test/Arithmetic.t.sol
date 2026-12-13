// SPDX-License-Identifier: Apache-2.0
pragma solidity 0.8.28;

interface Vm {
    function assume(bool condition) external pure;
}

contract ArithmeticTest {
    Vm private constant vm = Vm(0x7109709ECfa91a80626fF3989D68f67F5b1DD12D);

    function testFuzz_CheckedAdd(uint128 left, uint128 right) public pure {
        uint128 sum = left + right;
        require(sum >= left);
    }

    function testFuzz_AssumeNonZero(uint128 left, uint128 right) public pure {
        vm.assume(left != 0);
        uint128 sum = left + right;
        require(sum > right);
    }
}
