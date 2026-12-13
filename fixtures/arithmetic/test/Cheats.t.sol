// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

interface Vm {
    function prank(address msgSender) external;
    function startPrank(address msgSender) external;
    function stopPrank() external;
    function deal(address account, uint256 newBalance) external;
    function warp(uint256 newTimestamp) external;
}

contract Probe {
    function sender() external view returns (address) {
        return msg.sender;
    }

    function senders(Probe other) external view returns (address, address) {
        return (msg.sender, other.sender());
    }

    function timestamp() external view returns (uint256) {
        return block.timestamp;
    }

    // Leaves a prank at the depth of this call frame.
    function prankUnused(Vm vm, address who) external {
        vm.prank(who);
    }

    // Cheatcode effects stay after the revert.
    function dealAndRevert(Vm vm, address who) external {
        vm.deal(who, 7);
        vm.warp(99);
        revert("undo");
    }
}

contract CheatsTest {
    Vm constant vm = Vm(0x7109709ECfa91a80626fF3989D68f67F5b1DD12D);
    Probe probe;
    Probe other;

    function setUp() public {
        probe = new Probe();
        other = new Probe();
    }

    function testFuzz_Prank(address who, uint256 mode) public returns (address, address, address, address) {
        mode %= 5;
        if (mode == 0) vm.prank(who);
        if (mode == 1) vm.startPrank(who);
        if (mode == 2) {
            vm.startPrank(who);
            vm.stopPrank();
        }
        if (mode == 3) probe.prankUnused(vm, who);
        address first = probe.sender();
        (address outer, address inner) = probe.senders(other);
        return (first, outer, inner, probe.sender());
    }

    function testFuzz_Scope(address who, uint256 balance, uint256 time)
        public
        returns (uint256, uint256, uint256, bytes32, uint256)
    {
        vm.deal(who, balance);
        vm.warp(time);
        uint256 before = who.balance + block.timestamp;
        try probe.dealAndRevert(vm, who) {} catch {}
        return (who.balance, block.timestamp, probe.timestamp(), who.codehash, before);
    }
}
