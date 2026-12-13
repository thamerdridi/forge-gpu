// SPDX-License-Identifier: Apache-2.0
pragma solidity 0.8.28;

contract StorageTest {
    address private constant ALICE = address(0xA11CE);
    uint256 private counter;
    mapping(address => uint256) private balances;

    function setUp() public {
        counter = 7;
        balances[ALICE] = 1000;
    }

    function testFuzz_Storage(uint256 amount, uint256 slot, uint256 writes) public {
        balances[ALICE] -= amount % 1200;
        counter += 1;
        for (uint256 index = 0; index < writes % 40; ++index) {
            assembly {
                sstore(add(0x1000, index), index)
            }
        }
        uint256 readBack;
        assembly {
            sstore(slot, amount)
            readBack := sload(slot)
        }
        if (amount % 3 == 0) counter = 0;
        bytes32 environment = keccak256(
            abi.encode(
                address(this),
                msg.sender,
                tx.origin,
                block.timestamp,
                block.number,
                block.chainid,
                block.basefee,
                block.coinbase,
                block.gaslimit,
                block.prevrandao,
                tx.gasprice
            )
        );
        bytes32 accounts = keccak256(
            abi.encode(
                address(this).balance,
                ALICE.balance,
                msg.sender.balance,
                address(this).code.length,
                msg.sender.code.length,
                address(this).codehash,
                ALICE.codehash,
                msg.sender.codehash
            )
        );
        uint256 currentCounter = counter;
        uint256 aliceBalance = balances[ALICE];
        assembly {
            mstore(0x00, currentCounter)
            mstore(0x20, aliceBalance)
            mstore(0x40, readBack)
            mstore(0x60, environment)
            mstore(0x80, accounts)
            return(0x00, 0xa0)
        }
    }
}
