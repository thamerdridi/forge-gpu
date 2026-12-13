// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

interface Vm {
    function assume(bool condition) external pure;
}

contract Token {
    mapping(address => uint256) public balanceOf;
    mapping(address => mapping(address => uint256)) public allowance;

    event Transfer(address indexed from, address indexed to, uint256 amount);

    function mint(address to, uint256 amount) external {
        balanceOf[to] += amount;
        emit Transfer(address(0), to, amount);
    }

    function approve(address spender, uint256 amount) external returns (bool) {
        allowance[msg.sender][spender] = amount;
        return true;
    }

    // Writes before the check, so a revert must undo them.
    function transferFrom(address from, address to, uint256 amount) external returns (bool) {
        allowance[from][msg.sender] -= amount;
        balanceOf[from] -= amount;
        balanceOf[to] += amount;
        require(amount % 13 != 0 || amount == 0, "unlucky amount");
        emit Transfer(from, to, amount);
        return true;
    }
}

contract Vault {
    Token public immutable asset;
    mapping(address => uint256) public shares;
    uint256 public failedDeposits;

    constructor(Token token) {
        asset = token;
    }

    function deposit(uint256 amount, address receiver) external returns (uint256) {
        asset.transferFrom(msg.sender, address(this), amount);
        shares[receiver] += amount;
        return amount;
    }

    function tryDeposit(uint256 amount) external returns (bool) {
        try asset.transferFrom(msg.sender, address(this), amount) {
            shares[msg.sender] += amount;
            return true;
        } catch {
            failedDeposits += 1;
            return false;
        }
    }
}

contract VaultTest {
    Vm constant vm = Vm(0x7109709ECfa91a80626fF3989D68f67F5b1DD12D);
    Token token;
    Vault vault;

    function setUp() public {
        token = new Token();
        vault = new Vault(token);
        token.mint(address(this), 1000);
        token.approve(address(vault), type(uint256).max);
    }

    function testFuzz_Deposit(uint256 amount, address receiver) public returns (uint256) {
        vm.assume(amount <= 1000);
        uint256 minted = vault.deposit(amount, receiver);
        require(vault.shares(receiver) == minted, "shares");
        require(token.balanceOf(address(this)) == 1000 - amount, "balance");
        return minted;
    }

    function testFuzz_TryDeposit(uint256 amount) public returns (bool, uint256) {
        bool deposited = vault.tryDeposit(amount);
        uint256 balance = token.balanceOf(address(vault));
        require(deposited ? balance == amount : balance == 0, "rollback");
        require(vault.failedDeposits() == (deposited ? 0 : 1), "failed count");
        return (deposited, token.balanceOf(address(this)));
    }
}
