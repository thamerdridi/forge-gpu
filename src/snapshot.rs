//! The post-setup world that every generated case observes first.

use alloy_primitives::{Address, B256, U256, keccak256};
use foundry_evm::revm::context::{BlockEnv, CfgEnv, TxEnv};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Serialize)]
pub struct Snapshot {
    pub test_address: Address,
    pub sender: Address,
    pub accounts: BTreeMap<Address, Account>,
    pub cfg: CfgEnv,
    pub block: BlockEnv,
    pub tx: TxEnv,
}

#[derive(Serialize)]
pub struct Account {
    pub balance: U256,
    pub nonce: u64,
    pub code_hash: B256,
    pub code_size: usize,
    pub storage: BTreeMap<U256, U256>,
}

impl Snapshot {
    pub fn fingerprint(&self) -> eyre::Result<B256> {
        Ok(keccak256(serde_json::to_vec(self)?))
    }

    /// Serializes the world that every case observes first. Matches `World` in
    /// runtime/evm.cuh: every field is one word of eight little-endian 32-bit limbs. The header
    /// is followed by the accounts sorted by address, then the storage sorted by address and slot.
    pub fn world(&self) -> Vec<u8> {
        let address = |address: Address| U256::from_be_slice(address.as_slice());
        let storage_count: usize = self
            .accounts
            .values()
            .map(|account| account.storage.len())
            .sum();
        let mut words = vec![
            address(self.test_address),
            address(self.sender),
            address(self.sender),
            self.block.timestamp,
            self.block.number,
            U256::from(self.cfg.chain_id),
            U256::from(self.block.basefee),
            address(self.block.beneficiary),
            U256::from(self.block.gas_limit),
            self.block
                .prevrandao
                .map_or(U256::ZERO, |prevrandao| prevrandao.into()),
            U256::from(self.tx.gas_price),
            U256::from(self.accounts.len()),
            U256::from(storage_count),
        ];
        for (account_address, account) in &self.accounts {
            words.extend([
                address(*account_address),
                account.balance,
                U256::from(account.nonce),
                account.code_hash.into(),
                U256::from(account.code_size),
            ]);
        }
        for (account_address, account) in &self.accounts {
            for (slot, value) in &account.storage {
                words.extend([address(*account_address), *slot, *value]);
            }
        }
        words
            .iter()
            .flat_map(|word| word.to_le_bytes::<32>())
            .collect()
    }
}
