//! The post-setup world that every generated case observes first.

use alloy_primitives::{Address, B256, U256, keccak256};
use foundry_evm::revm::context::{BlockEnv, CfgEnv, TxEnv};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Serialize)]
pub struct Snapshot {
    pub test_address: Address,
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
    pub storage: BTreeMap<U256, U256>,
}

impl Snapshot {
    pub fn fingerprint(&self) -> eyre::Result<B256> {
        Ok(keccak256(serde_json::to_vec(self)?))
    }
}
