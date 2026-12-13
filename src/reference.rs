//! Reference execution through the pinned Foundry v1.5.1 runner.

use crate::snapshot::{Account, Snapshot};
use alloy_primitives::{Address, Bytes, U256, address};
use eyre::{OptionExt, Result, bail};
use forge::{MultiContractRunner, MultiContractRunnerBuilder};
use foundry_common::{TestFunctionExt, compile::ProjectCompiler};
use foundry_compilers::multi::MultiCompiler;
use foundry_config::Config;
use foundry_evm::{
    backend::Backend,
    constants::{CALLER, CHEATCODE_ADDRESS, MAGIC_ASSUME},
    executors::Executor,
    opts::EvmOpts,
    revm::database::AccountState,
};
use std::{path::Path, sync::Arc};

/// `forge::runner::LIBRARY_DEPLOYER`, private in Foundry v1.5.1.
const LIBRARY_DEPLOYER: Address = address!("0x1F95D37F27EA0dEA9C252FC09D5A6eaA97647353");

pub struct Project {
    pub runner: MultiContractRunner,
}

pub struct Fixture {
    pub executor: Executor,
    pub address: Address,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    Pass,
    Fail(String),
    Reject,
}

impl Project {
    /// Loads and compiles the project the same way as `forge test`.
    pub async fn load(root: &Path) -> Result<Self> {
        let figment = Config::figment_with_root(root);
        let evm_opts: EvmOpts = figment.extract()?;
        if evm_opts.fork_url.is_some() {
            bail!("forked state is not supported, run this project with forge");
        }
        let config = Arc::new(Config::from_provider(figment)?.sanitized());
        let project = config.project()?;
        let output = ProjectCompiler::new()
            .dynamic_test_linking(config.dynamic_test_linking)
            .quiet(true)
            .compile(&project)?;
        let env = evm_opts.evm_env().await?;
        let runner = MultiContractRunnerBuilder::new(config.clone())
            .initial_balance(evm_opts.initial_balance)
            .evm_spec(config.evm_spec_id())
            .sender(evm_opts.sender)
            .enable_isolation(evm_opts.isolate)
            .networks(evm_opts.networks)
            .build::<MultiCompiler>(&output, env, evm_opts)?;
        Ok(Self { runner })
    }

    /// Deploys the test contract and runs `setUp`. Mirrors `ContractRunner::_setup` in Foundry
    /// v1.5.1, which is private.
    pub fn setup(&self, contract_name: &str) -> Result<Fixture> {
        let runner = &self.runner;
        let (artifact, contract) = runner
            .contracts
            .iter()
            .find(|(artifact, _)| artifact.name == contract_name)
            .ok_or_eyre("test contract not found")?;
        if runner
            .tcfg
            .inline_config
            .contains_contract(&artifact.identifier())
        {
            bail!("inline configuration is not supported, run this contract with forge");
        }
        if contract
            .abi
            .functions()
            .any(|function| function.name.is_before_test_setup())
        {
            bail!("beforeTestSetup is not supported, run this contract with forge");
        }
        let setup_functions: Vec<_> = contract
            .abi
            .functions()
            .filter(|function| function.name.is_setup())
            .collect();
        if setup_functions.len() > 1 {
            bail!("multiple setUp functions");
        }

        let mut executor = runner.tcfg.executor(
            runner.known_contracts.clone(),
            runner.analysis.clone(),
            artifact,
            Backend::spawn(None)?,
        );
        let sender = runner.tcfg.sender;
        let initial_balance = runner.tcfg.evm_opts.initial_balance;
        executor.set_balance(sender, U256::MAX)?;
        executor.set_balance(CALLER, U256::MAX)?;
        executor.set_nonce(sender, 1)?;
        executor.set_balance(LIBRARY_DEPLOYER, U256::MAX)?;
        for code in &runner.libs_to_deploy {
            executor.deploy(
                LIBRARY_DEPLOYER,
                code.clone(),
                U256::ZERO,
                Some(&runner.revert_decoder),
            )?;
        }
        let address = sender.create(executor.get_nonce(sender)?);
        executor.set_balance(address, initial_balance)?;
        executor.deploy(
            sender,
            contract.bytecode.clone(),
            U256::ZERO,
            Some(&runner.revert_decoder),
        )?;
        executor.set_balance(sender, initial_balance)?;
        executor.set_balance(CALLER, initial_balance)?;
        executor.set_balance(LIBRARY_DEPLOYER, initial_balance)?;
        executor.deploy_create2_deployer()?;
        if setup_functions
            .first()
            .is_some_and(|function| function.name == "setUp")
        {
            executor.setup(None, address, Some(&runner.revert_decoder))?;
        }
        Ok(Fixture { executor, address })
    }

    /// Runs one case on an isolated copy of the post-setup state. Mirrors
    /// `FuzzedExecutor::single_fuzz` in Foundry v1.5.1, which is private.
    pub fn replay(&self, fixture: &Fixture, calldata: Bytes) -> Result<Verdict> {
        let tcfg = &self.runner.tcfg;
        let mut call =
            fixture
                .executor
                .call_raw(tcfg.sender, fixture.address, calldata, U256::ZERO)?;
        if call.result.as_ref() == MAGIC_ASSUME {
            return Ok(Verdict::Reject);
        }
        let tolerated_revert = !tcfg.config.fuzz.fail_on_revert
            && call.reverter.is_some_and(|reverter| {
                reverter != fixture.address && reverter != CHEATCODE_ADDRESS
            });
        if tolerated_revert
            || fixture
                .executor
                .is_raw_call_mut_success(fixture.address, &mut call, false)
        {
            return Ok(Verdict::Pass);
        }
        let reason = self
            .runner
            .revert_decoder
            .maybe_decode(&call.result, call.exit_reason);
        Ok(Verdict::Fail(reason.unwrap_or_default()))
    }
}

impl Fixture {
    pub fn snapshot(&self) -> Snapshot {
        let env = self.executor.env();
        let accounts = self
            .executor
            .backend()
            .mem_db()
            .cache
            .accounts
            .iter()
            .filter(|(_, account)| account.account_state != AccountState::NotExisting)
            .map(|(address, account)| {
                let storage = account
                    .storage
                    .iter()
                    .map(|(slot, value)| (*slot, *value))
                    .collect();
                let info = &account.info;
                let account = Account {
                    balance: info.balance,
                    nonce: info.nonce,
                    code_hash: info.code_hash,
                    storage,
                };
                (*address, account)
            })
            .collect();
        Snapshot {
            test_address: self.address,
            accounts,
            cfg: env.evm_env.cfg_env.clone(),
            block: env.evm_env.block_env.clone(),
            tx: env.tx.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread")]
    async fn snapshot_fingerprint_is_stable() {
        let first = Project::load(Path::new("fixtures/arithmetic"))
            .await
            .unwrap();
        let second = Project::load(Path::new("fixtures/arithmetic"))
            .await
            .unwrap();
        let first = first.setup("ArithmeticTest").unwrap().snapshot();
        let second = second.setup("ArithmeticTest").unwrap().snapshot();
        assert_eq!(first.fingerprint().unwrap(), second.fingerprint().unwrap());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn replay_matches_forge_verdicts() {
        let project = Project::load(Path::new("fixtures/arithmetic"))
            .await
            .unwrap();
        let fixture = project.setup("ArithmeticTest").unwrap();
        let overflow = Verdict::Fail("panic: arithmetic underflow or overflow (0x11)".to_string());
        let cases = [
            // testFuzz_CheckedAdd(1, 2)
            (
                alloy_primitives::bytes!(
                    "6b60a858"
                    "0000000000000000000000000000000000000000000000000000000000000001"
                    "0000000000000000000000000000000000000000000000000000000000000002"
                ),
                Verdict::Pass,
            ),
            // testFuzz_CheckedAdd(2^128 - 1, 1)
            (
                alloy_primitives::bytes!(
                    "6b60a858"
                    "00000000000000000000000000000000ffffffffffffffffffffffffffffffff"
                    "0000000000000000000000000000000000000000000000000000000000000001"
                ),
                overflow.clone(),
            ),
            // Counterexample reported by forge 1.5.1 with fuzz seed 0x1.
            (
                alloy_primitives::bytes!(
                    "6b60a858"
                    "0000000000000000000000000000000000000000000000000002f06af48f7892"
                    "00000000000000000000000000000000ffffffffffffffffffffffffffffffff"
                ),
                overflow,
            ),
            // testFuzz_AssumeNonZero(0, 1)
            (
                alloy_primitives::bytes!(
                    "40bcb0ea"
                    "0000000000000000000000000000000000000000000000000000000000000000"
                    "0000000000000000000000000000000000000000000000000000000000000001"
                ),
                Verdict::Reject,
            ),
        ];
        for (calldata, verdict) in cases {
            assert_eq!(project.replay(&fixture, calldata).unwrap(), verdict);
        }
    }
}
