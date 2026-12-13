//! Reference execution through the pinned Foundry v1.5.1 runner.

use eyre::{Result, bail};
use forge::{MultiContractRunner, MultiContractRunnerBuilder};
use foundry_common::compile::ProjectCompiler;
use foundry_compilers::multi::MultiCompiler;
use foundry_config::Config;
use foundry_evm::opts::EvmOpts;
use std::{path::Path, sync::Arc};

pub struct Project {
    pub runner: MultiContractRunner,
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
}
