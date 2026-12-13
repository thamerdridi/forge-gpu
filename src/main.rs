mod campaign;
mod gpu;
mod inputs;
mod reference;
mod snapshot;
mod translate;
mod yul;

use alloy_primitives::{Bytes, Selector, U256};
use clap::{Parser, Subcommand};
use eyre::OptionExt;
use foundry_common::TestFunctionExt;
use std::path::PathBuf;

#[derive(Parser)]
struct Cli {
    /// Root of the Foundry project.
    #[arg(long, default_value = ".")]
    root: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run fuzz campaigns on the GPU and report every failing case.
    Test {
        /// Only test contracts whose name contains this text.
        #[arg(long)]
        match_contract: Option<String>,
        /// Only test functions whose name contains this text.
        #[arg(long)]
        match_test: Option<String>,
        /// Accepted cases per test. Defaults to the fuzz runs of the project.
        #[arg(long)]
        runs: Option<u64>,
        /// Defaults to the fuzz seed of the project, else to a seed from the clock.
        #[arg(long)]
        seed: Option<U256>,
        /// Write every report, with every failing case, to this JSON file.
        #[arg(long)]
        report: Option<PathBuf>,
        /// Replay every GPU case on the CPU and count disagreements.
        #[arg(long)]
        validate: bool,
    },
    /// Regenerate one case of a report from its manifest and run it through Forge.
    Reproduce {
        /// Report written by `test --report`.
        #[arg(long)]
        report: PathBuf,
        /// Test key in the report, for example `test/Vault.t.sol:VaultTest:testFuzz_Deposit(uint256,address)`.
        #[arg(long)]
        test: String,
        #[arg(long)]
        case: u64,
    },
    /// List fuzz tests with their selectors.
    List,
    /// Run setup and print the fingerprint of the resulting snapshot.
    Snapshot {
        #[arg(long)]
        contract: String,
    },
    /// Run one case with exact calldata on the post-setup state.
    Replay {
        #[arg(long)]
        contract: String,
        #[arg(long)]
        calldata: Bytes,
    },
    /// Print the CUDA C++ source generated for one test.
    Translate {
        #[arg(long)]
        contract: String,
        #[arg(long)]
        selector: Selector,
    },
    /// Run cases on the GPU and on Forge, and print both verdicts.
    Compare {
        #[arg(long)]
        contract: String,
        #[arg(long)]
        selector: Selector,
        #[arg(long, required = true)]
        calldata: Vec<Bytes>,
    },
}

#[tokio::main]
async fn main() -> eyre::Result<()> {
    let cli = Cli::parse();
    let project = reference::Project::load(&cli.root).await?;
    match cli.command {
        Command::Test {
            match_contract,
            match_test,
            runs,
            seed,
            report: report_path,
            validate,
        } => {
            let config = &project.runner.tcfg.config;
            let runs = runs.unwrap_or(config.fuzz.runs as u64);
            let seed = seed.or(config.fuzz.seed).unwrap_or_else(|| {
                U256::from(
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_nanos(),
                )
            });
            println!("seed {seed}");
            let mut failed = false;
            let mut reports = serde_json::Map::new();
            for (artifact, contract) in &project.runner.contracts {
                if match_contract
                    .as_ref()
                    .is_some_and(|name| !artifact.name.contains(name.as_str()))
                {
                    continue;
                }
                let functions: Vec<_> = contract
                    .abi
                    .functions()
                    .filter(|function| function.is_fuzz_test())
                    .filter(|function| {
                        match_test
                            .as_ref()
                            .is_none_or(|name| function.name.contains(name.as_str()))
                    })
                    .collect();
                if functions.is_empty() {
                    continue;
                }
                println!("{}", artifact.identifier());
                let fixture = match project.setup(&artifact.name) {
                    Ok(fixture) => fixture,
                    Err(error) => {
                        println!("  [SKIP] setup: {error}");
                        continue;
                    }
                };
                let contracts = project.contracts(&fixture)?;
                let dictionary = campaign::dictionary(&fixture);
                let snapshot = fixture.snapshot();
                let code_hashes: serde_json::Map<_, _> = contracts
                    .iter()
                    .map(|contract| {
                        let code_hash = snapshot.accounts[&contract.address].code_hash;
                        (contract.address.to_string(), serde_json::json!(code_hash))
                    })
                    .collect();
                for function in functions {
                    let signature = function.signature();
                    let generator = match inputs::Generator::new(
                        function,
                        seed,
                        &format!("{}:{signature}", artifact.identifier()),
                        dictionary.clone(),
                        config.fuzz.dictionary.dictionary_weight,
                    ) {
                        Ok(generator) => generator,
                        Err(error) => {
                            println!("  [SKIP] {signature}: {error}, run it with forge");
                            continue;
                        }
                    };
                    let report = campaign::run(
                        &project,
                        &fixture,
                        &contracts,
                        function,
                        &generator,
                        &campaign::Settings {
                            runs,
                            batch: 1 << 20,
                            validate,
                        },
                    )?;
                    let passed = report.failures.is_empty() && report.rejected_too_many.is_none();
                    failed |= !passed || !report.mismatches.is_empty();
                    let label = if !report.mismatches.is_empty() {
                        "ERROR"
                    } else if passed {
                        "PASS"
                    } else {
                        "FAIL"
                    };
                    println!(
                        "  [{}] {signature} runs {} rejects {} gpu {} fallbacks {} failures {} ({} {:.2?}, gpu {:.2?}, replay {:.2?})",
                        label,
                        report.accepted,
                        report.rejected,
                        report.on_gpu,
                        report.fallbacks,
                        report.failures.len(),
                        if report.cache_hit {
                            "cached"
                        } else {
                            "compile"
                        },
                        report.compile_time,
                        report.gpu_time,
                        report.replay_time,
                    );
                    if let Some(reason) = &report.cpu_only {
                        println!(
                            "    cpu only: {}",
                            reason.lines().next().unwrap_or_default()
                        );
                    }
                    if let Some(allowed) = report.rejected_too_many {
                        println!("    `vm.assume` rejected too many inputs ({allowed} allowed)");
                    }
                    if !report.mismatches.is_empty() {
                        println!(
                            "    gpu verdicts not confirmed by forge, gpu disabled for this test after case ids {:?}",
                            report.mismatches
                        );
                    }
                    for failure in report.failures.iter().take(5) {
                        println!(
                            "    case {} {}; args=[{}] calldata={}",
                            failure.id, failure.reason, failure.arguments, failure.calldata
                        );
                    }
                    if report.failures.len() > 5 {
                        println!("    {} more failing cases", report.failures.len() - 5);
                    }
                    let mut entry = serde_json::to_value(&report)?;
                    entry["contract"] = serde_json::json!(artifact.name);
                    entry["signature"] = serde_json::json!(signature);
                    entry["selector"] = serde_json::json!(function.selector());
                    entry["fingerprint"] = serde_json::json!(snapshot.fingerprint()?);
                    entry["dictionary_hash"] =
                        serde_json::json!(campaign::dictionary_hash(&dictionary));
                    entry["code_hashes"] = serde_json::json!(code_hashes);
                    entry["compiler"] = serde_json::json!({
                        "solc": artifact.version.to_string(),
                        "evm_version": config.evm_version.to_string(),
                        "optimizer_runs": config.optimizer_runs,
                        "via_ir": config.via_ir,
                    });
                    reports.insert(format!("{}:{signature}", artifact.identifier()), entry);
                }
            }
            if let Some(path) = report_path {
                let (device, driver_version) = gpu::device()?;
                let manifest = serde_json::json!({
                    "forge_gpu": env!("CARGO_PKG_VERSION"),
                    "foundry": "v1.5.1",
                    "generator_version": inputs::GENERATOR_VERSION,
                    "dictionary_weight": config.fuzz.dictionary.dictionary_weight,
                    "seed": seed,
                    "runs": runs,
                    "validate": validate,
                    "target": gpu::target()?,
                    "device": device,
                    "driver_version": driver_version,
                    "tests": reports,
                });
                std::fs::write(path, serde_json::to_vec_pretty(&manifest)?)?;
            }
            if failed {
                std::process::exit(1);
            }
        }
        Command::Reproduce { report, test, case } => {
            let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(report)?)?;
            if manifest["generator_version"] != inputs::GENERATOR_VERSION {
                eyre::bail!("the report was written by another generator version");
            }
            let entry = &manifest["tests"][&test];
            let contract = entry["contract"]
                .as_str()
                .ok_or_eyre("test not found in the report")?;
            let fixture = project.setup(contract)?;
            if entry["fingerprint"] != serde_json::json!(fixture.snapshot().fingerprint()?) {
                eyre::bail!("the post-setup state differs from the report");
            }
            let dictionary = campaign::dictionary(&fixture);
            if entry["dictionary_hash"] != serde_json::json!(campaign::dictionary_hash(&dictionary))
            {
                eyre::bail!("the dictionary differs from the report");
            }
            let (_, test_contract) = project.test_contract(contract)?;
            let function = test_contract
                .abi
                .functions()
                .find(|function| serde_json::json!(function.signature()) == entry["signature"])
                .ok_or_eyre("test function not found")?;
            let generator = inputs::Generator::new(
                function,
                serde_json::from_value(manifest["seed"].clone())?,
                &test,
                dictionary,
                serde_json::from_value(manifest["dictionary_weight"].clone())?,
            )?;
            let calldata = generator.calldata(case);
            let recorded = entry["failures"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|failure| failure["id"] == case);
            if let Some(failure) = recorded
                && failure["calldata"] != serde_json::json!(calldata)
            {
                eyre::bail!("the regenerated calldata differs from the report");
            }
            let verdict = project.replay(&fixture, calldata.clone())?;
            println!("calldata {calldata}");
            println!("forge {verdict:?}");
            if let Some(failure) = recorded
                && verdict
                    != reference::Verdict::Fail(
                        failure["reason"].as_str().unwrap_or_default().to_string(),
                    )
            {
                println!("the report recorded: {}", failure["reason"]);
                std::process::exit(1);
            }
        }
        Command::List => {
            for (artifact, contract) in &project.runner.contracts {
                for function in contract
                    .abi
                    .functions()
                    .filter(|function| function.is_fuzz_test())
                {
                    println!(
                        "{} {} {}",
                        artifact.name,
                        function.selector(),
                        function.signature()
                    );
                }
            }
        }
        Command::Snapshot { contract } => {
            let snapshot = project.setup(&contract)?.snapshot();
            println!("{} accounts", snapshot.accounts.len());
            println!("fingerprint {}", snapshot.fingerprint()?);
        }
        Command::Replay { contract, calldata } => {
            let fixture = project.setup(&contract)?;
            println!("{:?}", project.replay(&fixture, calldata)?);
        }
        Command::Translate { contract, selector } => {
            let fixture = project.setup(&contract)?;
            let contracts = project.contracts(&fixture)?;
            print!(
                "{}",
                translate::translate(&contracts, fixture.address, selector)?
            );
        }
        Command::Compare {
            contract,
            selector,
            calldata,
        } => {
            let fixture = project.setup(&contract)?;
            let contracts = project.contracts(&fixture)?;
            let module = gpu::Module::compile(&translate::translate(
                &contracts,
                fixture.address,
                selector,
            )?)?;
            let results = module.run(&fixture.snapshot().world(), &calldata, true)?;
            for (case, result) in calldata.into_iter().zip(results) {
                let gpu = result.verdict(&project.runner.revert_decoder);
                let forge = project.replay(&fixture, case.clone())?;
                println!("{case}\n  gpu {gpu:?}\n  forge {forge:?}");
            }
        }
    }
    Ok(())
}
