mod campaign;
mod gpu;
mod inputs;
mod reference;
mod snapshot;
mod translate;
mod yul;

use alloy_primitives::{Bytes, Selector, U256};
use clap::{Parser, Subcommand};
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
                    reports.insert(
                        format!("{}:{signature}", artifact.identifier()),
                        serde_json::to_value(&report)?,
                    );
                }
            }
            if let Some(path) = report_path {
                let manifest = serde_json::json!({ "seed": seed, "runs": runs, "tests": reports });
                std::fs::write(path, serde_json::to_vec_pretty(&manifest)?)?;
            }
            if failed {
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
