mod gpu;
mod inputs;
mod reference;
mod snapshot;
mod translate;
mod yul;

use alloy_primitives::{Bytes, Selector};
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
            print!("{}", translate::translate(&contracts, fixture.address, selector)?);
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
            let results = module.run(&fixture.snapshot().world(), &calldata)?;
            for (case, result) in calldata.into_iter().zip(results) {
                let gpu = result.verdict(&project.runner.revert_decoder);
                let forge = project.replay(&fixture, case.clone())?;
                println!("{case}\n  gpu {gpu:?}\n  forge {forge:?}");
            }
        }
    }
    Ok(())
}
