mod reference;
mod snapshot;

use alloy_primitives::Bytes;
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
    }
    Ok(())
}
