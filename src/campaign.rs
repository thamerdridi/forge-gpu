//! One fuzz campaign per test function: GPU batches, CPU replay of candidates and fallbacks, and
//! a report of every confirmed failure.

use crate::{
    gpu::Module,
    inputs::Generator,
    reference::{Fixture, Project, Verdict},
    translate::{Contract, translate},
};
use alloy_dyn_abi::JsonAbiExt;
use alloy_json_abi::Function;
use alloy_primitives::{B256, Bytes, U256, keccak256};
use eyre::Result;
use std::{
    collections::BTreeSet,
    time::{Duration, Instant},
};

#[derive(serde::Serialize)]
pub struct Settings {
    /// Accepted cases to reach.
    pub runs: u64,
    /// Upper bound of cases in one launch. Free device memory can lower it.
    pub batch: u64,
    /// Replay every GPU case on the CPU.
    pub validate: bool,
}

#[derive(serde::Serialize)]
pub struct Failure {
    pub id: u64,
    pub calldata: Bytes,
    pub arguments: String,
    pub reason: String,
}

#[derive(Default, serde::Serialize)]
pub struct Report {
    pub accepted: u64,
    pub rejected: u64,
    pub on_gpu: u64,
    /// Cases the GPU could not finish, replayed on the CPU.
    pub fallbacks: u64,
    /// GPU verdicts that the CPU replay did not confirm. After the first one, the campaign
    /// stops using the GPU for this test.
    pub mismatches: Vec<u64>,
    /// GPU verdicts confirmed by a CPU replay.
    pub confirmed: u64,
    pub failures: Vec<Failure>,
    /// Set when the campaign stopped on the reject limit.
    pub rejected_too_many: Option<u32>,
    /// Why the test runs without GPU kernel, when it does.
    pub cpu_only: Option<String>,
    /// Cache key of the compiled module.
    pub module_key: Option<B256>,
    /// Cases per launch after the device memory bound.
    pub batch: u64,
    #[serde(skip)]
    pub cache_hit: bool,
    #[serde(skip)]
    pub compile_time: Duration,
    #[serde(skip)]
    pub gpu_time: Duration,
    #[serde(skip)]
    pub replay_time: Duration,
}

/// Values of the post-setup state that the generator mixes into inputs: addresses, storage
/// slots and values, and the PUSH immediates of deployed code.
pub fn dictionary(fixture: &Fixture) -> Vec<U256> {
    let database = fixture.executor.backend().mem_db();
    let mut values = BTreeSet::new();
    for (address, account) in &database.cache.accounts {
        values.insert(U256::from_be_slice(address.as_slice()));
        for (slot, value) in &account.storage {
            values.insert(*slot);
            values.insert(*value);
        }
        let info = &account.info;
        let Some(code) = info
            .code
            .as_ref()
            .or_else(|| database.cache.contracts.get(&info.code_hash))
        else {
            continue;
        };
        let code = code.original_bytes();
        let mut position = 0;
        while position < code.len() {
            let opcode = code[position];
            position += 1;
            if (0x60..=0x7f).contains(&opcode) {
                let size = (opcode - 0x5f) as usize;
                let end = (position + size).min(code.len());
                values.insert(U256::from_be_slice(&code[position..end]));
                position = end;
            }
        }
    }
    values.into_iter().collect()
}

/// Hash of the dictionary, for the manifest.
pub fn dictionary_hash(dictionary: &[U256]) -> B256 {
    keccak256(
        dictionary
            .iter()
            .flat_map(|value| value.to_be_bytes::<32>())
            .collect::<Vec<_>>(),
    )
}

pub fn run(
    project: &Project,
    fixture: &Fixture,
    contracts: &[Contract],
    function: &Function,
    generator: &Generator,
    settings: &Settings,
) -> Result<Report> {
    let Settings {
        runs,
        batch,
        validate,
    } = *settings;
    let mut report = Report::default();
    let started = Instant::now();
    let config = &project.runner.tcfg.config;
    let cache = config.root.join(&config.cache_path).join("forge-gpu");
    let module = translate(contracts, fixture.address, function.selector())
        .and_then(|source| Module::cached(&source, &cache));
    report.compile_time = started.elapsed();
    let mut module = match module {
        Ok((module, cache_hit, key)) => {
            report.cache_hit = cache_hit;
            report.module_key = Some(key);
            Some(module)
        }
        Err(error) => {
            report.cpu_only = Some(error.to_string());
            None
        }
    };
    let world = fixture.snapshot().world();
    let decoder = &project.runner.revert_decoder;
    let max_rejects = project.runner.tcfg.config.fuzz.max_test_rejects;
    let mut next_id = 0u64;
    let stride = 4 + 32 * function.inputs.len();
    let batch = match &module {
        Some(module) => batch.min(module.capacity(stride)?),
        None => batch,
    };
    report.batch = batch;
    while report.accepted < runs && report.rejected_too_many.is_none() {
        let count = (runs - report.accepted).min(batch);
        let calldata: Vec<Bytes> = (next_id..next_id + count)
            .map(|id| generator.calldata(id))
            .collect();
        let started = Instant::now();
        let verdicts: Vec<Option<Verdict>> = match &module {
            Some(module) => module
                .run(&world, &calldata, false)?
                .iter()
                .map(|result| result.verdict(decoder))
                .collect(),
            None => vec![None; calldata.len()],
        };
        report.gpu_time += started.elapsed();
        let started = Instant::now();
        for (offset, (calldata, gpu)) in calldata.into_iter().zip(verdicts).enumerate() {
            let id = next_id + offset as u64;
            // A GPU pass or reject is final unless validating. A failure is only a candidate.
            let verdict = match gpu {
                Some(gpu) if report.mismatches.is_empty() => {
                    report.on_gpu += 1;
                    if validate || matches!(gpu, Verdict::Fail(_)) {
                        let verdict = project.replay(fixture, calldata.clone())?;
                        if verdict == gpu {
                            report.confirmed += 1;
                        } else {
                            report.mismatches.push(id);
                        }
                        verdict
                    } else {
                        gpu
                    }
                }
                _ => {
                    report.fallbacks += 1;
                    project.replay(fixture, calldata.clone())?
                }
            };
            match verdict {
                Verdict::Reject => {
                    report.rejected += 1;
                    if max_rejects > 0 && report.rejected >= max_rejects as u64 {
                        report.rejected_too_many = Some(max_rejects);
                        break;
                    }
                }
                Verdict::Pass => report.accepted += 1,
                Verdict::Fail(reason) => {
                    report.accepted += 1;
                    let arguments = function
                        .abi_decode_input(&calldata[4..])
                        .map(|values| {
                            foundry_common::fmt::format_tokens_raw(&values)
                                .collect::<Vec<_>>()
                                .join(", ")
                        })
                        .unwrap_or_default();
                    report.failures.push(Failure {
                        id,
                        calldata,
                        arguments,
                        reason,
                    });
                }
            }
        }
        report.replay_time += started.elapsed();
        next_id += count;
        if !report.mismatches.is_empty() {
            module = None;
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// The IDs, counts and failures of a campaign do not depend on the batch size.
    #[tokio::test(flavor = "multi_thread")]
    async fn campaign_is_independent_of_batch_size() {
        let project = Project::load(Path::new("fixtures/arithmetic"))
            .await
            .unwrap();
        let (_, contract) = project.test_contract("ArithmeticTest").unwrap();
        let function = &contract.abi.function("testFuzz_AssumeNonZero").unwrap()[0];
        let fixture = project.setup("ArithmeticTest").unwrap();
        let contracts = project.contracts(&fixture).unwrap();
        let generator =
            Generator::new(function, U256::from(1), "test", dictionary(&fixture), 40).unwrap();
        let small = run(
            &project,
            &fixture,
            &contracts,
            function,
            &generator,
            &Settings {
                runs: 300,
                batch: 7,
                validate: false,
            },
        )
        .unwrap();
        let large = run(
            &project,
            &fixture,
            &contracts,
            function,
            &generator,
            &Settings {
                runs: 300,
                batch: 65_536,
                validate: false,
            },
        )
        .unwrap();
        assert!(small.rejected > 0 && !small.failures.is_empty() && small.mismatches.is_empty());
        let (mut small, mut large) = (
            serde_json::to_value(&small).unwrap(),
            serde_json::to_value(&large).unwrap(),
        );
        small["batch"].take();
        large["batch"].take();
        assert_eq!(small, large);
    }

    /// Forge confirms every GPU verdict of a campaign with passes, rejects and failures across
    /// three contracts.
    #[tokio::test(flavor = "multi_thread")]
    async fn validated_campaign_has_no_mismatch() {
        let project = Project::load(Path::new("fixtures/arithmetic"))
            .await
            .unwrap();
        let (_, contract) = project.test_contract("VaultTest").unwrap();
        let function = &contract.abi.function("testFuzz_Deposit").unwrap()[0];
        let fixture = project.setup("VaultTest").unwrap();
        let contracts = project.contracts(&fixture).unwrap();
        let generator =
            Generator::new(function, U256::from(1), "test", dictionary(&fixture), 40).unwrap();
        let report = run(
            &project,
            &fixture,
            &contracts,
            function,
            &generator,
            &Settings {
                runs: 2_000,
                batch: 65_536,
                validate: true,
            },
        )
        .unwrap();
        assert!(report.rejected > 0 && !report.failures.is_empty());
        assert!(report.mismatches.is_empty());
        assert_eq!(report.confirmed, report.on_gpu);
    }
}
