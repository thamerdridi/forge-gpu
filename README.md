# forge-gpu

Runs Foundry fuzz tests on an NVIDIA GPU. Each CUDA thread runs one fuzz case. Forge replays every failure and every case the GPU cannot finish, so each reported verdict is a Forge verdict.

The design is in [Forge-GPU-V1.pdf](Forge-GPU-V1.pdf).

## How it works

1. Forge compiles the project and runs `setUp`. The post-setup state is the start state of every case.
2. solc gives the optimized Yul of each contract in that state. The tool translates the test and the contracts it calls into CUDA C++.
3. NVRTC compiles the source. The cubin is cached on disk.
4. The CPU generates calldata from Philox4x32-10, keyed by seed, test and case ID. The GPU runs the cases in batches sized from free device memory.
5. A pass or a reject on the GPU is final. Forge replays each GPU failure to confirm it. Forge also runs each case that the GPU cannot finish.

## Requirements

- An NVIDIA GPU and a CUDA toolkit with NVRTC. Tested with CUDA 12.0 and driver 13.0 on sm_86.
- Rust 1.91 (pinned in `rust-toolchain.toml`).
- A Foundry project with `via_ir = true`. The tool pins Foundry v1.5.1.

## Build

```sh
cargo build --release
```

`build.rs` compiles `runtime/runtime.cpp` and links `libcuda` and `libnvrtc`.

## Usage

```sh
# Run fuzz campaigns and report every failing case. Exit code 1 if a test fails.
forge-gpu --root <project> test [--match-contract <text>] [--match-test <text>] [--runs <n>] [--seed <n>] [--report <file.json>] [--validate]

# Regenerate one case of a report and run it through Forge.
forge-gpu --root <project> reproduce --report <file.json> --test <test key> --case <id>

# List fuzz tests with their selectors.
forge-gpu --root <project> list

# Run one calldata through Forge on the post-setup state.
forge-gpu --root <project> replay --contract <name> --calldata <hex>

# Print the generated CUDA source of one test.
forge-gpu --root <project> translate --contract <name> --selector <hex>

# Run calldata on the GPU and on Forge, and print both verdicts.
forge-gpu --root <project> compare --contract <name> --selector <hex> --calldata <hex>...

# Print the fingerprint of the post-setup state.
forge-gpu --root <project> snapshot --contract <name>
```

`--runs` and `--seed` default to `[fuzz] runs` and `seed` in `foundry.toml`. Without a seed, the tool uses the clock and prints the seed. The reject limit is `max_test_rejects`.

Example output:

```
test/Vault.t.sol:VaultTest
  [FAIL] testFuzz_Deposit(uint256,address) runs 256 rejects 547 gpu 803 fallbacks 0 failures 6 (cached 107ms, gpu 12ms, replay 361µs)
    case 24 unlucky amount; args=[702, 0x0000000000000000000000000000000040c10F19] calldata=0x75b0ab8e...
```

- `gpu`: cases with a GPU verdict.
- `fallbacks`: cases that Forge ran because the GPU could not finish them.
- `[ERROR]`: Forge did not confirm a GPU verdict. The tool stops using the GPU for that test and Forge runs its remaining cases. The exit code is 1.

### Validation

A GPU pass or reject is final. Forge replays only GPU failures and fallbacks. `--validate` makes Forge replay every case and compare its verdict with the GPU verdict. Use it on a new project before you trust GPU passes. It runs at Forge speed.

### Report and reproduction

`--report` writes a JSON manifest with every failing case. It records:

- tool, Foundry and generator versions, seed, run count, dictionary weight,
- compile target, GPU name and driver version,
- for each test: setup fingerprint, dictionary hash, solc settings, code hashes, module key, batch size, counts and failures with case ID, arguments, calldata and reason.

`reproduce` rebuilds the calldata of a case from the manifest. It stops if the generator version, setup fingerprint, dictionary or saved calldata differ. Then it runs the case through Forge. The test key has the form `test/Vault.t.sol:VaultTest:testFuzz_Deposit(uint256,address)`.

## Supported

| Area | Support |
| --- | --- |
| Fuzz parameters | `uintN`, `intN`, `address`, `bool`, `bytesN` |
| EVM | Arithmetic, bitwise, memory, Keccak, calldata, storage, environment, logs, returndata |
| Calls | `call` and `staticcall` with zero value between contracts deployed in `setUp`, rollback on revert, `try`/`catch` |
| Cheatcodes | `assume`, `prank(address)`, `startPrank(address)`, `stopPrank`, `deal`, `warp` |

The GPU stops a case and Forge replays it when the case needs:

- more than 8 KiB of memory, 32 written storage slots or 64 journal entries,
- call depth 4 or more, or more than 1 KiB of returndata or 256 bytes of output,
- an unsupported cheatcode, a call with value, a precompile, `create`, `delegatecall`, or code that is not a project artifact.

## Not supported

These tests are skipped. Run them with `forge test`.

- Tests with dynamic parameters (`bytes`, `string`, arrays, tuples).
- Projects without `via_ir`, forked state, inline configuration, `beforeTestSetup`.

## Limits

- No gas metering. A test whose result depends on gas can disagree with Forge.
- The input distribution is not Forge's. The same seed does not give the same cases as `forge test`.
- No shrinking. The tool reports every failing case, not one minimal case.
- A GPU fault other than out of memory fails the run.

## Benchmark

RTX 3050 Ti Laptop (sm_86, 4 GiB), 12-thread CPU, Foundry v1.5.1. Warm caches for both tools. Same run count, passing tests only, fuzz seed 1.

| Test | Runs | `forge test` | `forge-gpu` total | GPU time | Speedup |
| --- | --- | --- | --- | --- | --- |
| `testFuzz_Arithmetic` | 100k | 0.77 s | 0.62 s | 0.17 s | 1.2x |
| `testFuzz_Loop` | 100k | 0.81 s | 0.59 s | 0.16 s | 1.4x |
| `testFuzz_Memory` | 100k | 0.96 s | 0.56 s | 0.15 s | 1.7x |
| `testFuzz_Prank` (3 contracts) | 100k | 2.24 s | 0.95 s | 0.10 s | 2.4x |
| `testFuzz_TryDeposit` (3 contracts) | 100k | 2.49 s | 1.08 s | 0.15 s | 2.3x |
| `testFuzz_Arithmetic` | 1M | 6.73 s | 2.18 s | 1.25 s | 3.1x |
| `testFuzz_TryDeposit` (3 contracts) | 1M | 25.26 s | 2.43 s | 1.24 s | 10.4x |

- Total time is wall-clock time of the full command. GPU time includes transfers to and from the device.
- forge-gpu has a fixed cost of 0.4 to 0.9 s before the first case: project load, setup, solc Yul and module load.
- Calls between contracts gain the most. Pure 256-bit arithmetic gains the least, because division, `mulmod` and `exp` are slow on the device.
- The inputs differ between the tools. Forge also tracks gas and collects its input dictionary on each run.
- Forge runs one fuzz test on one CPU core. A full `forge test` runs tests in parallel on all cores, so the gap is smaller for a full suite.

To reproduce, in `fixtures/arithmetic`:

```sh
forge test --match-test '^testFuzz_TryDeposit\b' --fuzz-runs 1000000 --fuzz-seed 1
forge-gpu test --match-test testFuzz_TryDeposit --runs 1000000 --seed 1
```

## Tests

```sh
cargo test --release
```

The tests compare GPU status, output and verdict with Forge on the fixtures in `fixtures/arithmetic`. `tests/reproduce.rs` runs the binary end to end: report, then reproduction by case ID. The tests need a GPU.

## Layout

| Path | Content |
| --- | --- |
| `src/reference.rs` | Forge runner, setup, replay, contract discovery |
| `src/translate.rs` | Yul to CUDA C++ |
| `src/inputs.rs` | Philox calldata generator |
| `src/campaign.rs` | Batches, replay, validation, report |
| `src/gpu.rs` | Rust side of the C ABI, module cache |
| `runtime/evm.cuh` | Device EVM semantics |
| `runtime/runtime.cpp` | NVRTC compile, module load, launch |
