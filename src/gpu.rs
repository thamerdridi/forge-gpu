//! Rust side of the C ABI in runtime/runtime.h.

use crate::reference::Verdict;
use alloy_primitives::{Bytes, hex, keccak256};
use eyre::{Result, bail};
use foundry_evm::{
    constants::MAGIC_ASSUME, decode::RevertDecoder, revm::interpreter::InstructionResult,
};
use std::{
    ffi::{CStr, CString, c_char, c_int},
    fs,
    path::Path,
};

const SCHEMA_VERSION: u32 = 2;
const ERROR_CAPACITY: usize = 16 * 1024;
/// Matches `OUTPUT_CAPACITY` in runtime/evm.cuh.
const OUTPUT_CAPACITY: usize = 256;
/// Private EVM memory bound of each case, shared by its call frames. A case that needs more is
/// replayed on the CPU.
const MEMORY_CAPACITY: u32 = 8192;
/// Device memory left free when sizing a batch, for the stack, the module and the driver.
const MEMORY_RESERVE: u64 = 256 << 20;
const OUT_OF_MEMORY: c_int = 2;
pub const STATUS_RETURN: u32 = 1;
pub const STATUS_REVERT: u32 = 2;

/// Matches `CaseResult` in runtime/evm.cuh.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CaseResult {
    pub status: u32,
    pub output_size: u32,
    pub output: [u8; OUTPUT_CAPACITY],
}

impl CaseResult {
    pub fn output(&self) -> &[u8] {
        &self.output[..self.output_size as usize]
    }

    /// Returns `None` when the case must be replayed on the CPU.
    pub fn verdict(&self, decoder: &RevertDecoder) -> Option<Verdict> {
        let output = self.output();
        match self.status {
            STATUS_RETURN => Some(Verdict::Pass),
            STATUS_REVERT if output == MAGIC_ASSUME => Some(Verdict::Reject),
            STATUS_REVERT => {
                let reason = decoder.maybe_decode(output, Some(InstructionResult::Revert));
                Some(Verdict::Fail(reason.unwrap_or_default()))
            }
            _ => None,
        }
    }
}

#[repr(C)]
struct Batch {
    schema_version: u32,
    case_count: u32,
    calldata_stride: u32,
    memory_capacity: u32,
    result_size: u32,
    world_size: u32,
    world: *const u8,
    calldata: *const u8,
    calldata_sizes: *const u32,
    results: *mut CaseResult,
}

const _: () = assert!(size_of::<CaseResult>() == 264 && size_of::<Batch>() == 56);

#[repr(C)]
struct RawModule {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn forge_gpu_target(
        target: *mut c_char,
        target_capacity: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn forge_gpu_compile(
        source: *const c_char,
        cubin: *mut *mut u8,
        cubin_size: *mut usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn forge_gpu_free(cubin: *mut u8);
    fn forge_gpu_module_load(
        cubin: *const u8,
        cubin_size: usize,
        module: *mut *mut RawModule,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn forge_gpu_module_memory(
        module: *mut RawModule,
        free_bytes: *mut usize,
        case_size: *mut u32,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn forge_gpu_module_launch(
        module: *mut RawModule,
        batch: *const Batch,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn forge_gpu_module_destroy(module: *mut RawModule);
}

/// Converts a runtime status and its error buffer into a result.
fn check(status: c_int, error: &[c_char]) -> Result<()> {
    if status != 0 {
        bail!(
            unsafe { CStr::from_ptr(error.as_ptr()) }
                .to_string_lossy()
                .into_owned()
        );
    }
    Ok(())
}

/// The architecture, NVRTC version and options that a cubin is built for.
pub fn target() -> Result<String> {
    let mut target = vec![0 as c_char; 256];
    let mut error = vec![0 as c_char; ERROR_CAPACITY];
    let status = unsafe {
        forge_gpu_target(
            target.as_mut_ptr(),
            target.len(),
            error.as_mut_ptr(),
            error.len(),
        )
    };
    check(status, &error)?;
    Ok(unsafe { CStr::from_ptr(target.as_ptr()) }
        .to_string_lossy()
        .into_owned())
}

fn compile(source: &str) -> Result<Vec<u8>> {
    let source = CString::new(source)?;
    let mut cubin = std::ptr::null_mut();
    let mut size = 0;
    let mut error = vec![0 as c_char; ERROR_CAPACITY];
    let status = unsafe {
        forge_gpu_compile(
            source.as_ptr(),
            &mut cubin,
            &mut size,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    check(status, &error)?;
    let bytes = unsafe { std::slice::from_raw_parts(cubin, size) }.to_vec();
    unsafe { forge_gpu_free(cubin) };
    Ok(bytes)
}

pub struct Module(*mut RawModule);

impl Module {
    pub fn compile(source: &str) -> Result<Self> {
        Self::load(&compile(source)?)
    }

    /// Loads the module of `source` from the cache directory, or compiles and publishes it.
    /// Returns true on a cache hit. A file is the Keccak hash of the cubin, then the cubin. It
    /// appears under its final name only once complete, so concurrent builds never read a
    /// partial file. A file that fails its checksum or fails to load is rebuilt once.
    pub fn cached(source: &str, directory: &Path) -> Result<(Self, bool)> {
        let key = keccak256(
            [
                &SCHEMA_VERSION.to_le_bytes(),
                target()?.as_bytes(),
                &[0],
                source.as_bytes(),
            ]
            .concat(),
        );
        let path = directory.join(format!("{}.cubin", hex::encode(key)));
        if let Ok(bytes) = fs::read(&path)
            && bytes.len() > 32
            && keccak256(&bytes[32..]) == bytes[..32]
            && let Ok(module) = Self::load(&bytes[32..])
        {
            return Ok((module, true));
        }
        let cubin = compile(source)?;
        fs::create_dir_all(directory)?;
        let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
        fs::write(&temporary, [keccak256(&cubin).as_slice(), &cubin].concat())?;
        fs::rename(&temporary, &path)?;
        Ok((Self::load(&cubin)?, false))
    }

    fn load(cubin: &[u8]) -> Result<Self> {
        let mut module = std::ptr::null_mut();
        let mut error = vec![0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            forge_gpu_module_load(
                cubin.as_ptr(),
                cubin.len(),
                &mut module,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check(status, &error)?;
        Ok(Self(module))
    }

    /// The number of cases with calldata of up to `calldata_stride` bytes that fit in free
    /// device memory after the reserve.
    pub fn capacity(&self, calldata_stride: usize) -> Result<u64> {
        let mut free = 0;
        let mut case_size = 0;
        let mut error = vec![0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            forge_gpu_module_memory(
                self.0,
                &mut free,
                &mut case_size,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check(status, &error)?;
        let per_case = case_size as u64
            + MEMORY_CAPACITY as u64
            + size_of::<CaseResult>() as u64
            + calldata_stride as u64
            + 4;
        Ok(((free as u64).saturating_sub(MEMORY_RESERVE) / per_case).max(1))
    }

    /// Runs one case per calldata. Every case starts from `world`, see `Snapshot::world`. When
    /// the device cannot allocate the batch, runs the same cases again in two halves.
    pub fn run(&self, world: &[u8], calldata: &[Bytes]) -> Result<Vec<CaseResult>> {
        let stride = calldata.iter().map(|case| case.len()).max().unwrap_or(0);
        let mut packed = vec![0; stride * calldata.len()];
        for (index, case) in calldata.iter().enumerate() {
            packed[index * stride..][..case.len()].copy_from_slice(case);
        }
        let sizes: Vec<u32> = calldata.iter().map(|case| case.len() as u32).collect();
        let empty = CaseResult {
            status: 0,
            output_size: 0,
            output: [0; OUTPUT_CAPACITY],
        };
        let mut results = vec![empty; calldata.len()];
        let batch = Batch {
            schema_version: SCHEMA_VERSION,
            case_count: calldata.len().try_into()?,
            calldata_stride: stride.try_into()?,
            memory_capacity: MEMORY_CAPACITY,
            result_size: size_of::<CaseResult>() as u32,
            world_size: world.len().try_into()?,
            world: world.as_ptr(),
            calldata: packed.as_ptr(),
            calldata_sizes: sizes.as_ptr(),
            results: results.as_mut_ptr(),
        };
        let mut error = vec![0 as c_char; ERROR_CAPACITY];
        let status =
            unsafe { forge_gpu_module_launch(self.0, &batch, error.as_mut_ptr(), error.len()) };
        if status == OUT_OF_MEMORY && calldata.len() > 1 {
            let (first, second) = calldata.split_at(calldata.len() / 2);
            let mut results = self.run(world, first)?;
            results.extend(self.run(world, second)?);
            return Ok(results);
        }
        check(status, &error)?;
        Ok(results)
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        unsafe { forge_gpu_module_destroy(self.0) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_rebuilds_a_corrupted_module() {
        let source = format!(
            "{}\n__device__ void forge_gpu_test(Context& ctx) {{}}\n__device__ bool run_contract(Context& ctx) {{ return false; }}\n",
            include_str!("../runtime/evm.cuh")
        );
        let directory =
            std::env::temp_dir().join(format!("forge-gpu-cache-{}", std::process::id()));
        assert!(!Module::cached(&source, &directory).unwrap().1);
        assert!(Module::cached(&source, &directory).unwrap().1);
        let path = fs::read_dir(&directory)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let mut bytes = fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        fs::write(&path, bytes).unwrap();
        assert!(!Module::cached(&source, &directory).unwrap().1);
        assert!(Module::cached(&source, &directory).unwrap().1);
        assert_eq!(fs::read_dir(&directory).unwrap().count(), 1);
        fs::remove_dir_all(directory).unwrap();
    }

    /// A batch far beyond device memory runs in smaller launches with the same results.
    #[test]
    fn oversized_batch_splits_on_out_of_memory() {
        let source = format!(
            "{}\n__device__ void forge_gpu_test(Context& ctx) {{ evm_return(ctx, word_zero(), word_from_u32(ctx.calldata[0])); }}\n__device__ bool run_contract(Context& ctx) {{ return false; }}\n",
            include_str!("../runtime/evm.cuh")
        );
        let module = Module::compile(&source).unwrap();
        let count = 1 << 20;
        assert!(module.capacity(1).unwrap() < count);
        let calldata: Vec<Bytes> = (0..count)
            .map(|index| Bytes::from(vec![(index % 33) as u8]))
            .collect();
        let world = vec![0u8; 13 * 32];
        let results = module.run(&world, &calldata).unwrap();
        assert_eq!(results.len(), calldata.len());
        for (index, result) in results.iter().enumerate() {
            assert_eq!(
                (result.status, result.output_size),
                (STATUS_RETURN, (index % 33) as u32)
            );
        }
    }
}
