//! Rust side of the C ABI in runtime/runtime.h.

use crate::reference::Verdict;
use alloy_primitives::Bytes;
use eyre::{Result, bail};
use foundry_evm::{
    constants::MAGIC_ASSUME, decode::RevertDecoder, revm::interpreter::InstructionResult,
};
use std::ffi::{CStr, CString, c_char, c_int};

const SCHEMA_VERSION: u32 = 2;
const ERROR_CAPACITY: usize = 16 * 1024;
/// Matches `OUTPUT_CAPACITY` in runtime/evm.cuh.
const OUTPUT_CAPACITY: usize = 256;
/// Private EVM memory bound of each case, shared by its call frames. A case that needs more is
/// replayed on the CPU.
const MEMORY_CAPACITY: u32 = 8192;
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
    fn forge_gpu_module_create(
        source: *const c_char,
        module: *mut *mut RawModule,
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

pub struct Module(*mut RawModule);

impl Module {
    pub fn compile(source: &str) -> Result<Self> {
        let source = CString::new(source)?;
        let mut module = std::ptr::null_mut();
        let mut error = vec![0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            forge_gpu_module_create(
                source.as_ptr(),
                &mut module,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            bail!(
                unsafe { CStr::from_ptr(error.as_ptr()) }
                    .to_string_lossy()
                    .into_owned()
            );
        }
        Ok(Self(module))
    }

    /// Runs one case per calldata. Every case starts from `world`, see `Snapshot::world`.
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
        if status != 0 {
            bail!(
                unsafe { CStr::from_ptr(error.as_ptr()) }
                    .to_string_lossy()
                    .into_owned()
            );
        }
        Ok(results)
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        unsafe { forge_gpu_module_destroy(self.0) }
    }
}
