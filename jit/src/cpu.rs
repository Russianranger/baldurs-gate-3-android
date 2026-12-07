//! Exact C-ABI structures matching `engine/runtime.h`, `engine/native_tier_table64.h`,
//! and `engine/nt_import_table64.h`. Zero copyrighted game bytes.

use core::ffi::c_void;

pub const SE_OK: i32 = 0;
pub const SE_MEMORY: i32 = 1;
pub const SE_STEPS: i32 = 2;
pub const SE_TARGET: i32 = 3;
pub const SE_ALIGNMENT: i32 = 4;
pub const SE_TRAP: i32 = 5;
pub const SE_TAIL_PENDING: i32 = 257;

pub const FLAG_CF: u64 = 1;
pub const FLAG_PF: u64 = 4;
pub const FLAG_AF: u64 = 16;
pub const FLAG_ZF: u64 = 64;
pub const FLAG_SF: u64 = 128;
pub const FLAG_DF: u64 = 1024;
pub const FLAG_OF: u64 = 2048;
pub const FLAG_ARITH: u64 = FLAG_CF | FLAG_PF | FLAG_AF | FLAG_ZF | FLAG_SF | FLAG_OF;

pub const SE_RETURN_PREDICTION_CAP64: usize = 256;

pub const SE_IMP_DIRECT64: u32 = 1;
pub const SE_IMP_TIME64: u32 = 2;
pub const SE_IMP_TURNFREE64: u32 = 4;
pub const SE_NTBRIDGE_FALLBACK64: i32 = i32::MIN;

pub type SeDispatchFn64 = extern "C" fn(*mut SeCpu, u64) -> i32;
pub type SeNtFn64 = extern "C" fn(*mut SeCpu) -> i32;
pub type SeImpFn64 = extern "C" fn(*mut SeCpu) -> i32;
pub type SeNtBridgeFn64 = extern "C" fn(*mut SeCpu, u64, u64, u64) -> i32;
pub type SeCpuidFn64 = extern "C" fn(*mut c_void, u32, u32, *mut u32) -> i32;
pub type SeXgetbvFn64 = extern "C" fn(*mut c_void, u32, *mut u64) -> i32;
pub type SeSafepointFn64 = extern "C" fn(*mut SeCpu) -> i32;
pub type SeReturnContinuation64 = extern "C" fn(*mut SeCpu) -> i32;
pub type SeSyscallFn64 = extern "C" fn(*mut SeCpu) -> i32;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SeRegion {
    pub base: u64,
    pub size: u64,
    pub data: *mut u8,
    pub writable: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SeReturnPrediction64 {
    pub guest_return: u64,
    pub guest_rsp_after: u64,
    pub host_continuation: Option<SeReturnContinuation64>,
}

#[repr(C)]
pub struct SeCpu {
    pub r: [u64; 16],
    pub rip: u64,
    pub flags: u64,
    pub defined_flags: u64,
    pub xmm: [[u8; 16]; 16],
    pub regions: *mut SeRegion,
    pub region_count: usize,
    pub steps: u64,
    pub step_limit: u64,
    pub error: i32,
    pub _pad0: i32,
    pub dispatch: Option<SeDispatchFn64>,
    pub call_depth: u32,
    pub call_limit: u32,
    pub gs_base: u64,
    pub platform_context: *mut c_void,
    pub cpuid: Option<SeCpuidFn64>,
    pub xgetbv: Option<SeXgetbvFn64>,
    pub last_error: u32,
    pub mxcsr: u32,
    pub execution_context: *mut c_void,
    pub safepoint: Option<SeSafepointFn64>,
    pub return_predictions: [SeReturnPrediction64; SE_RETURN_PREDICTION_CAP64],
    pub return_prediction_depth: u32,
    pub return_prediction_overflow: u32,
    pub return_prediction_hits: u64,
    pub return_prediction_misses: u64,
    pub region_gate: *mut c_void,
    pub region_count_shared: *mut usize,
    pub fs_base: u64,
    pub syscall_fn: Option<SeSyscallFn64>,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SeNtEntry64 {
    pub entry: u64,
    pub fn_ptr: Option<SeNtFn64>,
}
unsafe impl Sync for SeNtEntry64 {}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SeNtImage64 {
    pub lo: u64,
    pub hi: u64,
    pub lookup: Option<extern "C" fn(u64) -> Option<SeNtFn64>>,
}
unsafe impl Sync for SeNtImage64 {}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SeImportEntry64 {
    pub thunk: u64,
    pub fn_ptr: Option<SeImpFn64>,
    pub flags: u32,
    pub _pad: u32,
}
unsafe impl Sync for SeImportEntry64 {}

// Compile-time layout assertions matching engine/runtime.h & nt_import_table64.h (verified on x86_64 & aarch64).
const _: () = {
    assert!(core::mem::size_of::<SeRegion>() == 32);
    assert!(core::mem::size_of::<SeReturnPrediction64>() == 24);
    assert!(core::mem::size_of::<SeImportEntry64>() == 24);
    assert!(core::mem::size_of::<SeCpu>() == 6720);
    assert!(core::mem::offset_of!(SeCpu, r) == 0);
    assert!(core::mem::offset_of!(SeCpu, rip) == 128);
    assert!(core::mem::offset_of!(SeCpu, flags) == 136);
    assert!(core::mem::offset_of!(SeCpu, defined_flags) == 144);
    assert!(core::mem::offset_of!(SeCpu, xmm) == 152);
    assert!(core::mem::offset_of!(SeCpu, regions) == 408);
    assert!(core::mem::offset_of!(SeCpu, region_count) == 416);
    assert!(core::mem::offset_of!(SeCpu, steps) == 424);
    assert!(core::mem::offset_of!(SeCpu, step_limit) == 432);
    assert!(core::mem::offset_of!(SeCpu, error) == 440);
    assert!(core::mem::offset_of!(SeCpu, dispatch) == 448);
    assert!(core::mem::offset_of!(SeCpu, call_depth) == 456);
    assert!(core::mem::offset_of!(SeCpu, call_limit) == 460);
    assert!(core::mem::offset_of!(SeCpu, gs_base) == 464);
    assert!(core::mem::offset_of!(SeCpu, cpuid) == 480);
    assert!(core::mem::offset_of!(SeCpu, xgetbv) == 488);
    assert!(core::mem::offset_of!(SeCpu, mxcsr) == 500);
    assert!(core::mem::offset_of!(SeCpu, safepoint) == 512);
    assert!(core::mem::offset_of!(SeCpu, fs_base) == 6704);
    assert!(core::mem::offset_of!(SeCpu, syscall_fn) == 6712);
};
