//! Clean-room Direct AArch64 Register-Pinned Dynarec backend for BG3 Android.
//!
//! Eliminates Cranelift's per-function `SeCpu` prologue/epilogue loads/stores,
//! call-site register flushes/reloads, software RFLAGS reconstruction, and
//! `SE_TAIL_PENDING` bounce overhead by permanently pinning all 16 x86-64 GPRs
//! (`x0..x15`) and all 16 128-bit XMM registers (`v0..v15`) in AArch64 hardware
//! registers and lowering flags directly to hardware `NZCV`.
//!
//! Register Map (AArch64 Dynarec ABI):
//! - `x0..x15`   : Guest RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8..R15
//! - `v0..v15`   : Guest XMM0..XMM15 (128-bit live across all Dynarec calls!)
//! - `x16`       : Return address popped on RET / tail target VA
//! - `w17`       : Return status (`SE_OK = 0` or `SE_TAIL_PENDING = 257` / error)
//! - `x18`       : NEVER TOUCHED (Android platform / ShadowCallStack register!)
//! - `x19`       : `SeCpu *cpu`
//! - `x20`       : `CodeTable::slots` base pointer
//! - `x21`       : `cpu->fs_base` (TLS base; reloaded across C-ABI calls)
//! - `x22..x25`  : Emitter scratch `T0..T3`
//! - `x26`       : `&DYNAREC_RT` (trampoline & C helper pointer table -> 0 relocs!)
//! - `x27..x28`  : EA / load / store internal scratch `T4..T5`
//! - `x29, x30`  : Native FP/LR (saved ONLY in non-leaf functions!)
//! - `v16..v23`  : NEON scratch registers `VT0..VT7`

#![allow(dead_code)]

use crate::arena::{
    WxArena, CODE_TABLE_HASH_MUL, CODE_TABLE_HASH_SHIFT, TAG_EH, TAG_FAST_SYSV,
};
use crate::arm64_asm::{Arm64Asm, Cond, FP, LR, SP, XZR};
use crate::cpu::*;
use crate::decoder::{DecodedFunction, MappedPe};
use crate::lower::{compute_live_flags_detailed, gpr_info, xmm_index, CompiledCode};
use crate::memory::{
    se_jit_dynarec_miss, se_jit_finish_direct_call, se_jit_lock_cmpxchg16b, se_jit_rep_string,
};
use crate::lower::se_jit_idiv;
use iced_x86::{
    ConditionCode, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory,
    Mnemonic, OpKind, Register, RflagsBits,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

const CPU_REG: u32 = 19;
const TABLE_REG: u32 = 20;
const FS_REG: u32 = 21;
const T0: u32 = 22;
const T1: u32 = 23;
const T2: u32 = 24;
const T3: u32 = 25;
const RT_REG: u32 = 26;
const T4: u32 = 27;
const T5: u32 = 28;
const RA_REG: u32 = 16;
const RC_REG: u32 = 17;
const RSP_REG: u32 = 4;
const RBP_REG: u32 = 5;
const RAX_REG: u32 = 0;
const RCX_REG: u32 = 1;
const RDX_REG: u32 = 2;

const VT0: u32 = 16;
const VT1: u32 = 17;
const VT2: u32 = 18;
const VT3: u32 = 19;
const VT4: u32 = 20;

const OFF_CALL_C_ABI: u32 = 0;
const OFF_CALL_MISS: u32 = 8;
const OFF_FINISH_DIRECT: u32 = 16;
const OFF_FN_MISS: u32 = 24;
const OFF_FN_FINISH: u32 = 32;
const OFF_FN_IDIV: u32 = 40;
const OFF_IDIV_TRAMP: u32 = 48;
const OFF_REP_TRAMP: u32 = 56;
const OFF_FN_REP: u32 = 64;
const OFF_CMPXCHG16B_TRAMP: u32 = 72;
const OFF_FN_CMPXCHG16B: u32 = 80;
const OFF_CALL_FAST_SYSV: u32 = 88;
const OFF_DIRECT_CALL_TRAMP: u32 = 96;
const OFF_DIRECT_TAIL_TRAMP: u32 = 104;
const OFF_HASH_MUL: u32 = 112;

#[repr(C)]
pub struct DynarecRuntime {
    pub call_c_abi: usize,
    pub call_miss: usize,
    pub finish_direct: usize,
    pub fn_miss: usize,
    pub fn_finish: usize,
    pub fn_idiv: usize,
    pub idiv_tramp: usize,
    pub rep_tramp: usize,
    pub fn_rep: usize,
    pub cmpxchg16b_tramp: usize,
    pub fn_cmpxchg16b: usize,
    pub call_fast_sysv: usize,
    pub direct_call_tramp: usize,
    pub direct_tail_tramp: usize,
    pub hash_mul: u64,
}

const _: () = {
    assert!(core::mem::offset_of!(DynarecRuntime, call_c_abi) == OFF_CALL_C_ABI as usize);
    assert!(core::mem::offset_of!(DynarecRuntime, call_miss) == OFF_CALL_MISS as usize);
    assert!(core::mem::offset_of!(DynarecRuntime, finish_direct) == OFF_FINISH_DIRECT as usize);
    assert!(core::mem::offset_of!(DynarecRuntime, fn_miss) == OFF_FN_MISS as usize);
    assert!(core::mem::offset_of!(DynarecRuntime, fn_finish) == OFF_FN_FINISH as usize);
    assert!(core::mem::offset_of!(DynarecRuntime, fn_idiv) == OFF_FN_IDIV as usize);
    assert!(core::mem::offset_of!(DynarecRuntime, idiv_tramp) == OFF_IDIV_TRAMP as usize);
    assert!(core::mem::offset_of!(DynarecRuntime, rep_tramp) == OFF_REP_TRAMP as usize);
    assert!(core::mem::offset_of!(DynarecRuntime, fn_rep) == OFF_FN_REP as usize);
    assert!(core::mem::offset_of!(DynarecRuntime, cmpxchg16b_tramp) == OFF_CMPXCHG16B_TRAMP as usize);
    assert!(core::mem::offset_of!(DynarecRuntime, fn_cmpxchg16b) == OFF_FN_CMPXCHG16B as usize);
    assert!(core::mem::offset_of!(DynarecRuntime, call_fast_sysv) == OFF_CALL_FAST_SYSV as usize);
    assert!(core::mem::offset_of!(DynarecRuntime, direct_call_tramp) == OFF_DIRECT_CALL_TRAMP as usize);
    assert!(core::mem::offset_of!(DynarecRuntime, direct_tail_tramp) == OFF_DIRECT_TAIL_TRAMP as usize);
    assert!(core::mem::offset_of!(DynarecRuntime, hash_mul) == OFF_HASH_MUL as usize);
};

pub type DynarecEnterFn = unsafe extern "C" fn(*mut SeCpu, *const u8) -> i32;

pub struct DynarecTrampolines {
    pub enter: DynarecEnterFn,
    pub rt: Box<DynarecRuntime>,
}
unsafe impl Send for DynarecTrampolines {}
unsafe impl Sync for DynarecTrampolines {}

static TRAMPS: OnceLock<DynarecTrampolines> = OnceLock::new();

// Diagnostic fallback counters (indexed by iced_x86 Mnemonic as usize, up to 2048).
static FALLBACK_REASON_FLAGS: AtomicU64 = AtomicU64::new(0);
static FALLBACK_REASON_MNEM: [AtomicU64; 2048] = [const { AtomicU64::new(0) }; 2048];

pub fn record_fallback_mnemonic(m: Mnemonic) {
    let idx = (m as usize).min(2047);
    FALLBACK_REASON_MNEM[idx].fetch_add(1, Ordering::Relaxed);
}

pub fn format_top_fallbacks() -> String {
    let mut counts: Vec<(u64, usize)> = Vec::new();
    for (i, c) in FALLBACK_REASON_MNEM.iter().enumerate() {
        let v = c.load(Ordering::Relaxed);
        if v > 0 {
            counts.push((v, i));
        }
    }
    counts.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let fl = FALLBACK_REASON_FLAGS.load(Ordering::Relaxed);
    let mut out = format!("flags={fl}");
    for (cnt, id) in counts.into_iter().take(6) {
        out.push_str(&format!(" m{id}={cnt}"));
    }
    out
}

/// Emit `flush x0..x15 & v0..v15 -> cpu (x19)` using `T4` as temp.
fn emit_flush_all(a: &mut Arm64Asm) {
    for i in (0..16).step_by(2) {
        a.stp64(i as u32, (i + 1) as u32, CPU_REG, (i * 8) as i32);
    }
    a.add_imm(true, T4, CPU_REG, 152, false);
    for i in 0..16 {
        a.stur_q(i as u32, T4, (i * 16) as i32);
    }
}

/// Emit `reload x0..x15, v0..v15, x21(fs_base) <- cpu (x19)` using `T4` as temp.
fn emit_reload_all(a: &mut Arm64Asm) {
    for i in (0..16).step_by(2) {
        a.ldp64(i as u32, (i + 1) as u32, CPU_REG, (i * 8) as i32);
    }
    a.add_imm(true, T4, CPU_REG, 152, false);
    for i in 0..16 {
        a.ldur_q(i as u32, T4, (i * 16) as i32);
    }
    a.ldr_uimm(FS_REG, CPU_REG, 6704, 8);
}

fn emit_dynarec_enter(table_ptr: u64, rt_ptr: u64) -> Result<Vec<u8>, String> {
    let mut a = Arm64Asm::new(128);
    // Save AAPCS64 callee-saved x19..x30 (96B) + d8..d15 (64B) = 160B.
    a.sub_imm(true, SP, SP, 160, false);
    a.stp64(19, 20, SP, 0);
    a.stp64(21, 22, SP, 16);
    a.stp64(23, 24, SP, 32);
    a.stp64(25, 26, SP, 48);
    a.stp64(27, 28, SP, 64);
    a.stp64(FP, LR, SP, 80);
    a.stp_d(8, 9, SP, 96);
    a.stp_d(10, 11, SP, 112);
    a.stp_d(12, 13, SP, 128);
    a.stp_d(14, 15, SP, 144);

    a.mov_reg(true, CPU_REG, 0);
    a.mov_reg(true, T3, 1); // entry_fn
    a.ldr_lit64(TABLE_REG, table_ptr);
    a.ldr_lit64(RT_REG, rt_ptr);
    emit_reload_all(&mut a);

    // Call Dynarec function
    a.blr(T3);

    // Store guest GPRs, XMMs, rip (x16) back to cpu
    emit_flush_all(&mut a);
    a.str_uimm(RA_REG, CPU_REG, 128, 8);
    a.mov_reg(false, 0, RC_REG); // return rc in w0

    // Restore AAPCS64 callee-saved regs
    a.ldp_d(8, 9, SP, 96);
    a.ldp_d(10, 11, SP, 112);
    a.ldp_d(12, 13, SP, 128);
    a.ldp_d(14, 15, SP, 144);
    a.ldp64(19, 20, SP, 0);
    a.ldp64(21, 22, SP, 16);
    a.ldp64(23, 24, SP, 32);
    a.ldp64(25, 26, SP, 48);
    a.ldp64(27, 28, SP, 64);
    a.ldp64(FP, LR, SP, 80);
    a.add_imm(true, SP, SP, 160, false);
    a.ret();
    a.finish()
}

/// Shared trampoline `rt.call_c_abi`:
/// Input: `x16` = C-ABI function `extern "C" fn(*mut SeCpu) -> i32` (tag already stripped).
/// Output: `w17` = rc, `x16` = `cpu->rip`, all guest regs & `fs_base` reloaded.
/// Also works as a tail-call target (`BR`) once the caller has popped its own `(x29, x30)`.
fn emit_tramp_call_c_abi() -> Result<Vec<u8>, String> {
    let mut a = Arm64Asm::new(80);
    a.stp64_pre(FP, LR, SP, -16);
    emit_flush_all(&mut a);
    a.mov_reg(true, 0, CPU_REG);
    a.blr(RA_REG);
    a.mov_reg(false, RC_REG, 0);
    a.ldr_uimm(RA_REG, CPU_REG, 128, 8);
    emit_reload_all(&mut a);
    a.ldp64_post(FP, LR, SP, 16);
    a.ret();
    a.finish()
}

/// Shared trampoline `rt.call_miss`:
/// Input: `x22 (T0)` = target VA, `x23 (T1)` = resume_pc (already pushed on guest stack!).
/// Output: `w17` = rc, `x16` = `cpu->rip`, all guest regs & `fs_base` reloaded.
fn emit_tramp_call_miss() -> Result<Vec<u8>, String> {
    let mut a = Arm64Asm::new(80);
    a.stp64_pre(FP, LR, SP, -16);
    emit_flush_all(&mut a);
    a.mov_reg(true, 0, CPU_REG);
    a.mov_reg(true, 1, T0);
    a.mov_reg(true, 2, T1);
    a.ldr_uimm(T5, RT_REG, OFF_FN_MISS, 8);
    a.blr(T5);
    a.mov_reg(false, RC_REG, 0);
    a.ldr_uimm(RA_REG, CPU_REG, 128, 8);
    emit_reload_all(&mut a);
    a.ldp64_post(FP, LR, SP, 16);
    a.ret();
    a.finish()
}

/// Shared trampoline `rt.finish_direct`:
/// Input: `x16` = callee returned rip/tail-target, `w17` = callee rc, `x22 (T0)` = resume_pc.
/// Output: `w17` = rc (`SE_OK` if resumed normally, else `SE_TAIL_PENDING` / error), `x16` = `cpu->rip`.
fn emit_tramp_finish_direct() -> Result<Vec<u8>, String> {
    let mut a = Arm64Asm::new(80);
    a.stp64_pre(FP, LR, SP, -16);
    emit_flush_all(&mut a);
    a.str_uimm(RA_REG, CPU_REG, 128, 8); // cpu->rip = x16
    a.mov_reg(true, 0, CPU_REG);
    a.mov_reg(false, 1, RC_REG);
    a.mov_reg(true, 2, T0);
    a.ldr_uimm(T5, RT_REG, OFF_FN_FINISH, 8);
    a.blr(T5);
    a.mov_reg(false, RC_REG, 0);
    a.ldr_uimm(RA_REG, CPU_REG, 128, 8);
    emit_reload_all(&mut a);
    a.ldp64_post(FP, LR, SP, 16);
    a.ret();
    a.finish()
}

/// Shared trampoline `rt.idiv_tramp`:
/// Input: `x22 (T0)` = divisor, `w23 (T1)` = size, `w24 (T2)` = signed.
/// Output: `w17` = rc, RAX/RDX updated.
fn emit_tramp_idiv() -> Result<Vec<u8>, String> {
    let mut a = Arm64Asm::new(80);
    a.stp64_pre(FP, LR, SP, -16);
    emit_flush_all(&mut a);
    a.mov_reg(true, 0, CPU_REG);
    a.mov_reg(true, 1, T0);
    a.mov_reg(false, 2, T1);
    a.mov_reg(false, 3, T2);
    a.ldr_uimm(T5, RT_REG, OFF_FN_IDIV, 8);
    a.blr(T5);
    a.mov_reg(false, RC_REG, 0);
    emit_reload_all(&mut a);
    a.ldp64_post(FP, LR, SP, 16);
    a.ret();
    a.finish()
}

/// Shared trampoline `rt.rep_tramp`:
/// Input: `w22 (T0)` = op_flags, `w23 (T1)` = elem_size.
/// Clears DF in cpu->flags (always 0 in Dynarec) before calling `se_jit_rep_string`.
fn emit_tramp_rep() -> Result<Vec<u8>, String> {
    let mut a = Arm64Asm::new(84);
    a.stp64_pre(FP, LR, SP, -16);
    emit_flush_all(&mut a);
    // Ensure cpu->flags has DF=0 (bit 10 clear), reserved bit 1 set.
    a.movz(true, T5, 2, 0);
    a.str_uimm(T5, CPU_REG, 136, 8);
    a.mov_reg(true, 0, CPU_REG);
    a.mov_reg(false, 1, T0);
    a.mov_reg(false, 2, T1);
    a.ldr_uimm(T5, RT_REG, OFF_FN_REP, 8);
    a.blr(T5);
    a.mov_reg(false, RC_REG, 0);
    emit_reload_all(&mut a);
    a.ldp64_post(FP, LR, SP, 16);
    a.ret();
    a.finish()
}

/// Shared trampoline `rt.cmpxchg16b_tramp`:
/// Input: `x22 (T0)` = addr. Output: `w0` -> `w22 (T0)` = eq (1 or 0), NZCV Z set (`cmp w22, #1`!).
fn emit_tramp_cmpxchg16b() -> Result<Vec<u8>, String> {
    let mut a = Arm64Asm::new(84);
    a.stp64_pre(FP, LR, SP, -16);
    emit_flush_all(&mut a);
    a.mov_reg(true, 0, CPU_REG);
    a.mov_reg(true, 1, T0);
    a.movz(false, 2, 1, 0); // identity = 1
    a.ldr_uimm(T5, RT_REG, OFF_FN_CMPXCHG16B, 8);
    a.blr(T5);
    a.mov_reg(false, T0, 0); // save eq (1 or 0) in T0 (preserved across reload!)
    emit_reload_all(&mut a);
    a.cmp_imm(false, T0, 1); // Z=1 iff eq==1!
    a.ldp64_post(FP, LR, SP, 16);
    a.ret();
    a.finish()
}

/// Ultra-fast zero-SeCpu-spill trampoline `rt.call_fast_sysv`:
/// Input: `x16` = native ARM64 C function `fn(u64, u64, u64, u64, u64, u64) -> u64` (tag stripped).
/// SysV x86-64 integer args are ALREADY in `x7(rdi), x6(rsi), x2(rdx), x1(rcx), x8(r8), x9(r9)`!
/// In Linux SysV x86-64 ABI, all XMM0..XMM15 and RAX/RCX/RDX/RSI/RDI/R8..R11 are caller-saved,
/// so we ONLY preserve the 7 SysV callee-saved GPRs (`x3, x4, x5, x12..x15`) + `(x29, x30)`!
/// Zero `SeCpu` memory traffic, zero 512-byte XMM spill/reload!
fn emit_tramp_call_fast_sysv() -> Result<Vec<u8>, String> {
    let mut a = Arm64Asm::new(40);
    a.sub_imm(true, SP, SP, 80, false);
    a.stp64(FP, LR, SP, 0);
    a.stp64(3, 4, SP, 16);   // rbx, rsp
    a.stp64(5, 12, SP, 32);  // rbp, r12
    a.stp64(13, 14, SP, 48); // r13, r14
    a.str_uimm(15, SP, 64, 8); // r15

    // Shuffle SysV x86-64 (rdi, rsi, rdx, rcx, r8, r9, [rsp+8], [rsp+16]) -> AAPCS64 (x0..x7)!
    // Supports up to 8 integer/pointer args (including vkCmdBindDescriptorSets!) with zero SeCpu spills!
    a.mov_reg(true, 10, 1);    // save rcx
    a.mov_reg(true, 11, 2);    // save rdx
    a.mov_reg(true, 0, 7);     // arg0 = rdi
    a.mov_reg(true, 1, 6);     // arg1 = rsi
    a.ldp64(6, 7, RSP_REG, 8); // arg6 = [rsp+8], arg7 = [rsp+16] (before overwriting x4!)
    a.mov_reg(true, 2, 11);    // arg2 = rdx
    a.mov_reg(true, 3, 10);    // arg3 = rcx
    a.mov_reg(true, 4, 8);     // arg4 = r8
    a.mov_reg(true, 5, 9);     // arg5 = r9

    a.blr(RA_REG); // return value lands directly in x0 (guest RAX)!

    // Restore callee-saved GPRs + FP/LR (x19..x28 preserved automatically by AAPCS64!)
    a.ldr_uimm(15, SP, 64, 8);
    a.ldp64(13, 14, SP, 48);
    a.ldp64(5, 12, SP, 32);
    a.ldp64(3, 4, SP, 16);
    a.ldp64(FP, LR, SP, 0);
    a.add_imm(true, SP, SP, 80, false);

    // Pop guest return address from [RSP] into x16, w17 = SE_OK (0), return to caller!
    a.ldr64_post(RA_REG, RSP_REG, 8);
    a.movz(false, RC_REG, SE_OK as u16, 0);
    a.ret();
    a.finish()
}

/// Per-import Dynarec-ABI (`tags = 0`) zero-spill native SysV wrapper stub.
/// Supports up to 8 integer/pointer args (`x0..x7`) AND 8 float/double args (`v0..v7`),
/// returning in `x0` (RAX) and/or `v0` (XMM0) with ZERO `SeCpu` spills!
/// Because it uses the exact Dynarec callee ABI (`tags = 0`), BOTH direct PLT calls (`BL wrapper`)
/// AND indirect Vulkan calls (`BLR wrapper` with zero `tagged_lbl` jump!) execute straight-line!
pub fn emit_fast_sysv_wrapper(host_fn: usize) -> Result<Vec<u8>, String> {
    let mut a = Arm64Asm::new(40);
    a.sub_imm(true, SP, SP, 80, false);
    a.stp64(FP, LR, SP, 0);
    a.stp64(3, 4, SP, 16);     // rbx, rsp
    a.stp64(5, 12, SP, 32);    // rbp, r12
    a.stp64(13, 14, SP, 48);   // r13, r14
    a.str_uimm(15, SP, 64, 8); // r15

    a.mov_reg(true, 10, 1);    // save rcx
    a.mov_reg(true, 11, 2);    // save rdx
    a.mov_reg(true, 0, 7);     // arg0 = rdi
    a.mov_reg(true, 1, 6);     // arg1 = rsi
    a.ldp64(6, 7, RSP_REG, 8); // arg6 = [rsp+8], arg7 = [rsp+16]
    a.mov_reg(true, 2, 11);    // arg2 = rdx
    a.mov_reg(true, 3, 10);    // arg3 = rcx
    a.mov_reg(true, 4, 8);     // arg4 = r8
    a.mov_reg(true, 5, 9);     // arg5 = r9

    a.ldr_lit64(RA_REG, host_fn as u64);
    a.blr(RA_REG);

    a.ldr_uimm(15, SP, 64, 8);
    a.ldp64(13, 14, SP, 48);
    a.ldp64(5, 12, SP, 32);
    a.ldp64(3, 4, SP, 16);
    a.ldp64(FP, LR, SP, 0);
    a.add_imm(true, SP, SP, 80, false);

    a.ldr64_post(RA_REG, RSP_REG, 8);
    a.movz(false, RC_REG, SE_OK as u16, 0);
    a.ret();
    a.finish()
}

/// Shared cold direct-call 4-probe dispatcher (`rt.direct_call_tramp`):
/// Shrinks every per-call-site cold stub from ~180 bytes down to 16 bytes so the entire
/// 165k-function JIT cache fits inside one 128 MiB contiguous VA window (~99.5% direct BL patched!).
/// Input: `T0 (x22)` = target_va, `T1 (x23)` = resume_pc, `LR (x30)` = caller's `after_call_lbl`.
fn emit_tramp_direct_call() -> Result<Vec<u8>, String> {
    let mut a = Arm64Asm::new(48);
    a.ldr_uimm(T2, RT_REG, OFF_HASH_MUL, 8);
    a.mul(true, T2, T0, T2);
    a.lsr_imm(true, T2, T2, CODE_TABLE_HASH_SHIFT);
    a.add_reg_lsl(true, T2, TABLE_REG, T2, 4);

    let hit = a.new_label();
    let tagged = a.new_label();
    let real_miss = a.new_label();
    let fast_sysv = a.new_label();

    for p in 0..4u32 {
        let next_p = if p + 1 < 4 { a.new_label() } else { real_miss };
        a.ldp64(T3, RA_REG, T2, (p * 16) as i32);
        a.cmp_reg(true, T3, T0);
        a.b_cond(Cond::Ne, next_p);
        a.cbnz(true, RA_REG, hit);
        a.b(real_miss);
        if p + 1 < 4 {
            a.bind(next_p);
        }
    }

    a.bind(hit);
    a.tst_imm3(RA_REG);
    a.b_cond(Cond::Ne, tagged);
    a.br(RA_REG); // Dynarec callee returns straight to LR = after_call_lbl!

    a.bind(tagged);
    a.and_imm3(T3, RA_REG);
    a.cmp_imm(true, T3, TAG_EH as u32);
    a.b_cond(Cond::Eq, real_miss);
    a.bic_imm3(RA_REG, RA_REG);
    a.cmp_imm(true, T3, TAG_FAST_SYSV as u32);
    a.b_cond(Cond::Eq, fast_sysv);
    a.ldr_uimm(T3, RT_REG, OFF_CALL_C_ABI, 8);
    a.br(T3);
    a.bind(fast_sysv);
    a.ldr_uimm(T3, RT_REG, OFF_CALL_FAST_SYSV, 8);
    a.br(T3);

    a.bind(real_miss);
    a.ldr_uimm(T3, RT_REG, OFF_CALL_MISS, 8);
    a.br(T3); // returns to LR = after_call_lbl (which checks RC_REG & RA_REG == resume_pc)!
    a.finish()
}

/// Shared cold direct-tail 4-probe dispatcher (`rt.direct_tail_tramp`):
/// Shrinks every per-tail-site cold stub from ~160 bytes down to 12 bytes!
/// Input: `T0 (x22)` = target_va, caller's `(FP, LR)` already popped.
fn emit_tramp_direct_tail() -> Result<Vec<u8>, String> {
    let mut a = Arm64Asm::new(48);
    a.ldr_uimm(T2, RT_REG, OFF_HASH_MUL, 8);
    a.mul(true, T2, T0, T2);
    a.lsr_imm(true, T2, T2, CODE_TABLE_HASH_SHIFT);
    a.add_reg_lsl(true, T2, TABLE_REG, T2, 4);

    let hit = a.new_label();
    let tagged = a.new_label();
    let real_miss = a.new_label();
    let fast_sysv = a.new_label();

    for p in 0..4u32 {
        let next_p = if p + 1 < 4 { a.new_label() } else { real_miss };
        a.ldp64(T3, RA_REG, T2, (p * 16) as i32);
        a.cmp_reg(true, T3, T0);
        a.b_cond(Cond::Ne, next_p);
        a.cbnz(true, RA_REG, hit);
        a.b(real_miss);
        if p + 1 < 4 {
            a.bind(next_p);
        }
    }

    a.bind(hit);
    a.tst_imm3(RA_REG);
    a.b_cond(Cond::Ne, tagged);
    a.br(RA_REG);

    a.bind(tagged);
    a.and_imm3(T3, RA_REG);
    a.cmp_imm(true, T3, TAG_EH as u32);
    a.b_cond(Cond::Eq, real_miss);
    a.bic_imm3(RA_REG, RA_REG);
    a.cmp_imm(true, T3, TAG_FAST_SYSV as u32);
    a.b_cond(Cond::Eq, fast_sysv);
    a.ldr_uimm(T3, RT_REG, OFF_CALL_C_ABI, 8);
    a.br(T3);
    a.bind(fast_sysv);
    a.ldr_uimm(T3, RT_REG, OFF_CALL_FAST_SYSV, 8);
    a.br(T3);

    a.bind(real_miss);
    a.mov_reg(true, RA_REG, T0);
    a.movz(false, RC_REG, SE_TAIL_PENDING as u16, 0);
    a.ret();
    a.finish()
}

/// Initialize the per-process Dynarec entry stub and shared trampolines once.
pub fn init_trampolines(arena: &WxArena, table_ptr: u64) -> &'static DynarecTrampolines {
    TRAMPS.get_or_init(|| {
        let call_c_abi = arena.emit(&emit_tramp_call_c_abi().unwrap()).unwrap() as usize;
        let call_miss = arena.emit(&emit_tramp_call_miss().unwrap()).unwrap() as usize;
        let finish_direct = arena.emit(&emit_tramp_finish_direct().unwrap()).unwrap() as usize;
        let idiv_tramp = arena.emit(&emit_tramp_idiv().unwrap()).unwrap() as usize;
        let rep_tramp = arena.emit(&emit_tramp_rep().unwrap()).unwrap() as usize;
        let cmpxchg16b_tramp = arena.emit(&emit_tramp_cmpxchg16b().unwrap()).unwrap() as usize;
        let call_fast_sysv = arena.emit(&emit_tramp_call_fast_sysv().unwrap()).unwrap() as usize;
        let direct_call_tramp = arena.emit(&emit_tramp_direct_call().unwrap()).unwrap() as usize;
        let direct_tail_tramp = arena.emit(&emit_tramp_direct_tail().unwrap()).unwrap() as usize;

        let rt = Box::new(DynarecRuntime {
            call_c_abi,
            call_miss,
            finish_direct,
            fn_miss: se_jit_dynarec_miss as *const () as usize,
            fn_finish: se_jit_finish_direct_call as *const () as usize,
            fn_idiv: se_jit_idiv as *const () as usize,
            idiv_tramp,
            rep_tramp,
            fn_rep: se_jit_rep_string as *const () as usize,
            cmpxchg16b_tramp,
            fn_cmpxchg16b: se_jit_lock_cmpxchg16b as *const () as usize,
            call_fast_sysv,
            direct_call_tramp,
            direct_tail_tramp,
            hash_mul: CODE_TABLE_HASH_MUL,
        });
        let rt_ptr = (&*rt as *const DynarecRuntime) as u64;
        let enter_ptr = arena.emit(&emit_dynarec_enter(table_ptr, rt_ptr).unwrap()).unwrap();
        let enter: DynarecEnterFn = unsafe { core::mem::transmute(enter_ptr) };
        DynarecTrampolines { enter, rt }
    })
}

#[inline(always)]
pub fn dynarec_enter_fn() -> Option<DynarecEnterFn> {
    TRAMPS.get().map(|t| t.enter)
}

// ============================================================================
// Flag-mode tracking & eligibility analysis
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum FlagMode {
    Unknown,
    AddNormal,   // ARM64 C == x86 CF
    SubInverted, // ARM64 C == !x86 CF
    FloatCmp,    // ARM64 FCMP NZCV directly
}

#[inline]
fn is_supported_mnemonic(ins: &Instruction) -> bool {
    let m = ins.mnemonic();
    if ins.has_rep_prefix() || ins.has_repe_prefix() || ins.has_repne_prefix() {
        return matches!(
            m,
            Mnemonic::Movsb
                | Mnemonic::Movsw
                | Mnemonic::Movsd
                | Mnemonic::Movsq
                | Mnemonic::Stosb
                | Mnemonic::Stosw
                | Mnemonic::Stosd
                | Mnemonic::Stosq
        );
    }
    if ins.has_lock_prefix() {
        return matches!(
            m,
            Mnemonic::Add
                | Mnemonic::Sub
                | Mnemonic::And
                | Mnemonic::Or
                | Mnemonic::Xor
                | Mnemonic::Inc
                | Mnemonic::Dec
                | Mnemonic::Xadd
                | Mnemonic::Xchg
                | Mnemonic::Cmpxchg
                | Mnemonic::Cmpxchg16b
                | Mnemonic::Bts
                | Mnemonic::Btr
                | Mnemonic::Btc
        );
    }
    match m {
        Mnemonic::Nop
        | Mnemonic::Fnop
        | Mnemonic::Endbr64
        | Mnemonic::Prefetcht0
        | Mnemonic::Prefetcht1
        | Mnemonic::Prefetcht2
        | Mnemonic::Prefetchnta
        | Mnemonic::Prefetchw
        | Mnemonic::Pause
        | Mnemonic::Lfence
        | Mnemonic::Sfence
        | Mnemonic::Mfence
        | Mnemonic::Cld
        | Mnemonic::Mov
        | Mnemonic::Movzx
        | Mnemonic::Movsx
        | Mnemonic::Movsxd
        | Mnemonic::Lea
        | Mnemonic::Xchg
        | Mnemonic::Bswap
        | Mnemonic::Cbw
        | Mnemonic::Cwde
        | Mnemonic::Cdqe
        | Mnemonic::Cdq
        | Mnemonic::Cqo
        | Mnemonic::Push
        | Mnemonic::Pop
        | Mnemonic::Leave
        | Mnemonic::Add
        | Mnemonic::Sub
        | Mnemonic::Cmp
        | Mnemonic::Adc
        | Mnemonic::Sbb
        | Mnemonic::Inc
        | Mnemonic::Dec
        | Mnemonic::Neg
        | Mnemonic::Not
        | Mnemonic::And
        | Mnemonic::Or
        | Mnemonic::Xor
        | Mnemonic::Test
        | Mnemonic::Shl
        | Mnemonic::Sal
        | Mnemonic::Shr
        | Mnemonic::Sar
        | Mnemonic::Rol
        | Mnemonic::Ror
        | Mnemonic::Shld
        | Mnemonic::Shrd
        | Mnemonic::Bt
        | Mnemonic::Bts
        | Mnemonic::Btr
        | Mnemonic::Btc
        | Mnemonic::Bsf
        | Mnemonic::Bsr
        | Mnemonic::Tzcnt
        | Mnemonic::Lzcnt
        | Mnemonic::Popcnt
        | Mnemonic::Mul
        | Mnemonic::Imul
        | Mnemonic::Div
        | Mnemonic::Idiv
        | Mnemonic::Xadd
        | Mnemonic::Cmpxchg
        | Mnemonic::Cmpxchg16b
        | Mnemonic::Cmovo
        | Mnemonic::Cmovno
        | Mnemonic::Cmovb
        | Mnemonic::Cmovae
        | Mnemonic::Cmove
        | Mnemonic::Cmovne
        | Mnemonic::Cmovbe
        | Mnemonic::Cmova
        | Mnemonic::Cmovs
        | Mnemonic::Cmovns
        | Mnemonic::Cmovp
        | Mnemonic::Cmovnp
        | Mnemonic::Cmovl
        | Mnemonic::Cmovge
        | Mnemonic::Cmovle
        | Mnemonic::Cmovg
        | Mnemonic::Seto
        | Mnemonic::Setno
        | Mnemonic::Setb
        | Mnemonic::Setae
        | Mnemonic::Sete
        | Mnemonic::Setne
        | Mnemonic::Setbe
        | Mnemonic::Seta
        | Mnemonic::Sets
        | Mnemonic::Setns
        | Mnemonic::Setp
        | Mnemonic::Setnp
        | Mnemonic::Setl
        | Mnemonic::Setge
        | Mnemonic::Setle
        | Mnemonic::Setg
        | Mnemonic::Jo
        | Mnemonic::Jno
        | Mnemonic::Jb
        | Mnemonic::Jae
        | Mnemonic::Je
        | Mnemonic::Jne
        | Mnemonic::Jbe
        | Mnemonic::Ja
        | Mnemonic::Js
        | Mnemonic::Jns
        | Mnemonic::Jp
        | Mnemonic::Jnp
        | Mnemonic::Jl
        | Mnemonic::Jge
        | Mnemonic::Jle
        | Mnemonic::Jg
        | Mnemonic::Jmp
        | Mnemonic::Call
        | Mnemonic::Ret
        | Mnemonic::Jrcxz
        | Mnemonic::Jecxz
        | Mnemonic::Rdtsc
        | Mnemonic::Int3
        | Mnemonic::Ud2
        // SSE / SSE2 / SSSE3 / SSE4.1
        | Mnemonic::Movaps
        | Mnemonic::Movups
        | Mnemonic::Movapd
        | Mnemonic::Movupd
        | Mnemonic::Movdqa
        | Mnemonic::Movdqu
        | Mnemonic::Movntps
        | Mnemonic::Movntpd
        | Mnemonic::Movntdq
        | Mnemonic::Movss
        | Mnemonic::Movd
        | Mnemonic::Movq
        | Mnemonic::Addss
        | Mnemonic::Subss
        | Mnemonic::Mulss
        | Mnemonic::Divss
        | Mnemonic::Sqrtss
        | Mnemonic::Minss
        | Mnemonic::Maxss
        | Mnemonic::Comiss
        | Mnemonic::Ucomiss
        | Mnemonic::Addsd
        | Mnemonic::Subsd
        | Mnemonic::Mulsd
        | Mnemonic::Divsd
        | Mnemonic::Sqrtsd
        | Mnemonic::Minsd
        | Mnemonic::Maxsd
        | Mnemonic::Comisd
        | Mnemonic::Ucomisd
        | Mnemonic::Addps
        | Mnemonic::Subps
        | Mnemonic::Mulps
        | Mnemonic::Divps
        | Mnemonic::Sqrtps
        | Mnemonic::Minps
        | Mnemonic::Maxps
        | Mnemonic::Cmpps
        | Mnemonic::Addpd
        | Mnemonic::Subpd
        | Mnemonic::Mulpd
        | Mnemonic::Divpd
        | Mnemonic::Sqrtpd
        | Mnemonic::Minpd
        | Mnemonic::Maxpd
        | Mnemonic::Cmppd
        | Mnemonic::Andps
        | Mnemonic::Andnps
        | Mnemonic::Orps
        | Mnemonic::Xorps
        | Mnemonic::Andpd
        | Mnemonic::Andnpd
        | Mnemonic::Orpd
        | Mnemonic::Xorpd
        | Mnemonic::Pand
        | Mnemonic::Pandn
        | Mnemonic::Por
        | Mnemonic::Pxor
        | Mnemonic::Cvtsi2ss
        | Mnemonic::Cvtsi2sd
        | Mnemonic::Cvtss2sd
        | Mnemonic::Cvtsd2ss
        | Mnemonic::Cvttss2si
        | Mnemonic::Cvttsd2si
        | Mnemonic::Cvtss2si
        | Mnemonic::Cvtsd2si
        | Mnemonic::Cvtdq2ps
        | Mnemonic::Cvttps2dq
        | Mnemonic::Cvtps2dq
        | Mnemonic::Cvtps2pd
        | Mnemonic::Cvtpd2ps
        | Mnemonic::Movmskps
        | Mnemonic::Movmskpd
        | Mnemonic::Shufps
        | Mnemonic::Pshufd
        | Mnemonic::Unpcklps
        | Mnemonic::Unpckhps
        | Mnemonic::Unpcklpd
        | Mnemonic::Unpckhpd
        | Mnemonic::Punpcklbw
        | Mnemonic::Punpckhbw
        | Mnemonic::Punpcklwd
        | Mnemonic::Punpckhwd
        | Mnemonic::Punpckldq
        | Mnemonic::Punpckhdq
        | Mnemonic::Punpcklqdq
        | Mnemonic::Punpckhqdq
        | Mnemonic::Pextrd
        | Mnemonic::Pextrq
        | Mnemonic::Pextrw
        | Mnemonic::Extractps
        | Mnemonic::Pinsrd
        | Mnemonic::Pinsrq
        | Mnemonic::Pinsrw
        | Mnemonic::Insertps
        | Mnemonic::Ptest
        | Mnemonic::Cmpss
        | Mnemonic::Cmpsd
        | Mnemonic::Blendps
        | Mnemonic::Blendpd
        | Mnemonic::Pblendw
        | Mnemonic::Roundss
        | Mnemonic::Roundsd
        | Mnemonic::Pmovzxbw
        | Mnemonic::Pmovzxbd
        | Mnemonic::Pmovzxbq
        | Mnemonic::Pmovzxwd
        | Mnemonic::Pmovzxwq
        | Mnemonic::Pmovzxdq
        | Mnemonic::Pmovsxbw
        | Mnemonic::Pmovsxbd
        | Mnemonic::Pmovsxbq
        | Mnemonic::Pmovsxwd
        | Mnemonic::Pmovsxwq
        | Mnemonic::Pmovsxdq
        | Mnemonic::Pmuludq
        | Mnemonic::Haddps
        | Mnemonic::Haddpd
        | Mnemonic::Hsubps
        | Mnemonic::Packusdw
        | Mnemonic::Packssdw
        | Mnemonic::Pshuflw
        | Mnemonic::Pextrb
        | Mnemonic::Psllw
        | Mnemonic::Psrlw
        | Mnemonic::Psraw
        | Mnemonic::Pslld
        | Mnemonic::Psrld
        | Mnemonic::Psrad
        | Mnemonic::Psllq
        | Mnemonic::Psrlq
        | Mnemonic::Movhlps
        | Mnemonic::Movlhps
        | Mnemonic::Movlps
        | Mnemonic::Movhps
        | Mnemonic::Movlpd
        | Mnemonic::Movhpd
        | Mnemonic::Movsldup
        | Mnemonic::Movshdup
        | Mnemonic::Movddup
        | Mnemonic::Paddb
        | Mnemonic::Paddw
        | Mnemonic::Paddd
        | Mnemonic::Paddq
        | Mnemonic::Psubb
        | Mnemonic::Psubw
        | Mnemonic::Psubd
        | Mnemonic::Psubq
        | Mnemonic::Pcmpeqb
        | Mnemonic::Pcmpeqw
        | Mnemonic::Pcmpeqd
        | Mnemonic::Pcmpeqq
        | Mnemonic::Pcmpgtb
        | Mnemonic::Pcmpgtw
        | Mnemonic::Pcmpgtd
        | Mnemonic::Pcmpgtq
        | Mnemonic::Pmulld
        | Mnemonic::Pminsd
        | Mnemonic::Pmaxsd
        | Mnemonic::Pminud
        | Mnemonic::Pmaxud
        | Mnemonic::Pabsd
        | Mnemonic::Pshufb
        | Mnemonic::Psrldq
        | Mnemonic::Pslldq
        | Mnemonic::Blendvps
        | Mnemonic::Blendvpd
        | Mnemonic::Roundps
        | Mnemonic::Rcpps
        | Mnemonic::Rsqrtps
        | Mnemonic::Movsb
        | Mnemonic::Movsw
        | Mnemonic::Movsq
        | Mnemonic::Stosb
        | Mnemonic::Stosw
        | Mnemonic::Stosd
        | Mnemonic::Stosq => {
            // Special check: exclude non-SSE segment/CR/DR MOV, 16-bit PUSH/POP, far RET/JMP/CALL.
            if matches!(m, Mnemonic::Mov) {
                for op in 0..ins.op_count() {
                    if ins.op_kind(op) == OpKind::Register {
                        if gpr_info(ins.op_register(op)).is_none() {
                            return false;
                        }
                    }
                }
            }
            if matches!(m, Mnemonic::Push | Mnemonic::Pop) {
                if ins.op0_kind() == OpKind::Register && gpr_info(ins.op0_register()).is_none() {
                    return false;
                }
                if ins.op0_kind() == OpKind::Memory && ins.memory_size().size() != 8 {
                    return false;
                }
            }
            if matches!(m, Mnemonic::Call | Mnemonic::Jmp) {
                if matches!(
                    ins.op0_kind(),
                    OpKind::FarBranch16 | OpKind::FarBranch32
                ) {
                    return false;
                }
            }
            // Exclude non-64/32/16/8 weird widths on memory ops or YMM/ZMM registers
            for op in 0..ins.op_count() {
                if ins.op_kind(op) == OpKind::Register {
                    let r = ins.op_register(op);
                    if r.is_ymm() || r.is_zmm() || r.is_mm() || r.is_st() {
                        return false;
                    }
                }
            }
            // Exclude segment overrides other than None / FS / GS
            if !matches!(
                ins.segment_prefix(),
                Register::None | Register::DS | Register::SS | Register::CS | Register::ES | Register::FS | Register::GS
            ) {
                return false;
            }
            // Exclude non-immediate packed integer shifts (rare reg/mem count)
            if matches!(
                m,
                Mnemonic::Psllw | Mnemonic::Psrlw | Mnemonic::Psraw
                | Mnemonic::Pslld | Mnemonic::Psrld | Mnemonic::Psrad
                | Mnemonic::Psllq | Mnemonic::Psrlq
            ) && ins.op1_kind() != OpKind::Immediate8
            {
                return false;
            }
            // Check shift/rotate: only support imm or CL (no weird encodings)
            if matches!(m, Mnemonic::Rol | Mnemonic::Ror) {
                // Only accept if flags are dead after (checked below).
            }
            true
        }
        Mnemonic::Movsd => {
            // Both SSE MOVSD (2 ops) and string MOVSD (0 ops or mem-mem) supported!
            if ins.op_count() == 2 && ins.op0_kind() == OpKind::Memory && ins.op1_kind() == OpKind::Memory {
                true // string MOVSD -> rep_tramp
            } else {
                // SSE MOVSD
                for op in 0..ins.op_count() {
                    if ins.op_kind(op) == OpKind::Register && !ins.op_register(op).is_xmm() {
                        return false;
                    }
                }
                true
            }
        }
        _ => false,
    }
}

/// What FlagMode does executing `ins` (given current `mode` and `live_after`) produce?
/// Returns `Err(())` if this instruction's flag semantics cannot be represented cleanly in hardware NZCV.
fn step_flag_mode(ins: &Instruction, cur: FlagMode, live_after: u32) -> Result<FlagMode, ()> {
    let m = ins.mnemonic();
    let reads = ins.rflags_read();

    // AF is never supported in NZCV.
    if (reads & RflagsBits::AF) != 0 {
        return Err(());
    }
    // PF is only supported directly after FloatCmp (UCOMISS/UCOMISD -> JP/JNP/CMOVP/SETP).
    if (reads & RflagsBits::PF) != 0 && cur != FlagMode::FloatCmp {
        return Err(());
    }
    // Any arithmetic flag read requires a known valid FlagMode.
    if (reads & (RflagsBits::CF | RflagsBits::ZF | RflagsBits::SF | RflagsBits::OF | RflagsBits::PF)) != 0
        && cur == FlagMode::Unknown
    {
        return Err(());
    }
    // ADC / SBB cannot read FloatCmp flags.
    if matches!(m, Mnemonic::Adc | Mnemonic::Sbb) && cur == FlagMode::FloatCmp {
        return Err(());
    }
    // Conditional branches/set/cmov reading signed/overflow flags after FloatCmp are nonsensical.
    if cur == FlagMode::FloatCmp
        && (reads & (RflagsBits::SF | RflagsBits::OF)) != 0
    {
        return Err(());
    }

    // String ops don't preserve NZCV.
    if ins.has_rep_prefix() || ins.has_repe_prefix() || ins.has_repne_prefix()
        || matches!(
            m,
            Mnemonic::Movsb | Mnemonic::Movsw | Mnemonic::Movsq
            | Mnemonic::Stosb | Mnemonic::Stosw | Mnemonic::Stosd | Mnemonic::Stosq
        )
        || (m == Mnemonic::Movsd && ins.op0_kind() == OpKind::Memory && ins.op1_kind() == OpKind::Memory)
    {
        return if live_after == 0 { Ok(FlagMode::Unknown) } else { Err(()) };
    }

    match m {
        Mnemonic::Call => Ok(FlagMode::Unknown),
        Mnemonic::Sub | Mnemonic::Cmp => {
            if live_after == 0 && m == Mnemonic::Sub {
                Ok(FlagMode::Unknown)
            } else {
                Ok(FlagMode::SubInverted)
            }
        }
        Mnemonic::Add => {
            if live_after == 0 {
                Ok(FlagMode::Unknown)
            } else {
                Ok(FlagMode::AddNormal)
            }
        }
        Mnemonic::Adc => Ok(if live_after == 0 { FlagMode::Unknown } else { FlagMode::AddNormal }),
        Mnemonic::Sbb => Ok(if live_after == 0 { FlagMode::Unknown } else { FlagMode::SubInverted }),
        Mnemonic::Neg => {
            if live_after == 0 {
                Ok(FlagMode::Unknown)
            } else {
                Ok(FlagMode::SubInverted)
            }
        }
        Mnemonic::Inc => {
            if live_after == 0 {
                Ok(FlagMode::Unknown)
            } else if (live_after & RflagsBits::CF) != 0 {
                if ins.has_lock_prefix() || cur == FlagMode::Unknown || cur == FlagMode::FloatCmp {
                    return Err(());
                }
                Ok(FlagMode::AddNormal)
            } else {
                Ok(FlagMode::AddNormal)
            }
        }
        Mnemonic::Dec => {
            if live_after == 0 {
                Ok(FlagMode::Unknown)
            } else if (live_after & RflagsBits::CF) != 0 {
                if ins.has_lock_prefix() || cur == FlagMode::Unknown || cur == FlagMode::FloatCmp {
                    return Err(());
                }
                Ok(FlagMode::AddNormal)
            } else {
                Ok(FlagMode::SubInverted)
            }
        }
        Mnemonic::Test | Mnemonic::And => {
            if live_after == 0 && m == Mnemonic::And {
                Ok(FlagMode::Unknown)
            } else {
                // 32/64-bit ANDS -> C=0 (AddNormal); 8/16-bit CMP -> C=1 (SubInverted).
                let w = op_byte_size(ins, 0);
                Ok(if w >= 4 { FlagMode::AddNormal } else { FlagMode::SubInverted })
            }
        }
        Mnemonic::Or | Mnemonic::Xor => {
            if live_after == 0 {
                Ok(FlagMode::Unknown)
            } else {
                // ORR/EOR + CMP #0 -> C=1, V=0 (SubInverted, CF=0, OF=0!).
                Ok(FlagMode::SubInverted)
            }
        }
        Mnemonic::Comiss | Mnemonic::Ucomiss | Mnemonic::Comisd | Mnemonic::Ucomisd => {
            Ok(FlagMode::FloatCmp)
        }
        Mnemonic::Ptest => {
            if (live_after & (RflagsBits::SF | RflagsBits::OF | RflagsBits::PF)) != 0 {
                return Err(());
            }
            Ok(FlagMode::AddNormal)
        }
        Mnemonic::Cmpxchg => Ok(FlagMode::SubInverted),
        Mnemonic::Cmpxchg16b => {
            if (live_after & !RflagsBits::ZF) != 0 {
                return Err(());
            }
            Ok(FlagMode::SubInverted)
        }
        Mnemonic::Xadd => Ok(if live_after == 0 { FlagMode::Unknown } else { FlagMode::AddNormal }),
        Mnemonic::Shl | Mnemonic::Sal | Mnemonic::Shr | Mnemonic::Sar => {
            if live_after == 0 {
                Ok(FlagMode::Unknown)
            } else if (live_after & (RflagsBits::CF | RflagsBits::OF)) != 0 {
                // Immediate shifts (1..w*8-1) can compute CF cleanly; fall back if OF or var-count CF is needed.
                if (live_after & RflagsBits::OF) != 0 {
                    return Err(());
                }
                if !matches!(ins.op1_kind(), OpKind::Immediate8) {
                    return Err(());
                }
                Ok(FlagMode::AddNormal)
            } else {
                // Only ZF/SF needed!
                if !matches!(ins.op1_kind(), OpKind::Immediate8) {
                    return Err(());
                }
                Ok(FlagMode::SubInverted)
            }
        }
        Mnemonic::Rol | Mnemonic::Ror | Mnemonic::Shld | Mnemonic::Shrd => {
            if live_after == 0 {
                Ok(FlagMode::Unknown)
            } else {
                Err(())
            }
        }
        Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc => {
            if live_after == 0 {
                Ok(FlagMode::Unknown)
            } else if (live_after & !RflagsBits::CF) != 0 {
                Err(())
            } else {
                Ok(FlagMode::AddNormal)
            }
        }
        Mnemonic::Bsf | Mnemonic::Bsr | Mnemonic::Tzcnt | Mnemonic::Lzcnt => {
            if live_after == 0 {
                Ok(FlagMode::Unknown)
            } else if (live_after & !RflagsBits::ZF) != 0 {
                Err(())
            } else {
                Ok(FlagMode::SubInverted)
            }
        }
        Mnemonic::Popcnt => {
            if live_after == 0 {
                Ok(FlagMode::Unknown)
            } else if (live_after & !RflagsBits::ZF) != 0 {
                Err(())
            } else {
                Ok(FlagMode::SubInverted)
            }
        }
        Mnemonic::Mul | Mnemonic::Imul | Mnemonic::Div | Mnemonic::Idiv => {
            if live_after == 0 {
                Ok(FlagMode::Unknown)
            } else {
                Err(())
            }
        }
        // Instructions that do NOT modify arithmetic flags preserve `cur`!
        _ => Ok(cur),
    }
}

#[inline]
fn op_byte_size(ins: &Instruction, op: u32) -> u32 {
    match ins.op_kind(op) {
        OpKind::Register => {
            let r = ins.op_register(op);
            if let Some((_, w, _)) = gpr_info(r) {
                w as u32
            } else {
                r.size() as u32
            }
        }
        OpKind::Memory => ins.memory_size().size() as u32,
        OpKind::Immediate8 | OpKind::Immediate8to16 | OpKind::Immediate8to32 | OpKind::Immediate8to64 => {
            op_byte_size(ins, 0)
        }
        OpKind::Immediate16 => 2,
        OpKind::Immediate32 | OpKind::Immediate32to64 => op_byte_size(ins, 0),
        OpKind::Immediate64 => 8,
        _ => 8,
    }
}

/// Analyze whether `decoded` can be compiled cleanly to Direct AArch64 Dynarec,
/// returning per-block entry `FlagMode` map if eligible.
fn analyze_dynarec(
    decoded: &DecodedFunction,
    live_flags: &HashMap<u64, u32>,
    block_live_in: &HashMap<u64, u32>,
) -> Option<HashMap<u64, FlagMode>> {
    // Entry must not have live-in flags.
    if block_live_in.get(&decoded.entry).copied().unwrap_or(0) != 0 {
        FALLBACK_REASON_FLAGS.fetch_add(1, Ordering::Relaxed);
        return None;
    }

    // 1. Check every instruction's mnemonic/operand support.
    for ins in decoded.instructions.values() {
        if !is_supported_mnemonic(ins) {
            record_fallback_mnemonic(ins.mnemonic());
            return None;
        }
    }

    // 2. Build basic blocks and propagate FlagMode across CFG edges.
    let mut starts: Vec<u64> = decoded
        .block_starts
        .iter()
        .copied()
        .filter(|s| decoded.instructions.contains_key(s))
        .collect();
    starts.sort_unstable();
    let start_set: std::collections::HashSet<u64> = starts.iter().copied().collect();

    let mut blk_in: HashMap<u64, FlagMode> = HashMap::with_capacity(starts.len());
    blk_in.insert(decoded.entry, FlagMode::Unknown);

    // Fixpoint propagation of FlagMode across internal CFG edges.
    for _ in 0..16 {
        let mut changed = false;
        for &start in &starts {
            let Some(&entry_mode) = blk_in.get(&start) else {
                continue;
            };
            let mut mode = entry_mode;
            let mut pc = start;
            let mut succs = [None, None];
            while let Some(ins) = decoded.instructions.get(&pc) {
                if pc != start && start_set.contains(&pc) {
                    succs[0] = Some(pc);
                    break;
                }
                let live_after = live_flags.get(&pc).copied().unwrap_or(0);
                mode = match step_flag_mode(ins, mode, live_after) {
                    Ok(nm) => nm,
                    Err(()) => {
                        FALLBACK_REASON_FLAGS.fetch_add(1, Ordering::Relaxed);
                        return None;
                    }
                };
                match ins.flow_control() {
                    FlowControl::UnconditionalBranch => {
                        let t = ins.near_branch_target();
                        if start_set.contains(&t) {
                            succs[0] = Some(t);
                        }
                        break;
                    }
                    FlowControl::ConditionalBranch => {
                        let t = ins.near_branch_target();
                        let f = ins.next_ip();
                        if start_set.contains(&t) {
                            succs[0] = Some(t);
                        }
                        if start_set.contains(&f) {
                            succs[1] = Some(f);
                        }
                        break;
                    }
                    FlowControl::Return
                    | FlowControl::IndirectBranch
                    | FlowControl::Exception => break,
                    FlowControl::Interrupt if ins.mnemonic() != Mnemonic::Int3 => break,
                    _ => pc = ins.next_ip(),
                }
            }

            for s in succs.into_iter().flatten() {
                let s_live_in = block_live_in.get(&s).copied().unwrap_or(0);
                let pushed = if s_live_in == 0 { FlagMode::Unknown } else { mode };
                if let Some(&prev) = blk_in.get(&s) {
                    if prev != pushed {
                        // Allow AddNormal/SubInverted merge ONLY if CF and PF are NOT live-in!
                        let cf_pf_live = (s_live_in & (RflagsBits::CF | RflagsBits::PF)) != 0;
                        let both_int = matches!(
                            (prev, pushed),
                            (FlagMode::AddNormal, FlagMode::SubInverted)
                                | (FlagMode::SubInverted, FlagMode::AddNormal)
                        );
                        if !cf_pf_live && both_int {
                            // Compatible (N, Z, V identical in AddNormal and SubInverted).
                        } else {
                            FALLBACK_REASON_FLAGS.fetch_add(1, Ordering::Relaxed);
                            return None;
                        }
                    }
                } else {
                    blk_in.insert(s, pushed);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Ensure every reachable block was visited (unreachable blocks get Unknown).
    for &s in &starts {
        blk_in.entry(s).or_insert(FlagMode::Unknown);
    }

    Some(blk_in)
}

// ============================================================================
// Direct AArch64 Emitter
// ============================================================================

struct ColdCallStub {
    miss_lbl: usize,
    finish_lbl: usize,
    after_call_lbl: usize,
    post_call_lbl: usize,
    resume_pc: u64,
}

struct ColdDirectCallStub {
    stub_lbl: usize,
    finish_lbl: usize,
    post_call_lbl: usize,
    target_va: u64,
    resume_pc: u64,
}

struct ColdDirectTailStub {
    stub_lbl: usize,
    target_va: u64,
}

struct ColdTailStub {
    lbl: usize,
    target_va: u64,
}

#[derive(Clone)]
struct InlineLeaf {
    starts: Vec<u64>, // entry first, then sorted internal blocks
    instructions: std::collections::BTreeMap<u64, Instruction>,
    live_flags: HashMap<u64, u32>,
    blk_modes: HashMap<u64, FlagMode>,
}

struct DynarecCompiler<'a> {
    a: Arm64Asm,
    pe: Option<&'a MappedPe>,
    decoded: &'a DecodedFunction,
    live_flags: &'a HashMap<u64, u32>,
    inlined_leaves: HashMap<u64, InlineLeaf>,
    blk_labels: HashMap<u64, usize>,
    inline_ret_lbl: Option<usize>,
    has_calls: bool,
    arm_tso: bool,
    early_ret_lbl: usize,
    shared_finish_lbl: usize,
    cold_calls: Vec<ColdCallStub>,
    cold_direct_calls: Vec<ColdDirectCallStub>,
    cold_direct_tails: Vec<ColdDirectTailStub>,
    cold_tails: Vec<ColdTailStub>,
    direct_branches: Vec<(u32, u64, bool)>,
}

/// Check if a direct call target inside `pe` is a small self-contained leaf function
/// (`<= 24` insns, `<= 5` internal basic blocks, e.g. C++ null-check getters / clamps / ECS accessors)
/// that never touches `RSP` (other than `RET`) and has no external branches/calls, so we can inline
/// its full mini-CFG directly at the `CALL` site (zero push/pop, zero BL/RET, zero return check!).
fn try_decode_inline_leaf(pe: &MappedPe, entry_pc: u64, target: u64) -> Option<InlineLeaf> {
    if target == entry_pc || !pe.contains_code(target) || pe.is_eh_entry(target) {
        return None;
    }
    let slice = pe.slice_from(target, 192)?;
    let end_va = target + slice.len() as u64;

    let mut instructions: std::collections::BTreeMap<u64, Instruction> = std::collections::BTreeMap::new();
    let mut block_starts: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
    let mut worklist: std::collections::VecDeque<u64> = std::collections::VecDeque::new();
    let mut visited: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let mut factory = InstructionInfoFactory::new();

    block_starts.insert(target);
    worklist.push_back(target);

    while let Some(start_pc) = worklist.pop_front() {
        if !visited.insert(start_pc) {
            continue;
        }
        if block_starts.len() > 5 {
            return None;
        }
        let mut pc = start_pc;
        loop {
            if pc < target || pc >= end_va {
                return None;
            }
            if instructions.contains_key(&pc) {
                break;
            }
            if instructions.len() >= 24 {
                return None;
            }
            let off = (pc - target) as usize;
            let mut dec = Decoder::with_ip(64, &slice[off..], pc, DecoderOptions::NONE);
            if !dec.can_decode() {
                return None;
            }
            let ins = dec.decode();
            if ins.is_invalid() || ins.len() == 0 {
                return None;
            }
            let m = ins.mnemonic();
            if m == Mnemonic::Ret {
                if ins.op_count() != 0 {
                    return None; // RET imm16 modifies RSP
                }
                instructions.insert(pc, ins);
                break;
            }
            if ins.has_lock_prefix()
                || ins.has_rep_prefix()
                || ins.has_repe_prefix()
                || ins.has_repne_prefix()
                || matches!(
                    m,
                    Mnemonic::Push
                        | Mnemonic::Pop
                        | Mnemonic::Leave
                        | Mnemonic::Div
                        | Mnemonic::Idiv
                        | Mnemonic::Cmpxchg16b
                        | Mnemonic::Movsb
                        | Mnemonic::Movsw
                        | Mnemonic::Movsq
                        | Mnemonic::Stosb
                        | Mnemonic::Stosw
                        | Mnemonic::Stosd
                        | Mnemonic::Stosq
                        | Mnemonic::Ud2
                        | Mnemonic::Int3
                        | Mnemonic::Pause
                )
                || (m == Mnemonic::Movsd
                    && ins.op0_kind() == OpKind::Memory
                    && ins.op1_kind() == OpKind::Memory)
            {
                return None;
            }
            if !is_supported_mnemonic(&ins) {
                return None;
            }
            // Reject any instruction reading or writing RSP (e.g. stack frame / stack args).
            if matches!(ins.memory_base(), Register::RSP | Register::ESP)
                || matches!(ins.memory_index(), Register::RSP | Register::ESP)
            {
                return None;
            }
            let info = factory.info(&ins);
            for ur in info.used_registers() {
                if matches!(ur.register(), Register::RSP | Register::ESP | Register::SP | Register::SPL) {
                    return None;
                }
            }
            instructions.insert(pc, ins);

            match ins.flow_control() {
                FlowControl::Next => {
                    pc = ins.next_ip();
                }
                FlowControl::UnconditionalBranch => {
                    if !matches!(
                        ins.op0_kind(),
                        OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16
                    ) {
                        return None;
                    }
                    let t = ins.near_branch_target();
                    if t < target || t >= end_va {
                        return None;
                    }
                    block_starts.insert(t);
                    worklist.push_back(t);
                    break;
                }
                FlowControl::ConditionalBranch => {
                    let t = ins.near_branch_target();
                    let f = ins.next_ip();
                    if t < target || t >= end_va || f < target || f >= end_va {
                        return None;
                    }
                    block_starts.insert(t);
                    block_starts.insert(f);
                    worklist.push_back(t);
                    worklist.push_back(f);
                    break;
                }
                _ => return None,
            }
        }
    }

    if instructions.is_empty() || block_starts.len() > 5 {
        return None;
    }
    // Every block start must have decoded cleanly.
    if !block_starts.iter().all(|s| instructions.contains_key(s)) {
        return None;
    }

    let mini = DecodedFunction {
        entry: target,
        bound_lo: target,
        bound_hi: end_va,
        instructions,
        block_starts,
    };
    let (live_flags, block_live_in) = compute_live_flags_detailed(&mini, 0, true);
    let blk_modes = analyze_dynarec(&mini, &live_flags, &block_live_in)?;

    let mut starts: Vec<u64> = mini.block_starts.into_iter().collect();
    if let Some(pos) = starts.iter().position(|&s| s == target) {
        starts.remove(pos);
        starts.insert(0, target);
    }

    Some(InlineLeaf {
        starts,
        instructions: mini.instructions,
        live_flags,
        blk_modes,
    })
}

impl<'a> DynarecCompiler<'a> {
    fn new(
        pe: Option<&'a MappedPe>,
        decoded: &'a DecodedFunction,
        live_flags: &'a HashMap<u64, u32>,
        arm_tso: bool,
    ) -> Self {
        // Pre-scan direct CALL targets to see which ones can be inlined as zero-overhead leaves!
        let mut inlined_leaves: HashMap<u64, InlineLeaf> = HashMap::new();
        if let Some(pe_ref) = pe {
            for ins in decoded.instructions.values() {
                if ins.mnemonic() == Mnemonic::Call
                    && matches!(
                        ins.op0_kind(),
                        OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16
                    )
                {
                    let tva = ins.near_branch_target();
                    if !inlined_leaves.contains_key(&tva) {
                        if let Some(leaf) = try_decode_inline_leaf(pe_ref, decoded.entry, tva) {
                            inlined_leaves.insert(tva, leaf);
                        }
                    }
                }
            }
        }

        let mut has_calls = false;
        for ins in decoded.instructions.values() {
            let is_inlined_call = ins.mnemonic() == Mnemonic::Call
                && matches!(
                    ins.op0_kind(),
                    OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16
                )
                && inlined_leaves.contains_key(&ins.near_branch_target());
            if (!is_inlined_call
                && matches!(ins.flow_control(), FlowControl::Call | FlowControl::IndirectCall))
                || ins.has_rep_prefix()
                || ins.has_repe_prefix()
                || ins.has_repne_prefix()
                || matches!(
                    ins.mnemonic(),
                    Mnemonic::Div
                        | Mnemonic::Idiv
                        | Mnemonic::Cmpxchg16b
                        | Mnemonic::Movsb
                        | Mnemonic::Movsw
                        | Mnemonic::Movsq
                        | Mnemonic::Stosb
                        | Mnemonic::Stosw
                        | Mnemonic::Stosd
                        | Mnemonic::Stosq
                )
                || (ins.mnemonic() == Mnemonic::Movsd
                    && ins.op0_kind() == OpKind::Memory
                    && ins.op1_kind() == OpKind::Memory)
            {
                has_calls = true;
                break;
            }
        }
        let mut a = Arm64Asm::new(decoded.instructions.len() * 4 + 32);
        let early_ret_lbl = a.new_label();
        let shared_finish_lbl = a.new_label();
        let mut blk_labels = HashMap::with_capacity(decoded.block_starts.len());
        for &s in &decoded.block_starts {
            if decoded.instructions.contains_key(&s) {
                blk_labels.insert(s, a.new_label());
            }
        }
        Self {
            a,
            pe,
            decoded,
            live_flags,
            inlined_leaves,
            blk_labels,
            inline_ret_lbl: None,
            has_calls,
            arm_tso,
            early_ret_lbl,
            shared_finish_lbl,
            cold_calls: Vec::new(),
            cold_direct_calls: Vec::new(),
            cold_direct_tails: Vec::new(),
            cold_tails: Vec::new(),
            direct_branches: Vec::new(),
        }
    }

    // ------------------------------------------------------------------
    // Effective Address & Folded Load/Store Helpers (clobber only T4, T5)
    // ------------------------------------------------------------------

    /// Compute full guest memory effective address into `dst`. Clobbers only `T5`.
    fn compute_ea(&mut self, ins: &Instruction, dst: u32) {
        let base = ins.memory_base();
        let idx = ins.memory_index();
        let disp = ins.memory_displacement64() as i64;
        let seg = ins.segment_prefix();

        let mut has_acc = false;
        if base == Register::RIP {
            self.a.mov_imm64(dst, ins.memory_displacement64());
            has_acc = true;
        } else if base != Register::None {
            let (bidx, bw, _) = gpr_info(base).unwrap();
            if bw == 8 {
                if dst != bidx as u32 {
                    self.a.mov_reg(true, dst, bidx as u32);
                }
            } else {
                // 32-bit address override zero-extends
                self.a.mov_reg(false, dst, bidx as u32);
            }
            has_acc = true;
        }

        if idx != Register::None {
            let (iidx, iw, _) = gpr_info(idx).unwrap();
            let scale = ins.memory_index_scale();
            let sh = scale.trailing_zeros();
            let ireg = if iw == 8 {
                iidx as u32
            } else {
                self.a.mov_reg(false, T5, iidx as u32);
                T5
            };
            if has_acc {
                self.a.add_reg_lsl(true, dst, dst, ireg, sh);
            } else if sh == 0 {
                if dst != ireg {
                    self.a.mov_reg(true, dst, ireg);
                }
                has_acc = true;
            } else {
                self.a.lsl_imm(true, dst, ireg, sh);
                has_acc = true;
            }
        }

        if base != Register::RIP {
            if !has_acc {
                self.a.mov_imm64(dst, disp as u64);
            } else if disp != 0 {
                self.a.add_i64(true, dst, dst, disp, T5);
            }
        }

        match seg {
            Register::FS => {
                self.a.add_reg(true, dst, dst, FS_REG);
            }
            Register::GS => {
                self.a.ldr_uimm(T5, CPU_REG, 464, 8);
                self.a.add_reg(true, dst, dst, T5);
            }
            _ => {}
        }
    }

    #[inline]
    fn needs_tso_for_mem(&self, ins: &Instruction) -> bool {
        if !self.arm_tso {
            return false;
        }
        // Thread-private stack / RIP-relative .rodata / FS TLS never need LDAR/STLR.
        if matches!(ins.memory_base(), Register::RSP | Register::RBP | Register::RIP)
            || ins.segment_prefix() == Register::FS
        {
            return false;
        }
        true
    }

    /// Try to represent a memory operand as `(base_reg, offset)` for 1-insn folded LDR/STR!
    fn try_simple_mem(&self, ins: &Instruction) -> Option<(u32, i64)> {
        if self.needs_tso_for_mem(ins) {
            return None;
        }
        if matches!(ins.segment_prefix(), Register::FS | Register::GS) {
            return None;
        }
        if ins.memory_index() != Register::None {
            return None;
        }
        let base = ins.memory_base();
        if base == Register::None || base == Register::RIP {
            return None;
        }
        let (bidx, bw, _) = gpr_info(base)?;
        if bw != 8 {
            return None;
        }
        Some((bidx as u32, ins.memory_displacement64() as i64))
    }

    /// Try to represent `[base + idx*scale]` (disp==0, scale==1 or scale==size, 64-bit base & idx)
    /// for 1-instruction ARM64 register-offset `LDR/STR [Xn, Xm, LSL #sh]`!
    fn try_indexed_mem(&self, ins: &Instruction, size: u32) -> Option<(u32, u32, bool)> {
        if self.needs_tso_for_mem(ins) {
            return None;
        }
        if matches!(ins.segment_prefix(), Register::FS | Register::GS) {
            return None;
        }
        if ins.memory_displacement64() != 0 {
            return None;
        }
        let base = ins.memory_base();
        let idx = ins.memory_index();
        if base == Register::None || base == Register::RIP || idx == Register::None {
            return None;
        }
        let (bidx, bw, _) = gpr_info(base)?;
        let (iidx, iw, _) = gpr_info(idx)?;
        if bw != 8 || iw != 8 {
            return None;
        }
        let scale = ins.memory_index_scale();
        if scale == 1 {
            Some((bidx as u32, iidx as u32, false))
        } else if scale == size {
            Some((bidx as u32, iidx as u32, true))
        } else {
            None
        }
    }

    /// Alignment-safe `LDAR` (falls back to `DMB ISH + LDR + DMB ISH` on unaligned addr -> zero SIGBUS, zero NZCV clobber!).
    /// `addr_reg` must NOT alias `tmp_reg`.
    fn emit_tso_load(&mut self, dst: u32, addr_reg: u32, size: u32, tmp_reg: u32) {
        if size == 1 {
            self.a.ldar(dst, addr_reg, 1);
            return;
        }
        let unaligned = self.a.new_label();
        let done = self.a.new_label();
        self.a.ubfx(false, tmp_reg, addr_reg, 0, size.trailing_zeros());
        self.a.cbnz(false, tmp_reg, unaligned);
        self.a.ldar(dst, addr_reg, size);
        self.a.b(done);
        self.a.bind(unaligned);
        self.a.dmb_ish();
        self.a.ldr_uimm(dst, addr_reg, 0, size);
        self.a.dmb_ish();
        self.a.bind(done);
    }

    /// Alignment-safe `STLR` (falls back to `DMB ISH + STR + DMB ISH` on unaligned addr -> zero SIGBUS, zero NZCV clobber!).
    /// `addr_reg` must NOT alias `tmp_reg`.
    fn emit_tso_store(&mut self, src: u32, addr_reg: u32, size: u32, tmp_reg: u32) {
        if size == 1 {
            self.a.stlr(src, addr_reg, 1);
            return;
        }
        let unaligned = self.a.new_label();
        let done = self.a.new_label();
        self.a.ubfx(false, tmp_reg, addr_reg, 0, size.trailing_zeros());
        self.a.cbnz(false, tmp_reg, unaligned);
        self.a.stlr(src, addr_reg, size);
        self.a.b(done);
        self.a.bind(unaligned);
        self.a.dmb_ish();
        self.a.str_uimm(src, addr_reg, 0, size);
        self.a.dmb_ish();
        self.a.bind(done);
    }

    /// Load `size` bytes (1/2/4/8) from `ins` memory operand into `dst` (zero-extended).
    /// Clobbers `T4, T5`.
    fn load_mem(&mut self, ins: &Instruction, dst: u32, size: u32) {
        if let Some((breg, disp)) = self.try_simple_mem(ins) {
            if disp >= 0 && (disp as u64) < (4096 * size as u64) && ((disp as u32) & (size - 1)) == 0 {
                self.a.ldr_uimm(dst, breg, disp as u32, size);
                return;
            }
            if (-256..=255).contains(&disp) {
                self.a.ldur(dst, breg, disp as i32, size);
                return;
            }
        }
        if let Some((breg, ireg, scaled)) = self.try_indexed_mem(ins, size) {
            self.a.ldr_reg(dst, breg, ireg, size, scaled);
            return;
        }
        self.compute_ea(ins, T5);
        if self.needs_tso_for_mem(ins) {
            self.emit_tso_load(dst, T5, size, T4);
        } else {
            self.a.ldr_uimm(dst, T5, 0, size);
        }
    }

    /// Load `size` bytes (1/2/4) sign-extended to 64-bit into `dst`. Clobbers `T4, T5`.
    fn load_mem_sx(&mut self, ins: &Instruction, dst: u32, size: u32) {
        if let Some((breg, disp)) = self.try_simple_mem(ins) {
            if disp >= 0 && (disp as u64) < (4096 * size as u64) && ((disp as u32) & (size - 1)) == 0 {
                self.a.ldrs_uimm(dst, breg, disp as u32, size);
                return;
            }
            if (-256..=255).contains(&disp) {
                self.a.ldurs(dst, breg, disp as i32, size);
                return;
            }
        }
        if let Some((breg, ireg, scaled)) = self.try_indexed_mem(ins, size) {
            self.a.ldrs_reg(dst, breg, ireg, size, scaled);
            return;
        }
        self.compute_ea(ins, T5);
        if self.needs_tso_for_mem(ins) {
            self.emit_tso_load(dst, T5, size, T4);
            self.a.sbfx(true, dst, dst, 0, size * 8);
        } else {
            self.a.ldrs_uimm(dst, T5, 0, size);
        }
    }

    /// Store `size` bytes (1/2/4/8) from `src` to `ins` memory operand. Clobbers `T4, T5`.
    fn store_mem(&mut self, ins: &Instruction, src: u32, size: u32) {
        if let Some((breg, disp)) = self.try_simple_mem(ins) {
            if disp >= 0 && (disp as u64) < (4096 * size as u64) && ((disp as u32) & (size - 1)) == 0 {
                self.a.str_uimm(src, breg, disp as u32, size);
                return;
            }
            if (-256..=255).contains(&disp) {
                self.a.stur(src, breg, disp as i32, size);
                return;
            }
        }
        if let Some((breg, ireg, scaled)) = self.try_indexed_mem(ins, size) {
            self.a.str_reg(src, breg, ireg, size, scaled);
            return;
        }
        self.compute_ea(ins, T4);
        if self.needs_tso_for_mem(ins) {
            self.emit_tso_store(src, T4, size, T5);
        } else {
            self.a.str_uimm(src, T4, 0, size);
        }
    }

    fn load_xmm_mem(&mut self, ins: &Instruction, vt: u32, bytes: u32) {
        if let Some((breg, disp)) = self.try_simple_mem(ins) {
            match bytes {
                16 => {
                    if disp >= 0 && (disp as u64) < 4096 * 16 && (disp & 15) == 0 {
                        self.a.ldr_q_uimm(vt, breg, disp as u32);
                        return;
                    }
                    if (-256..=255).contains(&disp) {
                        self.a.ldur_q(vt, breg, disp as i32);
                        return;
                    }
                }
                8 => {
                    if disp >= 0 && (disp as u64) < 4096 * 8 && (disp & 7) == 0 {
                        self.a.ldr_d_uimm(vt, breg, disp as u32);
                        return;
                    }
                    if (-256..=255).contains(&disp) {
                        self.a.ldur_d(vt, breg, disp as i32);
                        return;
                    }
                }
                4 => {
                    if disp >= 0 && (disp as u64) < 4096 * 4 && (disp & 3) == 0 {
                        self.a.ldr_s_uimm(vt, breg, disp as u32);
                        return;
                    }
                    if (-256..=255).contains(&disp) {
                        self.a.ldur_s(vt, breg, disp as i32);
                        return;
                    }
                }
                _ => {}
            }
        }
        if let Some((breg, ireg, scaled)) = self.try_indexed_mem(ins, bytes) {
            self.a.ldr_v_reg(vt, breg, ireg, bytes, scaled);
            return;
        }
        self.compute_ea(ins, T4);
        match bytes {
            16 => self.a.ldr_q_uimm(vt, T4, 0),
            8 => self.a.ldr_d_uimm(vt, T4, 0),
            4 => self.a.ldr_s_uimm(vt, T4, 0),
            _ => unreachable!(),
        }
    }

    fn store_xmm_mem(&mut self, ins: &Instruction, vt: u32, bytes: u32) {
        if let Some((breg, disp)) = self.try_simple_mem(ins) {
            match bytes {
                16 => {
                    if disp >= 0 && (disp as u64) < 4096 * 16 && (disp & 15) == 0 {
                        self.a.str_q_uimm(vt, breg, disp as u32);
                        return;
                    }
                    if (-256..=255).contains(&disp) {
                        self.a.stur_q(vt, breg, disp as i32);
                        return;
                    }
                }
                8 => {
                    if disp >= 0 && (disp as u64) < 4096 * 8 && (disp & 7) == 0 {
                        self.a.str_d_uimm(vt, breg, disp as u32);
                        return;
                    }
                    if (-256..=255).contains(&disp) {
                        self.a.stur_d(vt, breg, disp as i32);
                        return;
                    }
                }
                4 => {
                    if disp >= 0 && (disp as u64) < 4096 * 4 && (disp & 3) == 0 {
                        self.a.str_s_uimm(vt, breg, disp as u32);
                        return;
                    }
                    if (-256..=255).contains(&disp) {
                        self.a.stur_s(vt, breg, disp as i32);
                        return;
                    }
                }
                _ => {}
            }
        }
        if let Some((breg, ireg, scaled)) = self.try_indexed_mem(ins, bytes) {
            self.a.str_v_reg(vt, breg, ireg, bytes, scaled);
            return;
        }
        self.compute_ea(ins, T4);
        match bytes {
            16 => self.a.str_q_uimm(vt, T4, 0),
            8 => self.a.str_d_uimm(vt, T4, 0),
            4 => self.a.str_s_uimm(vt, T4, 0),
            _ => unreachable!(),
        }
    }

    // ------------------------------------------------------------------
    // Operand Read / Write Helpers
    // ------------------------------------------------------------------

    /// Read GPR into `dst` (zero-extended to `width` bytes).
    fn read_gpr_to(&mut self, reg: Register, dst: u32) {
        let (idx, w, hi) = gpr_info(reg).unwrap();
        let src = idx as u32;
        if hi {
            self.a.ubfx(false, dst, src, 8, 8);
        } else {
            match w {
                8 => {
                    if dst != src {
                        self.a.mov_reg(true, dst, src);
                    }
                }
                4 => self.a.mov_reg(false, dst, src),
                2 => self.a.ubfx(false, dst, src, 0, 16),
                1 => self.a.ubfx(false, dst, src, 0, 8),
                _ => unreachable!(),
            }
        }
    }

    /// Write `val` into GPR (exact x86-64 partial-register rules: 32-bit zero-extends, 8/16/hi preserves upper!).
    fn write_gpr_from(&mut self, reg: Register, val: u32) {
        let (idx, w, hi) = gpr_info(reg).unwrap();
        let dst = idx as u32;
        if hi {
            self.a.bfi(true, dst, val, 8, 8);
        } else {
            match w {
                8 => {
                    if dst != val {
                        self.a.mov_reg(true, dst, val);
                    }
                }
                4 => self.a.mov_reg(false, dst, val),
                2 => self.a.bfi(true, dst, val, 0, 16),
                1 => self.a.bfi(true, dst, val, 0, 8),
                _ => unreachable!(),
            }
        }
    }

    /// Read operand `op` into `dst` (masked to `width` bytes). Clobbers only `T5`.
    fn read_op_to(&mut self, ins: &Instruction, op: u32, width: u32, dst: u32) {
        match ins.op_kind(op) {
            OpKind::Register => self.read_gpr_to(ins.op_register(op), dst),
            OpKind::Memory => self.load_mem(ins, dst, width),
            OpKind::Immediate8 => self.a.movz(false, dst, ins.immediate8() as u16, 0),
            OpKind::Immediate16 => self.a.movz(false, dst, ins.immediate16(), 0),
            OpKind::Immediate32 => self.a.mov_imm32(dst, ins.immediate32()),
            OpKind::Immediate64 => self.a.mov_imm64(dst, ins.immediate64()),
            OpKind::Immediate8to16 => self.a.movz(false, dst, ins.immediate8to16() as u16, 0),
            OpKind::Immediate8to32 => self.a.mov_imm32(dst, ins.immediate8to32() as u32),
            OpKind::Immediate8to64 => self.a.mov_imm64(dst, ins.immediate8to64() as u64),
            OpKind::Immediate32to64 => self.a.mov_imm64(dst, ins.immediate32to64() as u64),
            _ => unreachable!("unexpected op_kind {:?}", ins.op_kind(op)),
        }
    }

    /// Return immediate value if operand `op` is an immediate (sign-extended to width if appropriate).
    fn op_imm_u64(&self, ins: &Instruction, op: u32) -> Option<u64> {
        match ins.op_kind(op) {
            OpKind::Immediate8 => Some(ins.immediate8() as u64),
            OpKind::Immediate16 => Some(ins.immediate16() as u64),
            OpKind::Immediate32 => Some(ins.immediate32() as u64),
            OpKind::Immediate64 => Some(ins.immediate64()),
            OpKind::Immediate8to16 => Some(ins.immediate8to16() as u16 as u64),
            OpKind::Immediate8to32 => Some(ins.immediate8to32() as u32 as u64),
            OpKind::Immediate8to64 => Some(ins.immediate8to64() as u64),
            OpKind::Immediate32to64 => Some(ins.immediate32to64() as u64),
            _ => None,
        }
    }

    /// Fast direct register read for 32/64-bit GPR operand without copying, or load into `tmp`.
    fn read_op_fast(&mut self, ins: &Instruction, op: u32, width: u32, tmp: u32) -> u32 {
        if ins.op_kind(op) == OpKind::Register {
            let (idx, w, hi) = gpr_info(ins.op_register(op)).unwrap();
            if !hi && (w as u32) == width && width >= 4 {
                return idx as u32;
            }
        }
        self.read_op_to(ins, op, width, tmp);
        tmp
    }

    fn write_op_from(&mut self, ins: &Instruction, op: u32, val: u32, width: u32) {
        match ins.op_kind(op) {
            OpKind::Register => self.write_gpr_from(ins.op_register(op), val),
            OpKind::Memory => self.store_mem(ins, val, width),
            _ => unreachable!(),
        }
    }

    /// Read XMM operand into `tmp_v` (or return permanent `v0..v15` directly if register!).
    fn read_xmm_fast(&mut self, ins: &Instruction, op: u32, bytes: u32, tmp_v: u32) -> u32 {
        match ins.op_kind(op) {
            OpKind::Register => xmm_index(ins.op_register(op)).unwrap() as u32,
            OpKind::Memory => {
                self.load_xmm_mem(ins, tmp_v, bytes);
                tmp_v
            }
            _ => unreachable!(),
        }
    }

    // ------------------------------------------------------------------
    // Condition Code Mapping (AddNormal / SubInverted / FloatCmp)
    // ------------------------------------------------------------------

    /// Convert `ConditionCode` under `mode` to a single ARM64 `Cond` when possible,
    /// or return `None` for 2-part conditions (AddNormal A/BE, FloatCmp E/NE).
    fn cond_simple(&self, cc: ConditionCode, mode: FlagMode) -> Option<Cond> {
        match mode {
            FlagMode::SubInverted => Some(match cc {
                ConditionCode::e => Cond::Eq,
                ConditionCode::ne => Cond::Ne,
                ConditionCode::b => Cond::Cc,
                ConditionCode::ae => Cond::Cs,
                ConditionCode::be => Cond::Ls,
                ConditionCode::a => Cond::Hi,
                ConditionCode::s => Cond::Mi,
                ConditionCode::ns => Cond::Pl,
                ConditionCode::o => Cond::Vs,
                ConditionCode::no => Cond::Vc,
                ConditionCode::l => Cond::Lt,
                ConditionCode::ge => Cond::Ge,
                ConditionCode::le => Cond::Le,
                ConditionCode::g => Cond::Gt,
                _ => return None,
            }),
            FlagMode::AddNormal => Some(match cc {
                ConditionCode::e => Cond::Eq,
                ConditionCode::ne => Cond::Ne,
                ConditionCode::b => Cond::Cs,
                ConditionCode::ae => Cond::Cc,
                ConditionCode::s => Cond::Mi,
                ConditionCode::ns => Cond::Pl,
                ConditionCode::o => Cond::Vs,
                ConditionCode::no => Cond::Vc,
                ConditionCode::l => Cond::Lt,
                ConditionCode::ge => Cond::Ge,
                ConditionCode::le => Cond::Le,
                ConditionCode::g => Cond::Gt,
                ConditionCode::a | ConditionCode::be => return None,
                _ => return None,
            }),
            FlagMode::FloatCmp => Some(match cc {
                ConditionCode::p => Cond::Vs,
                ConditionCode::np => Cond::Vc,
                ConditionCode::a => Cond::Gt,
                ConditionCode::ae => Cond::Ge,
                ConditionCode::be => Cond::Le,
                ConditionCode::b => Cond::Lt,
                ConditionCode::e | ConditionCode::ne => return None,
                _ => return None,
            }),
            FlagMode::Unknown => unreachable!("condition read in Unknown FlagMode"),
        }
    }

    /// Compute boolean 0/1 of `cc` into `dst` without clobbering NZCV (clobbers `T5`).
    fn emit_eval_cond(&mut self, cc: ConditionCode, mode: FlagMode, dst: u32) {
        if let Some(c) = self.cond_simple(cc, mode) {
            self.a.cset(false, dst, c);
            return;
        }
        match (mode, cc) {
            (FlagMode::FloatCmp, ConditionCode::e) => {
                // a == b || NaN => Z==1 || V==1
                self.a.cset(false, dst, Cond::Eq);
                self.a.cset(false, T5, Cond::Vs);
                self.a.orr_reg(false, dst, dst, T5);
            }
            (FlagMode::FloatCmp, ConditionCode::ne) => {
                // a != b && !NaN => Z==0 && V==0
                self.a.cset(false, dst, Cond::Ne);
                self.a.cset(false, T5, Cond::Vc);
                self.a.and_reg(false, dst, dst, T5);
            }
            (FlagMode::AddNormal, ConditionCode::a) => {
                // CF==0 && ZF==0 => C==0 && Z==0
                self.a.cset(false, dst, Cond::Cc);
                self.a.cset(false, T5, Cond::Ne);
                self.a.and_reg(false, dst, dst, T5);
            }
            (FlagMode::AddNormal, ConditionCode::be) => {
                // CF==1 || ZF==1 => C==1 || Z==1
                self.a.cset(false, dst, Cond::Cs);
                self.a.cset(false, T5, Cond::Eq);
                self.a.orr_reg(false, dst, dst, T5);
            }
            _ => unreachable!("unhandled cond {:?} in mode {:?}", cc, mode),
        }
    }

    /// Emit conditional branch to `target_lbl` on `cc` (preserves NZCV!).
    fn emit_branch_cond(&mut self, cc: ConditionCode, mode: FlagMode, target_lbl: usize) {
        if let Some(c) = self.cond_simple(cc, mode) {
            self.a.b_cond(c, target_lbl);
            return;
        }
        match (mode, cc) {
            (FlagMode::FloatCmp, ConditionCode::e) => {
                self.a.b_cond(Cond::Eq, target_lbl);
                self.a.b_cond(Cond::Vs, target_lbl);
            }
            (FlagMode::FloatCmp, ConditionCode::ne) => {
                let skip = self.a.new_label();
                self.a.b_cond(Cond::Eq, skip);
                self.a.b_cond(Cond::Vc, target_lbl);
                self.a.bind(skip);
            }
            (FlagMode::AddNormal, ConditionCode::a) => {
                let skip = self.a.new_label();
                self.a.b_cond(Cond::Cs, skip);
                self.a.b_cond(Cond::Ne, target_lbl);
                self.a.bind(skip);
            }
            (FlagMode::AddNormal, ConditionCode::be) => {
                self.a.b_cond(Cond::Cs, target_lbl);
                self.a.b_cond(Cond::Eq, target_lbl);
            }
            _ => unreachable!("unhandled branch cond {:?} in mode {:?}", cc, mode),
        }
    }

    // ------------------------------------------------------------------
    // Arithmetic / Logic / Shift / Atomic Emission
    // ------------------------------------------------------------------

    /// Emit `ADD`/`SUB`/`CMP` with exact 8/16/32/64-bit semantics + optional NZCV update.
    fn emit_add_sub_cmp(&mut self, ins: &Instruction, is_sub: bool, write_dst: bool, live: u32) {
        let w = op_byte_size(ins, 0);
        let set_flags = !write_dst || live != 0;

        // Ultra-fast 32/64-bit register destination path!
        if w >= 4 && ins.op0_kind() == OpKind::Register {
            let sf = w == 8;
            let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
            let dst = didx as u32;
            let rd = if write_dst { dst } else { XZR };

            // Immediate12 fast path (1 single ARM64 instruction!)
            if let Some(imm) = self.op_imm_u64(ins, 1) {
                let simm = if sf { imm as i64 } else { (imm as u32 as i32) as i64 };
                if simm >= 0 && simm < 4096 {
                    if is_sub {
                        if set_flags { self.a.subs_imm(sf, rd, dst, simm as u32, false); }
                        else { self.a.sub_imm(sf, rd, dst, simm as u32, false); }
                    } else {
                        if set_flags { self.a.adds_imm(sf, rd, dst, simm as u32, false); }
                        else { self.a.add_imm(sf, rd, dst, simm as u32, false); }
                    }
                    return;
                }
                // Note: for non-flag ADD/SUB we can also negate small negative imms!
                if !set_flags && simm < 0 && (-simm) < 4096 {
                    if is_sub {
                        self.a.add_imm(sf, rd, dst, (-simm) as u32, false);
                    } else {
                        self.a.sub_imm(sf, rd, dst, (-simm) as u32, false);
                    }
                    return;
                }
            }

            let rhs = self.read_op_fast(ins, 1, w, T1);
            if is_sub {
                if set_flags { self.a.subs_reg(sf, rd, dst, rhs); }
                else { self.a.sub_reg(sf, rd, dst, rhs); }
            } else {
                if set_flags { self.a.adds_reg(sf, rd, dst, rhs); }
                else { self.a.add_reg(sf, rd, dst, rhs); }
            }
            return;
        }

        // General path (memory dst, or 8/16-bit)
        self.read_op_to(ins, 0, w, T0);
        self.read_op_to(ins, 1, w, T1);
        if w >= 4 {
            let sf = w == 8;
            let rd = if write_dst { T2 } else { XZR };
            if is_sub {
                if set_flags { self.a.subs_reg(sf, rd, T0, T1); }
                else { self.a.sub_reg(sf, rd, T0, T1); }
            } else {
                if set_flags { self.a.adds_reg(sf, rd, T0, T1); }
                else { self.a.add_reg(sf, rd, T0, T1); }
            }
            if write_dst {
                self.write_op_from(ins, 0, T2, w);
            }
        } else {
            // 8/16-bit shift-to-MSB trick gives 100% exact N, Z, C, V!
            if set_flags {
                let sh = 32 - w * 8;
                self.a.lsl_imm(false, T2, T0, sh);
                self.a.lsl_imm(false, T3, T1, sh);
                if is_sub {
                    self.a.subs_reg(false, T2, T2, T3);
                } else {
                    self.a.adds_reg(false, T2, T2, T3);
                }
                if write_dst {
                    self.a.lsr_imm(false, T2, T2, sh);
                    self.write_op_from(ins, 0, T2, w);
                }
            } else {
                if is_sub {
                    self.a.sub_reg(false, T2, T0, T1);
                } else {
                    self.a.add_reg(false, T2, T0, T1);
                }
                if write_dst {
                    self.write_op_from(ins, 0, T2, w);
                }
            }
        }
    }

    /// Emit `ADC` / `SBB` (exact carry-in for both `AddNormal` and `SubInverted`!).
    fn emit_adc_sbb(&mut self, ins: &Instruction, is_sbb: bool, cur_mode: FlagMode, live: u32) {
        let w = op_byte_size(ins, 0);
        // Ensure ARM64 C matches what ADCS/SBCS expects:
        // ADCS expects C == x86 CF (AddNormal).
        // SBCS expects C == !x86 CF (SubInverted).
        let want_inverted = is_sbb;
        let is_inverted = cur_mode == FlagMode::SubInverted;
        if want_inverted != is_inverted {
            // Flip bit 29 of NZCV!
            self.a.mrs_nzcv(T3);
            self.a.movz(true, T4, 0x2000, 16); // 1 << 29
            self.a.eor_reg(true, T3, T3, T4);
            self.a.msr_nzcv(T3);
        }

        self.read_op_to(ins, 0, w, T0);
        self.read_op_to(ins, 1, w, T1);
        if w >= 4 {
            let sf = w == 8;
            if is_sbb {
                if live != 0 { self.a.sbcs(sf, T2, T0, T1); }
                else { self.a.sbc(sf, T2, T0, T1); }
            } else {
                if live != 0 { self.a.adcs(sf, T2, T0, T1); }
                else { self.a.adc(sf, T2, T0, T1); }
            }
            self.write_op_from(ins, 0, T2, w);
        } else {
            // 8/16-bit exact ADC/SBB via 32-bit arithmetic + explicit N/Z/C/V reconstruction.
            let sh = 32 - w * 8;
            let bits = w * 8;
            if is_sbb {
                // C == !CF -> cf = (C == 0)
                self.a.cset(false, T3, Cond::Cc);
                self.a.sub_reg(false, T2, T0, T1);
                self.a.sub_reg(false, T2, T2, T3); // diff = a - b - cf
            } else {
                // C == CF -> cf = (C == 1)
                self.a.cset(false, T3, Cond::Cs);
                self.a.add_reg(false, T2, T0, T1);
                self.a.add_reg(false, T2, T2, T3); // sum = a + b + cf
            }
            if live != 0 {
                // Set N and Z via `lsl T4, T2, #sh; cmp T4, #0`
                self.a.lsl_imm(false, T4, T2, sh);
                self.a.cmp_imm(false, T4, 0);
                self.a.mrs_nzcv(T4);
                // Clear C (bit 29) and V (bit 28) in T4: mask 0xC000_0000
                self.a.ubfx(false, T4, T4, 30, 2);
                self.a.lsl_imm(false, T4, T4, 30);
                // Compute CF = bit `bits` of T2
                self.a.ubfx(false, T5, T2, bits, 1);
                if is_sbb {
                    // SubInverted: C = !CF
                    self.a.movz(false, T3, 1, 0);
                    self.a.eor_reg(false, T5, T5, T3);
                }
                self.a.lsl_imm(false, T5, T5, 29);
                self.a.orr_reg(false, T4, T4, T5);
                // Compute OF:
                // ADC: (!(a^b) & (a^r)) >> (bits-1)
                // SBB: ((a^b) & (a^r)) >> (bits-1)
                self.a.eor_reg(false, T5, T0, T1);
                if !is_sbb {
                    self.a.mvn_reg(false, T5, T5);
                }
                self.a.eor_reg(false, T3, T0, T2);
                self.a.and_reg(false, T5, T5, T3);
                self.a.ubfx(false, T5, T5, bits - 1, 1);
                self.a.lsl_imm(false, T5, T5, 28);
                self.a.orr_reg(false, T4, T4, T5);
                self.a.msr_nzcv(T4);
            }
            self.write_op_from(ins, 0, T2, w);
        }
    }

    fn emit_inc_dec(&mut self, ins: &Instruction, is_dec: bool, cur_mode: FlagMode, live: u32) {
        let w = op_byte_size(ins, 0);
        let save_cf = (live & RflagsBits::CF) != 0;
        let set_flags = live != 0;
        if save_cf {
            self.a.mrs_nzcv(T3);
            if cur_mode == FlagMode::SubInverted {
                self.a.movz(true, T4, 0x2000, 16); // bit 29
                self.a.eor_reg(true, T3, T3, T4);
            }
        }
        if w >= 4 && ins.op0_kind() == OpKind::Register && !save_cf {
            let sf = w == 8;
            let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
            let dst = didx as u32;
            if is_dec {
                if set_flags { self.a.subs_imm(sf, dst, dst, 1, false); }
                else { self.a.sub_imm(sf, dst, dst, 1, false); }
            } else {
                if set_flags { self.a.adds_imm(sf, dst, dst, 1, false); }
                else { self.a.add_imm(sf, dst, dst, 1, false); }
            }
            return;
        }
        self.read_op_to(ins, 0, w, T0);
        if w >= 4 {
            let sf = w == 8;
            if is_dec {
                if set_flags { self.a.subs_imm(sf, T1, T0, 1, false); }
                else { self.a.sub_imm(sf, T1, T0, 1, false); }
            } else {
                if set_flags { self.a.adds_imm(sf, T1, T0, 1, false); }
                else { self.a.add_imm(sf, T1, T0, 1, false); }
            }
            self.write_op_from(ins, 0, T1, w);
        } else if set_flags {
            let sh = 32 - w * 8;
            self.a.lsl_imm(false, T1, T0, sh);
            self.a.movz(false, T2, 1, 0);
            self.a.lsl_imm(false, T2, T2, sh);
            if is_dec {
                self.a.subs_reg(false, T1, T1, T2);
            } else {
                self.a.adds_reg(false, T1, T1, T2);
            }
            self.a.lsr_imm(false, T1, T1, sh);
            self.write_op_from(ins, 0, T1, w);
        } else {
            if is_dec { self.a.sub_imm(false, T1, T0, 1, false); }
            else { self.a.add_imm(false, T1, T0, 1, false); }
            self.write_op_from(ins, 0, T1, w);
        }
        if save_cf {
            // Restore saved CF (bit 29 of T3, already normalized to AddNormal) into NZCV!
            self.a.mrs_nzcv(T4);
            self.a.ubfx(false, T3, T3, 29, 1);
            self.a.bfi(false, T4, T3, 29, 1);
            self.a.msr_nzcv(T4);
        }
    }

    fn emit_logic(&mut self, ins: &Instruction, m: Mnemonic, live: u32) {
        let w = op_byte_size(ins, 0);
        let write_dst = m != Mnemonic::Test;
        let set_flags = !write_dst || live != 0;

        // Ultra-fast `xor reg32, reg32` / `xor reg64, reg64` idiom (zeros register in 1 insn!)
        if m == Mnemonic::Xor
            && ins.op0_kind() == OpKind::Register
            && ins.op1_kind() == OpKind::Register
            && ins.op0_register() == ins.op1_register()
            && w >= 4
        {
            let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
            let dst = didx as u32;
            self.a.movz(false, dst, 0, 0);
            if set_flags {
                self.a.cmp_imm(false, dst, 0); // Z=1, N=0, C=1 (SubInverted CF=0), V=0
            }
            return;
        }

        // Fast 32/64-bit register destination path
        if w >= 4 && ins.op0_kind() == OpKind::Register {
            let sf = w == 8;
            let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
            let dst = didx as u32;
            let rhs = self.read_op_fast(ins, 1, w, T1);
            match m {
                Mnemonic::Test => self.a.tst_reg(sf, dst, rhs),
                Mnemonic::And => {
                    if set_flags { self.a.ands_reg(sf, dst, dst, rhs); }
                    else { self.a.and_reg(sf, dst, dst, rhs); }
                }
                Mnemonic::Or => {
                    self.a.orr_reg(sf, dst, dst, rhs);
                    if set_flags { self.a.cmp_imm(sf, dst, 0); }
                }
                Mnemonic::Xor => {
                    self.a.eor_reg(sf, dst, dst, rhs);
                    if set_flags { self.a.cmp_imm(sf, dst, 0); }
                }
                _ => unreachable!(),
            }
            return;
        }

        self.read_op_to(ins, 0, w, T0);
        self.read_op_to(ins, 1, w, T1);
        if w >= 4 {
            let sf = w == 8;
            let rd = if write_dst { T2 } else { XZR };
            match m {
                Mnemonic::Test => self.a.tst_reg(sf, T0, T1),
                Mnemonic::And => {
                    if set_flags { self.a.ands_reg(sf, rd, T0, T1); }
                    else { self.a.and_reg(sf, rd, T0, T1); }
                }
                Mnemonic::Or => {
                    self.a.orr_reg(sf, T2, T0, T1);
                    if set_flags { self.a.cmp_imm(sf, T2, 0); }
                }
                Mnemonic::Xor => {
                    self.a.eor_reg(sf, T2, T0, T1);
                    if set_flags { self.a.cmp_imm(sf, T2, 0); }
                }
                _ => unreachable!(),
            }
            if write_dst {
                self.write_op_from(ins, 0, T2, w);
            }
        } else {
            match m {
                Mnemonic::Test | Mnemonic::And => self.a.and_reg(false, T2, T0, T1),
                Mnemonic::Or => self.a.orr_reg(false, T2, T0, T1),
                Mnemonic::Xor => self.a.eor_reg(false, T2, T0, T1),
                _ => unreachable!(),
            }
            if set_flags {
                let sh = 32 - w * 8;
                self.a.lsl_imm(false, T3, T2, sh);
                self.a.cmp_imm(false, T3, 0); // SubInverted: N, Z exact, C=1(CF=0), V=0(OF=0)
            }
            if write_dst {
                self.write_op_from(ins, 0, T2, w);
            }
        }
    }

    fn emit_shift_rotate(&mut self, ins: &Instruction, m: Mnemonic, live: u32) {
        let w = op_byte_size(ins, 0);
        let sf = w == 8;
        let bits = w * 8;
        let mask_bits = if w == 8 { 63u32 } else { 31u32 };

        if let Some(imm) = self.op_imm_u64(ins, 1) {
            let cnt = (imm as u32) & mask_bits;
            if cnt == 0 {
                // x86 shift by 0 is a no-op (does not even touch flags, though 32-bit zero-ext still applies on reg? No, 32-bit zero-ext on x86-64 still happens for `shl eax, 0`!)
                if w == 4 && ins.op0_kind() == OpKind::Register {
                    let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
                    self.a.mov_reg(false, didx as u32, didx as u32);
                }
                return;
            }
            // Fast 32/64-bit register shift without live flags
            if w >= 4 && live == 0 && ins.op0_kind() == OpKind::Register {
                let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
                let dst = didx as u32;
                match m {
                    Mnemonic::Shl | Mnemonic::Sal => self.a.lsl_imm(sf, dst, dst, cnt),
                    Mnemonic::Shr => self.a.lsr_imm(sf, dst, dst, cnt),
                    Mnemonic::Sar => self.a.asr_imm(sf, dst, dst, cnt),
                    Mnemonic::Ror => self.a.ror_imm(sf, dst, dst, cnt),
                    Mnemonic::Rol => self.a.ror_imm(sf, dst, dst, (bits - (cnt % bits)) % bits),
                    _ => unreachable!(),
                }
                return;
            }

            self.read_op_to(ins, 0, w, T0);
            // Save CF if live (AddNormal: C = last bit shifted out)
            let need_cf = (live & RflagsBits::CF) != 0;
            if need_cf {
                match m {
                    Mnemonic::Shl | Mnemonic::Sal => {
                        if cnt <= bits {
                            self.a.ubfx(sf, T3, T0, bits - cnt, 1);
                        } else {
                            self.a.movz(false, T3, 0, 0);
                        }
                    }
                    Mnemonic::Shr => {
                        if cnt <= bits {
                            self.a.ubfx(sf, T3, T0, cnt - 1, 1);
                        } else {
                            self.a.movz(false, T3, 0, 0);
                        }
                    }
                    Mnemonic::Sar => {
                        let bit_idx = (cnt - 1).min(bits - 1);
                        self.a.ubfx(sf, T3, T0, bit_idx, 1);
                    }
                    _ => {}
                }
            }

            match m {
                Mnemonic::Shl | Mnemonic::Sal => {
                    if cnt >= bits { self.a.movz(sf, T1, 0, 0); }
                    else { self.a.lsl_imm(sf, T1, T0, cnt); }
                }
                Mnemonic::Shr => {
                    if cnt >= bits { self.a.movz(sf, T1, 0, 0); }
                    else { self.a.lsr_imm(sf, T1, T0, cnt); }
                }
                Mnemonic::Sar => {
                    if w < 4 {
                        self.a.sbfx(false, T0, T0, 0, bits);
                    }
                    let eff = cnt.min(bits - 1);
                    self.a.asr_imm(sf, T1, T0, eff);
                }
                Mnemonic::Ror => {
                    let s = cnt % bits;
                    if w >= 4 {
                        self.a.ror_imm(sf, T1, T0, s);
                    } else if s == 0 {
                        self.a.mov_reg(false, T1, T0);
                    } else {
                        self.a.lsr_imm(false, T1, T0, s);
                        self.a.lsl_imm(false, T2, T0, bits - s);
                        self.a.orr_reg(false, T1, T1, T2);
                    }
                }
                Mnemonic::Rol => {
                    let s = cnt % bits;
                    if w >= 4 {
                        self.a.ror_imm(sf, T1, T0, (bits - s) % bits);
                    } else if s == 0 {
                        self.a.mov_reg(false, T1, T0);
                    } else {
                        self.a.lsl_imm(false, T1, T0, s);
                        self.a.lsr_imm(false, T2, T0, bits - s);
                        self.a.orr_reg(false, T1, T1, T2);
                    }
                }
                _ => unreachable!(),
            }

            if live != 0 {
                if w >= 4 {
                    self.a.cmp_imm(sf, T1, 0);
                } else {
                    self.a.lsl_imm(false, T2, T1, 32 - bits);
                    self.a.cmp_imm(false, T2, 0);
                }
                if need_cf {
                    // Insert T3 (0 or 1) into NZCV bit 29 (AddNormal!)
                    self.a.mrs_nzcv(T2);
                    self.a.bfi(false, T2, T3, 29, 1);
                    self.a.msr_nzcv(T2);
                }
            }
            self.write_op_from(ins, 0, T1, w);
            return;
        }

        // Variable count in CL (note: live == 0 guaranteed by step_flag_mode!)
        self.read_op_to(ins, 0, w, T0);
        if w == 8 {
            self.a.ubfx(true, T2, RCX_REG, 0, 6); // cl & 63
        } else {
            self.a.ubfx(false, T2, RCX_REG, 0, 5); // cl & 31
        }
        match m {
            Mnemonic::Shl | Mnemonic::Sal => self.a.lslv(sf, T1, T0, T2),
            Mnemonic::Shr => self.a.lsrv(sf, T1, T0, T2),
            Mnemonic::Sar => {
                if w < 4 {
                    self.a.sbfx(false, T0, T0, 0, bits);
                }
                self.a.asrv(sf, T1, T0, T2);
            }
            Mnemonic::Ror => {
                if w >= 4 {
                    self.a.rorv(sf, T1, T0, T2);
                } else {
                    // (T0 >> (cl % bits)) | (T0 << (bits - (cl % bits)))
                    self.a.ubfx(false, T2, RCX_REG, 0, bits.trailing_zeros());
                    self.a.lsrv(false, T1, T0, T2);
                    self.a.movz(false, T3, bits as u16, 0);
                    self.a.sub_reg(false, T3, T3, T2);
                    self.a.lslv(false, T3, T0, T3);
                    self.a.orr_reg(false, T1, T1, T3);
                }
            }
            Mnemonic::Rol => {
                if w >= 4 {
                    self.a.neg(sf, T3, T2);
                    self.a.rorv(sf, T1, T0, T3);
                } else {
                    self.a.ubfx(false, T2, RCX_REG, 0, bits.trailing_zeros());
                    self.a.lslv(false, T1, T0, T2);
                    self.a.movz(false, T3, bits as u16, 0);
                    self.a.sub_reg(false, T3, T3, T2);
                    self.a.lsrv(false, T3, T0, T3);
                    self.a.orr_reg(false, T1, T1, T3);
                }
            }
            _ => unreachable!(),
        }
        self.write_op_from(ins, 0, T1, w);
    }

    /// Emit `LOCK` LSE atomic RMW (`ADD/SUB/AND/OR/XOR/INC/DEC/XADD/XCHG`).
    fn emit_lock_rmw(&mut self, ins: &Instruction, m: Mnemonic, live: u32) {
        let w = op_byte_size(ins, 0);
        let sf = w == 8;
        self.compute_ea(ins, T0); // T0 = addr

        let (opc, rhs_reg) = match m {
            Mnemonic::Add | Mnemonic::Xadd => {
                self.read_op_to(ins, 1, w, T1);
                (0u32 /* LDADDAL */, T1)
            }
            Mnemonic::Sub => {
                self.read_op_to(ins, 1, w, T1);
                self.a.neg(sf, T2, T1);
                (0u32 /* LDADDAL(-rhs) */, T2)
            }
            Mnemonic::Inc => {
                self.a.movz(sf, T1, 1, 0);
                (0u32, T1)
            }
            Mnemonic::Dec => {
                self.a.movn(sf, T1, 0, 0); // -1
                (0u32, T1)
            }
            Mnemonic::And => {
                self.read_op_to(ins, 1, w, T1);
                self.a.mvn_reg(sf, T2, T1); // LDCLRAL clears bits set in Rs!
                (1u32 /* LDCLRAL */, T2)
            }
            Mnemonic::Or => {
                self.read_op_to(ins, 1, w, T1);
                (3u32 /* LDSETAL */, T1)
            }
            Mnemonic::Xor => {
                self.read_op_to(ins, 1, w, T1);
                (2u32 /* LDEORAL */, T1)
            }
            Mnemonic::Xchg => {
                let src_op = if ins.op0_kind() == OpKind::Memory { 1 } else { 0 };
                self.read_op_to(ins, src_op, w, T1);
                (8u32 /* SWPAL */, T1)
            }
            _ => unreachable!(),
        };

        // Execute SeqCst LSE atomic: old value returned in T3!
        self.a.lse_rmw_al(opc, rhs_reg, T3, T0, w);

        if m == Mnemonic::Xadd {
            self.write_op_from(ins, 1, T3, w);
        } else if m == Mnemonic::Xchg {
            let dst_op = if ins.op0_kind() == OpKind::Memory { 1 } else { 0 };
            self.write_op_from(ins, dst_op, T3, w);
            return;
        }

        if live != 0 {
            match m {
                Mnemonic::Add | Mnemonic::Xadd => {
                    if w >= 4 {
                        self.a.adds_reg(sf, XZR, T3, T1);
                    } else {
                        let sh = 32 - w * 8;
                        self.a.lsl_imm(false, T0, T3, sh);
                        self.a.lsl_imm(false, T2, T1, sh);
                        self.a.adds_reg(false, XZR, T0, T2);
                    }
                }
                Mnemonic::Sub => {
                    if w >= 4 {
                        self.a.subs_reg(sf, XZR, T3, T1);
                    } else {
                        let sh = 32 - w * 8;
                        self.a.lsl_imm(false, T0, T3, sh);
                        self.a.lsl_imm(false, T2, T1, sh);
                        self.a.subs_reg(false, XZR, T0, T2);
                    }
                }
                Mnemonic::Inc => {
                    if w >= 4 {
                        self.a.adds_imm(sf, XZR, T3, 1, false);
                    } else {
                        let sh = 32 - w * 8;
                        self.a.lsl_imm(false, T0, T3, sh);
                        self.a.movz(false, T2, 1, 0);
                        self.a.lsl_imm(false, T2, T2, sh);
                        self.a.adds_reg(false, XZR, T0, T2);
                    }
                }
                Mnemonic::Dec => {
                    if w >= 4 {
                        self.a.subs_imm(sf, XZR, T3, 1, false);
                    } else {
                        let sh = 32 - w * 8;
                        self.a.lsl_imm(false, T0, T3, sh);
                        self.a.movz(false, T2, 1, 0);
                        self.a.lsl_imm(false, T2, T2, sh);
                        self.a.subs_reg(false, XZR, T0, T2);
                    }
                }
                Mnemonic::And => {
                    if w >= 4 {
                        self.a.ands_reg(sf, XZR, T3, T1);
                    } else {
                        self.a.and_reg(false, T0, T3, T1);
                        self.a.lsl_imm(false, T0, T0, 32 - w * 8);
                        self.a.cmp_imm(false, T0, 0);
                    }
                }
                Mnemonic::Or => {
                    self.a.orr_reg(sf, T0, T3, T1);
                    if w >= 4 {
                        self.a.cmp_imm(sf, T0, 0);
                    } else {
                        self.a.lsl_imm(false, T0, T0, 32 - w * 8);
                        self.a.cmp_imm(false, T0, 0);
                    }
                }
                Mnemonic::Xor => {
                    self.a.eor_reg(sf, T0, T3, T1);
                    if w >= 4 {
                        self.a.cmp_imm(sf, T0, 0);
                    } else {
                        self.a.lsl_imm(false, T0, T0, 32 - w * 8);
                        self.a.cmp_imm(false, T0, 0);
                    }
                }
                _ => {}
            }
        }
    }

    // ------------------------------------------------------------------
    // CALL & Tail-JMP CodeTable Dispatch
    // ------------------------------------------------------------------

    /// Emit direct or indirect `CALL` with:
    /// - Fast path 0: pure straight-line leaf (`<=24` insns) inlined directly!
    /// - Fast path 1 (direct CALL): 1-word direct `BL stub` patched to `BL target_dynarec` (0 CodeTable miss, 0 BLR)!
    /// - Fast path 2 (indirect CALL / unpatched direct CALL): 4-probe same-cacheline CodeTable lookup (`probes 0..3`)!
    fn emit_call(&mut self, ins: &Instruction) {
        let resume_pc = ins.next_ip();
        let direct_target = match ins.op0_kind() {
            OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16 => {
                Some(ins.near_branch_target())
            }
            _ => None,
        };

        // Fast path 0: small self-contained leaf (<= 24 insns, <= 5 blocks) inlined directly!
        if let Some(tva) = direct_target {
            if let Some(leaf) = self.inlined_leaves.get(&tva).cloned() {
                let done_lbl = self.a.new_label();
                let mut leaf_labels: HashMap<u64, usize> = HashMap::with_capacity(leaf.starts.len());
                for &s in &leaf.starts {
                    leaf_labels.insert(s, self.a.new_label());
                }
                let saved_labels = core::mem::replace(&mut self.blk_labels, leaf_labels);
                let saved_ret = self.inline_ret_lbl.replace(done_lbl);

                for (bi, &start) in leaf.starts.iter().enumerate() {
                    let lbl = self.blk_labels[&start];
                    self.a.bind(lbl);
                    let mut leaf_mode = leaf.blk_modes.get(&start).copied().unwrap_or(FlagMode::Unknown);
                    let mut pc = start;
                    while let Some(leaf_ins) = leaf.instructions.get(&pc) {
                        if pc != start && self.blk_labels.contains_key(&pc) {
                            let next_emitted = leaf.starts.get(bi + 1).copied();
                            if next_emitted != Some(pc) {
                                self.a.b(self.blk_labels[&pc]);
                            }
                            break;
                        }
                        let leaf_live = leaf.live_flags.get(&pc).copied().unwrap_or(0);
                        let is_term = self.lower_insn_with_live(leaf_ins, leaf_mode, leaf_live);
                        leaf_mode = step_flag_mode(leaf_ins, leaf_mode, leaf_live)
                            .unwrap_or(FlagMode::Unknown);
                        if is_term {
                            break;
                        }
                        pc = leaf_ins.next_ip();
                    }
                }

                self.blk_labels = saved_labels;
                self.inline_ret_lbl = saved_ret;
                self.a.bind(done_lbl);
                return;
            }
        }

        // Fast path 1: direct CALL -> ultra-compact 7-insn hot call site with 1-branch return check & patchable `BL`!
        if let Some(tva) = direct_target {
            self.a.ldr_lit64(T1, resume_pc);
            self.a.str64_pre(T1, RSP_REG, -8);

            let stub_lbl = self.a.new_label();
            let finish_lbl = self.a.new_label();
            let post_call_lbl = self.a.new_label();

            let patch_off = self.a.cur_byte_off();
            self.a.bl(stub_lbl);
            if self.pe.map(|p| p.contains_code(tva) && !p.is_eh_entry(tva)).unwrap_or(false) {
                self.direct_branches.push((patch_off, tva, false));
            }

            // Single-branch combined check: T1 == 0 iff RA_REG == resume_pc && RC_REG == 0!
            // Leaves T0 = resume_pc ready for `shared_finish_lbl` if taken!
            self.a.ldr_lit64(T0, resume_pc);
            self.a.sub_reg(true, T1, RA_REG, T0);
            self.a.orr_reg(true, T1, T1, RC_REG);
            self.a.cbnz(true, T1, finish_lbl);
            self.a.bind(post_call_lbl);

            self.cold_direct_calls.push(ColdDirectCallStub {
                stub_lbl,
                finish_lbl,
                post_call_lbl,
                target_va: tva,
                resume_pc,
            });
            return;
        }

        // Indirect CALL: read target VA into T0 BEFORE pushing resume_pc (in case CALL [rsp+N]!).
        self.read_op_to(ins, 0, 8, T0);
        self.a.ldr_lit64(T1, resume_pc);
        self.a.str64_pre(T1, RSP_REG, -8);

        // Load HASH_MUL from L1-D-hot DynarecRuntime (zero per-site literal pool!)
        self.a.ldr_uimm(T2, RT_REG, OFF_HASH_MUL, 8);
        self.a.mul(true, T2, T0, T2);
        self.a.lsr_imm(true, T2, T2, CODE_TABLE_HASH_SHIFT);
        self.a.add_reg_lsl(true, T2, TABLE_REG, T2, 4);

        let miss_lbl = self.a.new_label();
        let finish_lbl = self.a.new_label();
        let after_call_lbl = self.a.new_label();
        let post_call_lbl = self.a.new_label();

        // Probe 0 inline on hot path; probe 1..3 + tagged + miss share `rt.direct_call_tramp`.
        self.a.ldp64(T3, RA_REG, T2, 0);
        self.a.cmp_reg(true, T3, T0);
        self.a.b_cond(Cond::Ne, miss_lbl);
        self.a.cbz(true, RA_REG, miss_lbl);
        self.a.tst_imm3(RA_REG);
        self.a.b_cond(Cond::Ne, miss_lbl);
        self.a.blr(RA_REG);

        self.a.bind(after_call_lbl);
        self.a.ldr_lit64(T0, resume_pc);
        self.a.sub_reg(true, T1, RA_REG, T0);
        self.a.orr_reg(true, T1, T1, RC_REG);
        self.a.cbnz(true, T1, finish_lbl);
        self.a.bind(post_call_lbl);

        self.cold_calls.push(ColdCallStub {
            miss_lbl,
            finish_lbl,
            after_call_lbl,
            post_call_lbl,
            resume_pc,
        });
    }

    /// Emit direct external tail jump to `target_va`: 1-word patchable `B` (0 insns overhead in leaves!).
    fn emit_direct_tail_jmp(&mut self, target_va: u64) {
        if self.has_calls {
            self.a.ldp64_post(FP, LR, SP, 16);
        }
        let stub_lbl = self.a.new_label();
        let patch_off = self.a.cur_byte_off();
        self.a.b(stub_lbl);
        if self.pe.map(|p| p.contains_code(target_va) && !p.is_eh_entry(target_va)).unwrap_or(false) {
            self.direct_branches.push((patch_off, target_va, true));
        }
        self.cold_direct_tails.push(ColdDirectTailStub { stub_lbl, target_va });
    }

    /// Emit compact indirect external tail jump to target VA already in `T0` (x22);
    /// probe 0 inline, slow path (probes 1..3 / tagged / miss) shared via `rt.direct_tail_tramp`!
    fn emit_tail_jmp_reg(&mut self) {
        if self.has_calls {
            self.a.ldp64_post(FP, LR, SP, 16);
        }
        self.a.ldr_uimm(T2, RT_REG, OFF_HASH_MUL, 8);
        self.a.mul(true, T2, T0, T2);
        self.a.lsr_imm(true, T2, T2, CODE_TABLE_HASH_SHIFT);
        self.a.add_reg_lsl(true, T2, TABLE_REG, T2, 4);

        let slow = self.a.new_label();
        self.a.ldp64(T3, RA_REG, T2, 0);
        self.a.cmp_reg(true, T3, T0);
        self.a.b_cond(Cond::Ne, slow);
        self.a.cbz(true, RA_REG, slow);
        self.a.tst_imm3(RA_REG);
        self.a.b_cond(Cond::Ne, slow);
        self.a.br(RA_REG);

        self.a.bind(slow);
        self.a.ldr_uimm(T3, RT_REG, OFF_DIRECT_TAIL_TRAMP, 8);
        self.a.br(T3);
    }

    // ------------------------------------------------------------------
    // SSE / SSE2 / SSSE3 / SSE4.1 Lowering (Permanent v0..v15!)
    // ------------------------------------------------------------------

    fn emit_sse(&mut self, ins: &Instruction, m: Mnemonic) {
        match m {
            Mnemonic::Movaps
            | Mnemonic::Movups
            | Mnemonic::Movapd
            | Mnemonic::Movupd
            | Mnemonic::Movdqa
            | Mnemonic::Movdqu
            | Mnemonic::Movntps
            | Mnemonic::Movntpd
            | Mnemonic::Movntdq => {
                if ins.op0_kind() == OpKind::Register {
                    let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                    if ins.op1_kind() == OpKind::Register {
                        let src = xmm_index(ins.op1_register()).unwrap() as u32;
                        self.a.mov_v(dst, src);
                    } else {
                        self.load_xmm_mem(ins, dst, 16);
                    }
                } else {
                    let src = xmm_index(ins.op1_register()).unwrap() as u32;
                    self.store_xmm_mem(ins, src, 16);
                }
            }
            Mnemonic::Movss | Mnemonic::Movsd => {
                let bytes = if m == Mnemonic::Movsd { 8 } else { 4 };
                if ins.op0_kind() == OpKind::Register {
                    let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                    if ins.op1_kind() == OpKind::Register {
                        // reg <- reg: insert lane 0, preserve upper lanes!
                        let src = xmm_index(ins.op1_register()).unwrap() as u32;
                        self.a.ins_v_elem(dst, 0, src, 0, bytes);
                    } else {
                        // reg <- mem: ARM64 LDR Sd/Dd automatically zero-extends upper bits!
                        self.load_xmm_mem(ins, dst, bytes);
                    }
                } else {
                    let src = xmm_index(ins.op1_register()).unwrap() as u32;
                    self.store_xmm_mem(ins, src, bytes);
                }
            }
            Mnemonic::Movd | Mnemonic::Movq => {
                let is_q = m == Mnemonic::Movq;
                let bytes = if is_q { 8 } else { 4 };
                if ins.op0_kind() == OpKind::Register && ins.op0_register().is_xmm() {
                    let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                    match ins.op1_kind() {
                        OpKind::Register if ins.op1_register().is_xmm() => {
                            let src = xmm_index(ins.op1_register()).unwrap() as u32;
                            self.a.umov_x(T0, src, 0);
                            self.a.fmov_to_v(true, dst, T0); // zero-extends upper 64 bits!
                        }
                        OpKind::Register => {
                            let r = self.read_op_fast(ins, 1, bytes, T0);
                            self.a.fmov_to_v(is_q, dst, r); // zero-extends upper lanes!
                        }
                        OpKind::Memory => {
                            self.load_xmm_mem(ins, dst, bytes);
                        }
                        _ => unreachable!(),
                    }
                } else {
                    let src = xmm_index(ins.op1_register()).unwrap() as u32;
                    if ins.op0_kind() == OpKind::Register {
                        let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
                        self.a.fmov_from_v(is_q, didx as u32, src);
                    } else {
                        self.store_xmm_mem(ins, src, bytes);
                    }
                }
            }

            // Scalar FP arithmetic (preserves upper lanes of dst!)
            Mnemonic::Addss | Mnemonic::Subss | Mnemonic::Mulss | Mnemonic::Divss | Mnemonic::Sqrtss
            | Mnemonic::Minss | Mnemonic::Maxss
            | Mnemonic::Addsd | Mnemonic::Subsd | Mnemonic::Mulsd | Mnemonic::Divsd | Mnemonic::Sqrtsd
            | Mnemonic::Minsd | Mnemonic::Maxsd => {
                let dbl = matches!(
                    m,
                    Mnemonic::Addsd | Mnemonic::Subsd | Mnemonic::Mulsd | Mnemonic::Divsd
                    | Mnemonic::Sqrtsd | Mnemonic::Minsd | Mnemonic::Maxsd
                );
                let bytes = if dbl { 8 } else { 4 };
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, bytes, VT0);
                match m {
                    Mnemonic::Addss | Mnemonic::Addsd => self.a.fadd_sc(dbl, VT1, dst, rhs),
                    Mnemonic::Subss | Mnemonic::Subsd => self.a.fsub_sc(dbl, VT1, dst, rhs),
                    Mnemonic::Mulss | Mnemonic::Mulsd => self.a.fmul_sc(dbl, VT1, dst, rhs),
                    Mnemonic::Divss | Mnemonic::Divsd => self.a.fdiv_sc(dbl, VT1, dst, rhs),
                    Mnemonic::Sqrtss | Mnemonic::Sqrtsd => self.a.fsqrt_sc(dbl, VT1, rhs),
                    Mnemonic::Minss | Mnemonic::Minsd => {
                        // x86 MINSS/MINSD: if (a < b) a else b (NaN/±0 returns rhs; NEVER clobbers NZCV!)
                        if dbl { self.a.fcmgt_2d(VT1, rhs, dst); } else { self.a.fcmgt_4s(VT1, rhs, dst); }
                        self.a.bsl_v(VT1, dst, rhs);
                    }
                    Mnemonic::Maxss | Mnemonic::Maxsd => {
                        // x86 MAXSS/MAXSD: if (a > b) a else b (NaN/±0 returns rhs; NEVER clobbers NZCV!)
                        if dbl { self.a.fcmgt_2d(VT1, dst, rhs); } else { self.a.fcmgt_4s(VT1, dst, rhs); }
                        self.a.bsl_v(VT1, dst, rhs);
                    }
                    _ => unreachable!(),
                }
                self.a.ins_v_elem(dst, 0, VT1, 0, bytes);
            }

            Mnemonic::Comiss | Mnemonic::Ucomiss | Mnemonic::Comisd | Mnemonic::Ucomisd => {
                let dbl = matches!(m, Mnemonic::Comisd | Mnemonic::Ucomisd);
                let bytes = if dbl { 8 } else { 4 };
                let lhs = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, bytes, VT0);
                self.a.fcmp_sc(dbl, lhs, rhs);
            }

            // Packed 128-bit FP arithmetic
            Mnemonic::Addps | Mnemonic::Subps | Mnemonic::Mulps | Mnemonic::Divps | Mnemonic::Sqrtps
            | Mnemonic::Addpd | Mnemonic::Subpd | Mnemonic::Mulpd | Mnemonic::Divpd | Mnemonic::Sqrtpd => {
                let dbl = matches!(
                    m,
                    Mnemonic::Addpd | Mnemonic::Subpd | Mnemonic::Mulpd | Mnemonic::Divpd | Mnemonic::Sqrtpd
                );
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                match m {
                    Mnemonic::Addps | Mnemonic::Addpd => self.a.fadd_v(dbl, dst, dst, rhs),
                    Mnemonic::Subps | Mnemonic::Subpd => self.a.fsub_v(dbl, dst, dst, rhs),
                    Mnemonic::Mulps | Mnemonic::Mulpd => self.a.fmul_v(dbl, dst, dst, rhs),
                    Mnemonic::Divps | Mnemonic::Divpd => self.a.fdiv_v(dbl, dst, dst, rhs),
                    Mnemonic::Sqrtps | Mnemonic::Sqrtpd => self.a.fsqrt_v(dbl, dst, rhs),
                    _ => unreachable!(),
                }
            }

            Mnemonic::Minps | Mnemonic::Maxps | Mnemonic::Minpd | Mnemonic::Maxpd => {
                // x86 exact NaN semantics: MIN = (a < b) ? a : b; MAX = (a > b) ? a : b
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                match m {
                    Mnemonic::Minps => self.a.fcmgt_4s(VT1, rhs, dst), // rhs > dst == dst < rhs
                    Mnemonic::Maxps => self.a.fcmgt_4s(VT1, dst, rhs),
                    Mnemonic::Minpd => self.a.fcmgt_2d(VT1, rhs, dst),
                    Mnemonic::Maxpd => self.a.fcmgt_2d(VT1, dst, rhs),
                    _ => unreachable!(),
                }
                self.a.bsl_v(VT1, dst, rhs);
                self.a.mov_v(dst, VT1);
            }

            Mnemonic::Cmpps | Mnemonic::Cmppd => {
                let dbl = m == Mnemonic::Cmppd;
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                let pred = ins.immediate8() & 7;
                macro_rules! fcmp_eq { ($d:expr, $a:expr, $b:expr) => { if dbl { self.a.fcmeq_2d($d, $a, $b); } else { self.a.fcmeq_4s($d, $a, $b); } }; }
                macro_rules! fcmp_gt { ($d:expr, $a:expr, $b:expr) => { if dbl { self.a.fcmgt_2d($d, $a, $b); } else { self.a.fcmgt_4s($d, $a, $b); } }; }
                macro_rules! fcmp_ge { ($d:expr, $a:expr, $b:expr) => { if dbl { self.a.fcmge_2d($d, $a, $b); } else { self.a.fcmge_4s($d, $a, $b); } }; }
                match pred {
                    0 => fcmp_eq!(dst, dst, rhs),                 // EQ
                    1 => fcmp_gt!(dst, rhs, dst),                 // LT (rhs > dst)
                    2 => fcmp_ge!(dst, rhs, dst),                 // LE (rhs >= dst)
                    3 => {
                        // UNORD: !(dst==dst && rhs==rhs)
                        fcmp_eq!(VT1, dst, dst);
                        fcmp_eq!(VT2, rhs, rhs);
                        self.a.and_v(VT1, VT1, VT2);
                        self.a.not_v(dst, VT1);
                    }
                    4 => {
                        // NEQ: !(dst == rhs)
                        fcmp_eq!(VT1, dst, rhs);
                        self.a.not_v(dst, VT1);
                    }
                    5 => {
                        // NLT: !(rhs > dst)
                        fcmp_gt!(VT1, rhs, dst);
                        self.a.not_v(dst, VT1);
                    }
                    6 => {
                        // NLE: !(rhs >= dst)
                        fcmp_ge!(VT1, rhs, dst);
                        self.a.not_v(dst, VT1);
                    }
                    7 => {
                        // ORD: (dst==dst) & (rhs==rhs)
                        fcmp_eq!(VT1, dst, dst);
                        fcmp_eq!(VT2, rhs, rhs);
                        self.a.and_v(dst, VT1, VT2);
                    }
                    _ => unreachable!(),
                }
            }

            Mnemonic::Rcpps | Mnemonic::Rsqrtps => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                // Exact 1.0f / x or 1.0f / sqrt(x) (even more accurate than x86 12-bit approx!)
                self.a.mov_imm32(T0, 1.0f32.to_bits());
                self.a.dup_4s_gpr(VT1, T0);
                if m == Mnemonic::Rsqrtps {
                    self.a.fsqrt_v(false, VT2, rhs);
                    self.a.fdiv_v(false, dst, VT1, VT2);
                } else {
                    self.a.fdiv_v(false, dst, VT1, rhs);
                }
            }

            // Packed 128-bit bitwise logic
            Mnemonic::Andps | Mnemonic::Andpd | Mnemonic::Pand => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.and_v(dst, dst, rhs);
            }
            Mnemonic::Andnps | Mnemonic::Andnpd | Mnemonic::Pandn => {
                // x86: dst = (~dst) & rhs == ARM64 BIC(rhs, dst)!
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.bic_v(dst, rhs, dst);
            }
            Mnemonic::Orps | Mnemonic::Orpd | Mnemonic::Por => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.orr_v(dst, dst, rhs);
            }
            Mnemonic::Xorps | Mnemonic::Xorpd | Mnemonic::Pxor => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.eor_v(dst, dst, rhs);
            }

            // Conversions
            Mnemonic::Cvtsi2ss | Mnemonic::Cvtsi2sd => {
                let dbl = m == Mnemonic::Cvtsi2sd;
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let sw = op_byte_size(ins, 1);
                let src = self.read_op_fast(ins, 1, sw, T0);
                self.a.scvtf_sc(sw == 8, dbl, VT0, src);
                self.a.ins_v_elem(dst, 0, VT0, 0, if dbl { 8 } else { 4 });
            }
            Mnemonic::Cvtss2sd => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 4, VT0);
                self.a.fcvt_s_to_d(VT1, src);
                self.a.ins_v_elem(dst, 0, VT1, 0, 8);
            }
            Mnemonic::Cvtsd2ss => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 8, VT0);
                self.a.fcvt_d_to_s(VT1, src);
                self.a.ins_v_elem(dst, 0, VT1, 0, 4);
            }
            Mnemonic::Cvttss2si | Mnemonic::Cvttsd2si | Mnemonic::Cvtss2si | Mnemonic::Cvtsd2si => {
                let dbl = matches!(m, Mnemonic::Cvttsd2si | Mnemonic::Cvtsd2si);
                let trunc = matches!(m, Mnemonic::Cvttss2si | Mnemonic::Cvttsd2si);
                let dw = op_byte_size(ins, 0);
                let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
                let src = self.read_xmm_fast(ins, 1, if dbl { 8 } else { 4 }, VT0);
                if trunc {
                    self.a.fcvtzs_sc(dw == 8, dbl, didx as u32, src);
                } else {
                    self.a.fcvtns_sc(dw == 8, dbl, didx as u32, src);
                }
            }
            Mnemonic::Cvtdq2ps => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.scvtf_4s(dst, src);
            }
            Mnemonic::Cvttps2dq => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.fcvtzs_4s(dst, src);
            }
            Mnemonic::Cvtps2dq => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.fcvtns_4s(dst, src);
            }
            Mnemonic::Cvtps2pd => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 8, VT0);
                self.a.fcvtl_2d_2s(dst, src);
            }
            Mnemonic::Cvtpd2ps => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.fcvtn_2s_2d(dst, src);
            }
            Mnemonic::Movmskps => {
                let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
                let src = xmm_index(ins.op1_register()).unwrap() as u32;
                self.a.ushr_v_imm(64 - 31, VT0, src); // sign bit in each 32-bit lane (0 or 1)
                self.a.mov_imm64(T0, 0x0000_0002_0000_0001);
                self.a.mov_imm64(T1, 0x0000_0008_0000_0004);
                self.a.ins_x_gpr(VT1, 0, T0);
                self.a.ins_x_gpr(VT1, 1, T1);
                self.a.mul_4s(VT0, VT0, VT1);
                self.a.addv_4s(VT0, VT0);
                self.a.umov_w(didx as u32, VT0, 0);
            }
            Mnemonic::Movmskpd => {
                let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
                let src = xmm_index(ins.op1_register()).unwrap() as u32;
                self.a.umov_x(T0, src, 0);
                self.a.umov_x(T1, src, 1);
                self.a.lsr_imm(true, T0, T0, 63);
                self.a.lsr_imm(true, T1, T1, 63);
                self.a.add_reg_lsl(false, didx as u32, T0, T1, 1);
            }
            Mnemonic::Punpcklbw => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.zip1_16b(dst, dst, src);
            }
            Mnemonic::Punpckhbw => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.zip2_16b(dst, dst, src);
            }
            Mnemonic::Punpcklwd => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.zip1_8h(dst, dst, src);
            }
            Mnemonic::Punpckhwd => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.zip2_8h(dst, dst, src);
            }
            Mnemonic::Punpckldq => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.zip1_4s(dst, dst, src);
            }
            Mnemonic::Punpckhdq => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.zip2_4s(dst, dst, src);
            }
            Mnemonic::Punpcklqdq => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.zip1_2d(dst, dst, src);
            }
            Mnemonic::Punpckhqdq => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.zip2_2d(dst, dst, src);
            }
            Mnemonic::Pextrd | Mnemonic::Extractps => {
                let src = xmm_index(ins.op1_register()).unwrap() as u32;
                let idx = (ins.immediate8() & 3) as u32;
                self.a.umov_w(T0, src, idx);
                self.write_op_from(ins, 0, T0, 4);
            }
            Mnemonic::Pextrq => {
                let src = xmm_index(ins.op1_register()).unwrap() as u32;
                let idx = (ins.immediate8() & 1) as u32;
                self.a.umov_x(T0, src, idx);
                self.write_op_from(ins, 0, T0, 8);
            }
            Mnemonic::Pinsrd => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let idx = (ins.immediate8() & 3) as u32;
                let r = self.read_op_fast(ins, 1, 4, T0);
                self.a.ins_w_gpr(dst, idx, r);
            }
            Mnemonic::Pinsrq => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let idx = (ins.immediate8() & 1) as u32;
                let r = self.read_op_fast(ins, 1, 8, T0);
                self.a.ins_x_gpr(dst, idx, r);
            }
            Mnemonic::Psllw | Mnemonic::Psrlw | Mnemonic::Psraw
            | Mnemonic::Pslld | Mnemonic::Psrld | Mnemonic::Psrad
            | Mnemonic::Psllq | Mnemonic::Psrlq => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let cnt = ins.immediate8() as u32;
                if cnt == 0 {
                    // no-op
                } else {
                    match m {
                        Mnemonic::Psllw => {
                            if cnt >= 16 { self.a.movi_zero_v(dst); }
                            else { self.a.shl_v_imm(16 + cnt, dst, dst); }
                        }
                        Mnemonic::Psrlw => {
                            if cnt >= 16 { self.a.movi_zero_v(dst); }
                            else { self.a.ushr_v_imm(32 - cnt, dst, dst); }
                        }
                        Mnemonic::Psraw => {
                            let c = cnt.min(15);
                            self.a.sshr_v_imm(32 - c, dst, dst);
                        }
                        Mnemonic::Pslld => {
                            if cnt >= 32 { self.a.movi_zero_v(dst); }
                            else { self.a.shl_v_imm(32 + cnt, dst, dst); }
                        }
                        Mnemonic::Psrld => {
                            if cnt >= 32 { self.a.movi_zero_v(dst); }
                            else { self.a.ushr_v_imm(64 - cnt, dst, dst); }
                        }
                        Mnemonic::Psrad => {
                            let c = cnt.min(31);
                            self.a.sshr_v_imm(64 - c, dst, dst);
                        }
                        Mnemonic::Psllq => {
                            if cnt >= 64 { self.a.movi_zero_v(dst); }
                            else { self.a.shl_v_imm(64 + cnt, dst, dst); }
                        }
                        Mnemonic::Psrlq => {
                            if cnt >= 64 { self.a.movi_zero_v(dst); }
                            else { self.a.ushr_v_imm(128 - cnt, dst, dst); }
                        }
                        _ => unreachable!(),
                    }
                }
            }

            // Shuffles / Unpacks / Moves
            Mnemonic::Shufps => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                let imm = ins.immediate8() as u32;
                let s0 = imm & 3;
                let s1 = (imm >> 2) & 3;
                let s2 = (imm >> 4) & 3;
                let s3 = (imm >> 6) & 3;
                if dst == src && s0 == s1 && s1 == s2 && s2 == s3 {
                    self.a.dup_4s_elem(dst, dst, s0);
                } else {
                    self.a.ins_v_elem(VT1, 0, dst, s0, 4);
                    self.a.ins_v_elem(VT1, 1, dst, s1, 4);
                    self.a.ins_v_elem(VT1, 2, src, s2, 4);
                    self.a.ins_v_elem(VT1, 3, src, s3, 4);
                    self.a.mov_v(dst, VT1);
                }
            }
            Mnemonic::Pshufd => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                let imm = ins.immediate8() as u32;
                let s0 = imm & 3;
                let s1 = (imm >> 2) & 3;
                let s2 = (imm >> 4) & 3;
                let s3 = (imm >> 6) & 3;
                if s0 == s1 && s1 == s2 && s2 == s3 {
                    self.a.dup_4s_elem(dst, src, s0);
                } else {
                    self.a.ins_v_elem(VT1, 0, src, s0, 4);
                    self.a.ins_v_elem(VT1, 1, src, s1, 4);
                    self.a.ins_v_elem(VT1, 2, src, s2, 4);
                    self.a.ins_v_elem(VT1, 3, src, s3, 4);
                    self.a.mov_v(dst, VT1);
                }
            }
            Mnemonic::Unpcklps => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.zip1_4s(dst, dst, src);
            }
            Mnemonic::Unpckhps => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.zip2_4s(dst, dst, src);
            }
            Mnemonic::Unpcklpd => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.zip1_2d(dst, dst, src);
            }
            Mnemonic::Unpckhpd => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.zip2_2d(dst, dst, src);
            }
            Mnemonic::Movhlps => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = xmm_index(ins.op1_register()).unwrap() as u32;
                self.a.ins_v_elem(dst, 0, src, 1, 8);
            }
            Mnemonic::Movlhps => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = xmm_index(ins.op1_register()).unwrap() as u32;
                self.a.ins_v_elem(dst, 1, src, 0, 8);
            }
            Mnemonic::Movlps | Mnemonic::Movlpd => {
                if ins.op0_kind() == OpKind::Register {
                    let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                    self.load_xmm_mem(ins, VT0, 8);
                    self.a.ins_v_elem(dst, 0, VT0, 0, 8);
                } else {
                    let src = xmm_index(ins.op1_register()).unwrap() as u32;
                    self.store_xmm_mem(ins, src, 8);
                }
            }
            Mnemonic::Movhps | Mnemonic::Movhpd => {
                if ins.op0_kind() == OpKind::Register {
                    let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                    self.load_xmm_mem(ins, VT0, 8);
                    self.a.ins_v_elem(dst, 1, VT0, 0, 8);
                } else {
                    let src = xmm_index(ins.op1_register()).unwrap() as u32;
                    self.a.ins_v_elem(VT0, 0, src, 1, 8);
                    self.store_xmm_mem(ins, VT0, 8);
                }
            }
            Mnemonic::Movsldup => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.trn1_4s(dst, src, src);
            }
            Mnemonic::Movshdup => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.trn2_4s(dst, src, src);
            }
            Mnemonic::Movddup => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 8, VT0);
                self.a.dup_2d_elem(dst, src, 0);
            }

            // Packed Integer Ops
            Mnemonic::Paddb | Mnemonic::Paddw | Mnemonic::Paddd | Mnemonic::Paddq => {
                let sz = match m { Mnemonic::Paddb => 0, Mnemonic::Paddw => 1, Mnemonic::Paddd => 2, _ => 3 };
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.add_v(sz, dst, dst, rhs);
            }
            Mnemonic::Psubb | Mnemonic::Psubw | Mnemonic::Psubd | Mnemonic::Psubq => {
                let sz = match m { Mnemonic::Psubb => 0, Mnemonic::Psubw => 1, Mnemonic::Psubd => 2, _ => 3 };
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.sub_v(sz, dst, dst, rhs);
            }
            Mnemonic::Pcmpeqb | Mnemonic::Pcmpeqw | Mnemonic::Pcmpeqd | Mnemonic::Pcmpeqq => {
                let sz = match m { Mnemonic::Pcmpeqb => 0, Mnemonic::Pcmpeqw => 1, Mnemonic::Pcmpeqd => 2, _ => 3 };
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.cmeq_v(sz, dst, dst, rhs);
            }
            Mnemonic::Pcmpgtb | Mnemonic::Pcmpgtw | Mnemonic::Pcmpgtd | Mnemonic::Pcmpgtq => {
                let sz = match m { Mnemonic::Pcmpgtb => 0, Mnemonic::Pcmpgtw => 1, Mnemonic::Pcmpgtd => 2, _ => 3 };
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.cmgt_v(sz, dst, dst, rhs);
            }
            Mnemonic::Pmulld => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.mul_4s(dst, dst, rhs);
            }
            Mnemonic::Pminsd => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.smin_4s(dst, dst, rhs);
            }
            Mnemonic::Pmaxsd => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.smax_4s(dst, dst, rhs);
            }
            Mnemonic::Pminud => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.umin_4s(dst, dst, rhs);
            }
            Mnemonic::Pmaxud => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.umax_4s(dst, dst, rhs);
            }
            Mnemonic::Pabsd => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.abs_4s(dst, rhs);
            }
            Mnemonic::Pshufb => {
                // x86 PSHUFB: if ctrl[i] & 0x80 != 0 => 0, else src[ctrl[i] & 0x0F].
                // ARM64 TBL1: if idx >= 16 => 0, else src[idx].
                // Map ctrl -> (ctrl & 0x8F) so high-bit bytes remain >= 0x80 (>= 16 -> 0!) and low bytes become 0..15!
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.mov_imm32(T0, 0x8F8F_8F8F);
                self.a.dup_4s_gpr(VT1, T0);
                self.a.and_v(VT1, rhs, VT1);
                self.a.tbl1_16b(dst, dst, VT1);
            }
            Mnemonic::Psrldq => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let cnt = ins.immediate8() as u32;
                if cnt == 0 {
                } else if cnt >= 16 {
                    self.a.movi_zero_v(dst);
                } else {
                    self.a.movi_zero_v(VT0);
                    self.a.ext_16b(dst, dst, VT0, cnt);
                }
            }
            Mnemonic::Pslldq => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let cnt = ins.immediate8() as u32;
                if cnt == 0 {
                } else if cnt >= 16 {
                    self.a.movi_zero_v(dst);
                } else {
                    self.a.movi_zero_v(VT0);
                    self.a.ext_16b(dst, VT0, dst, 16 - cnt);
                }
            }
            Mnemonic::Blendvps | Mnemonic::Blendvpd => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                // Implicit mask in XMM0 (v0)! Sign-extend MSB of each lane via SSHR #31 (4S) or #63 (2D)!
                if m == Mnemonic::Blendvps {
                    // immh=0100 (32-bit), shift=31 -> immb = 64-31 = 33 -> immh:immb = 0b0100_001 = 0x21!
                    // Wait: for SSHR 4S shift `s` in 1..=32: `immh:immb = 64 - s`. For s=31 -> `64 - 31 = 33 = 0x21`.
                    self.a.sshr_v_imm(64 - 31, VT1, 0);
                } else {
                    // For SSHR 2D shift `s` in 1..=64: `immh:immb = 128 - s`. For s=63 -> `128 - 63 = 65 = 0x41`.
                    self.a.sshr_v_imm(128 - 63, VT1, 0);
                }
                self.a.bsl_v(VT1, rhs, dst); // if mask==1 -> rhs, else dst!
                self.a.mov_v(dst, VT1);
            }
            Mnemonic::Roundps => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                match ins.immediate8() & 3 {
                    0 => self.a.frintn_4s(dst, src),
                    1 => self.a.frintm_4s(dst, src),
                    2 => self.a.frintp_4s(dst, src),
                    _ => self.a.frintz_4s(dst, src),
                }
            }
            Mnemonic::Roundss | Mnemonic::Roundsd => {
                let dbl = m == Mnemonic::Roundsd;
                let bytes = if dbl { 8 } else { 4 };
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, bytes, VT0);
                match ins.immediate8() & 3 {
                    0 => self.a.frintn_sc(dbl, VT1, src),
                    1 => self.a.frintm_sc(dbl, VT1, src),
                    2 => self.a.frintp_sc(dbl, VT1, src),
                    _ => self.a.frintz_sc(dbl, VT1, src),
                }
                self.a.ins_v_elem(dst, 0, VT1, 0, bytes);
            }
            Mnemonic::Ptest => {
                // ZF = ((dst & rhs) == 0), CF = (((~dst) & rhs) == 0), N=V=0 (AddNormal!)
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.and_v(VT1, dst, rhs);
                self.a.umaxv_4s(VT1, VT1);
                self.a.umov_w(T0, VT1, 0);
                self.a.bic_v(VT2, rhs, dst);
                self.a.umaxv_4s(VT2, VT2);
                self.a.umov_w(T1, VT2, 0);
                self.a.cmp_imm(false, T0, 0);
                self.a.cset(false, T0, Cond::Eq);
                self.a.cmp_imm(false, T1, 0);
                self.a.cset(false, T1, Cond::Eq);
                self.a.lsl_imm(false, T0, T0, 30);
                self.a.add_reg_lsl(false, T0, T0, T1, 29);
                self.a.msr_nzcv(T0);
            }
            Mnemonic::Insertps => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let imm = ins.immediate8() as u32;
                let count_d = (imm >> 4) & 3;
                let zmask = imm & 0xF;
                if ins.op1_kind() == OpKind::Register {
                    let src = xmm_index(ins.op1_register()).unwrap() as u32;
                    let count_s = (imm >> 6) & 3;
                    self.a.ins_v_elem(dst, count_d, src, count_s, 4);
                } else {
                    self.load_xmm_mem(ins, VT0, 4);
                    self.a.ins_v_elem(dst, count_d, VT0, 0, 4);
                }
                if zmask == 0xF {
                    self.a.movi_zero_v(dst);
                } else if zmask != 0 {
                    for lane in 0..4u32 {
                        if (zmask & (1 << lane)) != 0 {
                            self.a.ins_w_gpr(dst, lane, XZR);
                        }
                    }
                }
            }
            Mnemonic::Pinsrw => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let idx = (ins.immediate8() & 7) as u32;
                let sw = if ins.op1_kind() == OpKind::Memory { 2 } else { 4 };
                let r = self.read_op_fast(ins, 1, sw, T0);
                self.a.ins_h_gpr(dst, idx, r);
            }
            Mnemonic::Pextrw => {
                let src = xmm_index(ins.op1_register()).unwrap() as u32;
                let idx = (ins.immediate8() & 7) as u32;
                self.a.umov_h(T0, src, idx);
                let dw = if ins.op0_kind() == OpKind::Memory { 2 } else { op_byte_size(ins, 0) };
                self.write_op_from(ins, 0, T0, dw);
            }
            Mnemonic::Cmpss | Mnemonic::Cmpsd => {
                let dbl = m == Mnemonic::Cmpsd;
                let bytes = if dbl { 8 } else { 4 };
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, bytes, VT0);
                let pred = ins.immediate8() & 7;
                macro_rules! fcmp_eq { ($d:expr, $a:expr, $b:expr) => { if dbl { self.a.fcmeq_2d($d, $a, $b); } else { self.a.fcmeq_4s($d, $a, $b); } }; }
                macro_rules! fcmp_gt { ($d:expr, $a:expr, $b:expr) => { if dbl { self.a.fcmgt_2d($d, $a, $b); } else { self.a.fcmgt_4s($d, $a, $b); } }; }
                macro_rules! fcmp_ge { ($d:expr, $a:expr, $b:expr) => { if dbl { self.a.fcmge_2d($d, $a, $b); } else { self.a.fcmge_4s($d, $a, $b); } }; }
                match pred {
                    0 => fcmp_eq!(VT1, dst, rhs),
                    1 => fcmp_gt!(VT1, rhs, dst),
                    2 => fcmp_ge!(VT1, rhs, dst),
                    3 => {
                        fcmp_eq!(VT1, dst, dst);
                        fcmp_eq!(VT2, rhs, rhs);
                        self.a.and_v(VT1, VT1, VT2);
                        self.a.not_v(VT1, VT1);
                    }
                    4 => {
                        fcmp_eq!(VT1, dst, rhs);
                        self.a.not_v(VT1, VT1);
                    }
                    5 => {
                        fcmp_gt!(VT1, rhs, dst);
                        self.a.not_v(VT1, VT1);
                    }
                    6 => {
                        fcmp_ge!(VT1, rhs, dst);
                        self.a.not_v(VT1, VT1);
                    }
                    7 => {
                        fcmp_eq!(VT1, dst, dst);
                        fcmp_eq!(VT2, rhs, rhs);
                        self.a.and_v(VT1, VT1, VT2);
                    }
                    _ => unreachable!(),
                }
                self.a.ins_v_elem(dst, 0, VT1, 0, bytes);
            }
            Mnemonic::Blendps | Mnemonic::Blendpd | Mnemonic::Pblendw => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                if dst != rhs {
                    let imm = ins.immediate8() as u32;
                    let (lanes, lb) = match m {
                        Mnemonic::Blendps => (4u32, 4u32),
                        Mnemonic::Blendpd => (2u32, 8u32),
                        _ => (8u32, 2u32),
                    };
                    for lane in 0..lanes {
                        if (imm & (1 << lane)) != 0 {
                            self.a.ins_v_elem(dst, lane, rhs, lane, lb);
                        }
                    }
                }
            }
            Mnemonic::Pmovzxbw | Mnemonic::Pmovsxbw => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 8, VT0);
                if m == Mnemonic::Pmovzxbw { self.a.uxtl_8h(dst, src); }
                else { self.a.sxtl_8h(dst, src); }
            }
            Mnemonic::Pmovzxbd | Mnemonic::Pmovsxbd => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 4, VT0);
                if m == Mnemonic::Pmovzxbd {
                    self.a.uxtl_8h(VT1, src);
                    self.a.uxtl_4s(dst, VT1);
                } else {
                    self.a.sxtl_8h(VT1, src);
                    self.a.sxtl_4s(dst, VT1);
                }
            }
            Mnemonic::Pmovzxbq | Mnemonic::Pmovsxbq => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = if ins.op1_kind() == OpKind::Register {
                    xmm_index(ins.op1_register()).unwrap() as u32
                } else {
                    self.load_mem(ins, T0, 2);
                    self.a.fmov_to_v(false, VT0, T0);
                    VT0
                };
                if m == Mnemonic::Pmovzxbq {
                    self.a.uxtl_8h(VT1, src);
                    self.a.uxtl_4s(VT1, VT1);
                    self.a.uxtl_2d(dst, VT1);
                } else {
                    self.a.sxtl_8h(VT1, src);
                    self.a.sxtl_4s(VT1, VT1);
                    self.a.sxtl_2d(dst, VT1);
                }
            }
            Mnemonic::Pmovzxwd | Mnemonic::Pmovsxwd => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 8, VT0);
                if m == Mnemonic::Pmovzxwd { self.a.uxtl_4s(dst, src); }
                else { self.a.sxtl_4s(dst, src); }
            }
            Mnemonic::Pmovzxwq | Mnemonic::Pmovsxwq => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 4, VT0);
                if m == Mnemonic::Pmovzxwq {
                    self.a.uxtl_4s(VT1, src);
                    self.a.uxtl_2d(dst, VT1);
                } else {
                    self.a.sxtl_4s(VT1, src);
                    self.a.sxtl_2d(dst, VT1);
                }
            }
            Mnemonic::Pmovzxdq | Mnemonic::Pmovsxdq => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 8, VT0);
                if m == Mnemonic::Pmovzxdq { self.a.uxtl_2d(dst, src); }
                else { self.a.sxtl_2d(dst, src); }
            }
            Mnemonic::Pmuludq => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.ins_v_elem(VT1, 0, dst, 0, 4);
                self.a.ins_v_elem(VT1, 1, dst, 2, 4);
                self.a.ins_v_elem(VT2, 0, rhs, 0, 4);
                self.a.ins_v_elem(VT2, 1, rhs, 2, 4);
                self.a.umull_2d(dst, VT1, VT2);
            }
            Mnemonic::Haddps => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.faddp_4s(dst, dst, rhs);
            }
            Mnemonic::Haddpd => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.faddp_2d(dst, dst, rhs);
            }
            Mnemonic::Hsubps => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.uzp1_4s(VT1, dst, rhs);
                self.a.uzp2_4s(VT2, dst, rhs);
                self.a.fsub_v(false, dst, VT1, VT2);
            }
            Mnemonic::Packusdw => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.sqxtun_4h(VT1, dst);
                self.a.sqxtun2_8h(VT1, rhs);
                self.a.mov_v(dst, VT1);
            }
            Mnemonic::Packssdw => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let rhs = self.read_xmm_fast(ins, 1, 16, VT0);
                self.a.sqxtn_4h(VT1, dst);
                self.a.sqxtn2_8h(VT1, rhs);
                self.a.mov_v(dst, VT1);
            }
            Mnemonic::Pshuflw => {
                let dst = xmm_index(ins.op0_register()).unwrap() as u32;
                let src = self.read_xmm_fast(ins, 1, 16, VT0);
                let imm = ins.immediate8() as u32;
                self.a.ins_v_elem(VT1, 0, src, imm & 3, 2);
                self.a.ins_v_elem(VT1, 1, src, (imm >> 2) & 3, 2);
                self.a.ins_v_elem(VT1, 2, src, (imm >> 4) & 3, 2);
                self.a.ins_v_elem(VT1, 3, src, (imm >> 6) & 3, 2);
                self.a.ins_v_elem(VT1, 1, src, 1, 8);
                self.a.mov_v(dst, VT1);
            }
            Mnemonic::Pextrb => {
                let src = xmm_index(ins.op1_register()).unwrap() as u32;
                let idx = (ins.immediate8() & 15) as u32;
                self.a.umov_b(T0, src, idx);
                let dw = if ins.op0_kind() == OpKind::Memory { 1 } else { op_byte_size(ins, 0) };
                self.write_op_from(ins, 0, T0, dw);
            }
            _ => unreachable!("unhandled SSE mnemonic {:?}", m),
        }
    }

    // ------------------------------------------------------------------
    // Main Instruction Lowering
    // ------------------------------------------------------------------

    fn lower_insn(&mut self, ins: &Instruction, cur_mode: FlagMode) -> bool {
        let live = self.live_flags.get(&ins.ip()).copied().unwrap_or(0);
        self.lower_insn_with_live(ins, cur_mode, live)
    }

    fn lower_insn_with_live(&mut self, ins: &Instruction, cur_mode: FlagMode, live: u32) -> bool {
        let m = ins.mnemonic();

        // String / REP instructions -> shared `rt.rep_tramp`!
        let is_str_movsd = m == Mnemonic::Movsd
            && ins.op0_kind() == OpKind::Memory
            && ins.op1_kind() == OpKind::Memory;
        if ins.has_rep_prefix()
            || ins.has_repe_prefix()
            || ins.has_repne_prefix()
            || is_str_movsd
            || matches!(
                m,
                Mnemonic::Movsb | Mnemonic::Movsw | Mnemonic::Movsq
                | Mnemonic::Stosb | Mnemonic::Stosw | Mnemonic::Stosd | Mnemonic::Stosq
            )
        {
            let (op, sz) = match m {
                Mnemonic::Movsb => (0u32, 1u32),
                Mnemonic::Movsw => (0, 2),
                Mnemonic::Movsd => (0, 4),
                Mnemonic::Movsq => (0, 8),
                Mnemonic::Stosb => (1, 1),
                Mnemonic::Stosw => (1, 2),
                Mnemonic::Stosd => (1, 4),
                Mnemonic::Stosq => (1, 8),
                _ => unreachable!(),
            };
            let rep = if ins.has_rep_prefix() || ins.has_repe_prefix() {
                1u32
            } else if ins.has_repne_prefix() {
                2u32
            } else {
                0u32
            };
            let op_flags = op | (rep << 4) | 0x100; // identity_mem = 1
            self.a.movz(false, T0, op_flags as u16, 0);
            self.a.movz(false, T1, sz as u16, 0);
            self.a.ldr_uimm(T5, RT_REG, OFF_REP_TRAMP, 8);
            self.a.blr(T5);
            return false;
        }

        // LOCK atomics
        if ins.has_lock_prefix() {
            match m {
                Mnemonic::Cmpxchg => {
                    let w = op_byte_size(ins, 0);
                    let sf = w == 8;
                    self.compute_ea(ins, T0); // addr
                    self.read_op_to(ins, 1, w, T2); // desired
                    // Expected in RAX (masked to width)
                    if w == 8 { self.a.mov_reg(true, T1, RAX_REG); }
                    else if w == 4 { self.a.mov_reg(false, T1, RAX_REG); }
                    else { self.a.ubfx(false, T1, RAX_REG, 0, w * 8); }
                    self.a.casal(T1, T2, T0, w);
                    // Now T1 = old value from memory. Compare RAX vs old -> sets SubInverted flags!
                    if w >= 4 {
                        self.a.subs_reg(sf, XZR, RAX_REG, T1);
                    } else {
                        let sh = 32 - w * 8;
                        self.a.lsl_imm(false, T2, RAX_REG, sh);
                        self.a.lsl_imm(false, T3, T1, sh);
                        self.a.subs_reg(false, XZR, T2, T3);
                    }
                    let ok_lbl = self.a.new_label();
                    self.a.b_cond(Cond::Eq, ok_lbl);
                    match w {
                        8 => self.a.mov_reg(true, RAX_REG, T1),
                        4 => self.a.mov_reg(false, RAX_REG, T1),
                        2 => self.a.bfi(true, RAX_REG, T1, 0, 16),
                        1 => self.a.bfi(true, RAX_REG, T1, 0, 8),
                        _ => unreachable!(),
                    }
                    self.a.bind(ok_lbl);
                    return false;
                }
                Mnemonic::Cmpxchg16b => {
                    self.compute_ea(ins, T0);
                    self.a.ldr_uimm(T5, RT_REG, OFF_CMPXCHG16B_TRAMP, 8);
                    self.a.blr(T5);
                    return false;
                }
                Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc => {
                    let w = op_byte_size(ins, 0);
                    let sf = w == 8;
                    let mask_log2 = (w * 8).trailing_zeros();
                    self.compute_ea(ins, T0);
                    self.read_op_to(ins, 1, w, T1);
                    if ins.op1_kind() == OpKind::Register {
                        if w == 4 { self.a.sbfx(true, T1, T1, 0, 32); }
                        else if w == 2 { self.a.sbfx(true, T1, T1, 0, 16); }
                        self.a.asr_imm(true, T2, T1, mask_log2);
                        self.a.add_reg_lsl(true, T0, T0, T2, w.trailing_zeros());
                    }
                    self.a.ubfx(sf, T1, T1, 0, mask_log2);
                    self.a.movz(sf, T2, 1, 0);
                    self.a.lslv(sf, T2, T2, T1); // T2 = 1 << bit_in_word
                    let opc = match m {
                        Mnemonic::Bts => 3u32, // LDSETAL
                        Mnemonic::Btr => 1u32, // LDCLRAL
                        _ => 2u32,             // LDEORAL
                    };
                    self.a.lse_rmw_al(opc, T2, T3, T0, w); // T3 = old value
                    if live != 0 {
                        self.a.lsrv(sf, T3, T3, T1);
                        self.a.ubfx(false, T3, T3, 0, 1);
                        self.a.lsl_imm(false, T3, T3, 29);
                        self.a.msr_nzcv(T3);
                    }
                    return false;
                }
                _ => {
                    self.emit_lock_rmw(ins, m, live);
                    return false;
                }
            }
        }

        match m {
            Mnemonic::Nop
            | Mnemonic::Fnop
            | Mnemonic::Endbr64
            | Mnemonic::Prefetcht0
            | Mnemonic::Prefetcht1
            | Mnemonic::Prefetcht2
            | Mnemonic::Prefetchnta
            | Mnemonic::Prefetchw
            | Mnemonic::Cld
            | Mnemonic::Int3 => {}

            Mnemonic::Pause => {
                self.a.yield_hint();
            }

            Mnemonic::Lfence | Mnemonic::Sfence | Mnemonic::Mfence => {
                self.a.dmb_ish();
            }

            Mnemonic::Ud2 => {
                self.a.mov_imm64(RA_REG, ins.ip());
                self.a.movz(false, RC_REG, SE_TRAP as u16, 0);
                if self.has_calls {
                    self.a.ldp64_post(FP, LR, SP, 16);
                }
                self.a.ret();
                return true;
            }

            Mnemonic::Rdtsc => {
                // MRS x0, CNTVCT_EL0 -> EDX:EAX
                self.a.emit(0xD53B_E040 | RAX_REG);
                self.a.lsr_imm(true, RDX_REG, RAX_REG, 32);
                self.a.mov_reg(false, RAX_REG, RAX_REG);
            }

            Mnemonic::Mov => {
                let w = op_byte_size(ins, 0);
                // Direct 32/64-bit reg <- reg or reg <- mem or mem <- reg fast paths!
                if ins.op0_kind() == OpKind::Register && w >= 4 {
                    let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
                    let dst = didx as u32;
                    match ins.op1_kind() {
                        OpKind::Register => {
                            let (sidx, _, _) = gpr_info(ins.op1_register()).unwrap();
                            self.a.mov_reg(w == 8, dst, sidx as u32);
                        }
                        OpKind::Memory => self.load_mem(ins, dst, w),
                        _ => self.read_op_to(ins, 1, w, dst),
                    }
                } else if ins.op0_kind() == OpKind::Memory && ins.op1_kind() == OpKind::Register {
                    let (sidx, _, hi) = gpr_info(ins.op1_register()).unwrap();
                    if hi {
                        self.a.ubfx(false, T0, sidx as u32, 8, 8);
                        self.store_mem(ins, T0, 1);
                    } else {
                        self.store_mem(ins, sidx as u32, w);
                    }
                } else {
                    self.read_op_to(ins, 1, w, T0);
                    self.write_op_from(ins, 0, T0, w);
                }
            }

            Mnemonic::Movzx => {
                let sw = op_byte_size(ins, 1);
                let dw = op_byte_size(ins, 0);
                if dw >= 4 && ins.op0_kind() == OpKind::Register {
                    let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
                    self.read_op_to(ins, 1, sw, didx as u32);
                } else {
                    self.read_op_to(ins, 1, sw, T0);
                    self.write_op_from(ins, 0, T0, dw);
                }
            }

            Mnemonic::Movsx | Mnemonic::Movsxd => {
                let sw = op_byte_size(ins, 1);
                let dw = op_byte_size(ins, 0);
                if ins.op1_kind() == OpKind::Memory && dw >= 4 && ins.op0_kind() == OpKind::Register {
                    let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
                    self.load_mem_sx(ins, didx as u32, sw);
                    if dw == 4 {
                        self.a.mov_reg(false, didx as u32, didx as u32);
                    }
                } else {
                    self.read_op_to(ins, 1, sw, T0);
                    self.a.sbfx(true, T0, T0, 0, sw * 8);
                    self.write_op_from(ins, 0, T0, dw);
                }
            }

            Mnemonic::Lea => {
                let dw = op_byte_size(ins, 0);
                if dw == 8 && ins.op0_kind() == OpKind::Register {
                    let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
                    // Careful: compute_ea into didx directly if didx isn't memory_index!
                    let uses_didx_as_index = ins.memory_index() != Register::None
                        && gpr_info(ins.memory_index()).map(|(i, _, _)| i as u32) == Some(didx as u32);
                    if !uses_didx_as_index {
                        self.compute_ea(ins, didx as u32);
                    } else {
                        self.compute_ea(ins, T0);
                        self.a.mov_reg(true, didx as u32, T0);
                    }
                } else {
                    self.compute_ea(ins, T0);
                    self.write_op_from(ins, 0, T0, dw);
                }
            }

            Mnemonic::Xchg => {
                if ins.op0_kind() == OpKind::Memory || ins.op1_kind() == OpKind::Memory {
                    self.emit_lock_rmw(ins, m, 0);
                } else {
                    let w = op_byte_size(ins, 0);
                    self.read_op_to(ins, 0, w, T0);
                    self.read_op_to(ins, 1, w, T1);
                    self.write_op_from(ins, 0, T1, w);
                    self.write_op_from(ins, 1, T0, w);
                }
            }

            Mnemonic::Bswap => {
                let w = op_byte_size(ins, 0);
                let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
                self.a.rev(w == 8, didx as u32, didx as u32);
            }

            Mnemonic::Cbw => {
                self.a.sbfx(false, T0, RAX_REG, 0, 8);
                self.a.bfi(true, RAX_REG, T0, 0, 16);
            }
            Mnemonic::Cwde => self.a.sbfx(false, RAX_REG, RAX_REG, 0, 16),
            Mnemonic::Cdqe => self.a.sbfx(true, RAX_REG, RAX_REG, 0, 32),
            Mnemonic::Cdq => self.a.asr_imm(false, RDX_REG, RAX_REG, 31),
            Mnemonic::Cqo => self.a.asr_imm(true, RDX_REG, RAX_REG, 63),

            Mnemonic::Push => {
                // Fast 1-insn `STR Xt, [x4, #-8]!` for register PUSH!
                if ins.op0_kind() == OpKind::Register {
                    let (sidx, _, _) = gpr_info(ins.op0_register()).unwrap();
                    if sidx as u32 == RSP_REG {
                        self.a.mov_reg(true, T0, RSP_REG);
                        self.a.str64_pre(T0, RSP_REG, -8);
                    } else {
                        self.a.str64_pre(sidx as u32, RSP_REG, -8);
                    }
                } else {
                    self.read_op_to(ins, 0, 8, T0);
                    self.a.str64_pre(T0, RSP_REG, -8);
                }
            }

            Mnemonic::Pop => {
                if ins.op0_kind() == OpKind::Register {
                    let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
                    if didx as u32 == RSP_REG {
                        self.a.ldr_uimm(RSP_REG, RSP_REG, 0, 8);
                    } else {
                        self.a.ldr64_post(didx as u32, RSP_REG, 8);
                    }
                } else {
                    self.a.ldr64_post(T0, RSP_REG, 8);
                    self.store_mem(ins, T0, 8);
                }
            }

            Mnemonic::Leave => {
                self.a.mov_reg(true, RSP_REG, RBP_REG);
                self.a.ldr64_post(RBP_REG, RSP_REG, 8);
            }

            Mnemonic::Add => self.emit_add_sub_cmp(ins, false, true, live),
            Mnemonic::Sub => self.emit_add_sub_cmp(ins, true, true, live),
            Mnemonic::Cmp => self.emit_add_sub_cmp(ins, true, false, live),
            Mnemonic::Adc => self.emit_adc_sbb(ins, false, cur_mode, live),
            Mnemonic::Sbb => self.emit_adc_sbb(ins, true, cur_mode, live),
            Mnemonic::Inc => self.emit_inc_dec(ins, false, cur_mode, live),
            Mnemonic::Dec => self.emit_inc_dec(ins, true, cur_mode, live),

            Mnemonic::Neg => {
                let w = op_byte_size(ins, 0);
                let set_flags = live != 0;
                self.read_op_to(ins, 0, w, T0);
                if w >= 4 {
                    if set_flags { self.a.negs(w == 8, T1, T0); }
                    else { self.a.neg(w == 8, T1, T0); }
                } else if set_flags {
                    let sh = 32 - w * 8;
                    self.a.lsl_imm(false, T1, T0, sh);
                    self.a.negs(false, T1, T1);
                    self.a.lsr_imm(false, T1, T1, sh);
                } else {
                    self.a.neg(false, T1, T0);
                }
                self.write_op_from(ins, 0, T1, w);
            }

            Mnemonic::Not => {
                let w = op_byte_size(ins, 0);
                self.read_op_to(ins, 0, w, T0);
                self.a.mvn_reg(w == 8, T1, T0);
                self.write_op_from(ins, 0, T1, w);
            }

            Mnemonic::And | Mnemonic::Or | Mnemonic::Xor | Mnemonic::Test => {
                self.emit_logic(ins, m, live);
            }

            Mnemonic::Shl | Mnemonic::Sal | Mnemonic::Shr | Mnemonic::Sar | Mnemonic::Rol | Mnemonic::Ror => {
                self.emit_shift_rotate(ins, m, live);
            }

            Mnemonic::Shld | Mnemonic::Shrd => {
                // Double-precision shift (live == 0 guaranteed by step_flag_mode!):
                // Immediate 32/64-bit compiles to a SINGLE ARM64 `EXTR` instruction!
                let w = op_byte_size(ins, 0);
                let sf = w == 8;
                let bits = w * 8;
                let is_left = m == Mnemonic::Shld;
                let mask = if w == 8 { 63u32 } else { 31u32 };

                if ins.op2_kind() == OpKind::Immediate8 {
                    let cnt = (ins.immediate8() as u32) & mask;
                    if cnt == 0 {
                        if w == 4 && ins.op0_kind() == OpKind::Register {
                            let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
                            self.a.mov_reg(false, didx as u32, didx as u32);
                        }
                    } else if w >= 4 {
                        self.read_op_to(ins, 0, w, T0);
                        self.read_op_to(ins, 1, w, T1);
                        if is_left {
                            self.a.extr(sf, T2, T0, T1, bits - cnt);
                        } else {
                            self.a.extr(sf, T2, T1, T0, cnt);
                        }
                        self.write_op_from(ins, 0, T2, w);
                    } else {
                        // 16-bit SHLD/SHRD with immediate
                        let c = cnt % 16;
                        if c != 0 {
                            self.read_op_to(ins, 0, 2, T0);
                            self.read_op_to(ins, 1, 2, T1);
                            if is_left {
                                self.a.lsl_imm(false, T2, T0, c);
                                self.a.lsr_imm(false, T3, T1, 16 - c);
                            } else {
                                self.a.lsr_imm(false, T2, T0, c);
                                self.a.lsl_imm(false, T3, T1, 16 - c);
                            }
                            self.a.orr_reg(false, T2, T2, T3);
                            self.write_op_from(ins, 0, T2, 2);
                        }
                    }
                } else {
                    // Variable count in CL
                    self.read_op_to(ins, 0, w, T0);
                    self.read_op_to(ins, 1, w, T1);
                    if w == 8 {
                        self.a.ubfx(true, T2, RCX_REG, 0, 6);
                    } else {
                        self.a.ubfx(false, T2, RCX_REG, 0, 5);
                    }
                    let done = self.a.new_label();
                    if w == 4 {
                        self.a.mov_reg(false, T0, T0);
                    }
                    self.a.cbz(sf, T2, done);
                    if w >= 4 {
                        self.a.movz(sf, T3, bits as u16, 0);
                        self.a.sub_reg(sf, T3, T3, T2); // bits - cnt
                        if is_left {
                            self.a.lslv(sf, T4, T0, T2);
                            self.a.lsrv(sf, T5, T1, T3);
                        } else {
                            self.a.lsrv(sf, T4, T0, T2);
                            self.a.lslv(sf, T5, T1, T3);
                        }
                        self.a.orr_reg(sf, T0, T4, T5);
                    } else {
                        // 16-bit variable count (cnt &= 15)
                        self.a.ubfx(false, T2, T2, 0, 4);
                        self.a.cbz(false, T2, done);
                        self.a.movz(false, T3, 16, 0);
                        self.a.sub_reg(false, T3, T3, T2);
                        if is_left {
                            self.a.lslv(false, T4, T0, T2);
                            self.a.lsrv(false, T5, T1, T3);
                        } else {
                            self.a.lsrv(false, T4, T0, T2);
                            self.a.lslv(false, T5, T1, T3);
                        }
                        self.a.orr_reg(false, T0, T4, T5);
                    }
                    self.a.bind(done);
                    self.write_op_from(ins, 0, T0, w);
                }
            }

            Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc => {
                let w = op_byte_size(ins, 0);
                let sf = w == 8;
                let bits = w * 8;
                let mask_log2 = bits.trailing_zeros();
                self.read_op_to(ins, 1, w, T1);
                if ins.op0_kind() == OpKind::Memory && ins.op1_kind() == OpKind::Register {
                    // Memory bit-test with register index can offset byte address by signed (bit >> log2(bits)) * w!
                    self.compute_ea(ins, T0);
                    if w == 4 { self.a.sbfx(true, T1, T1, 0, 32); }
                    else if w == 2 { self.a.sbfx(true, T1, T1, 0, 16); }
                    self.a.asr_imm(true, T2, T1, mask_log2);
                    self.a.add_reg_lsl(true, T0, T0, T2, w.trailing_zeros());
                    self.a.ubfx(sf, T1, T1, 0, mask_log2);
                    self.a.ldr_uimm(T2, T0, 0, w);
                    self.a.lsrv(sf, T3, T2, T1);
                    self.a.ubfx(false, T3, T3, 0, 1);
                    if m != Mnemonic::Bt {
                        self.a.movz(sf, T4, 1, 0);
                        self.a.lslv(sf, T4, T4, T1);
                        match m {
                            Mnemonic::Bts => self.a.orr_reg(sf, T2, T2, T4),
                            Mnemonic::Btr => self.a.bic_reg(sf, T2, T2, T4),
                            Mnemonic::Btc => self.a.eor_reg(sf, T2, T2, T4),
                            _ => unreachable!(),
                        }
                        self.a.str_uimm(T2, T0, 0, w);
                    }
                } else {
                    self.read_op_to(ins, 0, w, T0);
                    self.a.ubfx(sf, T1, T1, 0, mask_log2);
                    self.a.lsrv(sf, T3, T0, T1);
                    self.a.ubfx(false, T3, T3, 0, 1);
                    if m != Mnemonic::Bt {
                        self.a.movz(sf, T2, 1, 0);
                        self.a.lslv(sf, T2, T2, T1);
                        match m {
                            Mnemonic::Bts => self.a.orr_reg(sf, T0, T0, T2),
                            Mnemonic::Btr => self.a.bic_reg(sf, T0, T0, T2),
                            Mnemonic::Btc => self.a.eor_reg(sf, T0, T0, T2),
                            _ => unreachable!(),
                        }
                        self.write_op_from(ins, 0, T0, w);
                    }
                }
                if live != 0 {
                    // Put T3 (0 or 1) into NZCV C (bit 29, AddNormal!)
                    self.a.lsl_imm(false, T3, T3, 29);
                    self.a.msr_nzcv(T3);
                }
            }

            Mnemonic::Bsf | Mnemonic::Tzcnt | Mnemonic::Bsr | Mnemonic::Lzcnt => {
                let w = op_byte_size(ins, 0);
                let sf = w == 8;
                let bits = w * 8;
                self.read_op_to(ins, 1, w, T0);
                if w < 4 {
                    self.a.ubfx(false, T0, T0, 0, bits);
                }
                match m {
                    Mnemonic::Bsf => {
                        self.a.rbit(sf, T1, T0);
                        self.a.clz(sf, T1, T1);
                        if live != 0 {
                            self.a.cmp_imm(sf, T0, 0);
                        }
                        // If src == 0, BSF leaves dst unmodified (skip write!)
                        let done = self.a.new_label();
                        self.a.cbz(sf, T0, done);
                        self.write_op_from(ins, 0, T1, w);
                        self.a.bind(done);
                    }
                    Mnemonic::Tzcnt => {
                        if w == 2 {
                            self.a.movz(false, T2, 1, 16);
                            self.a.orr_reg(false, T0, T0, T2);
                        }
                        self.a.rbit(sf, T1, T0);
                        self.a.clz(sf, T1, T1);
                        self.write_op_from(ins, 0, T1, w);
                        if live != 0 {
                            self.a.cmp_imm(sf, T1, 0);
                        }
                    }
                    Mnemonic::Bsr => {
                        self.a.clz(sf, T1, T0);
                        self.a.movz(sf, T2, (if sf { 63 } else { 31 }) as u16, 0);
                        self.a.sub_reg(sf, T1, T2, T1);
                        if live != 0 {
                            self.a.cmp_imm(sf, T0, 0);
                        }
                        let done = self.a.new_label();
                        self.a.cbz(sf, T0, done);
                        self.write_op_from(ins, 0, T1, w);
                        self.a.bind(done);
                    }
                    Mnemonic::Lzcnt => {
                        self.a.clz(sf, T1, T0);
                        if w == 2 {
                            self.a.sub_imm(false, T1, T1, 16, false);
                        }
                        self.write_op_from(ins, 0, T1, w);
                        if live != 0 {
                            self.a.cmp_imm(sf, T1, 0);
                        }
                    }
                    _ => unreachable!(),
                }
            }

            Mnemonic::Popcnt => {
                let w = op_byte_size(ins, 1);
                self.read_op_to(ins, 1, w, T0);
                if w < 8 {
                    self.a.ubfx(true, T0, T0, 0, w * 8);
                }
                self.a.fmov_to_v(true, VT0, T0);
                self.a.cnt_8b(VT0, VT0);
                self.a.addv_8b(VT0, VT0);
                self.a.umov_b0(T1, VT0);
                self.write_op_from(ins, 0, T1, op_byte_size(ins, 0));
                if live != 0 {
                    self.a.cmp_imm(w == 8, T0, 0);
                }
            }

            Mnemonic::Imul => {
                let w = op_byte_size(ins, 0);
                let sf = w == 8;
                match ins.op_count() {
                    1 => {
                        self.read_op_to(ins, 0, w, T1);
                        match w {
                            8 => {
                                self.a.smulh(RDX_REG, RAX_REG, T1);
                                self.a.mul(true, RAX_REG, RAX_REG, T1);
                            }
                            4 => {
                                self.a.sbfx(true, T0, RAX_REG, 0, 32);
                                self.a.sbfx(true, T1, T1, 0, 32);
                                self.a.mul(true, T2, T0, T1);
                                self.a.mov_reg(false, RAX_REG, T2);
                                self.a.lsr_imm(true, RDX_REG, T2, 32);
                            }
                            2 => {
                                self.a.sbfx(false, T0, RAX_REG, 0, 16);
                                self.a.sbfx(false, T1, T1, 0, 16);
                                self.a.mul(false, T2, T0, T1);
                                self.a.bfi(true, RAX_REG, T2, 0, 16);
                                self.a.lsr_imm(false, T2, T2, 16);
                                self.a.bfi(true, RDX_REG, T2, 0, 16);
                            }
                            1 => {
                                self.a.sbfx(false, T0, RAX_REG, 0, 8);
                                self.a.sbfx(false, T1, T1, 0, 8);
                                self.a.mul(false, T2, T0, T1);
                                self.a.bfi(true, RAX_REG, T2, 0, 16);
                            }
                            _ => unreachable!(),
                        }
                    }
                    2 => {
                        let a = self.read_op_fast(ins, 0, w, T0);
                        let b = self.read_op_fast(ins, 1, w, T1);
                        if w >= 4 && ins.op0_kind() == OpKind::Register {
                            let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
                            self.a.mul(sf, didx as u32, a, b);
                        } else {
                            self.a.mul(sf, T2, a, b);
                            self.write_op_from(ins, 0, T2, w);
                        }
                    }
                    3 => {
                        let a = self.read_op_fast(ins, 1, w, T0);
                        let b = self.read_op_fast(ins, 2, w, T1);
                        if w >= 4 && ins.op0_kind() == OpKind::Register {
                            let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
                            self.a.mul(sf, didx as u32, a, b);
                        } else {
                            self.a.mul(sf, T2, a, b);
                            self.write_op_from(ins, 0, T2, w);
                        }
                    }
                    _ => unreachable!(),
                }
            }

            Mnemonic::Mul => {
                let w = op_byte_size(ins, 0);
                self.read_op_to(ins, 0, w, T1);
                match w {
                    8 => {
                        self.a.umulh(RDX_REG, RAX_REG, T1);
                        self.a.mul(true, RAX_REG, RAX_REG, T1);
                    }
                    4 => {
                        self.a.mov_reg(false, T0, RAX_REG);
                        self.a.mov_reg(false, T1, T1);
                        self.a.mul(true, T2, T0, T1);
                        self.a.mov_reg(false, RAX_REG, T2);
                        self.a.lsr_imm(true, RDX_REG, T2, 32);
                    }
                    2 => {
                        self.a.ubfx(false, T0, RAX_REG, 0, 16);
                        self.a.mul(false, T2, T0, T1);
                        self.a.bfi(true, RAX_REG, T2, 0, 16);
                        self.a.lsr_imm(false, T2, T2, 16);
                        self.a.bfi(true, RDX_REG, T2, 0, 16);
                    }
                    1 => {
                        self.a.ubfx(false, T0, RAX_REG, 0, 8);
                        self.a.mul(false, T2, T0, T1);
                        self.a.bfi(true, RAX_REG, T2, 0, 16);
                    }
                    _ => unreachable!(),
                }
            }

            Mnemonic::Div | Mnemonic::Idiv => {
                let signed = m == Mnemonic::Idiv;
                let w = op_byte_size(ins, 0);
                self.read_op_to(ins, 0, w, T0); // divisor in T0
                if w == 4 || w == 8 {
                    let sf = w == 8;
                    let slow = self.a.new_label();
                    let done = self.a.new_label();
                    self.a.cbz(sf, T0, slow);
                    if signed {
                        // Fast path when RDX == sign_extend(RAX) and !(RAX==MIN && div==-1)
                        self.a.asr_imm(sf, T1, RAX_REG, if sf { 63 } else { 31 });
                        self.a.cmp_reg(sf, RDX_REG, T1);
                        self.a.b_cond(Cond::Ne, slow);
                        // Check div == -1 (rare, send to slow so MIN/-1 traps cleanly)
                        self.a.cmn_imm(sf, T0, 1);
                        self.a.b_cond(Cond::Eq, slow);
                        self.a.sdiv(sf, T2, RAX_REG, T0);
                        self.a.msub(sf, RDX_REG, T2, T0, RAX_REG);
                        self.a.mov_reg(sf, RAX_REG, T2);
                    } else {
                        // Fast path when RDX == 0
                        self.a.cbnz(sf, RDX_REG, slow);
                        self.a.udiv(sf, T2, RAX_REG, T0);
                        self.a.msub(sf, RDX_REG, T2, T0, RAX_REG);
                        self.a.mov_reg(sf, RAX_REG, T2);
                    }
                    self.a.b(done);
                    self.a.bind(slow);
                    self.a.movz(false, T1, w as u16, 0);
                    self.a.movz(false, T2, signed as u16, 0);
                    self.a.ldr_uimm(T5, RT_REG, OFF_IDIV_TRAMP, 8);
                    self.a.blr(T5);
                    self.a.cbnz(false, RC_REG, self.early_ret_lbl);
                    self.a.bind(done);
                } else {
                    self.a.movz(false, T1, w as u16, 0);
                    self.a.movz(false, T2, signed as u16, 0);
                    self.a.ldr_uimm(T5, RT_REG, OFF_IDIV_TRAMP, 8);
                    self.a.blr(T5);
                    self.a.cbnz(false, RC_REG, self.early_ret_lbl);
                }
            }

            // CMOVcc (NOTE: on x86-64, 32-bit CMOV ALWAYS zero-extends destination even when false!)
            Mnemonic::Cmovo | Mnemonic::Cmovno | Mnemonic::Cmovb | Mnemonic::Cmovae
            | Mnemonic::Cmove | Mnemonic::Cmovne | Mnemonic::Cmovbe | Mnemonic::Cmova
            | Mnemonic::Cmovs | Mnemonic::Cmovns | Mnemonic::Cmovp | Mnemonic::Cmovnp
            | Mnemonic::Cmovl | Mnemonic::Cmovge | Mnemonic::Cmovle | Mnemonic::Cmovg => {
                let w = op_byte_size(ins, 0);
                let cc = ins.condition_code();
                let (didx, _, _) = gpr_info(ins.op0_register()).unwrap();
                let dst = didx as u32;
                let src = self.read_op_fast(ins, 1, w, T0);
                if let Some(c) = self.cond_simple(cc, cur_mode) {
                    if w >= 4 {
                        self.a.csel(w == 8, dst, src, dst, c);
                    } else {
                        self.a.csel(false, T1, src, dst, c);
                        self.a.bfi(true, dst, T1, 0, 16);
                    }
                } else {
                    // 2-part condition: evaluate into T1 (0/1), branchless CSEL!
                    self.emit_eval_cond(cc, cur_mode, T1);
                    let skip = self.a.new_label();
                    if w == 4 {
                        // Zero-extend dst unconditionally first
                        self.a.mov_reg(false, dst, dst);
                    }
                    self.a.cbz(false, T1, skip);
                    self.write_gpr_from(ins.op0_register(), src);
                    self.a.bind(skip);
                }
            }

            // SETcc
            Mnemonic::Seto | Mnemonic::Setno | Mnemonic::Setb | Mnemonic::Setae
            | Mnemonic::Sete | Mnemonic::Setne | Mnemonic::Setbe | Mnemonic::Seta
            | Mnemonic::Sets | Mnemonic::Setns | Mnemonic::Setp | Mnemonic::Setnp
            | Mnemonic::Setl | Mnemonic::Setge | Mnemonic::Setle | Mnemonic::Setg => {
                let cc = ins.condition_code();
                self.emit_eval_cond(cc, cur_mode, T0);
                self.write_op_from(ins, 0, T0, 1);
            }

            // Jcc
            Mnemonic::Jo | Mnemonic::Jno | Mnemonic::Jb | Mnemonic::Jae
            | Mnemonic::Je | Mnemonic::Jne | Mnemonic::Jbe | Mnemonic::Ja
            | Mnemonic::Js | Mnemonic::Jns | Mnemonic::Jp | Mnemonic::Jnp
            | Mnemonic::Jl | Mnemonic::Jge | Mnemonic::Jle | Mnemonic::Jg => {
                let target = ins.near_branch_target();
                let next_pc = ins.next_ip();
                let cc = ins.condition_code();
                let tgt_lbl = if let Some(&lbl) = self.blk_labels.get(&target) {
                    lbl
                } else {
                    let lbl = self.a.new_label();
                    self.cold_tails.push(ColdTailStub { lbl, target_va: target });
                    lbl
                };
                self.emit_branch_cond(cc, cur_mode, tgt_lbl);
                if let Some(&fall_lbl) = self.blk_labels.get(&next_pc) {
                    self.a.b(fall_lbl);
                } else {
                    self.emit_direct_tail_jmp(next_pc);
                }
                return true;
            }

            Mnemonic::Jrcxz | Mnemonic::Jecxz => {
                let target = ins.near_branch_target();
                let next_pc = ins.next_ip();
                let tgt_lbl = if let Some(&lbl) = self.blk_labels.get(&target) {
                    lbl
                } else {
                    let lbl = self.a.new_label();
                    self.cold_tails.push(ColdTailStub { lbl, target_va: target });
                    lbl
                };
                self.a.cbz(m == Mnemonic::Jrcxz, RCX_REG, tgt_lbl);
                if let Some(&fall_lbl) = self.blk_labels.get(&next_pc) {
                    self.a.b(fall_lbl);
                } else {
                    self.emit_direct_tail_jmp(next_pc);
                }
                return true;
            }

            Mnemonic::Jmp => {
                if matches!(
                    ins.op0_kind(),
                    OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16
                ) {
                    let target = ins.near_branch_target();
                    if let Some(&lbl) = self.blk_labels.get(&target) {
                        self.a.b(lbl);
                    } else {
                        self.emit_direct_tail_jmp(target);
                    }
                } else {
                    self.read_op_to(ins, 0, 8, T0);
                    self.emit_tail_jmp_reg();
                }
                return true;
            }

            Mnemonic::Call => {
                self.emit_call(ins);
            }

            Mnemonic::Ret => {
                if let Some(done_lbl) = self.inline_ret_lbl {
                    self.a.b(done_lbl);
                    return true;
                }
                self.a.ldr64_post(RA_REG, RSP_REG, 8);
                if ins.op_count() == 1 && ins.op0_kind() == OpKind::Immediate16 {
                    let imm = ins.immediate16() as i64;
                    if imm != 0 {
                        self.a.add_i64(true, RSP_REG, RSP_REG, imm, T0);
                    }
                }
                self.a.movz(false, RC_REG, SE_OK as u16, 0);
                if self.has_calls {
                    self.a.ldp64_post(FP, LR, SP, 16);
                }
                self.a.ret();
                return true;
            }

            Mnemonic::Cmpxchg => {
                // Non-LOCK CMPXCHG (still use CASAL or normal compare; CASAL is 1 insn & safe!)
                let w = op_byte_size(ins, 0);
                let sf = w == 8;
                if ins.op0_kind() == OpKind::Memory {
                    self.compute_ea(ins, T0);
                    self.read_op_to(ins, 1, w, T2);
                    if w == 8 { self.a.mov_reg(true, T1, RAX_REG); }
                    else if w == 4 { self.a.mov_reg(false, T1, RAX_REG); }
                    else { self.a.ubfx(false, T1, RAX_REG, 0, w * 8); }
                    self.a.casal(T1, T2, T0, w);
                    if w >= 4 {
                        self.a.subs_reg(sf, XZR, RAX_REG, T1);
                    } else {
                        let sh = 32 - w * 8;
                        self.a.lsl_imm(false, T2, RAX_REG, sh);
                        self.a.lsl_imm(false, T3, T1, sh);
                        self.a.subs_reg(false, XZR, T2, T3);
                    }
                    let ok_lbl = self.a.new_label();
                    self.a.b_cond(Cond::Eq, ok_lbl);
                    match w {
                        8 => self.a.mov_reg(true, RAX_REG, T1),
                        4 => self.a.mov_reg(false, RAX_REG, T1),
                        2 => self.a.bfi(true, RAX_REG, T1, 0, 16),
                        1 => self.a.bfi(true, RAX_REG, T1, 0, 8),
                        _ => unreachable!(),
                    }
                    self.a.bind(ok_lbl);
                } else {
                    self.read_op_to(ins, 0, w, T0);
                    self.read_op_to(ins, 1, w, T1);
                    if w >= 4 {
                        self.a.subs_reg(sf, XZR, RAX_REG, T0);
                    } else {
                        let sh = 32 - w * 8;
                        self.a.lsl_imm(false, T2, RAX_REG, sh);
                        self.a.lsl_imm(false, T3, T0, sh);
                        self.a.subs_reg(false, XZR, T2, T3);
                    }
                    let neq = self.a.new_label();
                    let done = self.a.new_label();
                    self.a.b_cond(Cond::Ne, neq);
                    self.write_op_from(ins, 0, T1, w);
                    self.a.b(done);
                    self.a.bind(neq);
                    match w {
                        8 => self.a.mov_reg(true, RAX_REG, T0),
                        4 => self.a.mov_reg(false, RAX_REG, T0),
                        2 => self.a.bfi(true, RAX_REG, T0, 0, 16),
                        1 => self.a.bfi(true, RAX_REG, T0, 0, 8),
                        _ => unreachable!(),
                    }
                    self.a.bind(done);
                }
            }

            Mnemonic::Xadd => {
                if ins.op0_kind() == OpKind::Memory {
                    self.emit_lock_rmw(ins, m, live);
                } else {
                    let w = op_byte_size(ins, 0);
                    self.read_op_to(ins, 0, w, T0);
                    self.read_op_to(ins, 1, w, T1);
                    if w >= 4 {
                        if live != 0 { self.a.adds_reg(w == 8, T2, T0, T1); }
                        else { self.a.add_reg(w == 8, T2, T0, T1); }
                    } else {
                        let sh = 32 - w * 8;
                        self.a.lsl_imm(false, T2, T0, sh);
                        self.a.lsl_imm(false, T3, T1, sh);
                        if live != 0 { self.a.adds_reg(false, T2, T2, T3); }
                        else { self.a.add_reg(false, T2, T2, T3); }
                        self.a.lsr_imm(false, T2, T2, sh);
                    }
                    self.write_op_from(ins, 1, T0, w);
                    self.write_op_from(ins, 0, T2, w);
                }
            }

            Mnemonic::Cmpxchg16b => {
                self.compute_ea(ins, T0);
                self.a.ldr_uimm(T5, RT_REG, OFF_CMPXCHG16B_TRAMP, 8);
                self.a.blr(T5);
            }

            // Everything else supported by `is_supported_mnemonic` is SSE/SSE2/SSSE3/SSE4.1!
            _ => self.emit_sse(ins, m),
        }
        false
    }

    fn compile(mut self, blk_modes: &HashMap<u64, FlagMode>) -> Result<CompiledCode, String> {
        // Entry prologue: ZERO instructions for leaf functions!
        if self.has_calls {
            self.a.stp64_pre(FP, LR, SP, -16);
        }

        // Order blocks with entry first, then sorted by PC (preserves fallthrough locality!)
        let mut starts: Vec<u64> = self.blk_labels.keys().copied().collect();
        starts.sort_unstable();
        if let Some(pos) = starts.iter().position(|&s| s == self.decoded.entry) {
            starts.remove(pos);
            starts.insert(0, self.decoded.entry);
        }

        for (bi, &start) in starts.iter().enumerate() {
            let lbl = self.blk_labels[&start];
            self.a.bind(lbl);
            let mut mode = blk_modes.get(&start).copied().unwrap_or(FlagMode::Unknown);
            let mut pc = start;
            let mut terminated = false;

            while let Some(ins) = self.decoded.instructions.get(&pc) {
                if pc != start && self.blk_labels.contains_key(&pc) {
                    // Fallthrough into next basic block: skip explicit `b` if it's literally the next emitted block!
                    let next_emitted = starts.get(bi + 1).copied();
                    if next_emitted != Some(pc) {
                        self.a.b(self.blk_labels[&pc]);
                    }
                    terminated = true;
                    break;
                }
                let live_after = self.live_flags.get(&pc).copied().unwrap_or(0);
                let is_term = self.lower_insn(ins, mode);
                mode = step_flag_mode(ins, mode, live_after).unwrap_or(FlagMode::Unknown);
                if is_term {
                    terminated = true;
                    break;
                }
                pc = ins.next_ip();
            }

            if !terminated {
                // Fell off end of decoded instructions -> direct tail jump to `pc`
                self.emit_direct_tail_jmp(pc);
            }
        }

        // Shared early-return epilogue for error / non-local unwind from calls/idiv
        self.a.bind(self.early_ret_lbl);
        if self.has_calls {
            self.a.ldp64_post(FP, LR, SP, 16);
        }
        self.a.ret();

        // Shared per-function finish_direct stub (entered with T0=resume_pc, T1=post_call_lbl).
        // Cuts every per-call-site `finish_lbl` from 20 bytes down to 8 bytes!
        let cold_calls = core::mem::take(&mut self.cold_calls);
        let cold_direct_calls = core::mem::take(&mut self.cold_direct_calls);
        if !cold_calls.is_empty() || !cold_direct_calls.is_empty() {
            self.a.bind(self.shared_finish_lbl);
            self.a.str64_pre(T1, SP, -16);
            self.a.ldr_uimm(T3, RT_REG, OFF_FINISH_DIRECT, 8);
            self.a.blr(T3);
            self.a.ldr64_post(T1, SP, 16);
            self.a.cbnz(false, RC_REG, self.early_ret_lbl);
            self.a.br(T1);
        }

        // Emit ultra-compact 4-insn cold indirect-call stubs (16B + 8B finish vs 120B!)
        for stub in cold_calls {
            self.a.bind(stub.miss_lbl);
            self.a.ldr_lit64(T1, stub.resume_pc);
            self.a.ldr_uimm(T3, RT_REG, OFF_DIRECT_CALL_TRAMP, 8);
            self.a.blr(T3);
            self.a.b(stub.after_call_lbl);

            self.a.bind(stub.finish_lbl);
            self.a.adr(T1, stub.post_call_lbl);
            self.a.b(self.shared_finish_lbl);
        }

        // Emit ultra-compact 4-insn cold direct-call fallback stubs (bypassed once `BL` is patched!)
        for stub in cold_direct_calls {
            // Entered via `BL stub.stub_lbl`, so `LR` == return-check right after `BL`!
            self.a.bind(stub.stub_lbl);
            self.a.ldr_lit64(T0, stub.target_va);
            self.a.ldr_lit64(T1, stub.resume_pc);
            self.a.ldr_uimm(T3, RT_REG, OFF_DIRECT_CALL_TRAMP, 8);
            self.a.br(T3);

            self.a.bind(stub.finish_lbl);
            self.a.adr(T1, stub.post_call_lbl);
            self.a.b(self.shared_finish_lbl);
        }

        // Emit cold conditional tail-jump stubs (if any Jcc targeted outside function)
        let cold_tails = core::mem::take(&mut self.cold_tails);
        for st in cold_tails {
            self.a.bind(st.lbl);
            self.emit_direct_tail_jmp(st.target_va);
        }

        // Emit ultra-compact 3-insn cold direct-tail fallback stubs (bypassed once `B` is patched!)
        let cold_direct_tails = core::mem::take(&mut self.cold_direct_tails);
        for st in cold_direct_tails {
            self.a.bind(st.stub_lbl);
            self.a.ldr_lit64(T0, st.target_va);
            self.a.ldr_uimm(T3, RT_REG, OFF_DIRECT_TAIL_TRAMP, 8);
            self.a.br(T3);
        }

        let direct_branches = core::mem::take(&mut self.direct_branches);
        let bytes = self.a.finish()?;
        Ok(CompiledCode {
            bytes,
            relocs: Vec::new(),
            direct_branches,
        })
    }
}

/// Attempt to compile `decoded` using the Direct AArch64 Register-Pinned Dynarec.
/// Returns `Ok(Some(code))` on success, `Ok(None)` to fall back to Cranelift, or `Err` on asm error.
pub fn try_compile_dynarec(
    pe: Option<&MappedPe>,
    decoded: &DecodedFunction,
    arm_tso: bool,
) -> Result<Option<CompiledCode>, String> {
    let (live_flags, block_live_in) = compute_live_flags_detailed(decoded, 0, true);
    let Some(blk_modes) = analyze_dynarec(decoded, &live_flags, &block_live_in) else {
        return Ok(None);
    };
    let compiler = DynarecCompiler::new(pe, decoded, &live_flags, arm_tso);
    let compiled = compiler.compile(&blk_modes)?;
    Ok(Some(compiled))
}
