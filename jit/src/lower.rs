#![allow(deprecated)]
//! `iced-x86` -> Cranelift IR compiler for x86-64 guest functions.
//! Compiles to native host machine code (x86-64 on HOST Linux, ARM64 on Android).

use crate::cpu::*;
use crate::decoder::DecodedFunction;
use crate::memory::*;
use cranelift_codegen::binemit::Reloc;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types;
use cranelift_codegen::ir::{
    AbiParam, AtomicRmwOp, Block, ExternalName, GlobalValue, GlobalValueData, InstBuilder,
    MachMemFlags, Signature, UserExternalName, UserFuncName, Value,
};
use cranelift_codegen::isa::CallConv;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::{Context, RelocTarget};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use iced_x86::{
    FlowControl, Formatter, Instruction, InstructionInfoFactory, IntelFormatter, Mnemonic, OpAccess,
    OpKind, Register, RflagsBits,
};
use std::collections::HashMap;
use std::sync::OnceLock;

const ALL_ARITH_FLAGS: u32 =
    RflagsBits::CF | RflagsBits::PF | RflagsBits::AF | RflagsBits::ZF | RflagsBits::SF | RflagsBits::OF;

/// Per-function GPR and flag touch-set so leaf and small functions only load/flush
/// the exact registers they actually touch instead of all 16 GPRs + 7 RFLAGS bits.
#[derive(Copy, Clone, Debug)]
pub(crate) struct FunctionUsage {
    used_gprs: u16,
    written_gprs: u16,
    used_xmms: u16,
    written_xmms: u16,
    uses_flags: bool,
    writes_flags: bool,
    writes_df: bool,
    has_lock_atomic: bool,
}

fn is_live_flag_gated_mnemonic(m: Mnemonic) -> bool {
    matches!(
        m,
        Mnemonic::Add
            | Mnemonic::Sub
            | Mnemonic::Cmp
            | Mnemonic::Test
            | Mnemonic::And
            | Mnemonic::Or
            | Mnemonic::Xor
            | Mnemonic::Inc
            | Mnemonic::Dec
            | Mnemonic::Neg
            | Mnemonic::Shl
            | Mnemonic::Sal
            | Mnemonic::Shr
            | Mnemonic::Sar
            | Mnemonic::Bt
            | Mnemonic::Bts
            | Mnemonic::Btr
            | Mnemonic::Btc
            | Mnemonic::Bsf
            | Mnemonic::Tzcnt
            | Mnemonic::Bsr
            | Mnemonic::Lzcnt
            | Mnemonic::Comiss
            | Mnemonic::Ucomiss
            | Mnemonic::Comisd
            | Mnemonic::Ucomisd
    )
}

fn compute_function_usage(
    decoded: &DecodedFunction,
    live_flags: &HashMap<u64, u32>,
) -> FunctionUsage {
    let mut factory = InstructionInfoFactory::new();
    let mut used_gprs = 0u16;
    let mut written_gprs = 0u16;
    let mut used_xmms = 0u16;
    let mut written_xmms = 0u16;
    let mut uses_flags = false;
    let mut writes_flags = false;
    let mut writes_df = false;
    let mut has_lock_atomic = false;
    let insn_count = decoded.instructions.len();

    for (&pc, ins) in &decoded.instructions {
        if matches!(ins.flow_control(), FlowControl::Call | FlowControl::IndirectCall) {
            // Inline direct/indirect call fast-path pushes resume_pc via RSP (r4).
            used_gprs |= 1 << 4;
            written_gprs |= 1 << 4;
        }
        let info = factory.info(ins);
        for ur in info.used_registers() {
            if let Some((idx, _, _)) = gpr_info(ur.register()) {
                let bit = 1u16 << idx;
                used_gprs |= bit;
                match ur.access() {
                    OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite => {
                        written_gprs |= bit;
                    }
                    _ => {}
                }
            } else if let Some(xidx) = xmm_index(ur.register()) {
                let bit = 1u16 << xidx;
                used_xmms |= bit;
                match ur.access() {
                    OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite => {
                        written_xmms |= bit;
                    }
                    _ => {}
                }
            }
        }
        if let Some((idx, _, _)) = gpr_info(ins.memory_base()) {
            used_gprs |= 1u16 << idx;
        }
        if let Some((idx, _, _)) = gpr_info(ins.memory_index()) {
            used_gprs |= 1u16 << idx;
        }
        for op in 0..ins.op_count() {
            if ins.op_kind(op) == OpKind::Register {
                let r = ins.op_register(op);
                if let Some((idx, _, _)) = gpr_info(r) {
                    let bit = 1u16 << idx;
                    used_gprs |= bit;
                    if op == 0 || matches!(ins.mnemonic(), Mnemonic::Xchg | Mnemonic::Xadd) {
                        written_gprs |= bit;
                    }
                } else if let Some(xidx) = xmm_index(r) {
                    let bit = 1u16 << xidx;
                    used_xmms |= bit;
                    if op == 0 {
                        written_xmms |= bit;
                    }
                }
            }
        }
        let m = ins.mnemonic();
        if matches!(m, Mnemonic::Fxsave | Mnemonic::Xsave) {
            used_xmms = 0xFFFF;
        } else if matches!(m, Mnemonic::Fxrstor | Mnemonic::Xrstor) {
            used_xmms = 0xFFFF;
            written_xmms = 0xFFFF;
        } else if matches!(m, Mnemonic::Blendvps | Mnemonic::Blendvpd | Mnemonic::Pblendvb) {
            // Implicit mask in XMM0
            used_xmms |= 1;
        }
        match m {
            Mnemonic::Push | Mnemonic::Pop | Mnemonic::Pushfq | Mnemonic::Popfq | Mnemonic::Ret => {
                used_gprs |= 1 << 4;
                written_gprs |= 1 << 4;
            }
            Mnemonic::Leave => {
                used_gprs |= (1 << 4) | (1 << 5);
                written_gprs |= (1 << 4) | (1 << 5);
            }
            Mnemonic::Rdtsc | Mnemonic::Rdtscp => {
                used_gprs |= (1 << 0) | (1 << 2);
                written_gprs |= (1 << 0) | (1 << 2);
            }
            Mnemonic::Cbw | Mnemonic::Cwde | Mnemonic::Cdqe | Mnemonic::Lahf => {
                used_gprs |= 1 << 0;
                written_gprs |= 1 << 0;
            }
            Mnemonic::Cdq | Mnemonic::Cqo => {
                used_gprs |= (1 << 0) | (1 << 2);
                written_gprs |= 1 << 2;
            }
            Mnemonic::Xlatb => {
                used_gprs |= (1 << 0) | (1 << 3);
                written_gprs |= 1 << 0;
            }
            Mnemonic::Sahf => {
                used_gprs |= 1 << 0;
            }
            Mnemonic::Jrcxz | Mnemonic::Jecxz => {
                used_gprs |= 1 << 1;
            }
            Mnemonic::Loop | Mnemonic::Loope | Mnemonic::Loopne => {
                used_gprs |= 1 << 1;
                written_gprs |= 1 << 1;
            }
            Mnemonic::Syscall => {
                // Linux x86-64 syscall reads rax,rdi,rsi,rdx,r10,r8,r9 and clobbers rax,rcx,r11.
                used_gprs |= (1 << 0) | (1 << 1) | (1 << 2) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11);
                written_gprs |= (1 << 0) | (1 << 1) | (1 << 11);
            }
            Mnemonic::Mul | Mnemonic::Div | Mnemonic::Idiv => {
                used_gprs |= (1 << 0) | (1 << 2);
                written_gprs |= (1 << 0) | (1 << 2);
            }
            Mnemonic::Imul if ins.op_count() == 1 => {
                used_gprs |= (1 << 0) | (1 << 2);
                written_gprs |= (1 << 0) | (1 << 2);
            }
            Mnemonic::Cmpxchg => {
                used_gprs |= 1 << 0;
                written_gprs |= 1 << 0;
            }
            _ => {}
        }

        // Flag usage tracking
        let live = live_flags.get(&pc).copied().unwrap_or(ALL_ARITH_FLAGS);
        if ins.rflags_read() != 0
            || matches!(
                m,
                Mnemonic::Pushfq
                    | Mnemonic::Lahf
                    | Mnemonic::Loope
                    | Mnemonic::Loopne
                    | Mnemonic::Fcmovb
                    | Mnemonic::Fcmovnb
                    | Mnemonic::Fcmove
                    | Mnemonic::Fcmovne
                    | Mnemonic::Fcmovbe
                    | Mnemonic::Fcmovnbe
                    | Mnemonic::Fcmovu
                    | Mnemonic::Fcmovnu
            )
        {
            uses_flags = true;
        }
        if matches!(m, Mnemonic::Popfq | Mnemonic::Cld | Mnemonic::Std) {
            uses_flags = true;
            writes_flags = true;
            writes_df = true;
        }
        let rmod = ins.rflags_written() | ins.rflags_cleared() | ins.rflags_set() | ins.rflags_undefined();
        if (rmod & ALL_ARITH_FLAGS) != 0 {
            if is_live_flag_gated_mnemonic(m) {
                if live != 0 {
                    uses_flags = true;
                    writes_flags = true;
                }
            } else if !matches!(m, Mnemonic::Imul) || ins.op_count() == 1 {
                uses_flags = true;
                writes_flags = true;
            }
        }
        if ins.has_lock_prefix() || matches!(m, Mnemonic::Cmpxchg | Mnemonic::Xadd | Mnemonic::Cmpxchg16b) {
            uses_flags = true;
            writes_flags = true;
            // Only force full-function ARM64 LDAR/STLR TSO on actual synchronization primitives
            // (CMPXCHG/CMPXCHG16B/XCHG/PAUSE) or compact lock-free helpers (<= 160 insns).
            // Large gameplay/rendering functions with a single shared_ptr LOCK XADD refcount
            // already get full SeqCst barriers on the atomic op without bloating every normal load.
            if (matches!(m, Mnemonic::Cmpxchg | Mnemonic::Cmpxchg16b) && insn_count <= 160)
                || insn_count <= 96
            {
                has_lock_atomic = true;
            }
        } else if m == Mnemonic::Pause {
            has_lock_atomic = true;
        } else if m == Mnemonic::Xchg && (ins.op0_kind() == OpKind::Memory || ins.op1_kind() == OpKind::Memory) {
            has_lock_atomic = true;
        }
    }

    used_xmms |= written_xmms;
    FunctionUsage {
        used_gprs,
        written_gprs,
        used_xmms,
        written_xmms,
        uses_flags,
        writes_flags,
        writes_df,
        has_lock_atomic,
    }
}

/// Match Expert AOT `engine/native_tier64.h:26-42`: ordinary scalar loads/stores use plain
/// `LDR`/`STR` (`__ATOMIC_RELAXED`), with full `SeqCst` barriers on `LOCK`/XCHG/fences.
/// Set `SE64_JIT_STRICT_TSO=1` to opt into strict per-access `LDAR`/`STLR` A/B profiling.
fn strict_arm_tso_enabled() -> bool {
    static STRICT: OnceLock<bool> = OnceLock::new();
    *STRICT.get_or_init(|| {
        std::env::var("SE64_JIT_STRICT_TSO")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

fn arm_tso_disabled() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        std::env::var("SE64_JIT_TSO")
            .map(|v| v == "0")
            .unwrap_or(false)
    })
}

/// Detect ARMv8.1 LSE hardware atomics (`LDADDAL`/`CASAL`/`SWPAL`) at runtime on Android ARM64.
pub fn aarch64_has_lse() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static HAS_LSE: OnceLock<bool> = OnceLock::new();
        *HAS_LSE.get_or_init(|| {
            const HWCAP_ATOMICS: libc::c_ulong = 1 << 8;
            unsafe { (libc::getauxval(libc::AT_HWCAP) & HWCAP_ATOMICS) != 0 }
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Compute whether a function should use ARM64 LDAR/STLR TSO for ordinary loads/stores
/// (compact synchronization primitives / lock-free helpers).
#[allow(dead_code)]
pub(crate) fn function_needs_arm_tso(decoded: &DecodedFunction) -> bool {
    if arm_tso_disabled() {
        return false;
    }
    if strict_arm_tso_enabled() {
        return true;
    }
    let insn_count = decoded.instructions.len();
    for ins in decoded.instructions.values() {
        let m = ins.mnemonic();
        if ins.has_lock_prefix() || matches!(m, Mnemonic::Cmpxchg | Mnemonic::Xadd | Mnemonic::Cmpxchg16b) {
            if (matches!(m, Mnemonic::Cmpxchg | Mnemonic::Cmpxchg16b) && insn_count <= 160)
                || insn_count <= 96
            {
                return true;
            }
        } else if m == Mnemonic::Pause {
            return true;
        } else if m == Mnemonic::Xchg && (ins.op0_kind() == OpKind::Memory || ins.op1_kind() == OpKind::Memory) {
            return true;
        }
    }
    false
}

/// Exact CFG backwards liveness pass for arithmetic RFLAGS (`CF|PF|AF|ZF|SF|OF`).
/// Returns `(per_insn_live_after, per_block_live_in)`.
pub(crate) fn compute_live_flags_detailed(
    decoded: &DecodedFunction,
    stop_pc: u64,
    identity_mem: bool,
) -> (HashMap<u64, u32>, HashMap<u64, u32>) {
    let mut starts: Vec<u64> = decoded.block_starts.iter().copied()
        .filter(|s| decoded.instructions.contains_key(s))
        .collect();
    starts.sort_unstable();

    let is_call = |ins: &Instruction| -> bool {
        matches!(ins.flow_control(), FlowControl::Call | FlowControl::IndirectCall)
    };

    let is_barrier = |pc: u64, ins: &Instruction| -> bool {
        if stop_pc != 0 && pc == stop_pc {
            return true;
        }
        if !identity_mem
            && (ins.has_lock_prefix() || ins.has_rep_prefix() || ins.has_repe_prefix() || ins.has_repne_prefix())
        {
            return true;
        }
        if identity_mem && (ins.has_rep_prefix() || ins.has_repe_prefix() || ins.has_repne_prefix()) {
            // REP MOVS*/STOS* neither read nor write arithmetic flags; SCAS*/CMPS* do.
            if !matches!(
                ins.mnemonic(),
                Mnemonic::Movsb | Mnemonic::Movsw | Mnemonic::Movsd | Mnemonic::Movsq
                | Mnemonic::Stosb | Mnemonic::Stosw | Mnemonic::Stosd | Mnemonic::Stosq
            ) {
                return true;
            }
        }
        match ins.flow_control() {
            FlowControl::Call | FlowControl::IndirectCall => return !identity_mem,
            FlowControl::Return | FlowControl::IndirectBranch => return !identity_mem,
            FlowControl::Exception | FlowControl::Interrupt
            | FlowControl::XbeginXabortXend => {
                if identity_mem && matches!(ins.mnemonic(), Mnemonic::Ud2 | Mnemonic::Int3) {
                    return false;
                }
                return true;
            }
            _ => {}
        }
        matches!(
            ins.mnemonic(),
            Mnemonic::Pushfq | Mnemonic::Pushfd | Mnemonic::Lahf | Mnemonic::Cpuid
            | Mnemonic::Syscall | Mnemonic::Sysenter | Mnemonic::Int
            | Mnemonic::Fcmovb | Mnemonic::Fcmovnb | Mnemonic::Fcmove | Mnemonic::Fcmovne
            | Mnemonic::Fcmovbe | Mnemonic::Fcmovnbe | Mnemonic::Fcmovu | Mnemonic::Fcmovnu
        )
    };

    // Collect instruction PCs & successors per basic block.
    struct BlkInfo {
        pcs: Vec<u64>,
        succ: [Option<u64>; 2],
        exits_conservatively: bool,
        gen: u32,
        kill: u32,
    }

    let mut blk_map: HashMap<u64, usize> = HashMap::with_capacity(starts.len());
    for (idx, &s) in starts.iter().enumerate() {
        blk_map.insert(s, idx);
    }

    let mut blks: Vec<BlkInfo> = Vec::with_capacity(starts.len());
    for &start in &starts {
        let mut pcs = Vec::new();
        let mut pc = start;
        let mut succ = [None, None];
        let mut exits_conservatively = true;
        while let Some(ins) = decoded.instructions.get(&pc) {
            if pc != start && blk_map.contains_key(&pc) {
                succ[0] = Some(pc);
                exits_conservatively = false;
                break;
            }
            pcs.push(pc);
            match ins.flow_control() {
                FlowControl::UnconditionalBranch => {
                    let t = ins.near_branch_target();
                    if blk_map.contains_key(&t) {
                        succ[0] = Some(t);
                        exits_conservatively = false;
                    } else {
                        exits_conservatively = !identity_mem;
                    }
                    break;
                }
                FlowControl::ConditionalBranch => {
                    let t = ins.near_branch_target();
                    let f = ins.next_ip();
                    if blk_map.contains_key(&t) {
                        succ[0] = Some(t);
                    }
                    if blk_map.contains_key(&f) {
                        succ[1] = Some(f);
                    }
                    exits_conservatively = !(blk_map.contains_key(&t) && blk_map.contains_key(&f)) && !identity_mem;
                    break;
                }
                FlowControl::Return | FlowControl::IndirectBranch => {
                    exits_conservatively = !identity_mem;
                    break;
                }
                FlowControl::Interrupt if ins.mnemonic() == Mnemonic::Int3 => {
                    pc = ins.next_ip();
                }
                FlowControl::Exception if identity_mem && ins.mnemonic() == Mnemonic::Ud2 => {
                    exits_conservatively = false;
                    break;
                }
                FlowControl::Exception
                | FlowControl::Interrupt | FlowControl::XbeginXabortXend => {
                    exits_conservatively = true;
                    break;
                }
                _ => {
                    pc = ins.next_ip();
                }
            }
        }
        // Compute block-level gen/kill walking backwards.
        let mut gen = 0u32;
        let mut kill = 0u32;
        for &ipc in pcs.iter().rev() {
            let ins = &decoded.instructions[&ipc];
            if is_barrier(ipc, ins) {
                gen = ALL_ARITH_FLAGS;
                kill = 0;
            } else if identity_mem && is_call(ins) {
                // Win64 ABI: arithmetic flags are caller-clobbered across CALL.
                gen = 0;
                kill = ALL_ARITH_FLAGS;
            } else {
                let k = (ins.rflags_written() | ins.rflags_cleared() | ins.rflags_set() | ins.rflags_undefined())
                    & ALL_ARITH_FLAGS;
                let r = ins.rflags_read() & ALL_ARITH_FLAGS;
                gen = (gen & !k) | r;
                kill = (kill | k) & !r;
            }
        }
        blks.push(BlkInfo { pcs, succ, exits_conservatively, gen, kill });
    }

    // Fixpoint dataflow iteration (converges in 2-4 passes for typical functions).
    let mut live_in = vec![0u32; blks.len()];
    let mut live_out = vec![0u32; blks.len()];
    for _ in 0..32 {
        let mut changed = false;
        for i in (0..blks.len()).rev() {
            let mut out = if blks[i].exits_conservatively { ALL_ARITH_FLAGS } else { 0 };
            for s_pc in blks[i].succ.into_iter().flatten() {
                if let Some(&si) = blk_map.get(&s_pc) {
                    out |= live_in[si];
                } else {
                    out = ALL_ARITH_FLAGS;
                }
            }
            let new_in = blks[i].gen | (out & !blks[i].kill);
            if out != live_out[i] || new_in != live_in[i] {
                live_out[i] = out;
                live_in[i] = new_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Per-instruction live-after mask + per-block live-in mask.
    let mut result = HashMap::with_capacity(decoded.instructions.len());
    let mut blk_live_in = HashMap::with_capacity(starts.len());
    for (i, blk) in blks.iter().enumerate() {
        blk_live_in.insert(starts[i], live_in[i]);
        let mut live = live_out[i];
        for &ipc in blk.pcs.iter().rev() {
            let ins = &decoded.instructions[&ipc];
            result.insert(ipc, live);
            if is_barrier(ipc, ins) {
                live = ALL_ARITH_FLAGS;
            } else if identity_mem && is_call(ins) {
                live = 0;
            } else {
                let k = (ins.rflags_written() | ins.rflags_cleared() | ins.rflags_set() | ins.rflags_undefined())
                    & ALL_ARITH_FLAGS;
                let r = ins.rflags_read() & ALL_ARITH_FLAGS;
                live = (live & !k) | r;
            }
        }
    }
    (result, blk_live_in)
}

fn compute_live_flags(
    decoded: &DecodedFunction,
    stop_pc: u64,
    identity_mem: bool,
) -> HashMap<u64, u32> {
    compute_live_flags_detailed(decoded, stop_pc, identity_mem).0
}

/// Relocatable compiled native machine code for a single guest function.
/// Every external helper call is recorded as an exact 8-byte `Reloc::Abs8` slot
/// so cached bytes on disk can be reloaded across ASLR restarts in O(relocs).
/// `direct_branches` records ARM64 Dynarec `(byte_off, target_va, is_tail)` sites
/// eligible for direct PC-relative `BL`/`B` call chaining before pages are sealed `RX`.
#[derive(Clone, Debug)]
pub struct CompiledCode {
    pub bytes: Vec<u8>,
    pub relocs: Vec<(u32, u16)>,
    pub direct_branches: Vec<(u32, u64, bool)>,
}

/// Patch a single ARM64 `BL`/`B` direct call-chaining site in `code` while writable.
#[inline]
pub fn patch_arm64_direct_branch(
    code: &mut [u8],
    patch_off: usize,
    patch_host_addr: usize,
    target_host_addr: usize,
    is_tail: bool,
) -> bool {
    if patch_off + 4 > code.len() {
        return false;
    }
    let delta = (target_host_addr as isize).wrapping_sub(patch_host_addr as isize);
    if (delta & 3) != 0 || !(-134_217_728..=134_217_724).contains(&delta) {
        return false;
    }
    let imm26 = ((delta >> 2) as u32) & 0x03FF_FFFF;
    let op = if is_tail { 0x1400_0000u32 } else { 0x9400_0000u32 };
    code[patch_off..patch_off + 4].copy_from_slice(&(op | imm26).to_le_bytes());
    true
}

/// Patch all 8-byte helper slots in `bytes` with current-process helper addresses.
pub fn patch_relocs(bytes: &mut [u8], relocs: &[(u32, u16)]) -> Result<(), String> {
    for &(off, id) in relocs {
        let Some(addr) = helper_address(id) else {
            return Err(format!("unknown helper id {id}"));
        };
        let pos = off as usize;
        if pos + 8 > bytes.len() {
            return Err(format!("reloc offset {pos} out of range (len={})", bytes.len()));
        }
        bytes[pos..pos + 8].copy_from_slice(&addr.to_le_bytes());
    }
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn se_jit_unsupported(c: *mut SeCpu, pc: u64, mnemonic_id: u32) -> i32 {
    eprintln!(
        "se64_jit_unsupported_stop pc=0x{pc:x} mnemonic_id={mnemonic_id} rsp=0x{:x}",
        (*c).r[4]
    );
    (*c).rip = pc;
    (*c).error = SE_TARGET;
    SE_TARGET
}

#[no_mangle]
pub unsafe extern "C" fn se_jit_idiv(c: *mut SeCpu, divisor: u64, size: u32, signed: u32) -> i32 {
    if divisor == 0 {
        (*c).error = SE_TRAP;
        return SE_TRAP;
    }
    let cpu = &mut *c;
    match (size, signed != 0) {
        (1, false) => {
            let num = (cpu.r[0] & 0xffff) as u32;
            let den = (divisor & 0xff) as u32;
            if den == 0 { cpu.error = SE_TRAP; return SE_TRAP; }
            let q = num / den;
            let r = num % den;
            if q > u8::MAX as u32 { cpu.error = SE_TRAP; return SE_TRAP; }
            cpu.r[0] = (cpu.r[0] & !0xffff) | ((r & 0xff) << 8) as u64 | (q & 0xff) as u64;
        }
        (1, true) => {
            let num = (cpu.r[0] as u16 as i16) as i32;
            let den = (divisor as u8 as i8) as i32;
            if den == 0 { cpu.error = SE_TRAP; return SE_TRAP; }
            let q = num / den;
            let r = num % den;
            if q < i8::MIN as i32 || q > i8::MAX as i32 { cpu.error = SE_TRAP; return SE_TRAP; }
            cpu.r[0] = (cpu.r[0] & !0xffff) | (((r as i8 as u8) as u64) << 8) | ((q as i8 as u8) as u64);
        }
        (2, false) => {
            let num = (((cpu.r[2] & 0xffff) << 16) | (cpu.r[0] & 0xffff)) as u32;
            let den = (divisor & 0xffff) as u32;
            if den == 0 { cpu.error = SE_TRAP; return SE_TRAP; }
            let q = num / den;
            let r = num % den;
            if q > u16::MAX as u32 { cpu.error = SE_TRAP; return SE_TRAP; }
            cpu.r[0] = (cpu.r[0] & !0xffff) | (q & 0xffff) as u64;
            cpu.r[2] = (cpu.r[2] & !0xffff) | (r & 0xffff) as u64;
        }
        (2, true) => {
            let num = ((((cpu.r[2] & 0xffff) << 16) | (cpu.r[0] & 0xffff)) as u32 as i32) as i64;
            let den = (divisor as u16 as i16) as i64;
            if den == 0 { cpu.error = SE_TRAP; return SE_TRAP; }
            let q = num / den;
            let r = num % den;
            if q < i16::MIN as i64 || q > i16::MAX as i64 { cpu.error = SE_TRAP; return SE_TRAP; }
            cpu.r[0] = (cpu.r[0] & !0xffff) | (q as i16 as u16) as u64;
            cpu.r[2] = (cpu.r[2] & !0xffff) | (r as i16 as u16) as u64;
        }
        (4, false) => {
            let num = ((cpu.r[2] & 0xffff_ffff) << 32) | (cpu.r[0] & 0xffff_ffff);
            let den = divisor & 0xffff_ffff;
            if den == 0 { cpu.error = SE_TRAP; return SE_TRAP; }
            let q = num / den;
            let r = num % den;
            if q > u32::MAX as u64 { cpu.error = SE_TRAP; return SE_TRAP; }
            cpu.r[0] = q;
            cpu.r[2] = r;
        }
        (4, true) => {
            let num = ((((cpu.r[2] & 0xffff_ffff) << 32) | (cpu.r[0] & 0xffff_ffff)) as i64) as i128;
            let den = (divisor as u32 as i32) as i128;
            if den == 0 { cpu.error = SE_TRAP; return SE_TRAP; }
            let q = num / den;
            let r = num % den;
            if q < i32::MIN as i128 || q > i32::MAX as i128 { cpu.error = SE_TRAP; return SE_TRAP; }
            cpu.r[0] = (q as i32 as u32) as u64;
            cpu.r[2] = (r as i32 as u32) as u64;
        }
        (8, false) => {
            let num = ((cpu.r[2] as u128) << 64) | (cpu.r[0] as u128);
            let den = divisor as u128;
            if den == 0 { cpu.error = SE_TRAP; return SE_TRAP; }
            let q = num / den;
            let r = num % den;
            if q > u64::MAX as u128 { cpu.error = SE_TRAP; return SE_TRAP; }
            cpu.r[0] = q as u64;
            cpu.r[2] = r as u64;
        }
        (8, true) => {
            let num = (((cpu.r[2] as u128) << 64) | (cpu.r[0] as u128)) as i128;
            let den = (divisor as i64) as i128;
            if den == 0 { cpu.error = SE_TRAP; return SE_TRAP; }
            let q = num / den;
            let r = num % den;
            if q < i64::MIN as i128 || q > i64::MAX as i128 { cpu.error = SE_TRAP; return SE_TRAP; }
            cpu.r[0] = q as u64;
            cpu.r[2] = r as u64;
        }
        _ => {
            cpu.error = SE_TARGET;
            return SE_TARGET;
        }
    }
    SE_OK
}

#[no_mangle]
pub unsafe extern "C" fn se_jit_mul128(c: *mut SeCpu, rhs: u64, size: u32, signed: u32) -> u32 {
    let cpu = &mut *c;
    match (size, signed != 0) {
        (1, false) => {
            let p = ((cpu.r[0] & 0xff) as u16) * ((rhs & 0xff) as u16);
            cpu.r[0] = (cpu.r[0] & !0xffff) | (p as u64);
            u32::from((p >> 8) != 0)
        }
        (1, true) => {
            let p = ((cpu.r[0] as u8 as i8) as i16) * ((rhs as u8 as i8) as i16);
            cpu.r[0] = (cpu.r[0] & !0xffff) | ((p as u16) as u64);
            u32::from(p != (p as i8 as i16))
        }
        (2, false) => {
            let p = ((cpu.r[0] & 0xffff) as u32) * ((rhs & 0xffff) as u32);
            cpu.r[0] = (cpu.r[0] & !0xffff) | ((p & 0xffff) as u64);
            cpu.r[2] = (cpu.r[2] & !0xffff) | (((p >> 16) & 0xffff) as u64);
            u32::from((p >> 16) != 0)
        }
        (2, true) => {
            let p = ((cpu.r[0] as u16 as i16) as i32) * ((rhs as u16 as i16) as i32);
            cpu.r[0] = (cpu.r[0] & !0xffff) | ((p as u16) as u64);
            cpu.r[2] = (cpu.r[2] & !0xffff) | (((p >> 16) as u16) as u64);
            u32::from(p != (p as i16 as i32))
        }
        (4, false) => {
            let p = (cpu.r[0] & 0xffff_ffff) * (rhs & 0xffff_ffff);
            cpu.r[0] = p & 0xffff_ffff;
            cpu.r[2] = p >> 32;
            u32::from(cpu.r[2] != 0)
        }
        (4, true) => {
            let p = ((cpu.r[0] as u32 as i32) as i64) * ((rhs as u32 as i32) as i64);
            cpu.r[0] = (p as u32) as u64;
            cpu.r[2] = ((p >> 32) as u32) as u64;
            u32::from(p != (p as i32 as i64))
        }
        (8, false) => {
            let p = (cpu.r[0] as u128) * (rhs as u128);
            cpu.r[0] = p as u64;
            cpu.r[2] = (p >> 64) as u64;
            u32::from(cpu.r[2] != 0)
        }
        (8, true) => {
            let p = ((cpu.r[0] as i64) as i128) * ((rhs as i64) as i128);
            cpu.r[0] = p as u64;
            cpu.r[2] = (p >> 64) as u64;
            u32::from(p != (p as i64 as i128))
        }
        _ => 0,
    }
}

/// Build a Cranelift `TargetIsa` for `aarch64-linux-android` (used for on-host ARM64 cross-verification).
pub fn aarch64_android_isa() -> &'static dyn cranelift_codegen::isa::TargetIsa {
    static ISA: OnceLock<std::sync::Arc<dyn cranelift_codegen::isa::TargetIsa>> = OnceLock::new();
    ISA.get_or_init(|| {
        let mut fb = settings::builder();
        fb.set("opt_level", "speed").unwrap();
        fb.set("is_pic", "false").unwrap();
        let triple: target_lexicon::Triple = "aarch64-linux-android".parse().unwrap();
        let mut isa_builder = cranelift_codegen::isa::lookup(triple).expect("aarch64 isa missing");
        let _ = isa_builder.enable("has_lse");
        let flags = settings::Flags::new(fb);
        isa_builder.finish(flags).expect("failed to build aarch64 TargetIsa")
    })
    .as_ref()
}

pub fn host_isa() -> &'static dyn cranelift_codegen::isa::TargetIsa {
    static ISA: OnceLock<std::sync::Arc<dyn cranelift_codegen::isa::TargetIsa>> = OnceLock::new();
    ISA.get_or_init(|| {
        let mut fb = settings::builder();
        fb.set("opt_level", "speed").unwrap();
        // `is_pic = false` keeps internal branches PC-relative while emitting exact
        // `Reloc::Abs8` 8-byte helper slots for colocated=false symbols (ASLR-safe disk cache).
        fb.set("is_pic", "false").unwrap();
        #[allow(unused_mut)]
        let mut isa_builder = cranelift_codegen::isa::lookup(target_lexicon::Triple::host())
            .expect("unsupported host arch");
        #[cfg(target_arch = "x86_64")]
        {
            let _ = isa_builder.enable("has_ssse3");
            let _ = isa_builder.enable("has_sse41");
            let _ = isa_builder.enable("has_popcnt");
        }
        #[cfg(target_arch = "aarch64")]
        {
            if aarch64_has_lse() {
                let _ = isa_builder.enable("has_lse");
            }
        }
        let flags = settings::Flags::new(fb);
        isa_builder
            .finish(flags)
            .expect("failed to build host TargetIsa")
    })
    .as_ref()
}

#[inline]
pub(crate) fn mf_trusted() -> MachMemFlags {
    MachMemFlags::trusted()
}

/// Unaligned non-trapping flags for 128-bit XMM loads/stores in `SeCpu.xmm` (offset 152 is 8-byte aligned).
#[inline]
pub(crate) fn mf_xmm() -> MachMemFlags {
    MachMemFlags::new().with_notrap()
}

/// Map an iced-x86 GPR to `(reg_index 0..16, width_bytes 1|2|4|8, is_high_byte)`.
pub(crate) fn gpr_info(reg: Register) -> Option<(usize, u32, bool)> {
    use Register::*;
    Some(match reg {
        RAX => (0, 8, false), EAX => (0, 4, false), AX => (0, 2, false), AL => (0, 1, false), AH => (0, 1, true),
        RCX => (1, 8, false), ECX => (1, 4, false), CX => (1, 2, false), CL => (1, 1, false), CH => (1, 1, true),
        RDX => (2, 8, false), EDX => (2, 4, false), DX => (2, 2, false), DL => (2, 1, false), DH => (2, 1, true),
        RBX => (3, 8, false), EBX => (3, 4, false), BX => (3, 2, false), BL => (3, 1, false), BH => (3, 1, true),
        RSP => (4, 8, false), ESP => (4, 4, false), SP => (4, 2, false), SPL => (4, 1, false),
        RBP => (5, 8, false), EBP => (5, 4, false), BP => (5, 2, false), BPL => (5, 1, false),
        RSI => (6, 8, false), ESI => (6, 4, false), SI => (6, 2, false), SIL => (6, 1, false),
        RDI => (7, 8, false), EDI => (7, 4, false), DI => (7, 2, false), DIL => (7, 1, false),
        R8 => (8, 8, false), R8D => (8, 4, false), R8W => (8, 2, false), R8L => (8, 1, false),
        R9 => (9, 8, false), R9D => (9, 4, false), R9W => (9, 2, false), R9L => (9, 1, false),
        R10 => (10, 8, false), R10D => (10, 4, false), R10W => (10, 2, false), R10L => (10, 1, false),
        R11 => (11, 8, false), R11D => (11, 4, false), R11W => (11, 2, false), R11L => (11, 1, false),
        R12 => (12, 8, false), R12D => (12, 4, false), R12W => (12, 2, false), R12L => (12, 1, false),
        R13 => (13, 8, false), R13D => (13, 4, false), R13W => (13, 2, false), R13L => (13, 1, false),
        R14 => (14, 8, false), R14D => (14, 4, false), R14W => (14, 2, false), R14L => (14, 1, false),
        R15 => (15, 8, false), R15D => (15, 4, false), R15W => (15, 2, false), R15L => (15, 1, false),
        _ => return Option::None,
    })
}

pub(crate) fn xmm_index(reg: Register) -> Option<usize> {
    use Register::*;
    Some(match reg {
        XMM0 => 0, XMM1 => 1, XMM2 => 2, XMM3 => 3,
        XMM4 => 4, XMM5 => 5, XMM6 => 6, XMM7 => 7,
        XMM8 => 8, XMM9 => 9, XMM10 => 10, XMM11 => 11,
        XMM12 => 12, XMM13 => 13, XMM14 => 14, XMM15 => 15,
        _ => return Option::None,
    })
}

pub(crate) struct Lowerer<'a, 'b> {
    pub(crate) b: &'a mut FunctionBuilder<'b>,
    pub(crate) cpu: Value,
    pub(crate) regs: [Variable; 16],
    pub(crate) xmms: [Variable; 16],
    pub(crate) cf: Variable,
    pub(crate) zf: Variable,
    pub(crate) sf: Variable,
    pub(crate) of: Variable,
    pub(crate) pf: Variable,
    pub(crate) af: Variable,
    pub(crate) df: Variable,
    pub(crate) blocks: HashMap<u64, Block>,
    pub(crate) identity_mem: bool,
    pub(crate) arm_tso: bool,
    pub(crate) cur_live_flags: u32,
    pub(crate) entry_pc: u64,
    pub(crate) insn_count: usize,
    pub(crate) usage: FunctionUsage,
    pub(crate) helper_gvs: [Option<GlobalValue>; HELPER_COUNT],
    // Cached Cranelift SigRefs for helper calls
    pub(crate) sig_load_u64: cranelift_codegen::ir::SigRef,
    pub(crate) sig_store_u64: cranelift_codegen::ir::SigRef,
    pub(crate) sig_load_xmm: cranelift_codegen::ir::SigRef,
    pub(crate) sig_store_xmm: cranelift_codegen::ir::SigRef,
    pub(crate) sig_call_guest: cranelift_codegen::ir::SigRef,
    pub(crate) sig_finish_direct: cranelift_codegen::ir::SigRef,
    pub(crate) sig_tail_guest: cranelift_codegen::ir::SigRef,
    pub(crate) sig_cpu_i32: cranelift_codegen::ir::SigRef,
    pub(crate) sig_poll: cranelift_codegen::ir::SigRef,
    pub(crate) sig_cmpxchg: cranelift_codegen::ir::SigRef,
    pub(crate) sig_xadd: cranelift_codegen::ir::SigRef,
    pub(crate) sig_idiv: cranelift_codegen::ir::SigRef,
    pub(crate) sig_mul128: cranelift_codegen::ir::SigRef,
    pub(crate) sig_rep: cranelift_codegen::ir::SigRef,
    pub(crate) sig_x87: cranelift_codegen::ir::SigRef,
    pub(crate) sig_x87_4: cranelift_codegen::ir::SigRef,
    pub(crate) sig_unsupported: cranelift_codegen::ir::SigRef,
}

impl<'a, 'b> Lowerer<'a, 'b> {
    pub(crate) fn helper_ptr(&mut self, id: HelperId) -> Value {
        let idx = id as usize;
        let gv = if let Some(existing) = self.helper_gvs[idx] {
            existing
        } else {
            let uref = self.b.func.declare_imported_user_function(UserExternalName::new(0, id as u32));
            let gv = self.b.func.create_global_value(GlobalValueData::Symbol {
                name: ExternalName::user(uref),
                offset: 0i64.into(),
                colocated: false,
                tls: false,
            });
            self.helper_gvs[idx] = Some(gv);
            gv
        };
        self.b.ins().symbol_value(types::I64, gv)
    }

    #[inline]
    pub(crate) fn and_imm(&mut self, v: Value, mask: u64) -> Value {
        let m = self.b.ins().iconst(types::I64, mask as i64);
        self.b.ins().band(v, m)
    }

    pub(crate) fn load_state_from_cpu(&mut self) {
        self.load_state_from_cpu_ex(self.usage.uses_flags);
    }

    pub(crate) fn load_xmms_from_cpu_mask(&mut self, mask: u16) {
        if !self.identity_mem || mask == 0 {
            return;
        }
        let mf = mf_xmm();
        for i in 0..16 {
            if (mask & (1u16 << i)) != 0 {
                let v = self.b.ins().load(types::I64X2, mf, self.cpu, Self::xmm_offset(i));
                self.b.def_var(self.xmms[i], v);
            }
        }
    }

    pub(crate) fn load_xmms_from_cpu(&mut self) {
        self.load_xmms_from_cpu_mask(self.usage.used_xmms);
    }

    pub(crate) fn flush_xmms_to_cpu_mask(&mut self, mask: u16) {
        if !self.identity_mem || mask == 0 {
            return;
        }
        let mf = mf_xmm();
        for i in 0..16 {
            if (mask & (1u16 << i)) != 0 {
                let v = self.b.use_var(self.xmms[i]);
                self.b.ins().store(mf, v, self.cpu, Self::xmm_offset(i));
            }
        }
    }

    pub(crate) fn flush_xmms_to_cpu(&mut self) {
        self.flush_xmms_to_cpu_mask(self.usage.written_xmms);
    }

    pub(crate) fn load_state_from_cpu_masked(&mut self, gpr_mask: u16, xmm_mask: u16, load_flags: bool) {
        let mf = mf_trusted();
        for i in 0..16 {
            if (gpr_mask & (1u16 << i)) != 0 {
                let v = self.b.ins().load(types::I64, mf, self.cpu, (i * 8) as i32);
                self.b.def_var(self.regs[i], v);
            }
        }
        self.load_xmms_from_cpu_mask(xmm_mask);
        if load_flags && self.usage.uses_flags {
            let fl = self.b.ins().load(types::I64, mf, self.cpu, 136);
            let extract = |b: &mut FunctionBuilder, fl: Value, mask: u64| -> Value {
                let masked = b.ins().band_imm(fl, mask as i64);
                b.ins().icmp_imm(IntCC::NotEqual, masked, 0)
            };
            let v_cf = extract(self.b, fl, FLAG_CF);
            let v_zf = extract(self.b, fl, FLAG_ZF);
            let v_sf = extract(self.b, fl, FLAG_SF);
            let v_of = extract(self.b, fl, FLAG_OF);
            let v_pf = extract(self.b, fl, FLAG_PF);
            let v_af = extract(self.b, fl, FLAG_AF);
            let v_df = extract(self.b, fl, FLAG_DF);
            self.b.def_var(self.cf, v_cf);
            self.b.def_var(self.zf, v_zf);
            self.b.def_var(self.sf, v_sf);
            self.b.def_var(self.of, v_of);
            self.b.def_var(self.pf, v_pf);
            self.b.def_var(self.af, v_af);
            self.b.def_var(self.df, v_df);
        }
    }

    pub(crate) fn emit_return(&mut self, rc: Value) {
        self.b.ins().return_(&[rc]);
    }

    pub(crate) fn load_state_entry(&mut self) {
        self.load_state_from_cpu_masked(self.usage.used_gprs, self.usage.used_xmms, self.usage.uses_flags);
    }

    pub(crate) fn load_state_from_cpu_ex(&mut self, load_flags: bool) {
        self.load_state_from_cpu_masked(self.usage.used_gprs, self.usage.used_xmms, load_flags);
    }

    pub(crate) fn flush_state_to_cpu(&mut self) {
        self.flush_state_to_cpu_ex(self.usage.writes_flags);
    }

    pub(crate) fn flush_state_for_call_or_ret(&mut self) {
        let flush_flags = self.usage.writes_flags && (!self.identity_mem || self.usage.writes_df);
        self.flush_state_to_cpu_ex(flush_flags);
    }

    pub(crate) fn flush_state_to_cpu_ex(&mut self, flush_flags: bool) {
        self.flush_state_to_cpu_masked(self.usage.written_gprs, self.usage.written_xmms, flush_flags);
    }

    pub(crate) fn flush_state_to_cpu_masked(&mut self, gpr_mask: u16, xmm_mask: u16, flush_flags: bool) {
        let mf = mf_trusted();
        for i in 0..16 {
            if (gpr_mask & (1u16 << i)) != 0 {
                let v = self.b.use_var(self.regs[i]);
                self.b.ins().store(mf, v, self.cpu, (i * 8) as i32);
            }
        }
        self.flush_xmms_to_cpu_mask(xmm_mask);
        if flush_flags {
            let mut fl = self.b.ins().iconst(types::I64, 2); // reserved bit 1 always set
            let flags_bits = [
                (self.cf, 0i64),
                (self.pf, 2i64),
                (self.af, 4i64),
                (self.zf, 6i64),
                (self.sf, 7i64),
                (self.df, 10i64),
                (self.of, 11i64),
            ];
            for (var, shift) in flags_bits {
                let bit = self.b.use_var(var);
                let ext = self.b.ins().uextend(types::I64, bit);
                let shifted = if shift == 0 { ext } else { self.b.ins().ishl_imm(ext, shift) };
                fl = self.b.ins().bor(fl, shifted);
            }
            self.b.ins().store(mf, fl, self.cpu, 136);
            let def = self.b.ins().iconst(types::I64, FLAG_ARITH as i64);
            self.b.ins().store(mf, def, self.cpu, 144);
        }
    }

    pub(crate) fn read_gpr(&mut self, reg: Register) -> Value {
        let Some((idx, width, hi)) = gpr_info(reg) else {
            let seg_val: Option<i64> = match reg {
                Register::CS => Some(0x33),
                Register::DS | Register::ES | Register::SS | Register::GS => Some(0x2B),
                Register::FS => Some(0x53),
                _ => None,
            };
            if let Some(sv) = seg_val {
                return self.b.ins().iconst(types::I64, sv);
            }
            panic!("read_gpr called on non-GPR register {reg:?}");
        };
        assert!(
            (self.usage.used_gprs & (1u16 << idx)) != 0,
            "GPR r{idx} read without being in FunctionUsage.used_gprs"
        );
        let full = self.b.use_var(self.regs[idx]);
        if hi {
            let sh = self.b.ins().ushr_imm(full, 8);
            self.b.ins().band_imm(sh, 0xff)
        } else {
            match width {
                8 => full,
                4 => self.b.ins().band_imm(full, 0xffff_ffff),
                2 => self.b.ins().band_imm(full, 0xffff),
                1 => self.b.ins().band_imm(full, 0xff),
                _ => unreachable!(),
            }
        }
    }

    pub(crate) fn write_gpr(&mut self, reg: Register, val: Value) {
        let Some((idx, width, hi)) = gpr_info(reg) else {
            if matches!(reg, Register::CS | Register::DS | Register::ES | Register::FS | Register::GS | Register::SS) {
                return;
            }
            panic!("write_gpr called on non-GPR register {reg:?}");
        };
        assert!(
            (self.usage.used_gprs & (1u16 << idx)) != 0
                && (self.usage.written_gprs & (1u16 << idx)) != 0,
            "GPR r{idx} written without being in FunctionUsage.written_gprs"
        );
        let new_full = if hi {
            let old = self.b.use_var(self.regs[idx]);
            let cleared = self.b.ins().band_imm(old, !0xff00i64);
            let lo8 = self.b.ins().band_imm(val, 0xff);
            let sh = self.b.ins().ishl_imm(lo8, 8);
            self.b.ins().bor(cleared, sh)
        } else {
            match width {
                8 => val,
                // x86-64 rule: 32-bit writes zero-extend to 64 bits!
                4 => self.b.ins().band_imm(val, 0xffff_ffff),
                2 => {
                    let old = self.b.use_var(self.regs[idx]);
                    let cleared = self.b.ins().band_imm(old, !0xffffi64);
                    let lo = self.b.ins().band_imm(val, 0xffff);
                    self.b.ins().bor(cleared, lo)
                }
                1 => {
                    let old = self.b.use_var(self.regs[idx]);
                    let cleared = self.b.ins().band_imm(old, !0xffi64);
                    let lo = self.b.ins().band_imm(val, 0xff);
                    self.b.ins().bor(cleared, lo)
                }
                _ => unreachable!(),
            }
        };
        self.b.def_var(self.regs[idx], new_full);
    }

    pub(crate) fn effective_addr(&mut self, ins: &Instruction) -> Value {
        let mut acc: Option<Value> = None;
        let base = ins.memory_base();
        if base == Register::RIP {
            acc = Some(self.b.ins().iconst(types::I64, ins.memory_displacement64() as i64));
        } else if base != Register::None {
            let bv = self.read_gpr(base);
            acc = Some(bv);
            let idx = ins.memory_index();
            if idx != Register::None {
                let mut iv = self.read_gpr(idx);
                let scale = ins.memory_index_scale();
                if scale > 1 {
                    let sh = scale.trailing_zeros() as i64;
                    iv = self.b.ins().ishl_imm(iv, sh);
                }
                acc = Some(self.b.ins().iadd(acc.unwrap(), iv));
            }
            let disp = ins.memory_displacement64() as i64;
            if disp != 0 {
                acc = Some(self.b.ins().iadd_imm(acc.unwrap(), disp));
            }
        } else {
            let idx = ins.memory_index();
            if idx != Register::None {
                let mut iv = self.read_gpr(idx);
                let scale = ins.memory_index_scale();
                if scale > 1 {
                    let sh = scale.trailing_zeros() as i64;
                    iv = self.b.ins().ishl_imm(iv, sh);
                }
                acc = Some(iv);
            }
            let disp = ins.memory_displacement64() as i64;
            acc = Some(match acc {
                Some(v) if disp != 0 => self.b.ins().iadd_imm(v, disp),
                Some(v) => v,
                None => self.b.ins().iconst(types::I64, disp),
            });
        }
        let mut addr = acc.unwrap();
        if ins.segment_prefix() == Register::GS {
            let gs = self.b.ins().load(types::I64, mf_trusted(), self.cpu, 464);
            addr = self.b.ins().iadd(addr, gs);
        } else if ins.segment_prefix() == Register::FS {
            let fs = self.b.ins().load(types::I64, mf_trusted(), self.cpu, 6704);
            addr = self.b.ins().iadd(addr, fs);
        }
        addr
    }

    #[inline]
    fn is_stack_or_rip(ins: &Instruction) -> bool {
        matches!(ins.memory_base(), Register::RSP | Register::RBP | Register::RIP)
            || ins.segment_prefix() == Register::FS
    }

    pub(crate) fn mem_load(&mut self, addr: Value, size: u32) -> Value {
        self.mem_load_ex(addr, size, false)
    }

    pub(crate) fn mem_load_ex(&mut self, addr: Value, size: u32, ordered_arm_tso: bool) -> Value {
        if self.identity_mem {
            if self.arm_tso && ordered_arm_tso {
                let ty = match size {
                    1 => types::I8,
                    2 => types::I16,
                    4 => types::I32,
                    8 => types::I64,
                    _ => unreachable!(),
                };
                if size == 1 {
                    let v = self.b.ins().atomic_load(ty, MachMemFlags::new(), addr);
                    return self.b.ins().uextend(types::I64, v);
                }
                let mask_v = self.and_imm(addr, (size - 1) as u64);
                let aligned = self.b.ins().icmp_imm(IntCC::Equal, mask_v, 0);
                let fast_blk = self.b.create_block();
                let slow_blk = self.b.create_block();
                let merge_blk = self.b.create_block();
                self.b.append_block_param(merge_blk, types::I64);
                self.b.ins().brif(aligned, fast_blk, &[], slow_blk, &[]);

                self.b.switch_to_block(fast_blk);
                let fv = self.b.ins().atomic_load(ty, MachMemFlags::new(), addr);
                let fv64 = if size == 8 { fv } else { self.b.ins().uextend(types::I64, fv) };
                self.b.ins().jump(merge_blk, &[fv64.into()]);
                self.b.seal_block(fast_blk);

                self.b.switch_to_block(slow_blk);
                self.b.ins().fence();
                let sv = self.b.ins().load(ty, MachMemFlags::new(), addr, 0);
                self.b.ins().fence();
                let sv64 = if size == 8 { sv } else { self.b.ins().uextend(types::I64, sv) };
                self.b.ins().jump(merge_blk, &[sv64.into()]);
                self.b.seal_block(slow_blk);

                self.b.switch_to_block(merge_blk);
                self.b.seal_block(merge_blk);
                return self.b.block_params(merge_blk)[0];
            }
            let mf = MachMemFlags::new();
            return match size {
                1 => {
                    let v = self.b.ins().load(types::I8, mf, addr, 0);
                    self.b.ins().uextend(types::I64, v)
                }
                2 => {
                    let v = self.b.ins().load(types::I16, mf, addr, 0);
                    self.b.ins().uextend(types::I64, v)
                }
                4 => {
                    let v = self.b.ins().load(types::I32, mf, addr, 0);
                    self.b.ins().uextend(types::I64, v)
                }
                8 => self.b.ins().load(types::I64, mf, addr, 0),
                _ => panic!("mem_load_ex unsupported size={size}"),
            };
        }
        let fn_addr = self.helper_ptr(HelperId::LoadU64);
        let sz = self.b.ins().iconst(types::I32, size as i64);
        let call = self.b.ins().call_indirect(self.sig_load_u64, fn_addr, &[self.cpu, addr, sz]);
        self.b.inst_results(call)[0]
    }

    pub(crate) fn mem_store(&mut self, addr: Value, val: Value, size: u32) {
        self.mem_store_ex(addr, val, size, false)
    }

    pub(crate) fn mem_store_ex(&mut self, addr: Value, val: Value, size: u32, ordered_arm_tso: bool) {
        if self.identity_mem {
            if self.arm_tso && ordered_arm_tso {
                let (ty, v_ty) = match size {
                    1 => (types::I8, self.b.ins().ireduce(types::I8, val)),
                    2 => (types::I16, self.b.ins().ireduce(types::I16, val)),
                    4 => (types::I32, self.b.ins().ireduce(types::I32, val)),
                    8 => (types::I64, val),
                    _ => unreachable!(),
                };
                if size == 1 {
                    let _ = ty;
                    self.b.ins().atomic_store(MachMemFlags::new(), v_ty, addr);
                    return;
                }
                let _ = ty;
                let mask_v = self.and_imm(addr, (size - 1) as u64);
                let aligned = self.b.ins().icmp_imm(IntCC::Equal, mask_v, 0);
                let fast_blk = self.b.create_block();
                let slow_blk = self.b.create_block();
                let merge_blk = self.b.create_block();
                self.b.ins().brif(aligned, fast_blk, &[], slow_blk, &[]);

                self.b.switch_to_block(fast_blk);
                self.b.ins().atomic_store(MachMemFlags::new(), v_ty, addr);
                self.b.ins().jump(merge_blk, &[]);
                self.b.seal_block(fast_blk);

                self.b.switch_to_block(slow_blk);
                self.b.ins().fence();
                self.b.ins().store(MachMemFlags::new(), v_ty, addr, 0);
                self.b.ins().fence();
                self.b.ins().jump(merge_blk, &[]);
                self.b.seal_block(slow_blk);

                self.b.switch_to_block(merge_blk);
                self.b.seal_block(merge_blk);
                return;
            }
            let mf = MachMemFlags::new();
            match size {
                1 => {
                    let v = self.b.ins().ireduce(types::I8, val);
                    self.b.ins().store(mf, v, addr, 0);
                }
                2 => {
                    let v = self.b.ins().ireduce(types::I16, val);
                    self.b.ins().store(mf, v, addr, 0);
                }
                4 => {
                    let v = self.b.ins().ireduce(types::I32, val);
                    self.b.ins().store(mf, v, addr, 0);
                }
                8 => {
                    self.b.ins().store(mf, val, addr, 0);
                }
                _ => panic!("mem_store_ex unsupported size={size}"),
            }
            return;
        }
        let fn_addr = self.helper_ptr(HelperId::StoreU64);
        let sz = self.b.ins().iconst(types::I32, size as i64);
        self.b.ins().call_indirect(self.sig_store_u64, fn_addr, &[self.cpu, addr, val, sz]);
    }

    pub(crate) fn op_size(&self, ins: &Instruction, op: u32) -> u32 {
        match ins.op_kind(op) {
            OpKind::Register => {
                let r = ins.op_register(op);
                if let Some((_, w, _)) = gpr_info(r) {
                    w
                } else if matches!(r, Register::CS | Register::DS | Register::ES | Register::FS | Register::GS | Register::SS) {
                    2
                } else if matches!(r, Register::MM0 | Register::MM1 | Register::MM2 | Register::MM3 | Register::MM4 | Register::MM5 | Register::MM6 | Register::MM7) {
                    8
                } else {
                    16
                }
            }
            OpKind::Memory => ins.memory_size().size() as u32,
            OpKind::Immediate8 | OpKind::Immediate8to16 | OpKind::Immediate8to32 | OpKind::Immediate8to64 => 8,
            OpKind::Immediate16 => 2,
            OpKind::Immediate32 | OpKind::Immediate32to64 => 4,
            OpKind::Immediate64 => 8,
            _ => 8,
        }
    }

    pub(crate) fn read_op(&mut self, ins: &Instruction, op: u32, width: u32) -> Value {
        match ins.op_kind(op) {
            OpKind::Register => self.read_gpr(ins.op_register(op)),
            OpKind::Memory => {
                let a = self.effective_addr(ins);
                self.mem_load_ex(a, width, !Self::is_stack_or_rip(ins))
            }
            OpKind::Immediate8 => self.b.ins().iconst(types::I64, ins.immediate8() as i64),
            OpKind::Immediate16 => self.b.ins().iconst(types::I64, ins.immediate16() as i64),
            OpKind::Immediate32 => self.b.ins().iconst(types::I64, ins.immediate32() as i64),
            OpKind::Immediate64 => self.b.ins().iconst(types::I64, ins.immediate64() as i64),
            OpKind::Immediate8to16 => self.b.ins().iconst(types::I64, (ins.immediate8to16() as u16) as i64),
            OpKind::Immediate8to32 => self.b.ins().iconst(types::I64, (ins.immediate8to32() as u32) as i64),
            OpKind::Immediate8to64 => self.b.ins().iconst(types::I64, ins.immediate8to64()),
            OpKind::Immediate32to64 => self.b.ins().iconst(types::I64, ins.immediate32to64()),
            _ => self.b.ins().iconst(types::I64, 0),
        }
    }

    pub(crate) fn write_op(&mut self, ins: &Instruction, op: u32, val: Value, width: u32) {
        match ins.op_kind(op) {
            OpKind::Register => self.write_gpr(ins.op_register(op), val),
            OpKind::Memory => {
                let a = self.effective_addr(ins);
                self.mem_store_ex(a, val, width, !Self::is_stack_or_rip(ins));
            }
            _ => {}
        }
    }

    pub(crate) fn mask_width(&mut self, v: Value, width: u32) -> Value {
        match width {
            8 => v,
            4 => self.b.ins().band_imm(v, 0xffff_ffff),
            2 => self.b.ins().band_imm(v, 0xffff),
            1 => self.b.ins().band_imm(v, 0xff),
            _ => v,
        }
    }

    fn sign_extend_from(&mut self, v: Value, from_bytes: u32) -> Value {
        match from_bytes {
            8 => v,
            4 => {
                let r = self.b.ins().ireduce(types::I32, v);
                self.b.ins().sextend(types::I64, r)
            }
            2 => {
                let r = self.b.ins().ireduce(types::I16, v);
                self.b.ins().sextend(types::I64, r)
            }
            1 => {
                let r = self.b.ins().ireduce(types::I8, v);
                self.b.ins().sextend(types::I64, r)
            }
            _ => v,
        }
    }

    fn set_zsp_flags(&mut self, res: Value, width: u32) {
        let live = self.cur_live_flags;
        if (live & (RflagsBits::ZF | RflagsBits::SF | RflagsBits::PF)) == 0 {
            return;
        }
        let m = self.mask_width(res, width);
        if (live & RflagsBits::ZF) != 0 {
            let z8 = self.b.ins().icmp_imm(IntCC::Equal, m, 0);
            self.b.def_var(self.zf, z8);
        }
        if (live & RflagsBits::SF) != 0 {
            let sign_shift = (width * 8 - 1) as i64;
            let s = self.b.ins().ushr_imm(m, sign_shift);
            let s1 = self.b.ins().band_imm(s, 1);
            let s8 = self.b.ins().ireduce(types::I8, s1);
            self.b.def_var(self.sf, s8);
        }
        if (live & RflagsBits::PF) != 0 {
            // PF: even parity of low 8 bits (only emitted when PF is actually live!)
            let lo8 = self.b.ins().ireduce(types::I8, m);
            let pc = self.b.ins().popcnt(lo8);
            let odd = self.b.ins().band_imm(pc, 1);
            let even = self.b.ins().bxor_imm(odd, 1);
            self.b.def_var(self.pf, even);
        }
    }

    fn set_logic_flags(&mut self, res: Value, width: u32) {
        let live = self.cur_live_flags;
        if live == 0 {
            return;
        }
        self.set_zsp_flags(res, width);
        if (live & (RflagsBits::CF | RflagsBits::OF | RflagsBits::AF)) != 0 {
            let zero = self.b.ins().iconst(types::I8, 0);
            if (live & RflagsBits::CF) != 0 { self.b.def_var(self.cf, zero); }
            if (live & RflagsBits::OF) != 0 { self.b.def_var(self.of, zero); }
            if (live & RflagsBits::AF) != 0 { self.b.def_var(self.af, zero); }
        }
    }

    fn set_add_flags(&mut self, lhs: Value, rhs: Value, res: Value, width: u32, set_cf: bool) {
        let live = self.cur_live_flags;
        let need_cf = set_cf && (live & RflagsBits::CF) != 0;
        let need_of = (live & RflagsBits::OF) != 0;
        let need_af = (live & RflagsBits::AF) != 0;
        let need_zsp = (live & (RflagsBits::ZF | RflagsBits::SF | RflagsBits::PF)) != 0;
        if !need_cf && !need_of && !need_af && !need_zsp {
            return;
        }
        let r = self.mask_width(res, width);
        if need_zsp {
            self.set_zsp_flags(r, width);
        }
        if !need_cf && !need_of && !need_af {
            return;
        }
        let a = self.mask_width(lhs, width);
        if need_cf {
            let c8 = self.b.ins().icmp(IntCC::UnsignedLessThan, r, a);
            self.b.def_var(self.cf, c8);
        }
        if need_of || need_af {
            let b = self.mask_width(rhs, width);
            let ab = self.b.ins().bxor(a, b);
            if need_of {
                // OF = ((~(a ^ b)) & (a ^ r)) >> (bits - 1)
                let nab = self.b.ins().bnot(ab);
                let ar = self.b.ins().bxor(a, r);
                let ov = self.b.ins().band(nab, ar);
                let ovs = self.b.ins().ushr_imm(ov, (width * 8 - 1) as i64);
                let ov1 = self.b.ins().band_imm(ovs, 1);
                let ov8 = self.b.ins().ireduce(types::I8, ov1);
                self.b.def_var(self.of, ov8);
            }
            if need_af {
                // AF = ((a ^ b ^ r) >> 4) & 1
                let t = self.b.ins().bxor(ab, r);
                let ts = self.b.ins().ushr_imm(t, 4);
                let t1 = self.b.ins().band_imm(ts, 1);
                let t8 = self.b.ins().ireduce(types::I8, t1);
                self.b.def_var(self.af, t8);
            }
        }
    }

    fn set_sub_flags(&mut self, lhs: Value, rhs: Value, res: Value, width: u32, set_cf: bool) {
        let live = self.cur_live_flags;
        let need_cf = set_cf && (live & RflagsBits::CF) != 0;
        let need_of = (live & RflagsBits::OF) != 0;
        let need_af = (live & RflagsBits::AF) != 0;
        let need_zsp = (live & (RflagsBits::ZF | RflagsBits::SF | RflagsBits::PF)) != 0;
        if !need_cf && !need_of && !need_af && !need_zsp {
            return;
        }
        let r = self.mask_width(res, width);
        if need_zsp {
            self.set_zsp_flags(r, width);
        }
        if !need_cf && !need_of && !need_af {
            return;
        }
        let a = self.mask_width(lhs, width);
        let b = self.mask_width(rhs, width);
        if need_cf {
            let c8 = self.b.ins().icmp(IntCC::UnsignedLessThan, a, b);
            self.b.def_var(self.cf, c8);
        }
        if need_of || need_af {
            let ab = self.b.ins().bxor(a, b);
            if need_of {
                // OF = ((a ^ b) & (a ^ r)) >> (bits - 1)
                let ar = self.b.ins().bxor(a, r);
                let ov = self.b.ins().band(ab, ar);
                let ovs = self.b.ins().ushr_imm(ov, (width * 8 - 1) as i64);
                let ov1 = self.b.ins().band_imm(ovs, 1);
                let ov8 = self.b.ins().ireduce(types::I8, ov1);
                self.b.def_var(self.of, ov8);
            }
            if need_af {
                let t = self.b.ins().bxor(ab, r);
                let ts = self.b.ins().ushr_imm(t, 4);
                let t1 = self.b.ins().band_imm(ts, 1);
                let t8 = self.b.ins().ireduce(types::I8, t1);
                self.b.def_var(self.af, t8);
            }
        }
    }

    /// Evaluate an x86 condition code (0..15) returning I8 (0 or 1).
    fn eval_cc(&mut self, cc: u8) -> Value {
        let one = self.b.ins().iconst(types::I8, 1);
        match cc {
            0 => self.b.use_var(self.of),                                            // O
            1 => { let v = self.b.use_var(self.of); self.b.ins().bxor(v, one) }      // NO
            2 => self.b.use_var(self.cf),                                            // B/C/NAE
            3 => { let v = self.b.use_var(self.cf); self.b.ins().bxor(v, one) }      // AE/NB/NC
            4 => self.b.use_var(self.zf),                                            // E/Z
            5 => { let v = self.b.use_var(self.zf); self.b.ins().bxor(v, one) }      // NE/NZ
            6 => { let c = self.b.use_var(self.cf); let z = self.b.use_var(self.zf); self.b.ins().bor(c, z) } // BE/NA
            7 => { let c = self.b.use_var(self.cf); let z = self.b.use_var(self.zf); let o = self.b.ins().bor(c, z); self.b.ins().bxor(o, one) } // A/NBE
            8 => self.b.use_var(self.sf),                                            // S
            9 => { let v = self.b.use_var(self.sf); self.b.ins().bxor(v, one) }      // NS
            10 => self.b.use_var(self.pf),                                           // P/PE
            11 => { let v = self.b.use_var(self.pf); self.b.ins().bxor(v, one) }     // NP/PO
            12 => { let s = self.b.use_var(self.sf); let o = self.b.use_var(self.of); self.b.ins().bxor(s, o) } // L/NGE
            13 => { let s = self.b.use_var(self.sf); let o = self.b.use_var(self.of); let x = self.b.ins().bxor(s, o); self.b.ins().bxor(x, one) } // GE/NL
            14 => { let s = self.b.use_var(self.sf); let o = self.b.use_var(self.of); let x = self.b.ins().bxor(s, o); let z = self.b.use_var(self.zf); self.b.ins().bor(x, z) } // LE/NG
            15 => { let s = self.b.use_var(self.sf); let o = self.b.use_var(self.of); let x = self.b.ins().bxor(s, o); let z = self.b.use_var(self.zf); let oz = self.b.ins().bor(x, z); self.b.ins().bxor(oz, one) } // G/NLE
            _ => unreachable!(),
        }
    }

    fn mnemonic_cc(m: Mnemonic) -> Option<u8> {
        use Mnemonic::*;
        Some(match m {
            Jo | Cmovo | Seto => 0,
            Jno | Cmovno | Setno => 1,
            Jb | Cmovb | Setb => 2,
            Jae | Cmovae | Setae => 3,
            Je | Cmove | Sete => 4,
            Jne | Cmovne | Setne => 5,
            Jbe | Cmovbe | Setbe => 6,
            Ja | Cmova | Seta => 7,
            Js | Cmovs | Sets => 8,
            Jns | Cmovns | Setns => 9,
            Jp | Cmovp | Setp => 10,
            Jnp | Cmovnp | Setnp => 11,
            Jl | Cmovl | Setl => 12,
            Jge | Cmovge | Setge => 13,
            Jle | Cmovle | Setle => 14,
            Jg | Cmovg | Setg => 15,
            _ => return None,
        })
    }

    pub(crate) fn emit_tail(&mut self, target: Value) {
        self.emit_tail_ex(target, None, false);
    }

    pub(crate) fn emit_tail_ex(
        &mut self,
        target: Value,
        const_target: Option<u64>,
        allow_thunk_direct: bool,
    ) {
        self.flush_state_to_cpu();
        if self.identity_mem {
            // Direct inline tail-call for compact C++ thunks / tail-jump wrappers (<= 16 insns),
            // bounded by `c->call_depth < 32` (offset 456) to prevent host stack overflow.
            let try_direct = allow_thunk_direct
                && self.insn_count <= 16
                && const_target.map_or(true, |t| t != self.entry_pc && crate::is_guest_code_va(t));
            if try_direct {
                let slots_base = self.helper_ptr(HelperId::CodeTableSlots);
                let slot_addr = if let Some(t) = const_target {
                    let byte_off = (crate::arena::CodeTable::hash(t) as i64) * 16;
                    self.b.ins().iadd_imm(slots_base, byte_off)
                } else {
                    let mul_c = self.b.ins().iconst(types::I64, crate::arena::CODE_TABLE_HASH_MUL as i64);
                    let prod = self.b.ins().imul(target, mul_c);
                    let sh = self.b.ins().ushr_imm(prod, crate::arena::CODE_TABLE_HASH_SHIFT as i64);
                    let h = self.and_imm(sh, crate::arena::CODE_TABLE_MASK as u64);
                    let byte_off = self.b.ins().ishl_imm(h, 4);
                    self.b.ins().iadd(slots_base, byte_off)
                };
                let slot_k = self.b.ins().load(types::I64, mf_trusted(), slot_addr, 0);
                let slot_fn = self.b.ins().load(types::I64, mf_trusted(), slot_addr, 8);
                let depth = self.b.ins().load(types::I32, mf_trusted(), self.cpu, 456);
                let k_eq = self.b.ins().icmp(IntCC::Equal, slot_k, target);
                let fn_nz = self.b.ins().icmp_imm(IntCC::NotEqual, slot_fn, 0);
                // Direct C-ABI call only when tags == TAG_C_ABI (2) (not Dynarec 0, not EH 1/3)!
                let tag_bits = self.b.ins().band_imm(slot_fn, crate::arena::TAG_MASK as i64);
                let is_c_abi = self.b.ins().icmp_imm(IntCC::Equal, tag_bits, crate::arena::TAG_C_ABI as i64);
                let depth_ok = self.b.ins().icmp_imm(IntCC::UnsignedLessThan, depth, 32);
                let c1 = self.b.ins().band(k_eq, fn_nz);
                let c2 = self.b.ins().band(is_c_abi, depth_ok);
                let is_fast = self.b.ins().band(c1, c2);

                let fast_blk = self.b.create_block();
                let slow_blk = self.b.create_block();
                self.b.ins().brif(is_fast, fast_blk, &[], slow_blk, &[]);

                self.b.switch_to_block(fast_blk);
                let next_depth = self.b.ins().iadd_imm(depth, 1);
                self.b.ins().store(mf_trusted(), next_depth, self.cpu, 456);
                let clean_fn = self.b.ins().band_imm(slot_fn, !(crate::arena::TAG_MASK as i64));
                let call = self.b.ins().call_indirect(self.sig_cpu_i32, clean_fn, &[self.cpu]);
                let rc = self.b.inst_results(call)[0];
                self.b.ins().store(mf_trusted(), depth, self.cpu, 456);
                self.emit_return(rc);
                self.b.seal_block(fast_blk);

                self.b.switch_to_block(slow_blk);
                self.b.ins().store(mf_trusted(), target, self.cpu, 128);
                let rc = self.b.ins().iconst(types::I32, SE_TAIL_PENDING as i64);
                self.emit_return(rc);
                self.b.seal_block(slow_blk);
                return;
            }
            // Fast inline tail return: c->rip = target; return SE_TAIL_PENDING (0 helper call, 0 reloc!).
            self.b.ins().store(mf_trusted(), target, self.cpu, 128);
            let rc = self.b.ins().iconst(types::I32, SE_TAIL_PENDING as i64);
            self.emit_return(rc);
            return;
        }
        let fn_addr = self.helper_ptr(HelperId::TailGuest);
        let call = self.b.ins().call_indirect(self.sig_tail_guest, fn_addr, &[self.cpu, target]);
        let rc = self.b.inst_results(call)[0];
        self.emit_return(rc);
    }

    pub(crate) fn emit_call_ex(
        &mut self,
        target: Value,
        const_target: Option<u64>,
        resume_pc: u64,
        direct_code_call: bool,
    ) {
        if self.identity_mem {
            // Compact inline 1-slot lock-free CodeTable fast-path (works identically for both
            // compiled ARM64 callees and direct PLT host shims via shared `fn(*mut SeCpu)->i32` ABI!).
            let slots_base = self.helper_ptr(HelperId::CodeTableSlots);
            let slot_addr = if direct_code_call {
                if let Some(t) = const_target {
                    let byte_off = (crate::arena::CodeTable::hash(t) as i64) * 16;
                    self.b.ins().iadd_imm(slots_base, byte_off)
                } else {
                    let mul_c = self.b.ins().iconst(types::I64, crate::arena::CODE_TABLE_HASH_MUL as i64);
                    let prod = self.b.ins().imul(target, mul_c);
                    let sh = self.b.ins().ushr_imm(prod, crate::arena::CODE_TABLE_HASH_SHIFT as i64);
                    let h = self.and_imm(sh, crate::arena::CODE_TABLE_MASK as u64);
                    let byte_off = self.b.ins().ishl_imm(h, 4);
                    self.b.ins().iadd(slots_base, byte_off)
                }
            } else {
                let mul_c = self.b.ins().iconst(types::I64, crate::arena::CODE_TABLE_HASH_MUL as i64);
                let prod = self.b.ins().imul(target, mul_c);
                let sh = self.b.ins().ushr_imm(prod, crate::arena::CODE_TABLE_HASH_SHIFT as i64);
                let h = self.and_imm(sh, crate::arena::CODE_TABLE_MASK as u64);
                let byte_off = self.b.ins().ishl_imm(h, 4);
                self.b.ins().iadd(slots_base, byte_off)
            };

            let slot_k = self.b.ins().load(types::I64, mf_trusted(), slot_addr, 0);
            let slot_fn = self.b.ins().load(types::I64, mf_trusted(), slot_addr, 8);
            let k_eq = self.b.ins().icmp(IntCC::Equal, slot_k, target);
            let fn_nz = self.b.ins().icmp_imm(IntCC::NotEqual, slot_fn, 0);
            // Direct C-ABI call only when tags == TAG_C_ABI (2) (Dynarec 0 / EH 1/3 go via slow_blk -> invoke_jit)!
            let tag_bits = self.b.ins().band_imm(slot_fn, crate::arena::TAG_MASK as i64);
            let is_c_abi = self.b.ins().icmp_imm(IntCC::Equal, tag_bits, crate::arena::TAG_C_ABI as i64);
            let c1 = self.b.ins().band(k_eq, fn_nz);
            let is_fast = self.b.ins().band(c1, is_c_abi);

            let fast_blk = self.b.create_block();
            let slow_blk = self.b.create_block();
            let post_slow_blk = self.b.create_block();
            self.b.append_block_param(post_slow_blk, types::I32);
            let err_blk = self.b.create_block();
            self.b.append_block_param(err_blk, types::I32);
            let ok_blk = self.b.create_block();

            self.b.ins().brif(is_fast, fast_blk, &[], slow_blk, &[]);

            self.b.switch_to_block(fast_blk);
            let res_v = self.b.ins().iconst(types::I64, resume_pc as i64);
            let rsp = self.b.use_var(self.regs[4]);
            let nrsp = self.b.ins().iadd_imm(rsp, -8);
            self.b.ins().store(MachMemFlags::new(), res_v, nrsp, 0);
            self.b.def_var(self.regs[4], nrsp);
            self.flush_state_for_call_or_ret();
            let clean_fn = self.b.ins().band_imm(slot_fn, !(crate::arena::TAG_MASK as i64));
            let call = self.b.ins().call_indirect(self.sig_cpu_i32, clean_fn, &[self.cpu]);
            let rc = self.b.inst_results(call)[0];
            let rip_after = self.b.ins().load(types::I64, mf_trusted(), self.cpu, 128);
            let rc_ok = self.b.ins().icmp_imm(IntCC::Equal, rc, SE_OK as i64);
            let rip_ok = self.b.ins().icmp(IntCC::Equal, rip_after, res_v);
            let fast_done = self.b.ins().band(rc_ok, rip_ok);
            self.b.ins().brif(fast_done, ok_blk, &[], post_slow_blk, &[rc.into()]);
            self.b.seal_block(fast_blk);

            self.b.switch_to_block(post_slow_blk);
            let rc_in = self.b.block_params(post_slow_blk)[0];
            let fin_fn = self.helper_ptr(HelperId::FinishDirectCall);
            let res_v2 = self.b.ins().iconst(types::I64, resume_pc as i64);
            let call2 = self.b.ins().call_indirect(self.sig_finish_direct, fin_fn, &[self.cpu, rc_in, res_v2]);
            let rc2 = self.b.inst_results(call2)[0];
            let ok2 = self.b.ins().icmp_imm(IntCC::Equal, rc2, SE_OK as i64);
            self.b.ins().brif(ok2, ok_blk, &[], err_blk, &[rc2.into()]);
            self.b.seal_block(post_slow_blk);

            self.b.switch_to_block(slow_blk);
            self.flush_state_for_call_or_ret();
            let id = if direct_code_call {
                HelperId::CallNtDirect
            } else {
                HelperId::CallNtGuest
            };
            let fn_addr = self.helper_ptr(id);
            let res_s = self.b.ins().iconst(types::I64, resume_pc as i64);
            let call_s = self.b.ins().call_indirect(self.sig_call_guest, fn_addr, &[self.cpu, target, res_s]);
            let rc_s = self.b.inst_results(call_s)[0];
            let ok_s = self.b.ins().icmp_imm(IntCC::Equal, rc_s, SE_OK as i64);
            self.b.ins().brif(ok_s, ok_blk, &[], err_blk, &[rc_s.into()]);
            self.b.seal_block(slow_blk);

            self.b.switch_to_block(err_blk);
            let rc_err = self.b.block_params(err_blk)[0];
            self.emit_return(rc_err);
            self.b.seal_block(err_blk);

            self.b.switch_to_block(ok_blk);
            self.b.seal_block(ok_blk);
            let reload_flags = self.cur_live_flags != 0 || self.usage.writes_df;
            self.load_state_from_cpu_ex(reload_flags);
            return;
        }

        self.flush_state_for_call_or_ret();
        let fn_addr = self.helper_ptr(HelperId::CallGuest);
        let res = self.b.ins().iconst(types::I64, resume_pc as i64);
        let call = self.b.ins().call_indirect(self.sig_call_guest, fn_addr, &[self.cpu, target, res]);
        let rc = self.b.inst_results(call)[0];
        let ok_blk = self.b.create_block();
        let err_blk = self.b.create_block();
        let is_ok = self.b.ins().icmp_imm(IntCC::Equal, rc, SE_OK as i64);
        self.b.ins().brif(is_ok, ok_blk, &[], err_blk, &[]);
        self.b.switch_to_block(err_blk);
        self.emit_return(rc);
        self.b.seal_block(err_blk);
        self.b.switch_to_block(ok_blk);
        self.b.seal_block(ok_blk);
        self.load_state_from_cpu_ex(true);
    }

    pub(crate) fn emit_poll_backedge(&mut self) {
        if self.identity_mem {
            // Runtime NT mode uses unlimited step budget (UINT64_MAX) with no cooperative poll hooks:
            // zero overhead on hot inner loop back-edges!
            return;
        }
        let s = self.b.ins().load(types::I64, mf_trusted(), self.cpu, 424);
        let ns = self.b.ins().iadd_imm(s, 1);
        self.b.ins().store(mf_trusted(), ns, self.cpu, 424);
        // Fast inline bitmask check: only call out to poll helper every 4096 back-edges!
        let m = self.and_imm(ns, 4095);
        let need_poll = self.b.ins().icmp_imm(IntCC::Equal, m, 0);
        let poll_blk = self.b.create_block();
        let cont_blk = self.b.create_block();
        self.b.ins().brif(need_poll, poll_blk, &[], cont_blk, &[]);
        self.b.switch_to_block(poll_blk);
        self.flush_state_to_cpu();
        let id = if self.identity_mem { HelperId::PollNt } else { HelperId::Poll };
        let fn_addr = self.helper_ptr(id);
        let zero = self.b.ins().iconst(types::I64, 0);
        let call = self.b.ins().call_indirect(self.sig_poll, fn_addr, &[self.cpu, zero]);
        let rc = self.b.inst_results(call)[0];
        let ok = self.b.ins().icmp_imm(IntCC::Equal, rc, SE_OK as i64);
        let err_blk = self.b.create_block();
        self.b.ins().brif(ok, cont_blk, &[], err_blk, &[]);
        self.b.seal_block(poll_blk);
        self.b.switch_to_block(err_blk);
        self.emit_return(rc);
        self.b.seal_block(err_blk);
        self.b.switch_to_block(cont_blk);
        self.b.seal_block(cont_blk);
    }

    pub(crate) fn emit_cond_branch(&mut self, taken: Value, target: u64, next_pc: u64, pc: u64) {
        if target <= pc {
            self.emit_poll_backedge();
        }
        let fall_blk = self.blocks.get(&next_pc).copied();
        let tgt_blk = self.blocks.get(&target).copied();
        match (tgt_blk, fall_blk) {
            (Some(tb), Some(fb)) => {
                self.b.ins().brif(taken, tb, &[], fb, &[]);
            }
            (None, Some(fb)) => {
                let tail_blk = self.b.create_block();
                self.b.ins().brif(taken, tail_blk, &[], fb, &[]);
                self.b.switch_to_block(tail_blk);
                self.b.seal_block(tail_blk);
                let tv = self.b.ins().iconst(types::I64, target as i64);
                self.emit_tail(tv);
            }
            (Some(tb), None) => {
                let tail_blk = self.b.create_block();
                self.b.ins().brif(taken, tb, &[], tail_blk, &[]);
                self.b.switch_to_block(tail_blk);
                self.b.seal_block(tail_blk);
                let fv = self.b.ins().iconst(types::I64, next_pc as i64);
                self.emit_tail(fv);
            }
            (None, None) => {
                let tv = self.b.ins().iconst(types::I64, target as i64);
                let fv = self.b.ins().iconst(types::I64, next_pc as i64);
                let dest = self.b.ins().select(taken, tv, fv);
                self.emit_tail(dest);
            }
        }
    }

    fn emit_lock_rmw(&mut self, addr: Value, rhs: Value, width: u32, op_code: u32) -> Value {
        // Fast native ARM64 LSE atomic_rmw path (single LDADDAL/LDCLRAL/LDSETAL/LDEORAL/SWPAL
        // + inline flag updates, zero flush/reload!) for 1/2/4/8-byte LOCK ADD/SUB/INC/DEC/AND/OR/XOR/XCHG
        // in NT mode, even when arithmetic flags (e.g. LOCK DEC [rc]; JZ) are live!
        let atomic_op = match op_code {
            0 | 5 => Some(AtomicRmwOp::Add),
            1 | 6 => Some(AtomicRmwOp::Sub),
            2 => Some(AtomicRmwOp::And),
            3 => Some(AtomicRmwOp::Or),
            4 => Some(AtomicRmwOp::Xor),
            7 => Some(AtomicRmwOp::Xchg),
            _ => None,
        };
        if self.identity_mem && matches!(width, 1 | 2 | 4 | 8) {
            if let Some(rmw_op) = atomic_op {
                let ty = match width {
                    1 => types::I8,
                    2 => types::I16,
                    4 => types::I32,
                    _ => types::I64,
                };
                let emit_inline_rmw = |this: &mut Self| -> Value {
                    let rhs_v = if width == 8 {
                        rhs
                    } else {
                        this.b.ins().ireduce(ty, rhs)
                    };
                    let old_raw = this
                        .b
                        .ins()
                        .atomic_rmw(ty, MachMemFlags::new(), rmw_op, addr, rhs_v);
                    let old64 = if width == 8 {
                        old_raw
                    } else {
                        this.b.ins().uextend(types::I64, old_raw)
                    };
                    if op_code != 7 && this.cur_live_flags != 0 {
                        match op_code {
                            0 | 5 => {
                                let res = this.b.ins().iadd(old64, rhs);
                                this.set_add_flags(old64, rhs, res, width, op_code == 0);
                            }
                            1 | 6 => {
                                let res = this.b.ins().isub(old64, rhs);
                                this.set_sub_flags(old64, rhs, res, width, op_code == 1);
                            }
                            2 => {
                                let res = this.b.ins().band(old64, rhs);
                                this.set_logic_flags(res, width);
                            }
                            3 => {
                                let res = this.b.ins().bor(old64, rhs);
                                this.set_logic_flags(res, width);
                            }
                            4 => {
                                let res = this.b.ins().bxor(old64, rhs);
                                this.set_logic_flags(res, width);
                            }
                            _ => {}
                        }
                    }
                    old64
                };

                if width == 1 {
                    return emit_inline_rmw(self);
                }

                let mask_v = self.and_imm(addr, (width - 1) as u64);
                let aligned = self.b.ins().icmp_imm(IntCC::Equal, mask_v, 0);
                let fast_blk = self.b.create_block();
                let slow_blk = self.b.create_block();
                let merge_blk = self.b.create_block();
                self.b.append_block_param(merge_blk, types::I64);
                self.b.ins().brif(aligned, fast_blk, &[], slow_blk, &[]);

                self.b.switch_to_block(fast_blk);
                let old64 = emit_inline_rmw(self);
                self.b.ins().jump(merge_blk, &[old64.into()]);
                self.b.seal_block(fast_blk);

                self.b.switch_to_block(slow_blk);
                self.flush_state_to_cpu();
                let fn_addr = self.helper_ptr(HelperId::LockRmw);
                let packed = (width & 0xff) | 0x100 | (op_code << 16);
                let p_v = self.b.ins().iconst(types::I32, packed as i64);
                let call = self.b.ins().call_indirect(self.sig_xadd, fn_addr, &[self.cpu, addr, rhs, p_v]);
                let old_s = self.b.inst_results(call)[0];
                self.load_state_from_cpu_ex(self.usage.uses_flags || self.cur_live_flags != 0);
                self.b.ins().jump(merge_blk, &[old_s.into()]);
                self.b.seal_block(slow_blk);

                self.b.switch_to_block(merge_blk);
                self.b.seal_block(merge_blk);
                return self.b.block_params(merge_blk)[0];
            }
        }

        self.flush_state_to_cpu();
        let fn_addr = self.helper_ptr(HelperId::LockRmw);
        let packed = (width & 0xff) | if self.identity_mem { 0x100 } else { 0 } | (op_code << 16);
        let p_v = self.b.ins().iconst(types::I32, packed as i64);
        let call = self.b.ins().call_indirect(self.sig_xadd, fn_addr, &[self.cpu, addr, rhs, p_v]);
        let old = self.b.inst_results(call)[0];
        self.load_state_from_cpu();
        old
    }

    pub(crate) fn xmm_offset(idx: usize) -> i32 {
        152 + (idx as i32) * 16
    }

    #[inline]
    pub(crate) fn xmm_cast(&mut self, v: Value, dst_ty: types::Type) -> Value {
        if self.b.func.dfg.value_type(v) == dst_ty {
            v
        } else {
            self.b.ins().bitcast(
                dst_ty,
                MachMemFlags::new().with_endianness(cranelift_codegen::ir::Endianness::Little),
                v,
            )
        }
    }

    pub(crate) fn read_xmm(&mut self, idx: usize, ty: types::Type) -> Value {
        if self.identity_mem {
            assert!(
                (self.usage.used_xmms & (1u16 << idx)) != 0,
                "XMM{idx} read without used_xmms"
            );
            let raw = self.b.use_var(self.xmms[idx]);
            self.xmm_cast(raw, ty)
        } else {
            self.b.ins().load(ty, mf_xmm(), self.cpu, Self::xmm_offset(idx))
        }
    }

    pub(crate) fn write_xmm(&mut self, idx: usize, val: Value) {
        if self.identity_mem {
            assert!(
                (self.usage.written_xmms & (1u16 << idx)) != 0,
                "XMM{idx} written without written_xmms"
            );
            let raw = self.xmm_cast(val, types::I64X2);
            self.b.def_var(self.xmms[idx], raw);
        } else {
            self.b.ins().store(mf_xmm(), val, self.cpu, Self::xmm_offset(idx));
        }
    }

    pub(crate) fn read_xmm_f32(&mut self, idx: usize) -> Value {
        if self.identity_mem {
            let v = self.read_xmm(idx, types::F32X4);
            self.b.ins().extractlane(v, 0)
        } else {
            self.b.ins().load(types::F32, mf_trusted(), self.cpu, Self::xmm_offset(idx))
        }
    }

    pub(crate) fn write_xmm_f32_keep_hi(&mut self, idx: usize, val: Value) {
        if self.identity_mem {
            let cur = self.read_xmm(idx, types::F32X4);
            let nv = self.b.ins().insertlane(cur, val, 0);
            self.write_xmm(idx, nv);
        } else {
            self.b.ins().store(mf_trusted(), val, self.cpu, Self::xmm_offset(idx));
        }
    }

    pub(crate) fn read_xmm_f64(&mut self, idx: usize) -> Value {
        if self.identity_mem {
            let v = self.read_xmm(idx, types::F64X2);
            self.b.ins().extractlane(v, 0)
        } else {
            self.b.ins().load(types::F64, mf_trusted(), self.cpu, Self::xmm_offset(idx))
        }
    }

    pub(crate) fn write_xmm_f64_keep_hi(&mut self, idx: usize, val: Value) {
        if self.identity_mem {
            let cur = self.read_xmm(idx, types::F64X2);
            let nv = self.b.ins().insertlane(cur, val, 0);
            self.write_xmm(idx, nv);
        } else {
            self.b.ins().store(mf_trusted(), val, self.cpu, Self::xmm_offset(idx));
        }
    }

    pub(crate) fn read_xmm_i32(&mut self, idx: usize) -> Value {
        if self.identity_mem {
            let v = self.read_xmm(idx, types::I32X4);
            self.b.ins().extractlane(v, 0)
        } else {
            self.b.ins().load(types::I32, mf_trusted(), self.cpu, Self::xmm_offset(idx))
        }
    }

    pub(crate) fn read_xmm_i64(&mut self, idx: usize) -> Value {
        if self.identity_mem {
            let v = self.read_xmm(idx, types::I64X2);
            self.b.ins().extractlane(v, 0)
        } else {
            self.b.ins().load(types::I64, mf_trusted(), self.cpu, Self::xmm_offset(idx))
        }
    }

    pub(crate) fn write_xmm_i32_keep_hi(&mut self, idx: usize, val: Value) {
        if self.identity_mem {
            let cur = self.read_xmm(idx, types::I32X4);
            let nv = self.b.ins().insertlane(cur, val, 0);
            self.write_xmm(idx, nv);
        } else {
            self.b.ins().store(mf_trusted(), val, self.cpu, Self::xmm_offset(idx));
        }
    }

    pub(crate) fn write_xmm_i64_keep_hi(&mut self, idx: usize, val: Value) {
        if self.identity_mem {
            let cur = self.read_xmm(idx, types::I64X2);
            let nv = self.b.ins().insertlane(cur, val, 0);
            self.write_xmm(idx, nv);
        } else {
            self.b.ins().store(mf_trusted(), val, self.cpu, Self::xmm_offset(idx));
        }
    }

    pub(crate) fn write_xmm_i64_zero_hi(&mut self, idx: usize, lo: Value) {
        if self.identity_mem {
            let v0 = self.b.ins().scalar_to_vector(types::I64X2, lo);
            self.write_xmm(idx, v0);
        } else {
            let mf = mf_trusted();
            let off = Self::xmm_offset(idx);
            let z = self.b.ins().iconst(types::I64, 0);
            self.b.ins().store(mf, lo, self.cpu, off);
            self.b.ins().store(mf, z, self.cpu, off + 8);
        }
    }

    /// Load a 128-bit XMM register (from SSA NEON var in NT mode) or memory operand as SIMD vector (`ty`).
    pub(crate) fn load_xmm_v128(&mut self, ins: &Instruction, op: u32, ty: types::Type) -> Value {
        if ins.op_kind(op) == OpKind::Register {
            self.read_xmm(xmm_index(ins.op_register(op)).unwrap(), ty)
        } else {
            let a = self.effective_addr(ins);
            if self.identity_mem {
                self.b.ins().load(ty, MachMemFlags::new(), a, 0)
            } else {
                let a8 = self.b.ins().iadd_imm(a, 8);
                let lo = self.mem_load(a, 8);
                let hi = self.mem_load(a8, 8);
                let v0 = self.b.ins().scalar_to_vector(types::I64X2, lo);
                let v = self.b.ins().insertlane(v0, hi, 1);
                self.xmm_cast(v, ty)
            }
        }
    }

    /// Lower a single instruction. Returns `true` if this instruction terminated the Cranelift block.
    fn lower_insn(&mut self, ins: &Instruction, stop_pc: u64) -> Result<bool, String> {
        let pc = ins.ip();
        let next_pc = ins.next_ip();

        // Explicit cold-prefix checkpoint stop.
        if stop_pc != 0 && pc == stop_pc {
            self.flush_state_to_cpu();
            let rip_v = self.b.ins().iconst(types::I64, pc as i64);
            self.b.ins().store(mf_trusted(), rip_v, self.cpu, 128);
            let err_v = self.b.ins().iconst(types::I32, SE_TARGET as i64);
            self.b.ins().store(mf_trusted(), err_v, self.cpu, 440);
            self.emit_return(err_v);
            return Ok(true);
        }

        let m = ins.mnemonic();
        match m {
            Mnemonic::Nop | Mnemonic::Fnop | Mnemonic::Prefetcht0 | Mnemonic::Prefetcht1
            | Mnemonic::Prefetcht2 | Mnemonic::Prefetchnta | Mnemonic::Prefetchw
            | Mnemonic::Pause | Mnemonic::Lfence | Mnemonic::Sfence | Mnemonic::Mfence => {
                if matches!(m, Mnemonic::Mfence | Mnemonic::Sfence | Mnemonic::Lfence) {
                    self.b.ins().fence();
                }
                return Ok(false);
            }

            Mnemonic::Cld => {
                let z = self.b.ins().iconst(types::I8, 0);
                self.b.def_var(self.df, z);
                return Ok(false);
            }
            Mnemonic::Std => {
                let o = self.b.ins().iconst(types::I8, 1);
                self.b.def_var(self.df, o);
                return Ok(false);
            }

            Mnemonic::Mov => {
                let w = self.op_size(ins, 0);
                let v = self.read_op(ins, 1, w);
                self.write_op(ins, 0, v, w);
                return Ok(false);
            }
            Mnemonic::Movzx => {
                let sw = self.op_size(ins, 1);
                let dw = self.op_size(ins, 0);
                let v = self.read_op(ins, 1, sw);
                let m = self.mask_width(v, sw);
                self.write_op(ins, 0, m, dw);
                return Ok(false);
            }
            Mnemonic::Movsx | Mnemonic::Movsxd => {
                let sw = self.op_size(ins, 1);
                let dw = self.op_size(ins, 0);
                let v = self.read_op(ins, 1, sw);
                let s = self.sign_extend_from(v, sw);
                self.write_op(ins, 0, s, dw);
                return Ok(false);
            }
            Mnemonic::Lea => {
                let dw = self.op_size(ins, 0);
                let a = self.effective_addr(ins);
                self.write_op(ins, 0, a, dw);
                return Ok(false);
            }
            Mnemonic::Xchg => {
                let w = self.op_size(ins, 0);
                if ins.op0_kind() == OpKind::Memory {
                    let addr = self.effective_addr(ins);
                    let rhs = self.read_op(ins, 1, w);
                    let old = self.emit_lock_rmw(addr, rhs, w, 7);
                    self.write_op(ins, 1, old, w);
                } else if ins.op1_kind() == OpKind::Memory {
                    let addr = self.effective_addr(ins);
                    let rhs = self.read_op(ins, 0, w);
                    let old = self.emit_lock_rmw(addr, rhs, w, 7);
                    self.write_op(ins, 0, old, w);
                } else {
                    let a = self.read_op(ins, 0, w);
                    let b = self.read_op(ins, 1, w);
                    self.write_op(ins, 0, b, w);
                    self.write_op(ins, 1, a, w);
                }
                return Ok(false);
            }
            Mnemonic::Bswap => {
                let w = self.op_size(ins, 0);
                let v = self.read_op(ins, 0, w);
                let res = if w == 4 {
                    let v32 = self.b.ins().ireduce(types::I32, v);
                    let sw = self.b.ins().bswap(v32);
                    self.b.ins().uextend(types::I64, sw)
                } else {
                    self.b.ins().bswap(v)
                };
                self.write_op(ins, 0, res, w);
                return Ok(false);
            }

            Mnemonic::Cbw => {
                let al = self.read_gpr(Register::AL);
                let s = self.sign_extend_from(al, 1);
                self.write_gpr(Register::AX, s);
                return Ok(false);
            }
            Mnemonic::Cwde => {
                let ax = self.read_gpr(Register::AX);
                let s = self.sign_extend_from(ax, 2);
                self.write_gpr(Register::EAX, s);
                return Ok(false);
            }
            Mnemonic::Cdqe => {
                let eax = self.read_gpr(Register::EAX);
                let s = self.sign_extend_from(eax, 4);
                self.write_gpr(Register::RAX, s);
                return Ok(false);
            }
            Mnemonic::Cdq => {
                let eax = self.read_gpr(Register::EAX);
                let s = self.sign_extend_from(eax, 4);
                let hi = self.b.ins().sshr_imm(s, 32);
                self.write_gpr(Register::EDX, hi);
                return Ok(false);
            }
            Mnemonic::Cqo => {
                let rax = self.read_gpr(Register::RAX);
                let hi = self.b.ins().sshr_imm(rax, 63);
                self.write_gpr(Register::RDX, hi);
                return Ok(false);
            }

            Mnemonic::Push => {
                let w = if self.op_size(ins, 0) == 2 { 2 } else { 8 };
                let val = self.read_op(ins, 0, w);
                let rsp = self.b.use_var(self.regs[4]);
                let nrsp = self.b.ins().iadd_imm(rsp, -(w as i64));
                self.b.def_var(self.regs[4], nrsp);
                self.mem_store(nrsp, val, w);
                return Ok(false);
            }
            Mnemonic::Pop => {
                let w = if self.op_size(ins, 0) == 2 { 2 } else { 8 };
                let rsp = self.b.use_var(self.regs[4]);
                let val = self.mem_load(rsp, w);
                let nrsp = self.b.ins().iadd_imm(rsp, w as i64);
                self.b.def_var(self.regs[4], nrsp);
                self.write_op(ins, 0, val, w);
                return Ok(false);
            }
            Mnemonic::Pushfq => {
                self.flush_state_to_cpu();
                let fl = self.b.ins().load(types::I64, mf_trusted(), self.cpu, 136);
                let rsp = self.b.use_var(self.regs[4]);
                let nrsp = self.b.ins().iadd_imm(rsp, -8);
                self.b.def_var(self.regs[4], nrsp);
                self.mem_store(nrsp, fl, 8);
                return Ok(false);
            }
            Mnemonic::Popfq => {
                let rsp = self.b.use_var(self.regs[4]);
                let fl = self.mem_load(rsp, 8);
                let nrsp = self.b.ins().iadd_imm(rsp, 8);
                self.b.def_var(self.regs[4], nrsp);
                self.b.ins().store(mf_trusted(), fl, self.cpu, 136);
                let extract = |b: &mut FunctionBuilder, fl: Value, mask: u64| -> Value {
                    let m = b.ins().band_imm(fl, mask as i64);
                    b.ins().icmp_imm(IntCC::NotEqual, m, 0)
                };
                let v_cf = extract(self.b, fl, FLAG_CF);
                let v_zf = extract(self.b, fl, FLAG_ZF);
                let v_sf = extract(self.b, fl, FLAG_SF);
                let v_of = extract(self.b, fl, FLAG_OF);
                let v_pf = extract(self.b, fl, FLAG_PF);
                let v_af = extract(self.b, fl, FLAG_AF);
                let v_df = extract(self.b, fl, FLAG_DF);
                self.b.def_var(self.cf, v_cf);
                self.b.def_var(self.zf, v_zf);
                self.b.def_var(self.sf, v_sf);
                self.b.def_var(self.of, v_of);
                self.b.def_var(self.pf, v_pf);
                self.b.def_var(self.af, v_af);
                self.b.def_var(self.df, v_df);
                return Ok(false);
            }

            Mnemonic::Add => {
                let w = self.op_size(ins, 0);
                if ins.has_lock_prefix() && ins.op0_kind() == OpKind::Memory {
                    let addr = self.effective_addr(ins);
                    let b = self.read_op(ins, 1, w);
                    let _ = self.emit_lock_rmw(addr, b, w, 0);
                    return Ok(false);
                }
                let a = self.read_op(ins, 0, w);
                let b = self.read_op(ins, 1, w);
                let r = self.b.ins().iadd(a, b);
                self.write_op(ins, 0, r, w);
                self.set_add_flags(a, b, r, w, true);
                return Ok(false);
            }
            Mnemonic::Adc => {
                let w = self.op_size(ins, 0);
                let a_raw = self.read_op(ins, 0, w);
                let a = self.mask_width(a_raw, w);
                let b_raw = self.read_op(ins, 1, w);
                let b = self.mask_width(b_raw, w);
                let cin8 = self.b.use_var(self.cf);
                let cin = self.b.ins().uextend(types::I64, cin8);
                let ab = self.b.ins().iadd(a, b);
                let r = self.b.ins().iadd(ab, cin);
                self.write_op(ins, 0, r, w);
                self.set_add_flags(a, b, r, w, false);
                let r_m = self.mask_width(r, w);
                let c1 = self.b.ins().icmp(IntCC::UnsignedLessThan, r_m, a);
                let c2 = self.b.ins().icmp(IntCC::Equal, r_m, a);
                let cin_nz = self.b.ins().icmp_imm(IntCC::NotEqual, cin, 0);
                let c2a = self.b.ins().band(c2, cin_nz);
                let cf8 = self.b.ins().bor(c1, c2a);
                self.b.def_var(self.cf, cf8);
                return Ok(false);
            }
            Mnemonic::Sub => {
                let w = self.op_size(ins, 0);
                if ins.has_lock_prefix() && ins.op0_kind() == OpKind::Memory {
                    let addr = self.effective_addr(ins);
                    let b = self.read_op(ins, 1, w);
                    let _ = self.emit_lock_rmw(addr, b, w, 1);
                    return Ok(false);
                }
                let a = self.read_op(ins, 0, w);
                let b = self.read_op(ins, 1, w);
                let r = self.b.ins().isub(a, b);
                self.write_op(ins, 0, r, w);
                self.set_sub_flags(a, b, r, w, true);
                return Ok(false);
            }
            Mnemonic::Sbb => {
                let w = self.op_size(ins, 0);
                let a_raw = self.read_op(ins, 0, w);
                let a = self.mask_width(a_raw, w);
                let b_raw = self.read_op(ins, 1, w);
                let b = self.mask_width(b_raw, w);
                let bin8 = self.b.use_var(self.cf);
                let bin = self.b.ins().uextend(types::I64, bin8);
                let ab = self.b.ins().isub(a, b);
                let r = self.b.ins().isub(ab, bin);
                self.write_op(ins, 0, r, w);
                self.set_sub_flags(a, b, r, w, false);
                let c1 = self.b.ins().icmp(IntCC::UnsignedLessThan, a, b);
                let c2 = self.b.ins().icmp(IntCC::Equal, a, b);
                let bin_nz = self.b.ins().icmp_imm(IntCC::NotEqual, bin, 0);
                let c2a = self.b.ins().band(c2, bin_nz);
                let cf8 = self.b.ins().bor(c1, c2a);
                self.b.def_var(self.cf, cf8);
                return Ok(false);
            }
            Mnemonic::Cmp => {
                let w = self.op_size(ins, 0);
                let a = self.read_op(ins, 0, w);
                let b = self.read_op(ins, 1, w);
                let r = self.b.ins().isub(a, b);
                self.set_sub_flags(a, b, r, w, true);
                return Ok(false);
            }
            Mnemonic::Inc => {
                let w = self.op_size(ins, 0);
                if ins.has_lock_prefix() && ins.op0_kind() == OpKind::Memory {
                    let addr = self.effective_addr(ins);
                    let one = self.b.ins().iconst(types::I64, 1);
                    let _ = self.emit_lock_rmw(addr, one, w, 5);
                    return Ok(false);
                }
                let a = self.read_op(ins, 0, w);
                let one = self.b.ins().iconst(types::I64, 1);
                let r = self.b.ins().iadd(a, one);
                self.write_op(ins, 0, r, w);
                self.set_add_flags(a, one, r, w, false);
                return Ok(false);
            }
            Mnemonic::Dec => {
                let w = self.op_size(ins, 0);
                if ins.has_lock_prefix() && ins.op0_kind() == OpKind::Memory {
                    let addr = self.effective_addr(ins);
                    let one = self.b.ins().iconst(types::I64, 1);
                    let _ = self.emit_lock_rmw(addr, one, w, 6);
                    return Ok(false);
                }
                let a = self.read_op(ins, 0, w);
                let one = self.b.ins().iconst(types::I64, 1);
                let r = self.b.ins().isub(a, one);
                self.write_op(ins, 0, r, w);
                self.set_sub_flags(a, one, r, w, false);
                return Ok(false);
            }
            Mnemonic::Neg => {
                let w = self.op_size(ins, 0);
                let a = self.read_op(ins, 0, w);
                let zero = self.b.ins().iconst(types::I64, 0);
                let r = self.b.ins().isub(zero, a);
                self.write_op(ins, 0, r, w);
                self.set_sub_flags(zero, a, r, w, true);
                return Ok(false);
            }
            Mnemonic::Not => {
                let w = self.op_size(ins, 0);
                let a = self.read_op(ins, 0, w);
                let r = self.b.ins().bnot(a);
                self.write_op(ins, 0, r, w);
                return Ok(false);
            }
            Mnemonic::And => {
                let w = self.op_size(ins, 0);
                if ins.has_lock_prefix() && ins.op0_kind() == OpKind::Memory {
                    let addr = self.effective_addr(ins);
                    let b = self.read_op(ins, 1, w);
                    let _ = self.emit_lock_rmw(addr, b, w, 2);
                    return Ok(false);
                }
                let a = self.read_op(ins, 0, w);
                let b = self.read_op(ins, 1, w);
                let r = self.b.ins().band(a, b);
                self.write_op(ins, 0, r, w);
                self.set_logic_flags(r, w);
                return Ok(false);
            }
            Mnemonic::Or => {
                let w = self.op_size(ins, 0);
                if ins.has_lock_prefix() && ins.op0_kind() == OpKind::Memory {
                    let addr = self.effective_addr(ins);
                    let b = self.read_op(ins, 1, w);
                    let _ = self.emit_lock_rmw(addr, b, w, 3);
                    return Ok(false);
                }
                let a = self.read_op(ins, 0, w);
                let b = self.read_op(ins, 1, w);
                let r = self.b.ins().bor(a, b);
                self.write_op(ins, 0, r, w);
                self.set_logic_flags(r, w);
                return Ok(false);
            }
            Mnemonic::Xor => {
                let w = self.op_size(ins, 0);
                if ins.has_lock_prefix() && ins.op0_kind() == OpKind::Memory {
                    let addr = self.effective_addr(ins);
                    let b = self.read_op(ins, 1, w);
                    let _ = self.emit_lock_rmw(addr, b, w, 4);
                    return Ok(false);
                }
                let a = self.read_op(ins, 0, w);
                let b = self.read_op(ins, 1, w);
                let r = self.b.ins().bxor(a, b);
                self.write_op(ins, 0, r, w);
                self.set_logic_flags(r, w);
                return Ok(false);
            }
            Mnemonic::Test => {
                let w = self.op_size(ins, 0);
                let a = self.read_op(ins, 0, w);
                let b = self.read_op(ins, 1, w);
                let r = self.b.ins().band(a, b);
                self.set_logic_flags(r, w);
                return Ok(false);
            }

            Mnemonic::Imul => {
                let nops = ins.op_count();
                if nops == 1 {
                    let w = self.op_size(ins, 0);
                    let rhs = self.read_op(ins, 0, w);
                    if self.identity_mem && (w == 4 || w == 8) {
                        let a_raw = self.b.use_var(self.regs[0]);
                        let (lo, hi, ov8) = if w == 4 {
                            let sa = self.sign_extend_from(a_raw, 4);
                            let sb = self.sign_extend_from(rhs, 4);
                            let prod = self.b.ins().imul(sa, sb);
                            let lo32 = self.and_imm(prod, 0xFFFF_FFFF);
                            let hi32 = self.b.ins().ushr_imm(prod, 32);
                            let ov = if self.cur_live_flags != 0 {
                                let lo_sext = self.sign_extend_from(lo32, 4);
                                self.b.ins().icmp(IntCC::NotEqual, prod, lo_sext)
                            } else {
                                self.b.ins().iconst(types::I8, 0)
                            };
                            (lo32, hi32, ov)
                        } else {
                            let lo = self.b.ins().imul(a_raw, rhs);
                            let hi = self.b.ins().smulhi(a_raw, rhs);
                            let ov = if self.cur_live_flags != 0 {
                                let sign_lo = self.b.ins().sshr_imm(lo, 63);
                                self.b.ins().icmp(IntCC::NotEqual, hi, sign_lo)
                            } else {
                                self.b.ins().iconst(types::I8, 0)
                            };
                            (lo, hi, ov)
                        };
                        self.b.def_var(self.regs[0], lo);
                        self.b.def_var(self.regs[2], hi);
                        if self.cur_live_flags != 0 {
                            self.b.def_var(self.cf, ov8);
                            self.b.def_var(self.of, ov8);
                        }
                    } else {
                        self.flush_state_to_cpu();
                        let fn_addr = self.helper_ptr(HelperId::Mul128);
                        let sz = self.b.ins().iconst(types::I32, w as i64);
                        let sgn = self.b.ins().iconst(types::I32, 1);
                        let call = self.b.ins().call_indirect(self.sig_mul128, fn_addr, &[self.cpu, rhs, sz, sgn]);
                        let ov = self.b.inst_results(call)[0];
                        self.load_state_from_cpu();
                        let ov8 = self.b.ins().ireduce(types::I8, ov);
                        self.b.def_var(self.cf, ov8);
                        self.b.def_var(self.of, ov8);
                    }
                } else {
                    let w = self.op_size(ins, 0);
                    let (a, b) = if nops == 2 {
                        (self.read_op(ins, 0, w), self.read_op(ins, 1, w))
                    } else {
                        (self.read_op(ins, 1, w), self.read_op(ins, 2, w))
                    };
                    let sa = self.sign_extend_from(a, w);
                    let sb = self.sign_extend_from(b, w);
                    let r = self.b.ins().imul(sa, sb);
                    self.write_op(ins, 0, r, w);
                }
                return Ok(false);
            }
            Mnemonic::Mul => {
                let w = self.op_size(ins, 0);
                let rhs = self.read_op(ins, 0, w);
                if self.identity_mem && (w == 4 || w == 8) {
                    let a_raw = self.b.use_var(self.regs[0]);
                    let (lo, hi, ov8) = if w == 4 {
                        let ua = self.and_imm(a_raw, 0xFFFF_FFFF);
                        let ub = self.and_imm(rhs, 0xFFFF_FFFF);
                        let prod = self.b.ins().imul(ua, ub);
                        let lo32 = self.and_imm(prod, 0xFFFF_FFFF);
                        let hi32 = self.b.ins().ushr_imm(prod, 32);
                        let ov = if self.cur_live_flags != 0 {
                            self.b.ins().icmp_imm(IntCC::NotEqual, hi32, 0)
                        } else {
                            self.b.ins().iconst(types::I8, 0)
                        };
                        (lo32, hi32, ov)
                    } else {
                        let lo = self.b.ins().imul(a_raw, rhs);
                        let hi = self.b.ins().umulhi(a_raw, rhs);
                        let ov = if self.cur_live_flags != 0 {
                            self.b.ins().icmp_imm(IntCC::NotEqual, hi, 0)
                        } else {
                            self.b.ins().iconst(types::I8, 0)
                        };
                        (lo, hi, ov)
                    };
                    self.b.def_var(self.regs[0], lo);
                    self.b.def_var(self.regs[2], hi);
                    if self.cur_live_flags != 0 {
                        self.b.def_var(self.cf, ov8);
                        self.b.def_var(self.of, ov8);
                    }
                } else {
                    self.flush_state_to_cpu();
                    let fn_addr = self.helper_ptr(HelperId::Mul128);
                    let sz = self.b.ins().iconst(types::I32, w as i64);
                    let sgn = self.b.ins().iconst(types::I32, 0);
                    let call = self.b.ins().call_indirect(self.sig_mul128, fn_addr, &[self.cpu, rhs, sz, sgn]);
                    let ov = self.b.inst_results(call)[0];
                    self.load_state_from_cpu();
                    let ov8 = self.b.ins().ireduce(types::I8, ov);
                    self.b.def_var(self.cf, ov8);
                    self.b.def_var(self.of, ov8);
                }
                return Ok(false);
            }
            Mnemonic::Div | Mnemonic::Idiv => {
                let w = self.op_size(ins, 0);
                let den = self.read_op(ins, 0, w);
                let signed = m == Mnemonic::Idiv;
                if self.identity_mem && (w == 4 || w == 8) {
                    let lo_raw = self.b.use_var(self.regs[0]);
                    let hi_raw = self.b.use_var(self.regs[2]);
                    let fast_cond = if w == 4 {
                        let den32 = self.and_imm(den, 0xFFFF_FFFF);
                        let hi32 = self.and_imm(hi_raw, 0xFFFF_FFFF);
                        let den_nz = self.b.ins().icmp_imm(IntCC::NotEqual, den32, 0);
                        if !signed {
                            let hi_z = self.b.ins().icmp_imm(IntCC::Equal, hi32, 0);
                            self.b.ins().band(den_nz, hi_z)
                        } else {
                            let lo_sext = self.sign_extend_from(lo_raw, 4);
                            let exp_hi = self.b.ins().ushr_imm(lo_sext, 32);
                            let hi_ok = self.b.ins().icmp(IntCC::Equal, hi32, exp_hi);
                            let lo32 = self.and_imm(lo_raw, 0xFFFF_FFFF);
                            let is_min = self.b.ins().icmp_imm(IntCC::Equal, lo32, 0x8000_0000u64 as i64);
                            let is_m1 = self.b.ins().icmp_imm(IntCC::Equal, den32, 0xFFFF_FFFFu64 as i64);
                            let ov_pair = self.b.ins().band(is_min, is_m1);
                            let not_ov = self.b.ins().icmp_imm(IntCC::Equal, ov_pair, 0);
                            let c1 = self.b.ins().band(den_nz, hi_ok);
                            self.b.ins().band(c1, not_ov)
                        }
                    } else {
                        let den_nz = self.b.ins().icmp_imm(IntCC::NotEqual, den, 0);
                        if !signed {
                            let hi_z = self.b.ins().icmp_imm(IntCC::Equal, hi_raw, 0);
                            self.b.ins().band(den_nz, hi_z)
                        } else {
                            let exp_hi = self.b.ins().sshr_imm(lo_raw, 63);
                            let hi_ok = self.b.ins().icmp(IntCC::Equal, hi_raw, exp_hi);
                            let is_min = self.b.ins().icmp_imm(IntCC::Equal, lo_raw, i64::MIN);
                            let is_m1 = self.b.ins().icmp_imm(IntCC::Equal, den, -1);
                            let ov_pair = self.b.ins().band(is_min, is_m1);
                            let not_ov = self.b.ins().icmp_imm(IntCC::Equal, ov_pair, 0);
                            let c1 = self.b.ins().band(den_nz, hi_ok);
                            self.b.ins().band(c1, not_ov)
                        }
                    };

                    let fast_blk = self.b.create_block();
                    let slow_blk = self.b.create_block();
                    let ok_blk = self.b.create_block();
                    let err_blk = self.b.create_block();
                    self.b.append_block_param(err_blk, types::I32);
                    self.b.ins().brif(fast_cond, fast_blk, &[], slow_blk, &[]);

                    self.b.switch_to_block(fast_blk);
                    let (q_val, r_val) = if w == 4 {
                        let den32 = self.b.ins().ireduce(types::I32, den);
                        let lo32 = self.b.ins().ireduce(types::I32, lo_raw);
                        let (q32, r32) = if !signed {
                            (self.b.ins().udiv(lo32, den32), self.b.ins().urem(lo32, den32))
                        } else {
                            (self.b.ins().sdiv(lo32, den32), self.b.ins().srem(lo32, den32))
                        };
                        (self.b.ins().uextend(types::I64, q32), self.b.ins().uextend(types::I64, r32))
                    } else if !signed {
                        (self.b.ins().udiv(lo_raw, den), self.b.ins().urem(lo_raw, den))
                    } else {
                        (self.b.ins().sdiv(lo_raw, den), self.b.ins().srem(lo_raw, den))
                    };
                    self.b.def_var(self.regs[0], q_val);
                    self.b.def_var(self.regs[2], r_val);
                    self.b.ins().jump(ok_blk, &[]);
                    self.b.seal_block(fast_blk);

                    self.b.switch_to_block(slow_blk);
                    self.flush_state_to_cpu();
                    let fn_addr = self.helper_ptr(HelperId::Idiv);
                    let sz = self.b.ins().iconst(types::I32, w as i64);
                    let sgn = self.b.ins().iconst(types::I32, if signed { 1 } else { 0 });
                    let call = self.b.ins().call_indirect(self.sig_idiv, fn_addr, &[self.cpu, den, sz, sgn]);
                    let rc = self.b.inst_results(call)[0];
                    let is_ok = self.b.ins().icmp_imm(IntCC::Equal, rc, SE_OK as i64);
                    let reload_blk = self.b.create_block();
                    self.b.ins().brif(is_ok, reload_blk, &[], err_blk, &[rc.into()]);
                    self.b.seal_block(slow_blk);

                    self.b.switch_to_block(reload_blk);
                    self.load_state_from_cpu();
                    self.b.ins().jump(ok_blk, &[]);
                    self.b.seal_block(reload_blk);

                    self.b.switch_to_block(err_blk);
                    let rc_err = self.b.block_params(err_blk)[0];
                    self.emit_return(rc_err);
                    self.b.seal_block(err_blk);

                    self.b.switch_to_block(ok_blk);
                    self.b.seal_block(ok_blk);
                    return Ok(false);
                }
                self.flush_state_to_cpu();
                let fn_addr = self.helper_ptr(HelperId::Idiv);
                let sz = self.b.ins().iconst(types::I32, w as i64);
                let sgn = self.b.ins().iconst(types::I32, if signed { 1 } else { 0 });
                let call = self.b.ins().call_indirect(self.sig_idiv, fn_addr, &[self.cpu, den, sz, sgn]);
                let rc = self.b.inst_results(call)[0];
                let ok_blk = self.b.create_block();
                let err_blk = self.b.create_block();
                let is_ok = self.b.ins().icmp_imm(IntCC::Equal, rc, SE_OK as i64);
                self.b.ins().brif(is_ok, ok_blk, &[], err_blk, &[]);
                self.b.switch_to_block(err_blk);
                self.emit_return(rc);
                self.b.seal_block(err_blk);
                self.b.switch_to_block(ok_blk);
                self.b.seal_block(ok_blk);
                self.load_state_from_cpu();
                return Ok(false);
            }

            Mnemonic::Shl | Mnemonic::Sal | Mnemonic::Shr | Mnemonic::Sar | Mnemonic::Rol | Mnemonic::Ror => {
                let w = self.op_size(ins, 0);
                let a_raw = self.read_op(ins, 0, w);
                let a = self.mask_width(a_raw, w);
                let cnt_raw = self.read_op(ins, 1, 1);
                let mask = if w == 8 { 63i64 } else { 31i64 };
                let cnt = self.b.ins().band_imm(cnt_raw, mask);
                let res = match m {
                    Mnemonic::Shl | Mnemonic::Sal => self.b.ins().ishl(a, cnt),
                    Mnemonic::Shr => self.b.ins().ushr(a, cnt),
                    Mnemonic::Sar => {
                        let sa = self.sign_extend_from(a, w);
                        self.b.ins().sshr(sa, cnt)
                    }
                    Mnemonic::Rol => match w {
                        8 => self.b.ins().rotl(a, cnt),
                        4 => {
                            let a32 = self.b.ins().ireduce(types::I32, a);
                            let c32 = self.b.ins().ireduce(types::I32, cnt);
                            let r = self.b.ins().rotl(a32, c32);
                            self.b.ins().uextend(types::I64, r)
                        }
                        2 => {
                            let a16 = self.b.ins().ireduce(types::I16, a);
                            let c16 = self.b.ins().ireduce(types::I16, cnt);
                            let r = self.b.ins().rotl(a16, c16);
                            self.b.ins().uextend(types::I64, r)
                        }
                        _ => {
                            let a8 = self.b.ins().ireduce(types::I8, a);
                            let c8 = self.b.ins().ireduce(types::I8, cnt);
                            let r = self.b.ins().rotl(a8, c8);
                            self.b.ins().uextend(types::I64, r)
                        }
                    },
                    Mnemonic::Ror => match w {
                        8 => self.b.ins().rotr(a, cnt),
                        4 => {
                            let a32 = self.b.ins().ireduce(types::I32, a);
                            let c32 = self.b.ins().ireduce(types::I32, cnt);
                            let r = self.b.ins().rotr(a32, c32);
                            self.b.ins().uextend(types::I64, r)
                        }
                        2 => {
                            let a16 = self.b.ins().ireduce(types::I16, a);
                            let c16 = self.b.ins().ireduce(types::I16, cnt);
                            let r = self.b.ins().rotr(a16, c16);
                            self.b.ins().uextend(types::I64, r)
                        }
                        _ => {
                            let a8 = self.b.ins().ireduce(types::I8, a);
                            let c8 = self.b.ins().ireduce(types::I8, cnt);
                            let r = self.b.ins().rotr(a8, c8);
                            self.b.ins().uextend(types::I64, r)
                        }
                    },
                    _ => unreachable!(),
                };
                self.write_op(ins, 0, res, w);
                if matches!(m, Mnemonic::Shl | Mnemonic::Sal | Mnemonic::Shr | Mnemonic::Sar) {
                    let live = self.cur_live_flags;
                    if (live & (RflagsBits::ZF | RflagsBits::SF | RflagsBits::PF | RflagsBits::CF)) != 0 {
                        let nz = self.b.ins().icmp_imm(IntCC::NotEqual, cnt, 0);
                        let need_zf = (live & RflagsBits::ZF) != 0;
                        let need_sf = (live & RflagsBits::SF) != 0;
                        let need_pf = (live & RflagsBits::PF) != 0;
                        let need_cf = (live & RflagsBits::CF) != 0;
                        let old_zf = if need_zf { Some(self.b.use_var(self.zf)) } else { None };
                        let old_sf = if need_sf { Some(self.b.use_var(self.sf)) } else { None };
                        let old_pf = if need_pf { Some(self.b.use_var(self.pf)) } else { None };
                        let old_cf = if need_cf { Some(self.b.use_var(self.cf)) } else { None };
                        self.set_zsp_flags(res, w);
                        if let Some(oz) = old_zf {
                            let new_zf = self.b.use_var(self.zf);
                            let zf = self.b.ins().select(nz, new_zf, oz);
                            self.b.def_var(self.zf, zf);
                        }
                        if let Some(os) = old_sf {
                            let new_sf = self.b.use_var(self.sf);
                            let sf = self.b.ins().select(nz, new_sf, os);
                            self.b.def_var(self.sf, sf);
                        }
                        if let Some(op) = old_pf {
                            let new_pf = self.b.use_var(self.pf);
                            let pf = self.b.ins().select(nz, new_pf, op);
                            self.b.def_var(self.pf, pf);
                        }
                        if let Some(oc) = old_cf {
                            let c_val = match m {
                                Mnemonic::Shl | Mnemonic::Sal => {
                                    let bits = self.b.ins().iconst(types::I64, (w * 8) as i64);
                                    let sh = self.b.ins().isub(bits, cnt);
                                    let t = self.b.ins().ushr(a, sh);
                                    let b1 = self.b.ins().band_imm(t, 1);
                                    self.b.ins().ireduce(types::I8, b1)
                                }
                                _ => {
                                    let sh = self.b.ins().iadd_imm(cnt, -1);
                                    let t = self.b.ins().ushr(a, sh);
                                    let b1 = self.b.ins().band_imm(t, 1);
                                    self.b.ins().ireduce(types::I8, b1)
                                }
                            };
                            let cf = self.b.ins().select(nz, c_val, oc);
                            self.b.def_var(self.cf, cf);
                        }
                    }
                }
                return Ok(false);
            }

            Mnemonic::Bt | Mnemonic::Bts | Mnemonic::Btr | Mnemonic::Btc => {
                let w = self.op_size(ins, 0);
                if ins.has_lock_prefix() && ins.op0_kind() == OpKind::Memory && m != Mnemonic::Bt {
                    let addr = self.effective_addr(ins);
                    let bit_raw = self.read_op(ins, 1, w);
                    let op_code = match m {
                        Mnemonic::Bts => 8u32,
                        Mnemonic::Btr => 9u32,
                        _ => 10u32,
                    };
                    let _ = self.emit_lock_rmw(addr, bit_raw, w, op_code);
                    return Ok(false);
                }
                let a = self.read_op(ins, 0, w);
                let bit_raw = self.read_op(ins, 1, w);
                let bit = self.b.ins().band_imm(bit_raw, (w * 8 - 1) as i64);
                if (self.cur_live_flags & RflagsBits::CF) != 0 {
                    let sh = self.b.ins().ushr(a, bit);
                    let cf1 = self.b.ins().band_imm(sh, 1);
                    let cf8 = self.b.ins().ireduce(types::I8, cf1);
                    self.b.def_var(self.cf, cf8);
                }
                if m != Mnemonic::Bt {
                    let one = self.b.ins().iconst(types::I64, 1);
                    let mask = self.b.ins().ishl(one, bit);
                    let res = match m {
                        Mnemonic::Bts => self.b.ins().bor(a, mask),
                        Mnemonic::Btr => { let nm = self.b.ins().bnot(mask); self.b.ins().band(a, nm) }
                        Mnemonic::Btc => self.b.ins().bxor(a, mask),
                        _ => unreachable!(),
                    };
                    self.write_op(ins, 0, res, w);
                }
                return Ok(false);
            }

            Mnemonic::Bsf | Mnemonic::Tzcnt | Mnemonic::Bsr | Mnemonic::Lzcnt => {
                let w = self.op_size(ins, 0);
                let v_raw = self.read_op(ins, 1, w);
                let v = self.mask_width(v_raw, w);
                let is_z = self.b.ins().icmp_imm(IntCC::Equal, v, 0);
                if (self.cur_live_flags & RflagsBits::ZF) != 0 {
                    self.b.def_var(self.zf, is_z);
                }
                let res = match m {
                    Mnemonic::Bsf | Mnemonic::Tzcnt => {
                        if w == 4 {
                            let v32 = self.b.ins().ireduce(types::I32, v);
                            let c = self.b.ins().ctz(v32);
                            self.b.ins().uextend(types::I64, c)
                        } else {
                            self.b.ins().ctz(v)
                        }
                    }
                    Mnemonic::Lzcnt => {
                        if w == 4 {
                            let v32 = self.b.ins().ireduce(types::I32, v);
                            let c = self.b.ins().clz(v32);
                            self.b.ins().uextend(types::I64, c)
                        } else {
                            self.b.ins().clz(v)
                        }
                    }
                    Mnemonic::Bsr => {
                        if w == 4 {
                            let v32 = self.b.ins().ireduce(types::I32, v);
                            let c = self.b.ins().clz(v32);
                            let c64 = self.b.ins().uextend(types::I64, c);
                            let k = self.b.ins().iconst(types::I64, 31);
                            self.b.ins().isub(k, c64)
                        } else {
                            let c = self.b.ins().clz(v);
                            let k = self.b.ins().iconst(types::I64, 63);
                            self.b.ins().isub(k, c)
                        }
                    }
                    _ => unreachable!(),
                };
                if matches!(m, Mnemonic::Bsf | Mnemonic::Bsr) {
                    let old = self.read_op(ins, 0, w);
                    let sel = self.b.ins().select(is_z, old, res);
                    self.write_op(ins, 0, sel, w);
                } else {
                    self.write_op(ins, 0, res, w);
                }
                return Ok(false);
            }

            Mnemonic::Popcnt => {
                let w = self.op_size(ins, 0);
                let v_raw = self.read_op(ins, 1, w);
                let v = self.mask_width(v_raw, w);
                let res = self.b.ins().popcnt(v);
                self.write_op(ins, 0, res, w);
                self.set_logic_flags(v, w);
                return Ok(false);
            }

            // Conditional moves
            Mnemonic::Cmovo | Mnemonic::Cmovno | Mnemonic::Cmovb | Mnemonic::Cmovae
            | Mnemonic::Cmove | Mnemonic::Cmovne | Mnemonic::Cmovbe | Mnemonic::Cmova
            | Mnemonic::Cmovs | Mnemonic::Cmovns | Mnemonic::Cmovp | Mnemonic::Cmovnp
            | Mnemonic::Cmovl | Mnemonic::Cmovge | Mnemonic::Cmovle | Mnemonic::Cmovg => {
                let cc = Self::mnemonic_cc(m).unwrap();
                let cond = self.eval_cc(cc);
                let w = self.op_size(ins, 0);
                let old = self.read_op(ins, 0, w);
                let src = self.read_op(ins, 1, w);
                let nz = self.b.ins().icmp_imm(IntCC::NotEqual, cond, 0);
                let sel = self.b.ins().select(nz, src, old);
                self.write_op(ins, 0, sel, w);
                return Ok(false);
            }

            // Conditional sets
            Mnemonic::Seto | Mnemonic::Setno | Mnemonic::Setb | Mnemonic::Setae
            | Mnemonic::Sete | Mnemonic::Setne | Mnemonic::Setbe | Mnemonic::Seta
            | Mnemonic::Sets | Mnemonic::Setns | Mnemonic::Setp | Mnemonic::Setnp
            | Mnemonic::Setl | Mnemonic::Setge | Mnemonic::Setle | Mnemonic::Setg => {
                let cc = Self::mnemonic_cc(m).unwrap();
                let cond = self.eval_cc(cc);
                let c64 = self.b.ins().uextend(types::I64, cond);
                self.write_op(ins, 0, c64, 1);
                return Ok(false);
            }

            // Conditional jumps
            Mnemonic::Jo | Mnemonic::Jno | Mnemonic::Jb | Mnemonic::Jae
            | Mnemonic::Je | Mnemonic::Jne | Mnemonic::Jbe | Mnemonic::Ja
            | Mnemonic::Js | Mnemonic::Jns | Mnemonic::Jp | Mnemonic::Jnp
            | Mnemonic::Jl | Mnemonic::Jge | Mnemonic::Jle | Mnemonic::Jg => {
                let cc = Self::mnemonic_cc(m).unwrap();
                let cond = self.eval_cc(cc);
                let taken = self.b.ins().icmp_imm(IntCC::NotEqual, cond, 0);
                let target = ins.near_branch_target();
                self.emit_cond_branch(taken, target, next_pc, pc);
                return Ok(true);
            }

            Mnemonic::Jmp => {
                if matches!(ins.op0_kind(), OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16) {
                    let target = ins.near_branch_target();
                    if target <= pc {
                        self.emit_poll_backedge();
                    }
                    if let Some(&tb) = self.blocks.get(&target) {
                        self.b.ins().jump(tb, &[]);
                    } else {
                        let tv = self.b.ins().iconst(types::I64, target as i64);
                        self.emit_tail_ex(tv, Some(target), true);
                    }
                } else {
                    let tv = self.read_op(ins, 0, 8);
                    self.emit_tail_ex(tv, None, true);
                }
                return Ok(true);
            }

            Mnemonic::Call => {
                if matches!(ins.op0_kind(), OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16) {
                    let t = ins.near_branch_target();
                    let tv = self.b.ins().iconst(types::I64, t as i64);
                    self.emit_call_ex(tv, Some(t), next_pc, crate::is_guest_code_va(t));
                } else {
                    let tv = self.read_op(ins, 0, 8);
                    self.emit_call_ex(tv, None, next_pc, false);
                }
                return Ok(false);
            }

            Mnemonic::Ret => {
                let rsp = self.b.use_var(self.regs[4]);
                let ra = self.mem_load(rsp, 8);
                let pop_extra = if ins.op_count() == 1 { ins.immediate16() as i64 } else { 0 };
                let nrsp = self.b.ins().iadd_imm(rsp, 8 + pop_extra);
                self.b.def_var(self.regs[4], nrsp);
                self.flush_state_for_call_or_ret();
                self.b.ins().store(mf_trusted(), ra, self.cpu, 128);
                let ok = self.b.ins().iconst(types::I32, SE_OK as i64);
                self.emit_return(ok);
                return Ok(true);
            }

            Mnemonic::Cmpxchg => {
                let w = self.op_size(ins, 0);
                let addr = self.effective_addr(ins);
                let desired = self.read_op(ins, 1, w);
                if self.identity_mem && ins.op0_kind() == OpKind::Memory && (w == 4 || w == 8) {
                    let mask_v = self.and_imm(addr, (w - 1) as u64);
                    let aligned = self.b.ins().icmp_imm(IntCC::Equal, mask_v, 0);
                    let fast_blk = self.b.create_block();
                    let slow_blk = self.b.create_block();
                    let merge_blk = self.b.create_block();
                    self.b.ins().brif(aligned, fast_blk, &[], slow_blk, &[]);

                    self.b.switch_to_block(fast_blk);
                    let cur_rax = self.b.use_var(self.regs[0]);
                    let (old64, exp64) = if w == 4 {
                        let exp32 = self.b.ins().ireduce(types::I32, cur_rax);
                        let des32 = self.b.ins().ireduce(types::I32, desired);
                        let old32 = self.b.ins().atomic_cas(MachMemFlags::new(), addr, exp32, des32);
                        (
                            self.b.ins().uextend(types::I64, old32),
                            self.b.ins().uextend(types::I64, exp32),
                        )
                    } else {
                        let old = self.b.ins().atomic_cas(MachMemFlags::new(), addr, cur_rax, desired);
                        (old, cur_rax)
                    };
                    let eq = self.b.ins().icmp(IntCC::Equal, old64, exp64);
                    let new_rax = self.b.ins().select(eq, cur_rax, old64);
                    self.b.def_var(self.regs[0], new_rax);
                    if (self.cur_live_flags & !RflagsBits::ZF) != 0 {
                        let diff = self.b.ins().isub(exp64, old64);
                        self.set_sub_flags(exp64, old64, diff, w, true);
                    } else {
                        self.b.def_var(self.zf, eq);
                    }
                    self.b.ins().jump(merge_blk, &[]);
                    self.b.seal_block(fast_blk);

                    self.b.switch_to_block(slow_blk);
                    self.flush_state_to_cpu();
                    let fn_addr = self.helper_ptr(HelperId::LockCmpxchg);
                    let sz = self.b.ins().iconst(types::I32, (w | 0x100) as i64);
                    let call = self.b.ins().call_indirect(self.sig_cmpxchg, fn_addr, &[self.cpu, addr, desired, sz]);
                    let ok = self.b.inst_results(call)[0];
                    self.load_state_from_cpu();
                    let zf8 = self.b.ins().ireduce(types::I8, ok);
                    self.b.def_var(self.zf, zf8);
                    self.b.ins().jump(merge_blk, &[]);
                    self.b.seal_block(slow_blk);

                    self.b.switch_to_block(merge_blk);
                    self.b.seal_block(merge_blk);
                    return Ok(false);
                }
                self.flush_state_to_cpu();
                let fn_addr = self.helper_ptr(HelperId::LockCmpxchg);
                let sz = self.b.ins().iconst(types::I32, (w | if self.identity_mem { 0x100 } else { 0 }) as i64);
                let call = self.b.ins().call_indirect(self.sig_cmpxchg, fn_addr, &[self.cpu, addr, desired, sz]);
                let ok = self.b.inst_results(call)[0];
                self.load_state_from_cpu();
                let zf8 = self.b.ins().ireduce(types::I8, ok);
                self.b.def_var(self.zf, zf8);
                return Ok(false);
            }
            Mnemonic::Xadd => {
                let w = self.op_size(ins, 0);
                let addr = self.effective_addr(ins);
                let addend = self.read_op(ins, 1, w);
                let old = if self.identity_mem && (w == 4 || w == 8) {
                    let ty = if w == 4 { types::I32 } else { types::I64 };
                    let mask_v = self.and_imm(addr, (w - 1) as u64);
                    let aligned = self.b.ins().icmp_imm(IntCC::Equal, mask_v, 0);
                    let fast_blk = self.b.create_block();
                    let slow_blk = self.b.create_block();
                    let merge_blk = self.b.create_block();
                    self.b.append_block_param(merge_blk, types::I64);
                    self.b.ins().brif(aligned, fast_blk, &[], slow_blk, &[]);

                    self.b.switch_to_block(fast_blk);
                    let add_v = if w == 4 { self.b.ins().ireduce(types::I32, addend) } else { addend };
                    let old_raw = self.b.ins().atomic_rmw(ty, MachMemFlags::new(), AtomicRmwOp::Add, addr, add_v);
                    let old64 = if w == 4 { self.b.ins().uextend(types::I64, old_raw) } else { old_raw };
                    self.b.ins().jump(merge_blk, &[old64.into()]);
                    self.b.seal_block(fast_blk);

                    self.b.switch_to_block(slow_blk);
                    self.flush_state_to_cpu();
                    let fn_addr = self.helper_ptr(HelperId::LockXadd);
                    let sz = self.b.ins().iconst(types::I32, (w | 0x100) as i64);
                    let call = self.b.ins().call_indirect(self.sig_xadd, fn_addr, &[self.cpu, addr, addend, sz]);
                    let old_s = self.b.inst_results(call)[0];
                    self.load_state_from_cpu();
                    self.b.ins().jump(merge_blk, &[old_s.into()]);
                    self.b.seal_block(slow_blk);

                    self.b.switch_to_block(merge_blk);
                    self.b.seal_block(merge_blk);
                    self.b.block_params(merge_blk)[0]
                } else {
                    self.flush_state_to_cpu();
                    let fn_addr = self.helper_ptr(HelperId::LockXadd);
                    let sz = self.b.ins().iconst(types::I32, (w | if self.identity_mem { 0x100 } else { 0 }) as i64);
                    let call = self.b.ins().call_indirect(self.sig_xadd, fn_addr, &[self.cpu, addr, addend, sz]);
                    let old_s = self.b.inst_results(call)[0];
                    self.load_state_from_cpu();
                    old_s
                };
                self.write_op(ins, 1, old, w);
                let sum = self.b.ins().iadd(old, addend);
                self.set_add_flags(old, addend, sum, w, true);
                return Ok(false);
            }

            Mnemonic::Movsb | Mnemonic::Movsw | Mnemonic::Movsd | Mnemonic::Movsq
            | Mnemonic::Stosb | Mnemonic::Stosw | Mnemonic::Stosd | Mnemonic::Stosq
                if m != Mnemonic::Movsd
                    || (ins.op0_kind() != OpKind::Register && ins.op1_kind() != OpKind::Register) =>
            {
                let (op_id, esz) = match m {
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
                let rep_mode = if ins.has_rep_prefix() || ins.has_repe_prefix() { 1u32 } else { 0u32 };
                let flags = op_id | (rep_mode << 4) | if self.identity_mem { 0x100 } else { 0 };
                self.flush_state_to_cpu();
                let fn_addr = self.helper_ptr(HelperId::RepString);
                let o = self.b.ins().iconst(types::I32, flags as i64);
                let s = self.b.ins().iconst(types::I32, esz as i64);
                self.b.ins().call_indirect(self.sig_rep, fn_addr, &[self.cpu, o, s]);
                self.load_state_from_cpu();
                return Ok(false);
            }

            Mnemonic::Cpuid => {
                self.flush_state_to_cpu();
                let fn_addr = self.helper_ptr(HelperId::Cpuid);
                self.b.ins().call_indirect(self.sig_cpu_i32, fn_addr, &[self.cpu]);
                self.load_state_from_cpu();
                return Ok(false);
            }
            Mnemonic::Xgetbv => {
                self.flush_state_to_cpu();
                let fn_addr = self.helper_ptr(HelperId::Xgetbv);
                self.b.ins().call_indirect(self.sig_cpu_i32, fn_addr, &[self.cpu]);
                self.load_state_from_cpu();
                return Ok(false);
            }
            Mnemonic::Syscall => {
                let npc = self.b.ins().iconst(types::I64, next_pc as i64);
                self.b.ins().store(mf_trusted(), npc, self.cpu, 128);
                self.flush_state_to_cpu();
                let fn_addr = self.helper_ptr(HelperId::Syscall);
                self.b.ins().call_indirect(self.sig_cpu_i32, fn_addr, &[self.cpu]);
                self.load_state_from_cpu();
                return Ok(false);
            }

            // Core SSE/SSE2 moves & logic (native 128-bit SIMD / ARM64 NEON SSA Q-registers)
            Mnemonic::Movaps | Mnemonic::Movups | Mnemonic::Movdqa | Mnemonic::Movdqu
            | Mnemonic::Movapd | Mnemonic::Movupd => {
                match (ins.op0_kind(), ins.op1_kind()) {
                    (OpKind::Register, OpKind::Register) => {
                        let d = xmm_index(ins.op0_register()).unwrap();
                        let s = xmm_index(ins.op1_register()).unwrap();
                        let v = self.read_xmm(s, types::I64X2);
                        self.write_xmm(d, v);
                    }
                    (OpKind::Register, OpKind::Memory) => {
                        let d_idx = xmm_index(ins.op0_register()).unwrap();
                        let a = self.effective_addr(ins);
                        if self.identity_mem {
                            let v = self.b.ins().load(types::I64X2, MachMemFlags::new(), a, 0);
                            self.write_xmm(d_idx, v);
                        } else {
                            let fn_addr = self.helper_ptr(HelperId::LoadXmm);
                            let idx = self.b.ins().iconst(types::I32, d_idx as i64);
                            let sz = self.b.ins().iconst(types::I32, 16);
                            self.b.ins().call_indirect(self.sig_load_xmm, fn_addr, &[self.cpu, a, idx, sz]);
                        }
                    }
                    (OpKind::Memory, OpKind::Register) => {
                        let s_idx = xmm_index(ins.op1_register()).unwrap();
                        let a = self.effective_addr(ins);
                        if self.identity_mem {
                            let v = self.read_xmm(s_idx, types::I64X2);
                            self.b.ins().store(MachMemFlags::new(), v, a, 0);
                        } else {
                            let fn_addr = self.helper_ptr(HelperId::StoreXmm);
                            let idx = self.b.ins().iconst(types::I32, s_idx as i64);
                            let sz = self.b.ins().iconst(types::I32, 16);
                            self.b.ins().call_indirect(self.sig_store_xmm, fn_addr, &[self.cpu, a, idx, sz]);
                        }
                    }
                    _ => {}
                }
                return Ok(false);
            }

            Mnemonic::Xorps | Mnemonic::Xorpd | Mnemonic::Pxor
            | Mnemonic::Orps | Mnemonic::Orpd | Mnemonic::Por
            | Mnemonic::Andps | Mnemonic::Andpd | Mnemonic::Pand => {
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                // Zero-load fast path for `xorps xmmN, xmmN` / `pxor xmmN, xmmN` idiom.
                if matches!(m, Mnemonic::Xorps | Mnemonic::Xorpd | Mnemonic::Pxor)
                    && ins.op1_kind() == OpKind::Register
                    && xmm_index(ins.op1_register()) == Some(d_idx)
                {
                    let z64 = self.b.ins().iconst(types::I64, 0);
                    let zv = self.b.ins().splat(types::I64X2, z64);
                    self.write_xmm(d_idx, zv);
                    return Ok(false);
                }
                let dv = self.read_xmm(d_idx, types::I64X2);
                let sv = self.load_xmm_v128(ins, 1, types::I64X2);
                let rv = match m {
                    Mnemonic::Xorps | Mnemonic::Xorpd | Mnemonic::Pxor => self.b.ins().bxor(dv, sv),
                    Mnemonic::Orps | Mnemonic::Orpd | Mnemonic::Por => self.b.ins().bor(dv, sv),
                    _ => self.b.ins().band(dv, sv),
                };
                self.write_xmm(d_idx, rv);
                return Ok(false);
            }

            Mnemonic::Movss | Mnemonic::Movsd | Mnemonic::Movq | Mnemonic::Movd => {
                let is_64 = matches!(m, Mnemonic::Movsd | Mnemonic::Movq);
                let sz = if is_64 { 8 } else { 4 };
                match (ins.op0_kind(), ins.op1_kind()) {
                    (OpKind::Register, OpKind::Register) => {
                        let r0 = ins.op0_register();
                        let r1 = ins.op1_register();
                        match (xmm_index(r0), xmm_index(r1)) {
                            (Some(d), Some(s)) => {
                                if is_64 {
                                    let v = self.read_xmm_i64(s);
                                    if m == Mnemonic::Movq {
                                        self.write_xmm_i64_zero_hi(d, v);
                                    } else {
                                        self.write_xmm_i64_keep_hi(d, v);
                                    }
                                } else {
                                    let v = self.read_xmm_i32(s);
                                    self.write_xmm_i32_keep_hi(d, v);
                                }
                            }
                            (Some(d), None) => {
                                // movd/movq xmm, gpr
                                let v = self.read_gpr(r1);
                                let lo = if is_64 { v } else { self.b.ins().band_imm(v, 0xffff_ffff) };
                                self.write_xmm_i64_zero_hi(d, lo);
                            }
                            (None, Some(s)) => {
                                // movd/movq gpr, xmm
                                let v = if is_64 {
                                    self.read_xmm_i64(s)
                                } else {
                                    let v32 = self.read_xmm_i32(s);
                                    self.b.ins().uextend(types::I64, v32)
                                };
                                self.write_gpr(r0, v);
                            }
                            _ => {}
                        }
                    }
                    (OpKind::Register, OpKind::Memory) => {
                        let d = xmm_index(ins.op0_register()).unwrap();
                        let a = self.effective_addr(ins);
                        let v = self.mem_load(a, sz);
                        self.write_xmm_i64_zero_hi(d, v);
                    }
                    (OpKind::Memory, OpKind::Register) => {
                        let s = xmm_index(ins.op1_register()).unwrap();
                        let a = self.effective_addr(ins);
                        let v = if is_64 {
                            self.read_xmm_i64(s)
                        } else {
                            let v32 = self.read_xmm_i32(s);
                            self.b.ins().uextend(types::I64, v32)
                        };
                        self.mem_store(a, v, sz);
                    }
                    _ => {}
                }
                return Ok(false);
            }

            Mnemonic::Addss | Mnemonic::Subss | Mnemonic::Mulss | Mnemonic::Divss | Mnemonic::Sqrtss
            | Mnemonic::Addsd | Mnemonic::Subsd | Mnemonic::Mulsd | Mnemonic::Divsd | Mnemonic::Sqrtsd => {
                let is_f64 = matches!(
                    m,
                    Mnemonic::Addsd | Mnemonic::Subsd | Mnemonic::Mulsd | Mnemonic::Divsd | Mnemonic::Sqrtsd
                );
                let sz = if is_f64 { 8 } else { 4 };
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                let a = if is_f64 { self.read_xmm_f64(d_idx) } else { self.read_xmm_f32(d_idx) };
                let b_val = if ins.op1_kind() == OpKind::Register {
                    let s_idx = xmm_index(ins.op1_register()).unwrap();
                    if is_f64 { self.read_xmm_f64(s_idx) } else { self.read_xmm_f32(s_idx) }
                } else {
                    let addr = self.effective_addr(ins);
                    let raw = self.mem_load(addr, sz);
                    if is_f64 {
                        self.b.ins().bitcast(types::F64, MachMemFlags::new(), raw)
                    } else {
                        let r32 = self.b.ins().ireduce(types::I32, raw);
                        self.b.ins().bitcast(types::F32, MachMemFlags::new(), r32)
                    }
                };
                let res = match m {
                    Mnemonic::Addss | Mnemonic::Addsd => self.b.ins().fadd(a, b_val),
                    Mnemonic::Subss | Mnemonic::Subsd => self.b.ins().fsub(a, b_val),
                    Mnemonic::Mulss | Mnemonic::Mulsd => self.b.ins().fmul(a, b_val),
                    Mnemonic::Divss | Mnemonic::Divsd => self.b.ins().fdiv(a, b_val),
                    Mnemonic::Sqrtss | Mnemonic::Sqrtsd => self.b.ins().sqrt(b_val),
                    _ => unreachable!(),
                };
                if is_f64 {
                    self.write_xmm_f64_keep_hi(d_idx, res);
                } else {
                    self.write_xmm_f32_keep_hi(d_idx, res);
                }
                return Ok(false);
            }

            Mnemonic::Ucomiss | Mnemonic::Comiss | Mnemonic::Ucomisd | Mnemonic::Comisd => {
                let is_f64 = matches!(m, Mnemonic::Ucomisd | Mnemonic::Comisd);
                let sz = if is_f64 { 8 } else { 4 };
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                let a = if is_f64 { self.read_xmm_f64(d_idx) } else { self.read_xmm_f32(d_idx) };
                let b_val = if ins.op1_kind() == OpKind::Register {
                    let s_idx = xmm_index(ins.op1_register()).unwrap();
                    if is_f64 { self.read_xmm_f64(s_idx) } else { self.read_xmm_f32(s_idx) }
                } else {
                    let addr = self.effective_addr(ins);
                    let raw = self.mem_load(addr, sz);
                    if is_f64 {
                        self.b.ins().bitcast(types::F64, MachMemFlags::new(), raw)
                    } else {
                        let r32 = self.b.ins().ireduce(types::I32, raw);
                        self.b.ins().bitcast(types::F32, MachMemFlags::new(), r32)
                    }
                };
                let live = self.cur_live_flags;
                if live != 0 {
                    let unord = self.b.ins().fcmp(FloatCC::Unordered, a, b_val);
                    if (live & RflagsBits::ZF) != 0 {
                        let eq = self.b.ins().fcmp(FloatCC::Equal, a, b_val);
                        let zf8 = self.b.ins().bor(eq, unord);
                        self.b.def_var(self.zf, zf8);
                    }
                    if (live & RflagsBits::CF) != 0 {
                        let lt = self.b.ins().fcmp(FloatCC::LessThan, a, b_val);
                        let cf8 = self.b.ins().bor(lt, unord);
                        self.b.def_var(self.cf, cf8);
                    }
                    if (live & RflagsBits::PF) != 0 {
                        self.b.def_var(self.pf, unord);
                    }
                    if (live & (RflagsBits::SF | RflagsBits::OF | RflagsBits::AF)) != 0 {
                        let zero = self.b.ins().iconst(types::I8, 0);
                        if (live & RflagsBits::SF) != 0 { self.b.def_var(self.sf, zero); }
                        if (live & RflagsBits::OF) != 0 { self.b.def_var(self.of, zero); }
                        if (live & RflagsBits::AF) != 0 { self.b.def_var(self.af, zero); }
                    }
                }
                return Ok(false);
            }

            Mnemonic::Cvtsi2ss | Mnemonic::Cvtsi2sd => {
                let is_f64 = m == Mnemonic::Cvtsi2sd;
                let sw = self.op_size(ins, 1);
                let v = self.read_op(ins, 1, sw);
                let sv = self.sign_extend_from(v, sw);
                let f = self.b.ins().fcvt_from_sint(if is_f64 { types::F64 } else { types::F32 }, sv);
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                if is_f64 {
                    self.write_xmm_f64_keep_hi(d_idx, f);
                } else {
                    self.write_xmm_f32_keep_hi(d_idx, f);
                }
                return Ok(false);
            }
            Mnemonic::Cvttss2si | Mnemonic::Cvttsd2si | Mnemonic::Cvtss2si | Mnemonic::Cvtsd2si => {
                let is_f64 = matches!(m, Mnemonic::Cvttsd2si | Mnemonic::Cvtsd2si);
                let is_round = matches!(m, Mnemonic::Cvtss2si | Mnemonic::Cvtsd2si);
                let sz = if is_f64 { 8 } else { 4 };
                let fv = if ins.op1_kind() == OpKind::Register {
                    let s_idx = xmm_index(ins.op1_register()).unwrap();
                    if is_f64 { self.read_xmm_f64(s_idx) } else { self.read_xmm_f32(s_idx) }
                } else {
                    let addr = self.effective_addr(ins);
                    let raw = self.mem_load(addr, sz);
                    if is_f64 {
                        self.b.ins().bitcast(types::F64, MachMemFlags::new(), raw)
                    } else {
                        let r32 = self.b.ins().ireduce(types::I32, raw);
                        self.b.ins().bitcast(types::F32, MachMemFlags::new(), r32)
                    }
                };
                let fv = if is_round { self.b.ins().nearest(fv) } else { fv };
                let dw = self.op_size(ins, 0);
                let iv = if dw == 8 {
                    self.b.ins().fcvt_to_sint_sat(types::I64, fv)
                } else {
                    let i32v = self.b.ins().fcvt_to_sint_sat(types::I32, fv);
                    self.b.ins().uextend(types::I64, i32v)
                };
                self.write_op(ins, 0, iv, dw);
                return Ok(false);
            }
            Mnemonic::Cvtss2sd | Mnemonic::Cvtsd2ss => {
                let to_f64 = m == Mnemonic::Cvtss2sd;
                let src_sz = if to_f64 { 4 } else { 8 };
                let fv = if ins.op1_kind() == OpKind::Register {
                    let s_idx = xmm_index(ins.op1_register()).unwrap();
                    if to_f64 { self.read_xmm_f32(s_idx) } else { self.read_xmm_f64(s_idx) }
                } else {
                    let addr = self.effective_addr(ins);
                    let raw = self.mem_load(addr, src_sz);
                    if to_f64 {
                        let r32 = self.b.ins().ireduce(types::I32, raw);
                        self.b.ins().bitcast(types::F32, MachMemFlags::new(), r32)
                    } else {
                        self.b.ins().bitcast(types::F64, MachMemFlags::new(), raw)
                    }
                };
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                if to_f64 {
                    let out = self.b.ins().fpromote(types::F64, fv);
                    self.write_xmm_f64_keep_hi(d_idx, out);
                } else {
                    let out = self.b.ins().fdemote(types::F32, fv);
                    self.write_xmm_f32_keep_hi(d_idx, out);
                }
                return Ok(false);
            }

            Mnemonic::Int3 => {
                return Ok(false);
            }
            Mnemonic::Ud2 => {
                self.flush_state_to_cpu();
                let rip_v = self.b.ins().iconst(types::I64, pc as i64);
                self.b.ins().store(mf_trusted(), rip_v, self.cpu, 128);
                let err_v = self.b.ins().iconst(types::I32, SE_TRAP as i64);
                self.b.ins().store(mf_trusted(), err_v, self.cpu, 440);
                self.emit_return(err_v);
                return Ok(true);
            }

            Mnemonic::Cvtps2pd => {
                let (f0, f1) = if ins.op1_kind() == OpKind::Register {
                    let sv = self.read_xmm(xmm_index(ins.op1_register()).unwrap(), types::F32X4);
                    (self.b.ins().extractlane(sv, 0), self.b.ins().extractlane(sv, 1))
                } else {
                    let a = self.effective_addr(ins);
                    let raw = self.mem_load(a, 8);
                    let lo32 = self.b.ins().ireduce(types::I32, raw);
                    let hi_sh = self.b.ins().ushr_imm(raw, 32);
                    let hi32 = self.b.ins().ireduce(types::I32, hi_sh);
                    (
                        self.b.ins().bitcast(types::F32, MachMemFlags::new(), lo32),
                        self.b.ins().bitcast(types::F32, MachMemFlags::new(), hi32),
                    )
                };
                let d0 = self.b.ins().fpromote(types::F64, f0);
                let d1 = self.b.ins().fpromote(types::F64, f1);
                let v0 = self.b.ins().scalar_to_vector(types::F64X2, d0);
                let v = self.b.ins().insertlane(v0, d1, 1);
                self.write_xmm(xmm_index(ins.op0_register()).unwrap(), v);
                return Ok(false);
            }

            Mnemonic::Cvtpd2ps => {
                let (d0, d1) = if ins.op1_kind() == OpKind::Register {
                    let sv = self.read_xmm(xmm_index(ins.op1_register()).unwrap(), types::F64X2);
                    (self.b.ins().extractlane(sv, 0), self.b.ins().extractlane(sv, 1))
                } else {
                    let a = self.effective_addr(ins);
                    let a8 = self.b.ins().iadd_imm(a, 8);
                    let r0 = self.mem_load(a, 8);
                    let r1 = self.mem_load(a8, 8);
                    (
                        self.b.ins().bitcast(types::F64, MachMemFlags::new(), r0),
                        self.b.ins().bitcast(types::F64, MachMemFlags::new(), r1),
                    )
                };
                let f0 = self.b.ins().fdemote(types::F32, d0);
                let f1 = self.b.ins().fdemote(types::F32, d1);
                let v0 = self.b.ins().scalar_to_vector(types::F32X4, f0);
                let v = self.b.ins().insertlane(v0, f1, 1);
                self.write_xmm(xmm_index(ins.op0_register()).unwrap(), v);
                return Ok(false);
            }

            Mnemonic::Minss | Mnemonic::Maxss | Mnemonic::Minsd | Mnemonic::Maxsd => {
                let is_f64 = matches!(m, Mnemonic::Minsd | Mnemonic::Maxsd);
                let sz = if is_f64 { 8 } else { 4 };
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                let a = if is_f64 { self.read_xmm_f64(d_idx) } else { self.read_xmm_f32(d_idx) };
                let b_val = if ins.op1_kind() == OpKind::Register {
                    let s_idx = xmm_index(ins.op1_register()).unwrap();
                    if is_f64 { self.read_xmm_f64(s_idx) } else { self.read_xmm_f32(s_idx) }
                } else {
                    let addr = self.effective_addr(ins);
                    let raw = self.mem_load(addr, sz);
                    if is_f64 {
                        self.b.ins().bitcast(types::F64, MachMemFlags::new(), raw)
                    } else {
                        let r32 = self.b.ins().ireduce(types::I32, raw);
                        self.b.ins().bitcast(types::F32, MachMemFlags::new(), r32)
                    }
                };
                let cond = if matches!(m, Mnemonic::Minss | Mnemonic::Minsd) {
                    self.b.ins().fcmp(FloatCC::LessThan, a, b_val)
                } else {
                    self.b.ins().fcmp(FloatCC::GreaterThan, a, b_val)
                };
                let res = self.b.ins().select(cond, a, b_val);
                if is_f64 {
                    self.write_xmm_f64_keep_hi(d_idx, res);
                } else {
                    self.write_xmm_f32_keep_hi(d_idx, res);
                }
                return Ok(false);
            }

            Mnemonic::Andnps | Mnemonic::Andnpd | Mnemonic::Pandn => {
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                let dv = self.read_xmm(d_idx, types::I64X2);
                let sv = self.load_xmm_v128(ins, 1, types::I64X2);
                let rv = self.b.ins().band_not(sv, dv);
                self.write_xmm(d_idx, rv);
                return Ok(false);
            }

            Mnemonic::Addps | Mnemonic::Subps | Mnemonic::Mulps | Mnemonic::Divps | Mnemonic::Sqrtps => {
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                let bv = self.load_xmm_v128(ins, 1, types::F32X4);
                let rv = if m == Mnemonic::Sqrtps {
                    self.b.ins().sqrt(bv)
                } else {
                    let av = self.read_xmm(d_idx, types::F32X4);
                    match m {
                        Mnemonic::Addps => self.b.ins().fadd(av, bv),
                        Mnemonic::Subps => self.b.ins().fsub(av, bv),
                        Mnemonic::Mulps => self.b.ins().fmul(av, bv),
                        Mnemonic::Divps => self.b.ins().fdiv(av, bv),
                        _ => unreachable!(),
                    }
                };
                self.write_xmm(d_idx, rv);
                return Ok(false);
            }

            Mnemonic::Shufps => {
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                let imm = ins.immediate8();
                let av = self.read_xmm(d_idx, types::I8X16);
                let bv = self.load_xmm_v128(ins, 1, types::I8X16);
                let l0 = (imm & 3) * 4;
                let l1 = ((imm >> 2) & 3) * 4;
                let l2 = 16 + ((imm >> 4) & 3) * 4;
                let l3 = 16 + ((imm >> 6) & 3) * 4;
                let mask: [u8; 16] = [
                    l0, l0 + 1, l0 + 2, l0 + 3,
                    l1, l1 + 1, l1 + 2, l1 + 3,
                    l2, l2 + 1, l2 + 2, l2 + 3,
                    l3, l3 + 1, l3 + 2, l3 + 3,
                ];
                let shuf_imm = self.b.func.dfg.immediates.push(mask.as_slice().into());
                let rv = self.b.ins().shuffle(av, bv, shuf_imm);
                self.write_xmm(d_idx, rv);
                return Ok(false);
            }

            Mnemonic::Pshufd => {
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                let imm = ins.immediate8();
                let sv = self.load_xmm_v128(ins, 1, types::I8X16);
                let l0 = (imm & 3) * 4;
                let l1 = ((imm >> 2) & 3) * 4;
                let l2 = ((imm >> 4) & 3) * 4;
                let l3 = ((imm >> 6) & 3) * 4;
                let mask: [u8; 16] = [
                    l0, l0 + 1, l0 + 2, l0 + 3,
                    l1, l1 + 1, l1 + 2, l1 + 3,
                    l2, l2 + 1, l2 + 2, l2 + 3,
                    l3, l3 + 1, l3 + 2, l3 + 3,
                ];
                let shuf_imm = self.b.func.dfg.immediates.push(mask.as_slice().into());
                let rv = self.b.ins().shuffle(sv, sv, shuf_imm);
                self.write_xmm(d_idx, rv);
                return Ok(false);
            }

            Mnemonic::Cvtdq2ps | Mnemonic::Cvttps2dq | Mnemonic::Cvtps2dq => {
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                if m == Mnemonic::Cvtdq2ps {
                    let sv = self.load_xmm_v128(ins, 1, types::I32X4);
                    let fv = self.b.ins().fcvt_from_sint(types::F32X4, sv);
                    self.write_xmm(d_idx, fv);
                } else {
                    let sv = self.load_xmm_v128(ins, 1, types::F32X4);
                    let sv2 = if m == Mnemonic::Cvtps2dq { self.b.ins().nearest(sv) } else { sv };
                    let iv = self.b.ins().fcvt_to_sint_sat(types::I32X4, sv2);
                    self.write_xmm(d_idx, iv);
                }
                return Ok(false);
            }

            Mnemonic::Cvtdq2pd => {
                let (i0, i1) = if ins.op1_kind() == OpKind::Register {
                    let sv = self.read_xmm(xmm_index(ins.op1_register()).unwrap(), types::I32X4);
                    (self.b.ins().extractlane(sv, 0), self.b.ins().extractlane(sv, 1))
                } else {
                    let a = self.effective_addr(ins);
                    let raw = self.mem_load(a, 8);
                    let lo32 = self.b.ins().ireduce(types::I32, raw);
                    let hi_sh = self.b.ins().ushr_imm(raw, 32);
                    let hi32 = self.b.ins().ireduce(types::I32, hi_sh);
                    (lo32, hi32)
                };
                let d0 = self.b.ins().fcvt_from_sint(types::F64, i0);
                let d1 = self.b.ins().fcvt_from_sint(types::F64, i1);
                let v0 = self.b.ins().scalar_to_vector(types::F64X2, d0);
                let v = self.b.ins().insertlane(v0, d1, 1);
                self.write_xmm(xmm_index(ins.op0_register()).unwrap(), v);
                return Ok(false);
            }

            Mnemonic::Unpcklps | Mnemonic::Punpckldq | Mnemonic::Unpckhps | Mnemonic::Punpckhdq => {
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                let hi = matches!(m, Mnemonic::Unpckhps | Mnemonic::Punpckhdq);
                let av = self.read_xmm(d_idx, types::I8X16);
                let bv = self.load_xmm_v128(ins, 1, types::I8X16);
                let mask: [u8; 16] = if hi {
                    [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31]
                } else {
                    [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23]
                };
                let shuf_imm = self.b.func.dfg.immediates.push(mask.as_slice().into());
                let rv = self.b.ins().shuffle(av, bv, shuf_imm);
                self.write_xmm(d_idx, rv);
                return Ok(false);
            }

            Mnemonic::Movlhps | Mnemonic::Movhlps | Mnemonic::Punpcklqdq | Mnemonic::Punpckhqdq
            | Mnemonic::Unpcklpd | Mnemonic::Unpckhpd => {
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                let dv = self.read_xmm(d_idx, types::I64X2);
                let sv = self.load_xmm_v128(ins, 1, types::I64X2);
                let rv = match m {
                    Mnemonic::Movlhps | Mnemonic::Punpcklqdq | Mnemonic::Unpcklpd => {
                        let s_lo = self.b.ins().extractlane(sv, 0);
                        self.b.ins().insertlane(dv, s_lo, 1)
                    }
                    Mnemonic::Movhlps => {
                        let s_hi = self.b.ins().extractlane(sv, 1);
                        self.b.ins().insertlane(dv, s_hi, 0)
                    }
                    Mnemonic::Punpckhqdq | Mnemonic::Unpckhpd => {
                        let d_hi = self.b.ins().extractlane(dv, 1);
                        let s_hi = self.b.ins().extractlane(sv, 1);
                        let v0 = self.b.ins().scalar_to_vector(types::I64X2, d_hi);
                        self.b.ins().insertlane(v0, s_hi, 1)
                    }
                    _ => unreachable!(),
                };
                self.write_xmm(d_idx, rv);
                return Ok(false);
            }

            Mnemonic::Movmskps | Mnemonic::Movmskpd => {
                let s_idx = xmm_index(ins.op1_register()).unwrap();
                let mut mask = self.b.ins().iconst(types::I64, 0);
                if m == Mnemonic::Movmskps {
                    let sv = self.read_xmm(s_idx, types::I32X4);
                    for lane in 0..4u8 {
                        let w = self.b.ins().extractlane(sv, lane);
                        let w64 = self.b.ins().uextend(types::I64, w);
                        let sign = self.b.ins().ushr_imm(w64, 31);
                        let bit = if lane == 0 { sign } else { self.b.ins().ishl_imm(sign, lane as i64) };
                        mask = self.b.ins().bor(mask, bit);
                    }
                } else {
                    let sv = self.read_xmm(s_idx, types::I64X2);
                    for lane in 0..2u8 {
                        let q = self.b.ins().extractlane(sv, lane);
                        let sign = self.b.ins().ushr_imm(q, 63);
                        let bit = if lane == 0 { sign } else { self.b.ins().ishl_imm(sign, lane as i64) };
                        mask = self.b.ins().bor(mask, bit);
                    }
                }
                self.write_op(ins, 0, mask, self.op_size(ins, 0));
                return Ok(false);
            }

            Mnemonic::Pmovmskb => {
                let s_idx = xmm_index(ins.op1_register()).unwrap();
                let sv = self.read_xmm(s_idx, types::I8X16);
                let mut mask = self.b.ins().iconst(types::I64, 0);
                for lane in 0..16u8 {
                    let b = self.b.ins().extractlane(sv, lane);
                    let b64 = self.b.ins().uextend(types::I64, b);
                    let sign = self.b.ins().ushr_imm(b64, 7);
                    let bit = if lane == 0 { sign } else { self.b.ins().ishl_imm(sign, lane as i64) };
                    mask = self.b.ins().bor(mask, bit);
                }
                self.write_op(ins, 0, mask, self.op_size(ins, 0));
                return Ok(false);
            }

            Mnemonic::Movhps | Mnemonic::Movlps | Mnemonic::Movhpd | Mnemonic::Movlpd => {
                let hi = matches!(m, Mnemonic::Movhps | Mnemonic::Movhpd);
                let lane: u8 = if hi { 1 } else { 0 };
                match (ins.op0_kind(), ins.op1_kind()) {
                    (OpKind::Register, OpKind::Memory) => {
                        let d_idx = xmm_index(ins.op0_register()).unwrap();
                        let a = self.effective_addr(ins);
                        let v = self.mem_load(a, 8);
                        let dv = self.read_xmm(d_idx, types::I64X2);
                        let nv = self.b.ins().insertlane(dv, v, lane);
                        self.write_xmm(d_idx, nv);
                    }
                    (OpKind::Memory, OpKind::Register) => {
                        let s_idx = xmm_index(ins.op1_register()).unwrap();
                        let a = self.effective_addr(ins);
                        let sv = self.read_xmm(s_idx, types::I64X2);
                        let v = self.b.ins().extractlane(sv, lane);
                        self.mem_store(a, v, 8);
                    }
                    _ => {}
                }
                return Ok(false);
            }

            Mnemonic::Pcmpeqb | Mnemonic::Pcmpeqw | Mnemonic::Pcmpeqd
            | Mnemonic::Paddb | Mnemonic::Paddw | Mnemonic::Paddd | Mnemonic::Paddq
            | Mnemonic::Psubb | Mnemonic::Psubw | Mnemonic::Psubd | Mnemonic::Psubq => {
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                let vty = match m {
                    Mnemonic::Pcmpeqb | Mnemonic::Paddb | Mnemonic::Psubb => types::I8X16,
                    Mnemonic::Pcmpeqw | Mnemonic::Paddw | Mnemonic::Psubw => types::I16X8,
                    Mnemonic::Pcmpeqd | Mnemonic::Paddd | Mnemonic::Psubd => types::I32X4,
                    _ => types::I64X2,
                };
                let av = self.read_xmm(d_idx, vty);
                let bv = self.load_xmm_v128(ins, 1, vty);
                let rv = match m {
                    Mnemonic::Pcmpeqb | Mnemonic::Pcmpeqw | Mnemonic::Pcmpeqd => {
                        self.b.ins().icmp(IntCC::Equal, av, bv)
                    }
                    Mnemonic::Paddb | Mnemonic::Paddw | Mnemonic::Paddd | Mnemonic::Paddq => {
                        self.b.ins().iadd(av, bv)
                    }
                    _ => self.b.ins().isub(av, bv),
                };
                self.write_xmm(d_idx, rv);
                return Ok(false);
            }

            Mnemonic::Rdtsc => {
                let s = self.b.ins().load(types::I64, mf_trusted(), self.cpu, 424);
                let s = if self.identity_mem {
                    let ns = self.b.ins().iadd_imm(s, 1);
                    self.b.ins().store(mf_trusted(), ns, self.cpu, 424);
                    ns
                } else {
                    s
                };
                let lo = self.b.ins().band_imm(s, 0xffff_ffff);
                let hi = self.b.ins().ushr_imm(s, 32);
                self.b.def_var(self.regs[0], lo);
                self.b.def_var(self.regs[2], hi);
                return Ok(false);
            }

            Mnemonic::Pcmpgtb | Mnemonic::Pcmpgtw | Mnemonic::Pcmpgtd => {
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                let vty = match m {
                    Mnemonic::Pcmpgtb => types::I8X16,
                    Mnemonic::Pcmpgtw => types::I16X8,
                    _ => types::I32X4,
                };
                let av = self.read_xmm(d_idx, vty);
                let bv = self.load_xmm_v128(ins, 1, vty);
                let rv = self.b.ins().icmp(IntCC::SignedGreaterThan, av, bv);
                self.write_xmm(d_idx, rv);
                return Ok(false);
            }

            Mnemonic::Psllw | Mnemonic::Pslld | Mnemonic::Psllq
            | Mnemonic::Psrlw | Mnemonic::Psrld | Mnemonic::Psrlq
            | Mnemonic::Psraw | Mnemonic::Psrad => {
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                let (vty, bits) = match m {
                    Mnemonic::Psllw | Mnemonic::Psrlw | Mnemonic::Psraw => (types::I16X8, 16u64),
                    Mnemonic::Pslld | Mnemonic::Psrld | Mnemonic::Psrad => (types::I32X4, 32u64),
                    _ => (types::I64X2, 64u64),
                };
                let cnt = if ins.op1_kind() == OpKind::Immediate8 {
                    self.b.ins().iconst(types::I64, ins.immediate8() as i64)
                } else if ins.op1_kind() == OpKind::Register {
                    self.read_xmm_i64(xmm_index(ins.op1_register()).unwrap())
                } else {
                    let a = self.effective_addr(ins);
                    self.mem_load(a, 8)
                };
                let av = self.read_xmm(d_idx, vty);
                let is_arith = matches!(m, Mnemonic::Psraw | Mnemonic::Psrad);
                let ge_bits = self.b.ins().icmp_imm(IntCC::UnsignedGreaterThanOrEqual, cnt, bits as i64);
                let max_amt = self.b.ins().iconst(types::I64, (bits - 1) as i64);
                let safe_cnt = self.b.ins().select(ge_bits, max_amt, cnt);
                let shifted = match m {
                    Mnemonic::Psllw | Mnemonic::Pslld | Mnemonic::Psllq => self.b.ins().ishl(av, safe_cnt),
                    Mnemonic::Psrlw | Mnemonic::Psrld | Mnemonic::Psrlq => self.b.ins().ushr(av, safe_cnt),
                    _ => self.b.ins().sshr(av, safe_cnt),
                };
                let rv = if is_arith {
                    shifted
                } else {
                    let z64 = self.b.ins().iconst(types::I64, 0);
                    let zv = self.b.ins().splat(types::I64X2, z64);
                    let sh64 = self.xmm_cast(shifted, types::I64X2);
                    self.b.ins().select(ge_bits, zv, sh64)
                };
                self.write_xmm(d_idx, rv);
                return Ok(false);
            }

            Mnemonic::Addpd | Mnemonic::Subpd | Mnemonic::Mulpd | Mnemonic::Divpd | Mnemonic::Sqrtpd => {
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                let bv = self.load_xmm_v128(ins, 1, types::F64X2);
                let rv = if m == Mnemonic::Sqrtpd {
                    self.b.ins().sqrt(bv)
                } else {
                    let av = self.read_xmm(d_idx, types::F64X2);
                    match m {
                        Mnemonic::Addpd => self.b.ins().fadd(av, bv),
                        Mnemonic::Subpd => self.b.ins().fsub(av, bv),
                        Mnemonic::Mulpd => self.b.ins().fmul(av, bv),
                        Mnemonic::Divpd => self.b.ins().fdiv(av, bv),
                        _ => unreachable!(),
                    }
                };
                self.write_xmm(d_idx, rv);
                return Ok(false);
            }

            Mnemonic::Pinsrw | Mnemonic::Pinsrd => {
                let d_idx = xmm_index(ins.op0_register()).unwrap();
                let is_d = m == Mnemonic::Pinsrd;
                let imm = ins.immediate8() & if is_d { 3 } else { 7 };
                let w = if is_d { 4 } else { 2 };
                let val = self.read_op(ins, 1, w);
                if is_d {
                    let v32 = self.b.ins().ireduce(types::I32, val);
                    let dv = self.read_xmm(d_idx, types::I32X4);
                    let nv = self.b.ins().insertlane(dv, v32, imm);
                    self.write_xmm(d_idx, nv);
                } else {
                    let v16 = self.b.ins().ireduce(types::I16, val);
                    let dv = self.read_xmm(d_idx, types::I16X8);
                    let nv = self.b.ins().insertlane(dv, v16, imm);
                    self.write_xmm(d_idx, nv);
                }
                return Ok(false);
            }

            Mnemonic::Pextrw | Mnemonic::Pextrd => {
                let s_idx = xmm_index(ins.op1_register()).unwrap();
                let is_d = m == Mnemonic::Pextrd;
                let imm = ins.immediate8() & if is_d { 3 } else { 7 };
                let val = if is_d {
                    let sv = self.read_xmm(s_idx, types::I32X4);
                    let v32 = self.b.ins().extractlane(sv, imm);
                    self.b.ins().uextend(types::I64, v32)
                } else {
                    let sv = self.read_xmm(s_idx, types::I16X8);
                    let v16 = self.b.ins().extractlane(sv, imm);
                    self.b.ins().uextend(types::I64, v16)
                };
                self.write_op(ins, 0, val, self.op_size(ins, 0));
                return Ok(false);
            }

            Mnemonic::Cvttpd2dq | Mnemonic::Cvtpd2dq => {
                let (d0, d1) = if ins.op1_kind() == OpKind::Register {
                    let sv = self.read_xmm(xmm_index(ins.op1_register()).unwrap(), types::F64X2);
                    (self.b.ins().extractlane(sv, 0), self.b.ins().extractlane(sv, 1))
                } else {
                    let a = self.effective_addr(ins);
                    let a8 = self.b.ins().iadd_imm(a, 8);
                    let r0 = self.mem_load(a, 8);
                    let r1 = self.mem_load(a8, 8);
                    (
                        self.b.ins().bitcast(types::F64, MachMemFlags::new(), r0),
                        self.b.ins().bitcast(types::F64, MachMemFlags::new(), r1),
                    )
                };
                let (d0, d1) = if m == Mnemonic::Cvtpd2dq {
                    (self.b.ins().nearest(d0), self.b.ins().nearest(d1))
                } else {
                    (d0, d1)
                };
                let i0 = self.b.ins().fcvt_to_sint_sat(types::I32, d0);
                let i1 = self.b.ins().fcvt_to_sint_sat(types::I32, d1);
                let v0 = self.b.ins().scalar_to_vector(types::I32X4, i0);
                let v = self.b.ins().insertlane(v0, i1, 1);
                self.write_xmm(xmm_index(ins.op0_register()).unwrap(), v);
                return Ok(false);
            }

            Mnemonic::Stmxcsr => {
                let mx = self.b.ins().load(types::I32, mf_trusted(), self.cpu, 500);
                let mx64 = self.b.ins().uextend(types::I64, mx);
                self.write_op(ins, 0, mx64, 4);
                return Ok(false);
            }
            Mnemonic::Ldmxcsr => {
                let mx64 = self.read_op(ins, 0, 4);
                let mx32 = self.b.ins().ireduce(types::I32, mx64);
                self.b.ins().store(mf_trusted(), mx32, self.cpu, 500);
                return Ok(false);
            }
            Mnemonic::Fnstcw | Mnemonic::Fstcw => {
                let cw = self.b.ins().iconst(types::I64, 0x027F);
                self.write_op(ins, 0, cw, 2);
                return Ok(false);
            }
            Mnemonic::Fnstsw | Mnemonic::Fstsw => {
                let sw = self.b.ins().iconst(types::I64, 0);
                self.write_op(ins, 0, sw, 2);
                return Ok(false);
            }
            Mnemonic::Fldcw | Mnemonic::Fnclex | Mnemonic::Fclex | Mnemonic::Wait | Mnemonic::Fninit | Mnemonic::Finit => {
                return Ok(false);
            }

            _ => {
                if let Some(ended) = self.lower_ext_insn(ins)? {
                    return Ok(ended);
                }
                // Fail-closed runtime stop with exact PC & mnemonic ID (no silent miscompilation).
                if std::env::var_os("NINAH_JIT_VERBOSE").is_some() {
                    let mut fmt = IntelFormatter::new();
                    let mut text = String::new();
                    fmt.format(ins, &mut text);
                    eprintln!("se64_jit_unlowered pc=0x{pc:x} ins=\"{text}\"");
                }
                self.flush_state_to_cpu();
                let fn_addr = self.helper_ptr(HelperId::Unsupported);
                let pc_v = self.b.ins().iconst(types::I64, pc as i64);
                let mid = self.b.ins().iconst(types::I32, m as u32 as i64);
                let call = self.b.ins().call_indirect(self.sig_unsupported, fn_addr, &[self.cpu, pc_v, mid]);
                let rc = self.b.inst_results(call)[0];
                self.emit_return(rc);
                return Ok(true);
            }
        }
    }
}

/// Compile a decoded x86-64 function to relocatable native host machine code via Cranelift.
pub fn compile_function(
    decoded: &DecodedFunction,
    stop_pc: u64,
    identity_mem: bool,
) -> Result<CompiledCode, String> {
    compile_function_for_isa(decoded, stop_pc, identity_mem, host_isa())
}

/// Compile a decoded x86-64 function for an explicit Cranelift `TargetIsa` (e.g. `aarch64-linux-android`).
pub fn compile_function_for_isa(
    decoded: &DecodedFunction,
    stop_pc: u64,
    identity_mem: bool,
    isa: &dyn cranelift_codegen::isa::TargetIsa,
) -> Result<CompiledCode, String> {
    let live_flags = compute_live_flags(decoded, stop_pc, identity_mem);
    let usage = compute_function_usage(decoded, &live_flags);
    /* Enforce hardware ARM64 LDAR/STLR TSO ordering automatically on functions containing
     * LOCK/atomic instructions (lock-free MPMC queues, spinlocks, allocators) while keeping
     * full-speed relaxed LDR/STR on the remaining 98%+ of scalar/rendering/DSP functions. */
    let arm_tso = matches!(isa.triple().architecture, target_lexicon::Architecture::Aarch64(_))
        && !arm_tso_disabled()
        && (strict_arm_tso_enabled() || usage.has_lock_atomic);
    let cc = CallConv::triple_default(isa.triple());

    let mut sig = Signature::new(cc);
    sig.params.push(AbiParam::new(types::I64)); // SeCpu *
    sig.returns.push(AbiParam::new(types::I32)); // int rc

    let mut ctx = Context::new();
    ctx.func.name = UserFuncName::user(0, decoded.entry as u32);
    ctx.func.signature = sig;

    let mut fb_ctx = FunctionBuilderContext::new();
    {
        let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);

        let entry_blk = b.create_block();
        b.append_block_params_for_function_params(entry_blk);
        b.switch_to_block(entry_blk);
        let cpu = b.block_params(entry_blk)[0];

        let regs: [Variable; 16] = core::array::from_fn(|_| b.declare_var(types::I64));
        let xmms: [Variable; 16] = core::array::from_fn(|_| b.declare_var(types::I64X2));
        let cf = b.declare_var(types::I8);
        let zf = b.declare_var(types::I8);
        let sf = b.declare_var(types::I8);
        let of = b.declare_var(types::I8);
        let pf = b.declare_var(types::I8);
        let af = b.declare_var(types::I8);
        let df = b.declare_var(types::I8);

        let mk_sig = |b: &mut FunctionBuilder, params: &[types::Type], ret: Option<types::Type>| {
            let mut s = Signature::new(cc);
            for &t in params {
                s.params.push(AbiParam::new(t));
            }
            if let Some(r) = ret {
                s.returns.push(AbiParam::new(r));
            }
            b.import_signature(s)
        };

        let sig_load_u64 = mk_sig(&mut b, &[types::I64, types::I64, types::I32], Some(types::I64));
        let sig_store_u64 = mk_sig(&mut b, &[types::I64, types::I64, types::I64, types::I32], None);
        let sig_load_xmm = mk_sig(&mut b, &[types::I64, types::I64, types::I32, types::I32], None);
        let sig_store_xmm = mk_sig(&mut b, &[types::I64, types::I64, types::I32, types::I32], None);
        let sig_call_guest = mk_sig(&mut b, &[types::I64, types::I64, types::I64], Some(types::I32));
        let sig_finish_direct = mk_sig(&mut b, &[types::I64, types::I32, types::I64], Some(types::I32));
        let sig_tail_guest = mk_sig(&mut b, &[types::I64, types::I64], Some(types::I32));
        let sig_cpu_i32 = mk_sig(&mut b, &[types::I64], Some(types::I32));
        let sig_poll = mk_sig(&mut b, &[types::I64, types::I64], Some(types::I32));
        let sig_cmpxchg = mk_sig(&mut b, &[types::I64, types::I64, types::I64, types::I32], Some(types::I32));
        let sig_xadd = mk_sig(&mut b, &[types::I64, types::I64, types::I64, types::I32], Some(types::I64));
        let sig_idiv = mk_sig(&mut b, &[types::I64, types::I64, types::I32, types::I32], Some(types::I32));
        let sig_mul128 = mk_sig(&mut b, &[types::I64, types::I64, types::I32, types::I32], Some(types::I32));
        let sig_rep = mk_sig(&mut b, &[types::I64, types::I32, types::I32], Some(types::I32));
        let sig_x87 = mk_sig(&mut b, &[types::I64, types::I64, types::I32], Some(types::I32));
        let sig_x87_4 = mk_sig(&mut b, &[types::I64, types::I32, types::I64, types::I32], Some(types::I32));
        let sig_unsupported = mk_sig(&mut b, &[types::I64, types::I64, types::I32], Some(types::I32));

        let mut blocks = HashMap::with_capacity(decoded.block_starts.len());
        for &start in &decoded.block_starts {
            if decoded.instructions.contains_key(&start) {
                blocks.insert(start, b.create_block());
            }
        }

        let mut lower = Lowerer {
            b: &mut b,
            cpu,
            regs,
            xmms,
            cf,
            zf,
            sf,
            of,
            pf,
            af,
            df,
            blocks,
            identity_mem,
            arm_tso,
            cur_live_flags: ALL_ARITH_FLAGS,
            entry_pc: decoded.entry,
            insn_count: decoded.instructions.len(),
            usage,
            helper_gvs: [None; HELPER_COUNT],
            sig_load_u64,
            sig_store_u64,
            sig_load_xmm,
            sig_store_xmm,
            sig_call_guest,
            sig_finish_direct,
            sig_tail_guest,
            sig_cpu_i32,
            sig_poll,
            sig_cmpxchg,
            sig_xadd,
            sig_idiv,
            sig_mul128,
            sig_rep,
            sig_x87,
            sig_x87_4,
            sig_unsupported,
        };

        lower.load_state_entry();
        let first_blk = *lower.blocks.get(&decoded.entry).unwrap();
        lower.b.ins().jump(first_blk, &[]);
        lower.b.seal_block(entry_blk);

        // Emit every decoded basic block in deterministic address order.
        let mut sorted_starts: Vec<u64> = lower.blocks.keys().copied().collect();
        sorted_starts.sort_unstable();

        for &start_pc in &sorted_starts {
            let blk = lower.blocks[&start_pc];
            lower.b.switch_to_block(blk);

            let mut pc = start_pc;
            let mut terminated = false;
            let mut steps_in_blk = 0u64;

            while let Some(ins) = decoded.instructions.get(&pc) {
                if pc != start_pc && lower.blocks.contains_key(&pc) {
                    // Fallthrough into next basic block
                    let next_blk = lower.blocks[&pc];
                    if !identity_mem && steps_in_blk > 0 {
                        let s = lower.b.ins().load(types::I64, mf_trusted(), lower.cpu, 424);
                        let ns = lower.b.ins().iadd_imm(s, steps_in_blk as i64);
                        lower.b.ins().store(mf_trusted(), ns, lower.cpu, 424);
                    }
                    lower.b.ins().jump(next_blk, &[]);
                    terminated = true;
                    break;
                }
                steps_in_blk += 1;
                lower.cur_live_flags = live_flags.get(&pc).copied().unwrap_or(ALL_ARITH_FLAGS);
                let ended = lower.lower_insn(ins, stop_pc)?;
                if ended {
                    terminated = true;
                    break;
                }
                pc = ins.next_ip();
            }

            if !terminated {
                // Reached end of decoded span without explicit branch/ret: tail dispatch to pc.
                let tv = lower.b.ins().iconst(types::I64, pc as i64);
                lower.emit_tail(tv);
            }
        }

        lower.b.seal_all_blocks();
        drop(lower);
        b.finalize(isa.frontend_config());
    }

    let (bytes, raw_relocs) = {
        let compiled = ctx
            .compile(isa, &mut Default::default())
            .map_err(|e| format!("cranelift compile error: {e:?}"))?;

        let mut raw_relocs = Vec::with_capacity(compiled.buffer.relocs().len());
        for r in compiled.buffer.relocs() {
            if r.kind != Reloc::Abs8 || r.addend != 0 {
                return Err(format!(
                    "unsupported reloc kind {:?} addend={} in 0x{:x}",
                    r.kind, r.addend, decoded.entry
                ));
            }
            match &r.target {
                RelocTarget::ExternalName(ExternalName::User(uref)) => {
                    raw_relocs.push((r.offset, *uref));
                }
                other => {
                    return Err(format!(
                        "unexpected non-user reloc target {other:?} in 0x{:x}",
                        decoded.entry
                    ));
                }
            }
        }
        (compiled.code_buffer().to_vec(), raw_relocs)
    };

    let relocs: Vec<(u32, u16)> = raw_relocs
        .into_iter()
        .map(|(off, uref)| (off, ctx.func.params.user_named_funcs()[uref].index as u16))
        .collect();

    Ok(CompiledCode { bytes, relocs, direct_branches: Vec::new() })
}
