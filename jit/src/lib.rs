//! Clean-room `libninahjit.so` entrypoint: on-device x86-64 -> ARM64/x86-64 Cranelift JIT
//! for multi-module Win64 PE images (zero copyrighted game bytes).

pub mod arena;
pub mod cache;
pub mod cpu;
pub mod decoder;
pub mod lower;
pub mod lower_ext;
pub mod memory;
pub mod sha256;

use crate::arena::{CodeTable, WxArena};
use crate::cache::{DiskCache, FLAG_EH};
use crate::cpu::*;
use crate::decoder::MappedPe;
use core::ffi::{c_char, c_void, CStr};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

struct JitEngine {
    images: RwLock<Vec<MappedPe>>,
    nt_table: CodeTable,
    direct_hosts: RwLock<HashMap<u64, SeNtFn64>>,
    arena: WxArena,
    compile_lock: Mutex<()>,
    cache: RwLock<Option<DiskCache>>,
    compiled_count: AtomicU64,
    cache_loaded_count: AtomicU64,
}

impl JitEngine {
    fn new() -> Self {
        Self {
            images: RwLock::new(Vec::new()),
            nt_table: CodeTable::new(),
            direct_hosts: RwLock::new(HashMap::new()),
            arena: WxArena::new(),
            compile_lock: Mutex::new(()),
            cache: RwLock::new(None),
            compiled_count: AtomicU64::new(0),
            cache_loaded_count: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub(crate) fn nt_fast_lookup(&self, target: u64) -> Option<(SeNtFn64, bool)> {
        if let Some(hit) = self.nt_table.get_tagged(target) {
            return Some(hit);
        }
        self.find_or_compile(target)
    }

    fn find_or_compile(&self, target: u64) -> Option<(SeNtFn64, bool)> {
        if let Some(hit) = self.nt_table.get_tagged(target) {
            return Some(hit);
        }

        let _guard = self.compile_lock.lock().unwrap();
        if let Some(hit) = self.nt_table.get_tagged(target) {
            return Some(hit);
        }

        let imgs = self.images.read().unwrap();
        let pe = imgs.iter().find(|p| p.contains_code(target))?;
        let has_eh = pe.is_eh_entry(target);

        let decoded = match decoder::decode_function(pe, target, 0) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[jit] decode_err target=0x{target:x} err={e}");
                return None;
            }
        };

        // Direct PLT-thunk aliasing: if this function is an ELF PLT stub
        // (`[endbr64;] jmp qword ptr [rip + got_off]`) whose GOT slot already points
        // to a registered direct host shim (`malloc`, `free`, `memcpy`, `pthread_mutex_lock`, etc.),
        // bind the PLT entry's CodeTable slot straight to the native host shim!
        // This eliminates the PLT stub, SE_TAIL_PENDING, and se_jit_finish_direct_call completely!
        if !has_eh && decoded.instructions.len() <= 2 {
            use iced_x86::{Mnemonic, OpKind, Register};
            let mut jmp_ins = None;
            let mut only_plt = true;
            for ins in decoded.instructions.values() {
                match ins.mnemonic() {
                    Mnemonic::Endbr64 | Mnemonic::Nop => {}
                    Mnemonic::Jmp
                        if jmp_ins.is_none()
                            && ins.op0_kind() == OpKind::Memory
                            && ins.memory_base() == Register::RIP
                            && ins.memory_index() == Register::None =>
                    {
                        jmp_ins = Some(*ins);
                    }
                    _ => {
                        only_plt = false;
                        break;
                    }
                }
            }
            if only_plt {
                if let Some(ins) = jmp_ins {
                    let got_va = ins.memory_displacement64();
                    if got_va >= pe.base && got_va.saturating_add(8) <= pe.base + pe.size as u64 {
                        let resolved = unsafe { core::ptr::read_unaligned(got_va as *const u64) };
                        if let Some(&direct_fn) = self.direct_hosts.read().unwrap().get(&resolved) {
                            self.nt_table.insert_tagged(target, direct_fn, false);
                            return Some((direct_fn, false));
                        }
                    }
                }
            }
        }

        let compiled = match lower::compile_function(&decoded, 0, true) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[jit] compile_err target=0x{target:x} err={e}");
                return None;
            }
        };

        // Persist unpatched template bytes + relocs to on-device cache before patching.
        if let Ok(cache_guard) = self.cache.read() {
            if let Some(ref dc) = *cache_guard {
                let flags = if has_eh { FLAG_EH } else { 0 };
                dc.append(target, flags, &compiled);
            }
        }

        let mut patched = compiled.bytes;
        if let Err(e) = lower::patch_relocs(&mut patched, &compiled.relocs) {
            eprintln!("[jit] reloc_err target=0x{target:x} err={e}");
            return None;
        }

        // Concurrent-safe W^X emit: never toggles PROT_EXEC off any page with live code.
        let ptr = match self.arena.emit_live(&patched) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[jit] arena_err target=0x{target:x} err={e}");
                return None;
            }
        };

        let func: SeNtFn64 = unsafe { core::mem::transmute(ptr) };
        self.nt_table.insert_tagged(target, func, has_eh);
        let n = self.compiled_count.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || (n & (n - 1)) == 0 {
            eprintln!(
                "[jit] compiled count={n} target=0x{target:x} insns={} bytes={} eh={}",
                decoded.instructions.len(),
                patched.len(),
                has_eh as u8
            );
        }
        Some((func, has_eh))
    }
}

static ENGINE: OnceLock<JitEngine> = OnceLock::new();
static CODE_MIN_VA: AtomicU64 = AtomicU64::new(u64::MAX);
static CODE_MAX_VA: AtomicU64 = AtomicU64::new(0);

fn record_code_bounds(lo: u64, hi: u64) {
    let mut cur = CODE_MIN_VA.load(Ordering::Relaxed);
    while lo < cur {
        match CODE_MIN_VA.compare_exchange_weak(cur, lo, Ordering::Release, Ordering::Relaxed) {
            Ok(_) => break,
            Err(v) => cur = v,
        }
    }
    let mut cur_hi = CODE_MAX_VA.load(Ordering::Relaxed);
    while hi > cur_hi {
        match CODE_MAX_VA.compare_exchange_weak(cur_hi, hi, Ordering::Release, Ordering::Relaxed) {
            Ok(_) => break,
            Err(v) => cur_hi = v,
        }
    }
}

#[inline(always)]
pub(crate) fn is_guest_code_va(va: u64) -> bool {
    let lo = CODE_MIN_VA.load(Ordering::Acquire);
    let hi = CODE_MAX_VA.load(Ordering::Acquire);
    va >= lo && va < hi
}

fn engine() -> &'static JitEngine {
    ENGINE.get_or_init(JitEngine::new)
}

#[inline(always)]
pub(crate) fn nt_fast_lookup_global(entry: u64) -> Option<(SeNtFn64, bool)> {
    engine().nt_fast_lookup(entry)
}

#[inline(always)]
pub(crate) fn code_table_slots_ptr() -> u64 {
    engine().nt_table.slots_ptr() as u64
}

// ============================================================================
// Clean-room C ABI (`runtime/src/w64_jit.h`)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn w64_jit_lookup_host_pc(host_pc: usize, off_out: *mut usize) -> u64 {
    if let Some(eng) = ENGINE.get() {
        let (va, off) = eng.nt_table.lookup_host_pc(host_pc);
        if !off_out.is_null() {
            *off_out = off;
        }
        return va;
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn w64_jit_set_eh_hook(eh_call_fn: *mut c_void) {
    memory::EH_CALL_HOOK.store(eh_call_fn, Ordering::Release);
}

#[cfg(target_os = "android")]
extern "C" {
    fn __android_log_write(prio: i32, tag: *const c_char, text: *const c_char) -> i32;
}

fn install_panic_hook() {
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| {
        std::panic::set_hook(Box::new(|info| {
            let msg = format!("[BG3JIT PANIC] {info}");
            eprintln!("{msg}");
            #[cfg(target_os = "android")]
            unsafe {
                let tag = b"BG3JIT\0".as_ptr() as *const c_char;
                if let Ok(cmsg) = std::ffi::CString::new(msg.as_str()) {
                    __android_log_write(6 /* ANDROID_LOG_ERROR */, tag, cmsg.as_ptr());
                }
            }
        }));
    });
}

#[no_mangle]
pub unsafe extern "C" fn w64_jit_init(
    image_base: u64,
    image_bytes: *const u8,
    image_size: usize,
    cache_dir: *const c_char,
) -> i32 {
    install_panic_hook();
    if image_bytes.is_null() || image_size == 0 {
        return -1;
    }
    let eng = engine();
    let pe = MappedPe::from_memory(image_base, image_bytes, image_size);
    let pe_slice = core::slice::from_raw_parts(image_bytes, image_size);
    /* Hash the first executable (.text) section only so runtime GOT/IAT patching with
     * host ASLR data-import addresses never invalidates the persistent disk cache. */
    let mut hash_slice = pe_slice;
    if pe_slice.len() >= 64 && &pe_slice[0..4] == b"\x7fELF" && pe_slice[4] == 2 && pe_slice[5] == 1 {
        let e_phoff = u64::from_le_bytes(pe_slice[32..40].try_into().unwrap()) as usize;
        let e_phentsize = u16::from_le_bytes(pe_slice[54..56].try_into().unwrap()) as usize;
        let e_phnum = u16::from_le_bytes(pe_slice[56..58].try_into().unwrap()) as usize;
        for i in 0..e_phnum {
            let po = e_phoff.saturating_add(i.saturating_mul(e_phentsize));
            if po + 56 > pe_slice.len() { break; }
            let p_type = u32::from_le_bytes(pe_slice[po..po + 4].try_into().unwrap());
            let p_flags = u32::from_le_bytes(pe_slice[po + 4..po + 8].try_into().unwrap());
            let p_vaddr = u64::from_le_bytes(pe_slice[po + 16..po + 24].try_into().unwrap()) as usize;
            let p_filesz = u64::from_le_bytes(pe_slice[po + 32..po + 40].try_into().unwrap()) as usize;
            if p_type == 1 && (p_flags & 1) != 0 && p_filesz > 0 {
                let end = p_vaddr.saturating_add(p_filesz).min(pe_slice.len());
                if end > p_vaddr {
                    hash_slice = &pe_slice[p_vaddr..end];
                    break;
                }
            }
        }
    } else if pe_slice.len() >= 0x40 {
        let pe_off = u32::from_le_bytes([pe_slice[0x3c], pe_slice[0x3d], pe_slice[0x3e], pe_slice[0x3f]]) as usize;
        if pe_off + 24 <= pe_slice.len() {
            let nsecs = u16::from_le_bytes([pe_slice[pe_off + 6], pe_slice[pe_off + 7]]) as usize;
            let opt_sz = u16::from_le_bytes([pe_slice[pe_off + 20], pe_slice[pe_off + 21]]) as usize;
            let sec_base = pe_off + 24 + opt_sz;
            for i in 0..nsecs {
                let so = sec_base + i * 40;
                if so + 40 > pe_slice.len() { break; }
                let ch = u32::from_le_bytes([pe_slice[so + 36], pe_slice[so + 37], pe_slice[so + 38], pe_slice[so + 39]]);
                if (ch & 0x2000_0000) != 0 {
                    let vs = u32::from_le_bytes([pe_slice[so + 8], pe_slice[so + 9], pe_slice[so + 10], pe_slice[so + 11]]) as usize;
                    let va = u32::from_le_bytes([pe_slice[so + 12], pe_slice[so + 13], pe_slice[so + 14], pe_slice[so + 15]]) as usize;
                    let end = va.saturating_add(vs).min(pe_slice.len());
                    if end > va {
                        hash_slice = &pe_slice[va..end];
                        break;
                    }
                }
            }
        }
    }
    let pe_sha16 = sha256::sha256_hex_prefix(hash_slice, 8);

    eng.nt_table.clear();
    let cache_dir_str = if !cache_dir.is_null() {
        CStr::from_ptr(cache_dir).to_str().unwrap_or("")
    } else {
        ""
    };
    let (dc, loaded) = DiskCache::open_and_load(
        cache_dir_str,
        &pe_sha16,
        image_size as u64,
        &eng.arena,
        &eng.nt_table,
    );
    eng.cache_loaded_count.store(loaded as u64, Ordering::Relaxed);
    *eng.cache.write().unwrap() = dc;

    eprintln!(
        "[jit] init base=0x{:x} size=0x{:x} code=0x{:x}..0x{:x} pdata={} eh={} cached={} sha16={}",
        pe.base,
        pe.size,
        pe.code_lo,
        pe.code_hi,
        pe.pdata.len(),
        pe.eh_funcs.len(),
        loaded,
        pe_sha16
    );
    CODE_MIN_VA.store(pe.code_lo, Ordering::Release);
    CODE_MAX_VA.store(pe.code_hi, Ordering::Release);
    let mut imgs = eng.images.write().unwrap();
    imgs.clear();
    imgs.push(pe);
    0
}

#[no_mangle]
pub unsafe extern "C" fn w64_jit_add_image(
    image_base: u64,
    image_bytes: *const u8,
    image_size: usize,
) -> i32 {
    if image_bytes.is_null() || image_size == 0 {
        return -1;
    }
    let eng = engine();
    let pe = MappedPe::from_memory(image_base, image_bytes, image_size);
    record_code_bounds(pe.code_lo, pe.code_hi);
    eprintln!(
        "[jit] add_image base=0x{:x} size=0x{:x} code=0x{:x}..0x{:x} pdata={} eh={}",
        pe.base,
        pe.size,
        pe.code_lo,
        pe.code_hi,
        pe.pdata.len(),
        pe.eh_funcs.len()
    );
    eng.images.write().unwrap().push(pe);
    0
}

#[no_mangle]
pub unsafe extern "C" fn w64_jit_call(c: *mut SeCpu, mut target: u64) -> i32 {
    if c.is_null() {
        return SE_TARGET;
    }
    let eng = engine();
    loop {
        let Some((func, has_eh)) = eng.nt_fast_lookup(target) else {
            if let Some(disp) = (*c).dispatch {
                return disp(c, target);
            }
            (*c).rip = target;
            (*c).error = SE_TARGET;
            return SE_TARGET;
        };
        let rc = memory::invoke_jit(c, target, func, has_eh);
        if rc == SE_TAIL_PENDING && (*c).error == SE_OK {
            target = (*c).rip;
            continue;
        }
        return rc;
    }
}

/// Direct continuation entry (skips EH push since caller's landing pad is already active).
#[no_mangle]
pub unsafe extern "C" fn w64_jit_call_raw(c: *mut SeCpu, mut target: u64) -> i32 {
    if c.is_null() {
        return SE_TARGET;
    }
    let eng = engine();
    let Some((func, _)) = eng.nt_fast_lookup(target) else {
        (*c).rip = target;
        (*c).error = SE_TARGET;
        return SE_TARGET;
    };
    let mut rc = func(c);
    while rc == SE_TAIL_PENDING && (*c).error == SE_OK {
        target = (*c).rip;
        let Some((f2, eh2)) = eng.nt_fast_lookup(target) else {
            if let Some(disp) = (*c).dispatch {
                return disp(c, target);
            }
            (*c).rip = target;
            (*c).error = SE_TARGET;
            return SE_TARGET;
        };
        rc = memory::invoke_jit(c, target, f2, eh2);
    }
    rc
}

#[no_mangle]
pub unsafe extern "C" fn w64_jit_register_direct(target: u64, host_fn: *const c_void) {
    if target == 0 || host_fn.is_null() {
        return;
    }
    let eng = engine();
    let func: SeNtFn64 = core::mem::transmute(host_fn);
    eng.direct_hosts.write().unwrap().insert(target, func);
    eng.nt_table.insert_tagged(target, func, false);
}

#[no_mangle]
pub extern "C" fn w64_jit_stats(compiled_out: *mut u64, cached_out: *mut u64) {
    let eng = engine();
    if !compiled_out.is_null() {
        unsafe { *compiled_out = eng.compiled_count.load(Ordering::Relaxed); }
    }
    if !cached_out.is_null() {
        unsafe { *cached_out = eng.cache_loaded_count.load(Ordering::Relaxed); }
    }
}

#[cfg(test)]
mod opt_tests {
    use super::*;
    use std::ptr;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn test_inline_calls_atomics_and_vector_ops() {
        let _guard = TEST_LOCK.lock().unwrap();
        // Build a tiny synthetic x86-64 code buffer at an aligned guest base:
        //   0x00: callee1: add eax, 7; ret
        //   0x10: callee2 (tail-jumps to callee1): add eax, 10; jmp callee1
        //   0x20: caller:
        //           call callee1         (direct call: +7)
        //           call callee2         (direct call + tail jump: +17 -> 24)
        //           lea rcx, [rip + ...] (indirect call to callee1: +7 -> 31)
        //           call rcx
        //           lock xadd [rdi], eax (atomically adds 31 to *rdi=100 -> *rdi=131, eax=100)
        //           lock add dword ptr [rdi], 5 (*rdi=136)
        //           shufps xmm0, xmm1, 0xE4
        //           pshufd xmm2, xmm0, 0x1B
        //           unpcklps xmm3, xmm1
        //           cvtdq2ps xmm4, xmm4
        //           cvttps2dq xmm5, xmm4
        //           minps xmm6, xmm7
        //           maxps xmm8, xmm7
        //           cmpps xmm9, xmm7, 1
        //           rcpps xmm10, xmm10
        //           rsqrtps xmm11, xmm11
        //           ret
        let mut code = vec![0x90u8; 0x2000];
        let base_off = 0x1000usize;
        // +0x00: add eax, 7 (83 C0 07); ret (C3)
        code[base_off + 0x00..base_off + 0x04].copy_from_slice(&[0x83, 0xC0, 0x07, 0xC3]);
        // +0x10: add eax, 10 (83 C0 0A); jmp rel8 -21 (EB EB -> +0x15 - 21 = +0x00)
        code[base_off + 0x10..base_off + 0x15].copy_from_slice(&[0x83, 0xC0, 0x0A, 0xEB, 0xEB]);
        // +0x20:
        let caller_seq: &[u8] = &[
            // call +0x00 (from +0x20 -> next=+0x25, rel32 = -37 = 0xFFFFFFDB)
            0xE8, 0xDB, 0xFF, 0xFF, 0xFF,
            // call +0x10 (from +0x25 -> next=+0x2A, rel32 = -26 = 0xFFFFFFE6)
            0xE8, 0xE6, 0xFF, 0xFF, 0xFF,
            // call rcx (FF D1)
            0xFF, 0xD1,
            // lock xadd dword ptr [rdi], eax (F0 0F C1 07)
            0xF0, 0x0F, 0xC1, 0x07,
            // lock add dword ptr [rdi], 5 (F0 83 07 05)
            0xF0, 0x83, 0x07, 0x05,
            // shufps xmm0, xmm1, 0x88 (0F C6 C1 88) -> [a0, a2, b0, b2]
            0x0F, 0xC6, 0xC1, 0x88,
            // pshufd xmm2, xmm0, 0x1B (66 0F 70 D0 1B) -> reverse lanes [3,2,1,0]
            0x66, 0x0F, 0x70, 0xD0, 0x1B,
            // unpcklps xmm3, xmm1 (0F 14 D9) -> [x3[0], x1[0], x3[1], x1[1]]
            0x0F, 0x14, 0xD9,
            // cvtdq2ps xmm4, xmm4 (0F 5B E4)
            0x0F, 0x5B, 0xE4,
            // cvttps2dq xmm5, xmm4 (F3 0F 5B EC)
            0xF3, 0x0F, 0x5B, 0xEC,
            // minps xmm6, xmm7 (0F 5D F7)
            0x0F, 0x5D, 0xF7,
            // maxps xmm8, xmm7 (44 0F 5F C7)
            0x44, 0x0F, 0x5F, 0xC7,
            // cmpps xmm9, xmm7, 1 (lt) (44 0F C2 CF 01)
            0x44, 0x0F, 0xC2, 0xCF, 0x01,
            // rcpps xmm10, xmm10 (45 0F 53 D2)
            0x45, 0x0F, 0x53, 0xD2,
            // rsqrtps xmm11, xmm11 (45 0F 52 DB)
            0x45, 0x0F, 0x52, 0xDB,
            // ret
            0xC3,
        ];
        code[base_off + 0x20..base_off + 0x20 + caller_seq.len()].copy_from_slice(caller_seq);

        let base = code.as_ptr() as u64;
        let cbase = base + base_off as u64;
        unsafe {
            assert_eq!(w64_jit_init(base, code.as_ptr(), code.len(), ptr::null()), 0);
        }

        // 1) Cross-compile caller & callees to aarch64-linux-android (verifies Cranelift ARM64 IR!)
        let pe = unsafe { decoder::MappedPe::from_memory(base, code.as_ptr(), code.len()) };
        for off in [0x00u64, 0x10, 0x20] {
            let dec = decoder::decode_function(&pe, cbase + off, 0).expect("decode failed");
            let arm = lower::compile_function_for_isa(&dec, 0, true, lower::aarch64_android_isa())
                .expect("aarch64 compile failed");
            assert!(!arm.bytes.is_empty());
        }

        // 2) Execute twice on host (first run compiles/populates CodeTable, second run hits inline fast-path!)
        let mut stack = vec![0u64; 256];
        for run in 0..2 {
            let mut atomic_cell: u32 = 100;
            let mut cpu: SeCpu = unsafe { core::mem::zeroed() };
            let sp = (stack.as_mut_ptr() as u64 + 1024) & !15;
            unsafe { *(sp as *mut u64) = 0xDEAD_BEEF_CAFE_0000; }
            cpu.r[4] = sp;
            cpu.r[0] = 0; // eax = 0
            cpu.r[1] = cbase + 0x00; // rcx = callee1
            cpu.r[7] = (&mut atomic_cell as *mut u32) as u64; // rdi
            cpu.step_limit = u64::MAX;
            cpu.call_limit = 64;

            let set_f32x4 = |c: &mut SeCpu, idx: usize, v: [f32; 4]| {
                for i in 0..4 {
                    c.xmm[idx][i * 4..i * 4 + 4].copy_from_slice(&v[i].to_le_bytes());
                }
            };
            let get_f32x4 = |c: &SeCpu, idx: usize| -> [f32; 4] {
                core::array::from_fn(|i| f32::from_le_bytes(c.xmm[idx][i * 4..i * 4 + 4].try_into().unwrap()))
            };
            let get_i32x4 = |c: &SeCpu, idx: usize| -> [i32; 4] {
                core::array::from_fn(|i| i32::from_le_bytes(c.xmm[idx][i * 4..i * 4 + 4].try_into().unwrap()))
            };

            set_f32x4(&mut cpu, 0, [1.0, 2.0, 3.0, 4.0]);
            set_f32x4(&mut cpu, 1, [10.0, 20.0, 30.0, 40.0]);
            set_f32x4(&mut cpu, 3, [5.0, 6.0, 7.0, 8.0]);
            for (i, n) in [-3i32, 0, 7, 42].iter().enumerate() {
                cpu.xmm[4][i * 4..i * 4 + 4].copy_from_slice(&n.to_le_bytes());
            }
            set_f32x4(&mut cpu, 6, [1.0, 9.0, f32::NAN, -2.0]);
            set_f32x4(&mut cpu, 7, [5.0, 3.0, 4.0, -2.0]);
            set_f32x4(&mut cpu, 8, [1.0, 9.0, f32::NAN, -2.0]);
            set_f32x4(&mut cpu, 9, [1.0, 9.0, 4.0, -5.0]);
            set_f32x4(&mut cpu, 10, [2.0, 4.0, 0.5, -1.0]);
            set_f32x4(&mut cpu, 11, [4.0, 16.0, 0.25, 1.0]);

            let rc = unsafe { w64_jit_call(&mut cpu, cbase + 0x20) };
            assert_eq!(rc, SE_OK, "run={run} failed");
            assert_eq!(cpu.rip, 0xDEAD_BEEF_CAFE_0000);
            assert_eq!(cpu.r[0], 100, "xadd returned old cell value (run={run})");
            assert_eq!(atomic_cell, 136, "atomic cell 100 + 31 + 5 = 136 (run={run})");
            assert_eq!(get_f32x4(&cpu, 0), [1.0, 3.0, 10.0, 30.0], "shufps");
            assert_eq!(get_f32x4(&cpu, 2), [30.0, 10.0, 3.0, 1.0], "pshufd");
            assert_eq!(get_f32x4(&cpu, 3), [5.0, 10.0, 6.0, 20.0], "unpcklps");
            assert_eq!(get_f32x4(&cpu, 4), [-3.0, 0.0, 7.0, 42.0], "cvtdq2ps");
            assert_eq!(get_i32x4(&cpu, 5), [-3, 0, 7, 42], "cvttps2dq");
            assert_eq!(get_f32x4(&cpu, 6), [1.0, 3.0, 4.0, -2.0], "minps (NaN selects rhs!)");
            assert_eq!(get_f32x4(&cpu, 8), [5.0, 9.0, 4.0, -2.0], "maxps (NaN selects rhs!)");
            assert_eq!(get_i32x4(&cpu, 9), [-1, 0, 0, -1], "cmpps lt");
            assert_eq!(get_f32x4(&cpu, 10), [0.5, 0.25, 2.0, -1.0], "rcpps");
            assert_eq!(get_f32x4(&cpu, 11), [0.5, 0.25, 2.0, 1.0], "rsqrtps");
        }
    }

    #[test]
    fn test_xmm_ssa_scalar_shifts_and_dpps() {
        let _guard = TEST_LOCK.lock().unwrap();
        let mut code = vec![0x90u8; 0x2000];
        let base_off = 0x1000usize;
        let seq: &[u8] = &[
            // addss xmm0, xmm1 (F3 0F 58 C1) -> lane 0 = a0+b0, upper lanes preserved
            0xF3, 0x0F, 0x58, 0xC1,
            // mulss xmm0, xmm2 (F3 0F 59 C2)
            0xF3, 0x0F, 0x59, 0xC2,
            // movss xmm3, xmm0 (F3 0F 10 D8) -> copy lane 0, preserve upper lanes of xmm3
            0xF3, 0x0F, 0x10, 0xD8,
            // pslld xmm4, 2 (66 0F 72 F4 02)
            0x66, 0x0F, 0x72, 0xF4, 0x02,
            // psrld xmm5, 33 (66 0F 72 D5 21) -> >= 32 => all zeros!
            0x66, 0x0F, 0x72, 0xD5, 0x21,
            // psrad xmm6, 40 (66 0F 72 E6 28) -> >= 32 => sign fill!
            0x66, 0x0F, 0x72, 0xE6, 0x28,
            // dpps xmm7, xmm1, 0xF1 (66 0F 3A 40 F9 F1) -> fallback sync test!
            0x66, 0x0F, 0x3A, 0x40, 0xF9, 0xF1,
            // ret
            0xC3,
        ];
        code[base_off..base_off + seq.len()].copy_from_slice(seq);

        let base = code.as_ptr() as u64;
        let cbase = base + base_off as u64;
        let pe = unsafe { decoder::MappedPe::from_memory(base, code.as_ptr(), code.len()) };
        let dec = decoder::decode_function(&pe, cbase, 0).expect("decode");
        // Verify AArch64 Cranelift lowering + register allocation + code emission!
        let arm = lower::compile_function_for_isa(&dec, 0, true, lower::aarch64_android_isa())
            .expect("aarch64 compile failed");
        assert!(!arm.bytes.is_empty());

        unsafe {
            assert_eq!(w64_jit_init(base, code.as_ptr(), code.len(), ptr::null()), 0);
        }
        let mut stack = vec![0u64; 256];
        let mut cpu: SeCpu = unsafe { core::mem::zeroed() };
        let sp = (stack.as_mut_ptr() as u64 + 1024) & !15;
        unsafe { *(sp as *mut u64) = 0xCAFE_1234; }
        cpu.r[4] = sp;
        cpu.step_limit = u64::MAX;
        cpu.call_limit = 16;

        let set_f = |c: &mut SeCpu, idx: usize, v: [f32; 4]| {
            for i in 0..4 { c.xmm[idx][i*4..i*4+4].copy_from_slice(&v[i].to_le_bytes()); }
        };
        let set_i = |c: &mut SeCpu, idx: usize, v: [i32; 4]| {
            for i in 0..4 { c.xmm[idx][i*4..i*4+4].copy_from_slice(&v[i].to_le_bytes()); }
        };
        let get_f = |c: &SeCpu, idx: usize| -> [f32; 4] {
            core::array::from_fn(|i| f32::from_le_bytes(c.xmm[idx][i*4..i*4+4].try_into().unwrap()))
        };
        let get_i = |c: &SeCpu, idx: usize| -> [i32; 4] {
            core::array::from_fn(|i| i32::from_le_bytes(c.xmm[idx][i*4..i*4+4].try_into().unwrap()))
        };

        set_f(&mut cpu, 0, [2.0, 99.0, 88.0, 77.0]);
        set_f(&mut cpu, 1, [3.0, 4.0, 5.0, 6.0]);
        set_f(&mut cpu, 2, [10.0, 0.0, 0.0, 0.0]);
        set_f(&mut cpu, 3, [-1.0, 11.0, 22.0, 33.0]);
        set_i(&mut cpu, 4, [1, 2, -3, 10]);
        set_i(&mut cpu, 5, [123, -1, 456, 789]);
        set_i(&mut cpu, 6, [123, -5, 0, -100]);
        set_f(&mut cpu, 7, [1.0, 2.0, 3.0, 4.0]);

        let rc = unsafe { w64_jit_call(&mut cpu, cbase) };
        assert_eq!(rc, SE_OK);
        assert_eq!(get_f(&cpu, 0), [50.0, 99.0, 88.0, 77.0], "addss+mulss keep hi");
        assert_eq!(get_f(&cpu, 3), [50.0, 11.0, 22.0, 33.0], "movss keep hi");
        assert_eq!(get_i(&cpu, 4), [4, 8, -12, 40], "pslld");
        assert_eq!(get_i(&cpu, 5), [0, 0, 0, 0], "psrld >= 32");
        assert_eq!(get_i(&cpu, 6), [0, -1, 0, -1], "psrad >= 32");
        // dpps([1,2,3,4], [3,4,5,6]) = 3 + 8 + 15 + 24 = 50.0 in lane 0, 0 in lanes 1..3
        assert_eq!(get_f(&cpu, 7), [50.0, 0.0, 0.0, 0.0], "dpps sync");
    }

    #[test]
    fn test_ssse3_sse41_neon_fast_ops() {
        let _guard = TEST_LOCK.lock().unwrap();
        let mut code = vec![0x90u8; 0x2000];
        let base_off = 0x1000usize;
        let seq: &[u8] = &[
            // pshufb xmm1, xmm2 (66 0F 38 00 CA)
            0x66, 0x0F, 0x38, 0x00, 0xCA,
            // blendvps xmm3, xmm4, xmm0 (66 0F 38 14 DC)
            0x66, 0x0F, 0x38, 0x14, 0xDC,
            // pmulld xmm5, xmm6 (66 0F 38 40 EE)
            0x66, 0x0F, 0x38, 0x40, 0xEE,
            // pminsd xmm7, xmm6 (66 0F 38 39 FE)
            0x66, 0x0F, 0x38, 0x39, 0xFE,
            // pabsd xmm8, xmm6 (66 44 0F 38 1E C6)
            0x66, 0x44, 0x0F, 0x38, 0x1E, 0xC6,
            // psrldq xmm9, 4 (66 41 0F 73 D9 04)
            0x66, 0x41, 0x0F, 0x73, 0xD9, 0x04,
            // roundps xmm10, xmm10, 1 (floor) (66 45 0F 3A 08 D2 01)
            0x66, 0x45, 0x0F, 0x3A, 0x08, 0xD2, 0x01,
            // movsldup xmm11, xmm4 (F3 44 0F 12 DC)
            0xF3, 0x44, 0x0F, 0x12, 0xDC,
            // ret
            0xC3,
        ];
        code[base_off..base_off + seq.len()].copy_from_slice(seq);

        let base = code.as_ptr() as u64;
        let cbase = base + base_off as u64;
        let pe = unsafe { decoder::MappedPe::from_memory(base, code.as_ptr(), code.len()) };
        let dec = decoder::decode_function(&pe, cbase, 0).expect("decode");
        let arm = lower::compile_function_for_isa(&dec, 0, true, lower::aarch64_android_isa())
            .expect("aarch64 compile failed");
        assert!(!arm.bytes.is_empty());

        unsafe { assert_eq!(w64_jit_init(base, code.as_ptr(), code.len(), ptr::null()), 0); }
        let mut stack = vec![0u64; 256];
        let mut cpu: SeCpu = unsafe { core::mem::zeroed() };
        let sp = (stack.as_mut_ptr() as u64 + 1024) & !15;
        unsafe { *(sp as *mut u64) = 0xBEEF_5678; }
        cpu.r[4] = sp;
        cpu.step_limit = u64::MAX;
        cpu.call_limit = 16;

        let set_i = |c: &mut SeCpu, idx: usize, v: [i32; 4]| {
            for i in 0..4 { c.xmm[idx][i*4..i*4+4].copy_from_slice(&v[i].to_le_bytes()); }
        };
        let set_f = |c: &mut SeCpu, idx: usize, v: [f32; 4]| {
            for i in 0..4 { c.xmm[idx][i*4..i*4+4].copy_from_slice(&v[i].to_le_bytes()); }
        };
        let get_i = |c: &SeCpu, idx: usize| -> [i32; 4] {
            core::array::from_fn(|i| i32::from_le_bytes(c.xmm[idx][i*4..i*4+4].try_into().unwrap()))
        };
        let get_f = |c: &SeCpu, idx: usize| -> [f32; 4] {
            core::array::from_fn(|i| f32::from_le_bytes(c.xmm[idx][i*4..i*4+4].try_into().unwrap()))
        };

        // xmm0 mask for blendvps: lanes 1 and 3 negative (MSB=1)
        set_i(&mut cpu, 0, [0, -1, 0x7FFF_FFFF, i32::MIN]);
        for i in 0..16 { cpu.xmm[1][i] = (i as u8) + 10; }
        // pshufb ctrl: [15, 0, 0x80 (zero!), 0xFF (zero!), 3, ...]
        cpu.xmm[2] = [15, 0, 0x80, 0xFF, 3, 2, 1, 0, 0x90, 4, 5, 6, 7, 8, 9, 10];
        set_f(&mut cpu, 3, [1.0, 2.0, 3.0, 4.0]);
        set_f(&mut cpu, 4, [10.0, 20.0, 30.0, 40.0]);
        set_i(&mut cpu, 5, [3, -4, 5, 6]);
        set_i(&mut cpu, 6, [-2, 7, -8, 10]);
        set_i(&mut cpu, 7, [1, 2, 3, 4]);
        set_i(&mut cpu, 9, [11, 22, 33, 44]);
        set_f(&mut cpu, 10, [1.9, -1.1, 2.0, -0.5]);

        let rc = unsafe { w64_jit_call(&mut cpu, cbase) };
        assert_eq!(rc, SE_OK);
        assert_eq!(cpu.xmm[1][0..5], [25, 10, 0, 0, 13], "pshufb");
        assert_eq!(get_f(&cpu, 3), [1.0, 20.0, 3.0, 40.0], "blendvps");
        assert_eq!(get_i(&cpu, 5), [-6, -28, -40, 60], "pmulld");
        assert_eq!(get_i(&cpu, 7), [-2, 2, -8, 4], "pminsd");
        assert_eq!(get_i(&cpu, 8), [2, 7, 8, 10], "pabsd");
        assert_eq!(get_i(&cpu, 9), [22, 33, 44, 0], "psrldq 4");
        assert_eq!(get_f(&cpu, 10), [1.0, -2.0, 2.0, -1.0], "roundps floor");
        assert_eq!(get_f(&cpu, 11), [10.0, 10.0, 30.0, 30.0], "movsldup");
    }

    #[test]
    fn test_all_new_neon_and_atomic_ops_aarch64_compile() {
        let _guard = TEST_LOCK.lock().unwrap();
        let mut code = vec![0x90u8; 0x2000];
        let base_off = 0x1000usize;
        let seq: &[u8] = &[
            // lock sub [rdi], eax; lock and [rdi], eax; lock or [rdi], eax; lock xor [rdi], eax; xchg [rdi], eax
            0xF0, 0x29, 0x07,
            0xF0, 0x21, 0x07,
            0xF0, 0x09, 0x07,
            0xF0, 0x31, 0x07,
            0x87, 0x07,
            // lock cmpxchg [rdi], ecx; lock cmpxchg [rdi], rcx
            0xF0, 0x0F, 0xB1, 0x0F,
            0xF0, 0x48, 0x0F, 0xB1, 0x0F,
            // mul ecx; imul ecx; mul rcx; imul rcx; div ecx; idiv ecx; div rcx; idiv rcx
            0xF7, 0xE1,
            0xF7, 0xE9,
            0x48, 0xF7, 0xE1,
            0x48, 0xF7, 0xE9,
            0xF7, 0xF1,
            0xF7, 0xF9,
            0x48, 0xF7, 0xF1,
            0x48, 0xF7, 0xF9,
            // paddsb/paddsw/paddusb/paddusw/psubsb/psubsw/psubusb/psubusw xmm1, xmm2
            0x66, 0x0F, 0xEC, 0xCA,
            0x66, 0x0F, 0xED, 0xCA,
            0x66, 0x0F, 0xDC, 0xCA,
            0x66, 0x0F, 0xDD, 0xCA,
            0x66, 0x0F, 0xE8, 0xCA,
            0x66, 0x0F, 0xE9, 0xCA,
            0x66, 0x0F, 0xD8, 0xCA,
            0x66, 0x0F, 0xD9, 0xCA,
            // pcmpeqq / pcmpgtq xmm1, xmm2
            0x66, 0x0F, 0x38, 0x29, 0xCA,
            0x66, 0x0F, 0x38, 0x37, 0xCA,
            // blendvpd / pblendvb xmm1, xmm2, xmm0
            0x66, 0x0F, 0x38, 0x15, 0xCA,
            0x66, 0x0F, 0x38, 0x10, 0xCA,
            // minpd / maxpd / cmppd (all 8 preds) / cmpps (all 8 preds)
            0x66, 0x0F, 0x5D, 0xCA,
            0x66, 0x0F, 0x5F, 0xCA,
            0x66, 0x0F, 0xC2, 0xCA, 0x00,
            0x66, 0x0F, 0xC2, 0xCA, 0x01,
            0x66, 0x0F, 0xC2, 0xCA, 0x02,
            0x66, 0x0F, 0xC2, 0xCA, 0x03,
            0x66, 0x0F, 0xC2, 0xCA, 0x04,
            0x66, 0x0F, 0xC2, 0xCA, 0x05,
            0x66, 0x0F, 0xC2, 0xCA, 0x06,
            0x66, 0x0F, 0xC2, 0xCA, 0x07,
            0x0F, 0xC2, 0xCA, 0x00,
            0x0F, 0xC2, 0xCA, 0x01,
            0x0F, 0xC2, 0xCA, 0x02,
            0x0F, 0xC2, 0xCA, 0x03,
            0x0F, 0xC2, 0xCA, 0x04,
            0x0F, 0xC2, 0xCA, 0x05,
            0x0F, 0xC2, 0xCA, 0x06,
            0x0F, 0xC2, 0xCA, 0x07,
            // shufpd / movddup / movsldup / movshdup / roundps(0..3) / roundpd(0..3)
            0x66, 0x0F, 0xC6, 0xCA, 0x01,
            0xF2, 0x0F, 0x12, 0xCA,
            0xF3, 0x0F, 0x12, 0xCA,
            0xF3, 0x0F, 0x16, 0xCA,
            0x66, 0x0F, 0x3A, 0x08, 0xCA, 0x00,
            0x66, 0x0F, 0x3A, 0x08, 0xCA, 0x01,
            0x66, 0x0F, 0x3A, 0x08, 0xCA, 0x02,
            0x66, 0x0F, 0x3A, 0x08, 0xCA, 0x03,
            0x66, 0x0F, 0x3A, 0x09, 0xCA, 0x00,
            0x66, 0x0F, 0x3A, 0x09, 0xCA, 0x01,
            0x66, 0x0F, 0x3A, 0x09, 0xCA, 0x02,
            0x66, 0x0F, 0x3A, 0x09, 0xCA, 0x03,
            // pshufb / palignr / psrldq / pslldq / blendps / blendpd / pblendw / blendvps
            0x66, 0x0F, 0x38, 0x00, 0xCA,
            0x66, 0x0F, 0x3A, 0x0F, 0xCA, 0x04,
            0x66, 0x0F, 0x73, 0xD9, 0x04,
            0x66, 0x0F, 0x73, 0xF9, 0x04,
            0x66, 0x0F, 0x3A, 0x0C, 0xCA, 0x05,
            0x66, 0x0F, 0x3A, 0x0D, 0xCA, 0x02,
            0x66, 0x0F, 0x3A, 0x0E, 0xCA, 0x55,
            0x66, 0x0F, 0x38, 0x14, 0xCA,
            // pmulld / pmullw / pabsb / pabsw / pabsd / minps / maxps / rcpps / rsqrtps
            0x66, 0x0F, 0x38, 0x40, 0xCA,
            0x66, 0x0F, 0xD5, 0xCA,
            0x66, 0x0F, 0x38, 0x1C, 0xCA,
            0x66, 0x0F, 0x38, 0x1D, 0xCA,
            0x66, 0x0F, 0x38, 0x1E, 0xCA,
            0x0F, 0x5D, 0xCA,
            0x0F, 0x5F, 0xCA,
            0x0F, 0x53, 0xCA,
            0x0F, 0x52, 0xCA,
            // pminub / pmaxub / pminsb / pmaxsb / pminuw / pmaxuw / pminsw / pmaxsw / pminud / pmaxud / pminsd / pmaxsd
            0x66, 0x0F, 0xDA, 0xCA,
            0x66, 0x0F, 0xDE, 0xCA,
            0x66, 0x0F, 0x38, 0x38, 0xCA,
            0x66, 0x0F, 0x38, 0x3C, 0xCA,
            0x66, 0x0F, 0x38, 0x3A, 0xCA,
            0x66, 0x0F, 0x38, 0x3E, 0xCA,
            0x66, 0x0F, 0xEA, 0xCA,
            0x66, 0x0F, 0xEE, 0xCA,
            0x66, 0x0F, 0x38, 0x3B, 0xCA,
            0x66, 0x0F, 0x38, 0x3F, 0xCA,
            0x66, 0x0F, 0x38, 0x39, 0xCA,
            0x66, 0x0F, 0x38, 0x3D, 0xCA,
            0xC3,
        ];
        code[base_off..base_off + seq.len()].copy_from_slice(seq);
        let base = code.as_ptr() as u64;
        let cbase = base + base_off as u64;
        let pe = unsafe { decoder::MappedPe::from_memory(base, code.as_ptr(), code.len()) };
        let dec = decoder::decode_function(&pe, cbase, 0).expect("decode");
        let arm = lower::compile_function_for_isa(&dec, 0, true, lower::aarch64_android_isa())
            .expect("aarch64 compile failed");
        assert!(!arm.bytes.is_empty());
    }

    #[test]
    fn test_inline_mul_div_and_cmpxchg() {
        let _g = TEST_LOCK.lock().unwrap();
        // Test 64-bit mul, 64-bit udiv/idiv, 32-bit idiv, and lock cmpxchg (success + failure)
        let mut code = vec![0x90u8; 0x2000];
        let base_off = 0x1000usize;
        // Guest fn(rdi=&cell64, rsi=a, rdx=b):
        //   mov rax, rsi        (48 89 F0)
        //   mul rdx             (48 F7 E2)       -> rax = lo, rdx = hi
        //   mov [rdi+8], rax    (48 89 47 08)
        //   mov [rdi+16], rdx   (48 89 57 10)
        //   mov rax, -100       (48 C7 C0 9C FF FF FF)
        //   cqo                 (48 99)
        //   mov rcx, 7          (48 C7 C1 07 00 00 00)
        //   idiv rcx            (48 F7 F9)       -> rax = -14, rdx = -2
        //   mov [rdi+24], rax   (48 89 47 18)
        //   mov [rdi+32], rdx   (48 89 57 20)
        //   mov rax, 42         (48 C7 C0 2A 00 00 00)
        //   mov rcx, 99         (48 C7 C1 63 00 00 00)
        //   lock cmpxchg [rdi], rcx (F0 48 0F B1 0F) -> cell64: 42 -> 99, ZF=1
        //   sete al             (0F 94 C0)
        //   movzx eax, al       (0F B6 C0)
        //   ret                 (C3)
        let seq: &[u8] = &[
            0x48, 0x89, 0xF0,
            0x48, 0xF7, 0xE2,
            0x48, 0x89, 0x47, 0x08,
            0x48, 0x89, 0x57, 0x10,
            0x48, 0xC7, 0xC0, 0x9C, 0xFF, 0xFF, 0xFF,
            0x48, 0x99,
            0x48, 0xC7, 0xC1, 0x07, 0x00, 0x00, 0x00,
            0x48, 0xF7, 0xF9,
            0x48, 0x89, 0x47, 0x18,
            0x48, 0x89, 0x57, 0x20,
            0x48, 0xC7, 0xC0, 0x2A, 0x00, 0x00, 0x00,
            0x48, 0xC7, 0xC1, 0x63, 0x00, 0x00, 0x00,
            0xF0, 0x48, 0x0F, 0xB1, 0x0F,
            0x0F, 0x94, 0xC0,
            0x0F, 0xB6, 0xC0,
            0xC3,
        ];
        code[base_off..base_off + seq.len()].copy_from_slice(seq);
        let base = code.as_ptr() as u64;
        let fn_va = base + base_off as u64;
        unsafe { w64_jit_init(base, code.as_ptr(), code.len(), ptr::null()); }

        let mut cells = [42u64, 0, 0, 0, 0];
        let mut stack = vec![0u64; 1024];
        let mut cpu: SeCpu = unsafe { core::mem::zeroed() };
        let sp = stack.as_mut_ptr() as u64 + (stack.len() as u64 - 8) * 8;
        unsafe { *(sp as *mut u64) = 0xDEAD_BEEF_0000_0000; }
        cpu.r[4] = sp;
        cpu.r[7] = cells.as_mut_ptr() as u64;
        cpu.r[6] = 0x1_0000_0000u64;
        cpu.r[2] = 0x2_0000_0003u64;
        let rc = unsafe { w64_jit_call(&mut cpu, fn_va) };
        assert_eq!(rc, SE_OK);
        assert_eq!(cpu.r[0], 1, "cmpxchg should succeed (ZF=1)");
        assert_eq!(cells[0], 99, "cell should update 42 -> 99");
        assert_eq!(cells[1], 0x3_0000_0000u64, "mul lo");
        assert_eq!(cells[2], 2u64, "mul hi");
        assert_eq!(cells[3] as i64, -14, "idiv quotient");
        assert_eq!(cells[4] as i64, -2, "idiv remainder");

        // Second call: cell is now 99 != 42 -> cmpxchg fails (ZF=0), cell remains 99
        cpu.r[4] = sp;
        cpu.r[7] = cells.as_mut_ptr() as u64;
        cpu.r[6] = 7;
        cpu.r[2] = 6;
        let rc2 = unsafe { w64_jit_call(&mut cpu, fn_va) };
        assert_eq!(rc2, SE_OK);
        assert_eq!(cpu.r[0], 0, "cmpxchg should fail (ZF=0)");
        assert_eq!(cells[0], 99);
        assert_eq!(cells[1], 42);
        assert_eq!(cells[2], 0);
    }

    #[test]
    fn test_plt_direct_aliasing() {
        let _g = TEST_LOCK.lock().unwrap();
        extern "C" fn host_add100(c: *mut SeCpu) -> i32 {
            unsafe {
                let sp = (*c).r[4];
                let ra = *(sp as *const u64);
                (*c).r[4] = sp + 8;
                (*c).r[0] = (*c).r[7].wrapping_add(100);
                (*c).rip = ra;
            }
            SE_OK
        }
        let mut code = vec![0x90u8; 0x3000];
        let base = code.as_ptr() as u64;
        let plt_off = 0x1000usize;
        let caller_off = 0x1100usize;
        let got_off = 0x2000usize;
        let tramp_va = 0x1000_0040u64;
        code[got_off..got_off + 8].copy_from_slice(&tramp_va.to_le_bytes());

        // PLT stub at +0x1000: endbr64 (F3 0F 1E FA); jmp qword ptr [rip + (0x2000 - 0x100A)]
        let disp: i32 = (got_off as i32) - ((plt_off + 10) as i32);
        let mut plt = vec![0xF3, 0x0F, 0x1E, 0xFA, 0xFF, 0x25];
        plt.extend_from_slice(&disp.to_le_bytes());
        code[plt_off..plt_off + plt.len()].copy_from_slice(&plt);

        // Caller at +0x1100: call plt (+0x1000); add rax, 5; ret
        let call_disp: i32 = (plt_off as i32) - ((caller_off + 5) as i32);
        let mut caller = vec![0xE8];
        caller.extend_from_slice(&call_disp.to_le_bytes());
        caller.extend_from_slice(&[0x48, 0x83, 0xC0, 0x05, 0xC3]);
        code[caller_off..caller_off + caller.len()].copy_from_slice(&caller);

        unsafe {
            w64_jit_init(base, code.as_ptr(), code.len(), ptr::null());
            w64_jit_register_direct(tramp_va, host_add100 as *const c_void);
        }

        let mut stack = vec![0u64; 1024];
        let mut cpu: SeCpu = unsafe { core::mem::zeroed() };
        let sp = stack.as_mut_ptr() as u64 + (stack.len() as u64 - 8) * 8;
        unsafe { *(sp as *mut u64) = 0xDEAD_BEEF_0000_0000; }
        cpu.r[4] = sp;
        cpu.r[7] = 23;
        cpu.call_limit = 64;
        let rc = unsafe { w64_jit_call(&mut cpu, base + caller_off as u64) };
        assert_eq!(rc, SE_OK);
        assert_eq!(cpu.r[0], 128, "23 + 100 + 5 = 128 via direct PLT alias");
        // Verify PLT VA itself is aliased straight to host_add100 in CodeTable!
        let (fn_ptr, eh) = engine().nt_table.get_tagged(base + plt_off as u64).expect("plt cached");
        assert!(!eh);
        assert_eq!(fn_ptr as usize, host_add100 as *const () as usize);
    }

    #[test]
    fn test_inline_lock_rmw_live_flags_and_aarch64_lse() {
        let _g = TEST_LOCK.lock().unwrap();
        let mut code = vec![0x90u8; 0x2000];
        let base_off = 0x1000usize;
        // Guest fn(rdi=&cells[0]):
        //   stc                          (F9)             -> CF=1
        //   lock dec dword ptr [rdi]     (F0 FF 0F)       -> 1->0, ZF=1, CF preserved (=1)!
        //   sete al                      (0F 94 C0)       -> al=1
        //   setc dl                      (0F 92 C2)       -> dl=1 (DEC preserves CF)
        //   lock add qword ptr [rdi+8], 5 (F0 48 83 47 08 05) -> 10->15, ZF=0, CF=0
        //   setne cl                     (0F 95 C1)       -> cl=1
        //   lock or byte ptr [rdi+16], 0x80 (F0 80 4F 10 80) -> 0x01->0x81, SF=1
        //   sets r8b                     (41 0F 98 C0)    -> r8b=1
        //   lock and word ptr [rdi+18], 0x00FF (F0 66 81 67 12 FF 00) -> 0x1200->0x0000, ZF=1
        //   sete r9b                     (41 0F 94 C1)    -> r9b=1
        //   movzx eax, al                (0F B6 C0)
        //   movzx edx, dl                (0F B6 D2)
        //   movzx ecx, cl                (0F B6 C9)
        //   movzx r8d, r8b               (45 0F B6 C0)
        //   movzx r9d, r9b               (45 0F B6 C9)
        //   ret                          (C3)
        let seq: &[u8] = &[
            0xF9,
            0xF0, 0xFF, 0x0F,
            0x0F, 0x94, 0xC0,
            0x0F, 0x92, 0xC2,
            0xF0, 0x48, 0x83, 0x47, 0x08, 0x05,
            0x0F, 0x95, 0xC1,
            0xF0, 0x80, 0x4F, 0x10, 0x80,
            0x41, 0x0F, 0x98, 0xC0,
            0xF0, 0x66, 0x81, 0x67, 0x12, 0xFF, 0x00,
            0x41, 0x0F, 0x94, 0xC1,
            0x0F, 0xB6, 0xC0,
            0x0F, 0xB6, 0xD2,
            0x0F, 0xB6, 0xC9,
            0x45, 0x0F, 0xB6, 0xC0,
            0x45, 0x0F, 0xB6, 0xC9,
            0xC3,
        ];
        code[base_off..base_off + seq.len()].copy_from_slice(seq);
        let base = code.as_ptr() as u64;
        let fn_va = base + base_off as u64;

        // Cross-compile to AArch64 LSE first to verify I8/I16/I32/I64 atomic_rmw + live flags!
        let pe = unsafe { decoder::MappedPe::from_memory(base, code.as_ptr(), code.len()) };
        let dec = decoder::decode_function(&pe, fn_va, 0).expect("decode lock rmw");
        let arm = lower::compile_function_for_isa(&dec, 0, true, lower::aarch64_android_isa())
            .expect("aarch64 LSE compile failed");
        assert!(!arm.bytes.is_empty());

        unsafe { w64_jit_init(base, code.as_ptr(), code.len(), ptr::null()); }
        #[repr(C, align(16))]
        struct Cells {
            c32: u32,
            _pad: u32,
            c64: u64,
            c8: u8,
            _pad2: u8,
            c16: u16,
        }
        let mut cells = Cells { c32: 1, _pad: 0, c64: 10, c8: 0x01, _pad2: 0, c16: 0x1200 };
        let mut stack = vec![0u64; 1024];
        let mut cpu: SeCpu = unsafe { core::mem::zeroed() };
        let sp = stack.as_mut_ptr() as u64 + (stack.len() as u64 - 8) * 8;
        unsafe { *(sp as *mut u64) = 0xDEAD_BEEF_0000_0000; }
        cpu.r[4] = sp;
        cpu.r[7] = &mut cells as *mut Cells as u64;
        let rc = unsafe { w64_jit_call(&mut cpu, fn_va) };
        assert_eq!(rc, SE_OK);
        assert_eq!(cells.c32, 0);
        assert_eq!(cells.c64, 15);
        assert_eq!(cells.c8, 0x81);
        assert_eq!(cells.c16, 0x0000);
        assert_eq!(cpu.r[0], 1, "LOCK DEC 1->0 sets ZF=1");
        assert_eq!(cpu.r[2], 1, "LOCK DEC preserves CF=1");
        assert_eq!(cpu.r[1], 1, "LOCK ADD 10+5 sets ZF=0");
        assert_eq!(cpu.r[8], 1, "LOCK OR 0x01|0x80 sets SF=1");
        assert_eq!(cpu.r[9], 1, "LOCK AND 0x1200&0x00FF sets ZF=1");
    }

    #[test]
    fn test_reg_liveness_across_calls_branches_and_partials() {
        let _g = TEST_LOCK.lock().unwrap();
        let mut code = vec![0x90u8; 0x3000];
        let base = code.as_ptr() as u64;
        let callee_off = 0x1000usize;
        let caller_off = 0x1100usize;

        // Callee at +0x1000: mov rax, 0x42; mov r10, 0x7777; ret
        let callee: &[u8] = &[
            0x48, 0xC7, 0xC0, 0x42, 0x00, 0x00, 0x00,
            0x49, 0xC7, 0xC2, 0x77, 0x77, 0x00, 0x00,
            0xC3,
        ];
        code[callee_off..callee_off + callee.len()].copy_from_slice(callee);

        // Caller at +0x1100:
        //   test edi, edi        (85 FF)
        //   je skip_write        (74 07)
        //   mov r12, 0x1111      (49 C7 C4 11 11 00 00)  -- only written on taken=false branch!
        // skip_write:
        //   pxor xmm2, xmm2      (66 0F EF D2)           -- full xmm overwrite
        //   mov al, 0x55         (B0 55)                 -- partial write to RAX (preserves hi56)
        //   mov r13, rax         (49 89 C5)
        //   call callee          (E8 disp)
        //   add rax, r10         (4C 01 D0)              -- reads post-call r10=0x7777
        //   ret                  (C3)
        let mut caller: Vec<u8> = vec![
            0x85, 0xFF,
            0x74, 0x07,
            0x49, 0xC7, 0xC4, 0x11, 0x11, 0x00, 0x00,
            0x66, 0x0F, 0xEF, 0xD2,
            0xB0, 0x55,
            0x49, 0x89, 0xC5,
        ];
        let call_ip = caller_off + caller.len() + 5;
        let disp: i32 = (callee_off as i32) - (call_ip as i32);
        caller.push(0xE8);
        caller.extend_from_slice(&disp.to_le_bytes());
        caller.extend_from_slice(&[0x4C, 0x01, 0xD0, 0xC3]);
        code[caller_off..caller_off + caller.len()].copy_from_slice(&caller);

        unsafe { w64_jit_init(base, code.as_ptr(), code.len(), ptr::null()); }
        let mut stack = vec![0u64; 1024];
        let sp = stack.as_mut_ptr() as u64 + (stack.len() as u64 - 8) * 8;
        unsafe { *(sp as *mut u64) = 0xDEAD_BEEF_0000_0000; }

        // Path 1: edi == 0 -> r12 is NOT written, must preserve caller's 0xCAFE_BABE_1234_5678!
        let mut cpu: SeCpu = unsafe { core::mem::zeroed() };
        cpu.r[4] = sp;
        cpu.r[7] = 0;
        cpu.r[0] = 0xAABB_CCDD_EEFF_0099;
        cpu.r[12] = 0xCAFE_BABE_1234_5678;
        cpu.r[14] = 0x9999_8888_7777_6666; // completely untouched by caller & callee
        cpu.xmm[2] = [0xFFu8; 16];
        cpu.xmm[3] = [0xABu8; 16]; // completely untouched
        cpu.call_limit = 64;
        let rc = unsafe { w64_jit_call(&mut cpu, base + caller_off as u64) };
        assert_eq!(rc, SE_OK);
        assert_eq!(cpu.r[12], 0xCAFE_BABE_1234_5678, "branch-unmodified r12 must stay intact");
        assert_eq!(cpu.r[14], 0x9999_8888_7777_6666, "untouched r14 must stay intact");
        assert_eq!(cpu.r[13], 0xAABB_CCDD_EEFF_0055, "partial write al must preserve hi56 of rax");
        assert_eq!(cpu.r[0], 0x42 + 0x7777, "post-call rax + r10");
        assert_eq!(cpu.xmm[2], [0u8; 16], "pxor xmm2, xmm2 must zero xmm2");
        assert_eq!(cpu.xmm[3], [0xABu8; 16], "untouched xmm3 must stay intact");

        // Path 2: edi == 1 -> r12 IS written to 0x1111!
        cpu.r[4] = sp;
        cpu.r[7] = 1;
        cpu.r[12] = 0xCAFE_BABE_1234_5678;
        let rc2 = unsafe { w64_jit_call(&mut cpu, base + caller_off as u64) };
        assert_eq!(rc2, SE_OK);
        assert_eq!(cpu.r[12], 0x1111, "taken branch must flush r12=0x1111");
    }

    #[test]
    fn test_compact_thunk_direct_tail_call() {
        let _g = TEST_LOCK.lock().unwrap();
        let mut code = vec![0x90u8; 0x3000];
        let base = code.as_ptr() as u64;
        let target_off = 0x1000usize;
        let thunk_off = 0x1100usize;
        let caller_off = 0x1200usize;

        // Target at +0x1000: lea rax, [rdi + 7]; ret
        let target: &[u8] = &[0x48, 0x8D, 0x47, 0x07, 0xC3];
        code[target_off..target_off + target.len()].copy_from_slice(target);

        // Thunk at +0x1100 (2 insns <= 16): sub rdi, 16; jmp target
        let jmp_disp: i32 = (target_off as i32) - ((thunk_off + 4 + 5) as i32);
        let mut thunk = vec![0x48, 0x83, 0xEF, 0x10, 0xE9];
        thunk.extend_from_slice(&jmp_disp.to_le_bytes());
        code[thunk_off..thunk_off + thunk.len()].copy_from_slice(&thunk);

        // Caller at +0x1200: call thunk; add rax, 100; ret
        let call_disp: i32 = (thunk_off as i32) - ((caller_off + 5) as i32);
        let mut caller = vec![0xE8];
        caller.extend_from_slice(&call_disp.to_le_bytes());
        caller.extend_from_slice(&[0x48, 0x83, 0xC0, 0x64, 0xC3]);
        code[caller_off..caller_off + caller.len()].copy_from_slice(&caller);

        unsafe { w64_jit_init(base, code.as_ptr(), code.len(), ptr::null()); }
        let mut stack = vec![0u64; 1024];
        let sp = stack.as_mut_ptr() as u64 + (stack.len() as u64 - 8) * 8;
        unsafe { *(sp as *mut u64) = 0xDEAD_BEEF_0000_0000; }

        let mut cpu: SeCpu = unsafe { core::mem::zeroed() };
        cpu.r[4] = sp;
        cpu.r[7] = 50;
        cpu.call_limit = 64;
        // Call twice: 1st warms target into CodeTable, 2nd executes direct inline tail-call!
        for _ in 0..2 {
            cpu.r[4] = sp;
            cpu.r[7] = 50;
            let rc = unsafe { w64_jit_call(&mut cpu, base + caller_off as u64) };
            assert_eq!(rc, SE_OK);
            assert_eq!(cpu.r[0], (50 - 16) + 7 + 100);
            assert_eq!(cpu.call_depth, 0, "call_depth must be cleanly restored");
        }
        // Verify AArch64 cross-compile of compact thunk direct tail-call.
        let pe = unsafe { decoder::MappedPe::from_memory(base, code.as_ptr(), code.len()) };
        let dec = decoder::decode_function(&pe, base + thunk_off as u64, 0).expect("decode thunk");
        let arm_thunk = lower::compile_function_for_isa(&dec, 0, true, lower::aarch64_android_isa())
            .expect("aarch64 thunk compile failed");
        assert!(!arm_thunk.bytes.is_empty());
    }
}
