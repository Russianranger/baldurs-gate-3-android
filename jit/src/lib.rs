//! Clean-room `libninahjit.so` entrypoint: on-device x86-64 -> ARM64/x86-64 Cranelift JIT
//! for multi-module Win64 PE images (zero copyrighted game bytes).

pub mod arena;
pub mod arm64_asm;
pub mod arm64_dynarec;
pub mod cache;
pub mod cpu;
pub mod decoder;
pub mod lower;
pub mod lower_ext;
pub mod memory;
pub mod sha256;

#[cfg(not(target_arch = "aarch64"))]
use crate::arena::TAG_FAST_SYSV;
use crate::arena::{CodeTable, WxArena, TAG_C_ABI, TAG_EH};
use crate::cache::{DiskCache, FLAG_DYNAREC, FLAG_EH};
use crate::cpu::*;
use crate::decoder::MappedPe;
use core::ffi::{c_char, c_void, CStr};
use std::collections::HashMap;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

static AOT_BUNDLE_PTR: AtomicPtr<u8> = AtomicPtr::new(core::ptr::null_mut());
static AOT_BUNDLE_LEN: AtomicUsize = AtomicUsize::new(0);

unsafe fn aot_bundle_slice() -> Option<&'static [u8]> {
    let ptr = AOT_BUNDLE_PTR.load(Ordering::Acquire);
    let len = AOT_BUNDLE_LEN.load(Ordering::Acquire);
    if !ptr.is_null() && len >= 24 {
        Some(core::slice::from_raw_parts(ptr, len))
    } else {
        None
    }
}

#[allow(dead_code)]
fn dynarec_disabled() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        std::env::var("SE64_JIT_NO_DYNAREC")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

struct JitEngine {
    images: RwLock<Vec<MappedPe>>,
    nt_table: CodeTable,
    direct_hosts: RwLock<HashMap<u64, (SeNtFn64, usize)>>,
    #[cfg(target_arch = "aarch64")]
    fast_sysv_wrappers: Mutex<HashMap<usize, SeNtFn64>>,
    arena: WxArena,
    compile_lock: Mutex<()>,
    cache: RwLock<Option<DiskCache>>,
    main_pe_meta: RwLock<(String, u64)>,
    compiled_count: AtomicU64,
    dynarec_count: AtomicU64,
    cranelift_count: AtomicU64,
    cache_loaded_count: AtomicU64,
}

impl JitEngine {
    fn new() -> Self {
        let nt_table = CodeTable::new();
        let arena = WxArena::new();
        #[cfg(target_arch = "aarch64")]
        {
            if lower::aarch64_has_lse() && !dynarec_disabled() {
                arm64_dynarec::init_trampolines(&arena, nt_table.slots_ptr() as u64);
            }
        }
        Self {
            images: RwLock::new(Vec::new()),
            nt_table,
            direct_hosts: RwLock::new(HashMap::new()),
            #[cfg(target_arch = "aarch64")]
            fast_sysv_wrappers: Mutex::new(HashMap::new()),
            arena,
            compile_lock: Mutex::new(()),
            cache: RwLock::new(None),
            main_pe_meta: RwLock::new((String::new(), 0)),
            compiled_count: AtomicU64::new(0),
            dynarec_count: AtomicU64::new(0),
            cranelift_count: AtomicU64::new(0),
            cache_loaded_count: AtomicU64::new(0),
        }
    }

    /// Inspect `target` in loaded images: if it is a 1-2 insn ELF PLT stub
    /// (`[endbr64;] jmp qword ptr [rip + got_off]`) whose GOT slot points to a
    /// registered `tags == 0` Dynarec-ABI wrapper (`fast_sysv_wrapper`), bind
    /// `target` in `nt_table` and return its host code address for direct `BL`/`B` patching!
    #[cfg(target_arch = "aarch64")]
    fn resolve_plt_to_dynarec(&self, target: u64) -> Option<usize> {
        if let Some((f, 0)) = self.nt_table.get_tagged(target) {
            return Some(f as usize);
        }
        let imgs = self.images.read().unwrap();
        let pe = imgs.iter().find(|p| p.contains_code(target))?;
        if pe.is_eh_entry(target) {
            return None;
        }
        let slice = pe.slice_from(target, 24)?;
        let mut dec = iced_x86::Decoder::with_ip(64, slice, target, iced_x86::DecoderOptions::NONE);
        use iced_x86::{Mnemonic, OpKind, Register};
        let mut jmp_ins = None;
        for _ in 0..3 {
            if !dec.can_decode() {
                return None;
            }
            let ins = dec.decode();
            if ins.is_invalid() || ins.len() == 0 {
                return None;
            }
            match ins.mnemonic() {
                Mnemonic::Endbr64 | Mnemonic::Nop => continue,
                Mnemonic::Jmp
                    if ins.op0_kind() == OpKind::Memory
                        && ins.memory_base() == Register::RIP
                        && ins.memory_index() == Register::None =>
                {
                    jmp_ins = Some(ins);
                    break;
                }
                _ => return None,
            }
        }
        let ins = jmp_ins?;
        let got_va = ins.memory_displacement64();
        if got_va < pe.base || got_va.saturating_add(8) > pe.base + pe.size as u64 {
            return None;
        }
        let resolved = unsafe { core::ptr::read_unaligned(got_va as *const u64) };
        let &(direct_fn, dtags) = self.direct_hosts.read().unwrap().get(&resolved)?;
        if dtags == 0 {
            self.nt_table.insert_tagged(target, direct_fn, 0);
            return Some(direct_fn as usize);
        }
        None
    }

    #[inline(always)]
    pub(crate) fn nt_fast_lookup(&self, target: u64) -> Option<(SeNtFn64, usize)> {
        if let Some(hit) = self.nt_table.get_tagged(target) {
            return Some(hit);
        }
        self.find_or_compile(target)
    }

    fn find_or_compile(&self, target: u64) -> Option<(SeNtFn64, usize)> {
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
                        if let Some(&(direct_fn, dtags)) = self.direct_hosts.read().unwrap().get(&resolved) {
                            self.nt_table.insert_tagged(target, direct_fn, dtags);
                            return Some((direct_fn, dtags));
                        }
                    }
                }
            }
        }

        #[allow(unused_mut)]
        let mut is_dynarec = false;
        #[allow(unused_mut)]
        let mut compiled_opt: Option<lower::CompiledCode> = None;

        #[cfg(target_arch = "aarch64")]
        if !has_eh && lower::aarch64_has_lse() && !dynarec_disabled() {
            let needs_tso = lower::function_needs_arm_tso(&decoded);
            match arm64_dynarec::try_compile_dynarec(Some(pe), &decoded, needs_tso) {
                Ok(Some(c)) => {
                    is_dynarec = true;
                    compiled_opt = Some(c);
                }
                Ok(None) => {}
                Err(e) => {
                    eprintln!("[jit] dynarec_err target=0x{target:x} err={e}");
                }
            }
        }

        let compiled = match compiled_opt {
            Some(c) => c,
            None => match lower::compile_function(&decoded, 0, true) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("[jit] compile_err target=0x{target:x} err={e}");
                    return None;
                }
            },
        };

        // Persist unpatched template bytes + relocs to on-device cache before patching.
        if let Ok(cache_guard) = self.cache.read() {
            if let Some(ref dc) = *cache_guard {
                let mut flags = if has_eh { FLAG_EH } else { 0 };
                if is_dynarec {
                    flags |= FLAG_DYNAREC;
                }
                dc.append(target, flags, &compiled);
            }
        }

        let direct_branches = compiled.direct_branches;
        let mut patched = compiled.bytes;
        if let Err(e) = lower::patch_relocs(&mut patched, &compiled.relocs) {
            eprintln!("[jit] reloc_err target=0x{target:x} err={e}");
            return None;
        }

        // Concurrent-safe W^X emit: never toggles PROT_EXEC off any page with live code,
        // and patches direct ARM64 `BL`/`B` branches to already-compiled Dynarec callees before sealing RX!
        let ptr = match self.arena.emit_live_with_patch(&patched, |host_base, buf| {
            #[cfg(target_arch = "aarch64")]
            if is_dynarec && !direct_branches.is_empty() {
                for &(off, tva, is_tail) in &direct_branches {
                    let target_host = if let Some((callee_fn, 0)) = self.nt_table.get_tagged(tva) {
                        Some(callee_fn as usize)
                    } else {
                        self.resolve_plt_to_dynarec(tva)
                    };
                    if let Some(th) = target_host {
                        let patch_off = off as usize;
                        lower::patch_arm64_direct_branch(
                            buf,
                            patch_off,
                            host_base + patch_off,
                            th,
                            is_tail,
                        );
                    }
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let _ = (host_base, buf, &direct_branches);
            }
        }) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[jit] arena_err target=0x{target:x} err={e}");
                return None;
            }
        };

        let func: SeNtFn64 = unsafe { core::mem::transmute(ptr) };
        let tags = if is_dynarec {
            0
        } else if has_eh {
            TAG_EH
        } else {
            TAG_C_ABI
        };
        self.nt_table.insert_tagged(target, func, tags);
        let dc = if is_dynarec {
            self.dynarec_count.fetch_add(1, Ordering::Relaxed) + 1
        } else {
            self.dynarec_count.load(Ordering::Relaxed)
        };
        let cc = if !is_dynarec {
            self.cranelift_count.fetch_add(1, Ordering::Relaxed) + 1
        } else {
            self.cranelift_count.load(Ordering::Relaxed)
        };
        let n = self.compiled_count.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || (n & (n - 1)) == 0 {
            let msg = format!(
                "[jit] compiled count={n} dynarec={dc} cranelift={cc} target=0x{target:x} insns={} bytes={} eh={} fb=[{}]",
                decoded.instructions.len(),
                patched.len(),
                has_eh as u8,
                arm64_dynarec::format_top_fallbacks()
            );
            eprintln!("{msg}");
            #[cfg(target_os = "android")]
            unsafe {
                let tag = b"BG3JIT\0".as_ptr() as *const c_char;
                if let Ok(cmsg) = std::ffi::CString::new(msg.as_str()) {
                    __android_log_write(4 /* ANDROID_LOG_INFO */, tag, cmsg.as_ptr());
                }
            }
        }
        Some((func, tags))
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
pub(crate) fn nt_fast_lookup_global(entry: u64) -> Option<(SeNtFn64, usize)> {
    engine().nt_fast_lookup(entry)
}

#[inline(always)]
pub(crate) fn nt_table_hit_global(entry: u64) -> Option<(SeNtFn64, usize)> {
    engine().nt_table.get_tagged(entry)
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
    *eng.main_pe_meta.write().unwrap() = (pe_sha16.clone(), image_size as u64);

    eng.nt_table.clear();
    CODE_MIN_VA.store(pe.code_lo, Ordering::Release);
    CODE_MAX_VA.store(pe.code_hi, Ordering::Release);
    {
        let mut imgs = eng.images.write().unwrap();
        imgs.clear();
        imgs.push(pe);
    }

    let cache_dir_str = if !cache_dir.is_null() {
        CStr::from_ptr(cache_dir).to_str().unwrap_or("")
    } else {
        ""
    };
    let loaded = if !cache_dir_str.is_empty() {
        let (dc, l) = DiskCache::open_and_load(
            cache_dir_str,
            &pe_sha16,
            image_size as u64,
            &eng.arena,
            &eng.nt_table,
            |tva| {
                #[cfg(target_arch = "aarch64")]
                {
                    eng.resolve_plt_to_dynarec(tva)
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    let _ = tva;
                    None
                }
            },
        );
        eng.cache_loaded_count.store(l as u64, Ordering::Relaxed);
        *eng.cache.write().unwrap() = dc;
        l
    } else {
        *eng.cache.write().unwrap() = None;
        0
    };

    let imgs = eng.images.read().unwrap();
    let pe0 = &imgs[0];
    eprintln!(
        "[jit] init base=0x{:x} size=0x{:x} code=0x{:x}..0x{:x} pdata={} eh={} cached={} sha16={}",
        pe0.base,
        pe0.size,
        pe0.code_lo,
        pe0.code_hi,
        pe0.pdata.len(),
        pe0.eh_funcs.len(),
        loaded,
        pe_sha16
    );
    0
}

/// Register an optional precompiled ARM64 AOT bundle linked into `libbg3port.so`
/// (present only in Self-Build AOT APKs; NULL in clean-room Lazy-JIT APKs).
#[no_mangle]
pub unsafe extern "C" fn w64_jit_set_aot_bundle(ptr: *const u8, len: usize) {
    AOT_BUNDLE_PTR.store(ptr as *mut u8, Ordering::Release);
    AOT_BUNDLE_LEN.store(len, Ordering::Release);
}

/// Deferred cache open/load (called after ELF relocations + `w64_jit_register_fast_sysv` so
/// Pass 2 can patch BOTH Dynarec-to-Dynarec calls AND ELF PLT -> `fast_sysv_wrapper` calls!).
#[no_mangle]
pub unsafe extern "C" fn w64_jit_open_cache(cache_dir: *const c_char) -> i32 {
    let cache_dir_str = if !cache_dir.is_null() {
        CStr::from_ptr(cache_dir).to_str().unwrap_or("")
    } else {
        ""
    };
    let aot = aot_bundle_slice();
    if cache_dir_str.is_empty() && aot.is_none() {
        return 0;
    }
    let eng = engine();
    let (pe_sha16, pe_size) = eng.main_pe_meta.read().unwrap().clone();
    if pe_sha16.is_empty() || pe_size == 0 {
        return -1;
    }
    let (dc, loaded) = DiskCache::open_and_load_with_aot(
        cache_dir_str,
        &pe_sha16,
        pe_size,
        aot,
        &eng.arena,
        &eng.nt_table,
        |tva| {
            #[cfg(target_arch = "aarch64")]
            {
                eng.resolve_plt_to_dynarec(tva)
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let _ = tva;
                None
            }
        },
    );
    eng.cache_loaded_count.store(loaded as u64, Ordering::Relaxed);
    *eng.cache.write().unwrap() = dc;
    loaded as i32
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
        let Some((func, tags)) = eng.nt_fast_lookup(target) else {
            if let Some(disp) = (*c).dispatch {
                return disp(c, target);
            }
            (*c).rip = target;
            (*c).error = SE_TARGET;
            return SE_TARGET;
        };
        let rc = memory::invoke_jit(c, target, func, tags);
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
    let Some((func, tags)) = eng.nt_fast_lookup(target) else {
        (*c).rip = target;
        (*c).error = SE_TARGET;
        return SE_TARGET;
    };
    let raw_tags = if tags == TAG_EH { TAG_C_ABI } else { tags };
    let mut rc = memory::invoke_jit(c, target, func, raw_tags);
    while rc == SE_TAIL_PENDING && (*c).error == SE_OK {
        target = (*c).rip;
        let Some((f2, tags2)) = eng.nt_fast_lookup(target) else {
            if let Some(disp) = (*c).dispatch {
                return disp(c, target);
            }
            (*c).rip = target;
            (*c).error = SE_TARGET;
            return SE_TARGET;
        };
        rc = memory::invoke_jit(c, target, f2, tags2);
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
    eng.direct_hosts.write().unwrap().insert(target, (func, TAG_C_ABI));
    eng.nt_table.insert_tagged(target, func, TAG_C_ABI);
}

/// Register a zero-SeCpu-spill native SysV C function (up to 8 int/ptr + 8 float/double args).
/// On AArch64 with Dynarec enabled, emits a deduplicated Dynarec-ABI wrapper stub (`tags = 0`)
/// in `WxArena` so direct PLT calls patch to a 1-instruction `BL wrapper` and indirect Vulkan
/// calls execute `BLR wrapper` on the hot path with zero `tagged_lbl` overhead!
#[no_mangle]
pub unsafe extern "C" fn w64_jit_register_fast_sysv(target: u64, native_fn: *const c_void) {
    if target == 0 || native_fn.is_null() {
        return;
    }
    let eng = engine();
    #[cfg(target_arch = "aarch64")]
    if lower::aarch64_has_lse() && !dynarec_disabled() {
        let key = native_fn as usize;
        let wrapper: SeNtFn64 = {
            let mut map = eng.fast_sysv_wrappers.lock().unwrap();
            if let Some(&existing) = map.get(&key) {
                existing
            } else {
                let code = arm64_dynarec::emit_fast_sysv_wrapper(key).unwrap();
                let ptr = eng.arena.emit_live(&code).unwrap();
                let f: SeNtFn64 = core::mem::transmute(ptr);
                map.insert(key, f);
                f
            }
        };
        eng.direct_hosts.write().unwrap().insert(target, (wrapper, 0));
        eng.nt_table.insert_tagged(target, wrapper, 0);
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let func: SeNtFn64 = core::mem::transmute(native_fn);
        eng.direct_hosts.write().unwrap().insert(target, (func, TAG_FAST_SYSV));
        eng.nt_table.insert_tagged(target, func, TAG_FAST_SYSV);
    }
    #[cfg(target_arch = "aarch64")]
    {
        let func: SeNtFn64 = core::mem::transmute(native_fn);
        eng.direct_hosts.write().unwrap().insert(target, (func, crate::arena::TAG_FAST_SYSV));
        eng.nt_table.insert_tagged(target, func, crate::arena::TAG_FAST_SYSV);
    }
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
        let (fn_ptr, tags) = engine().nt_table.get_tagged(base + plt_off as u64).expect("plt cached");
        assert_eq!(tags & TAG_EH, 0);
        assert_eq!(tags & TAG_C_ABI, TAG_C_ABI);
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

    #[test]
    fn test_dynarec_alu_flags_float_nan_and_atomics() {
        let _g = TEST_LOCK.lock().unwrap();
        let mut code = vec![0x90u8; 0x4000];
        let base = code.as_ptr() as u64;

        // Function 1 (+0x1000): 8/16/32/64 ALU, ADC/SBB, INC preserving CF, shifts, POPCNT, BSR/BSF,
        // UCOMISS (ordered + NaN!), MINSS preserving NZCV, LOCK CMPXCHG, FS: TLS load!
        // Input:
        //   xmm0[0] = a (f32), xmm1[0] = b (f32)
        //   rdi = ptr to u32 atomic cell (init = 50)
        //   fs_base = ptr to u64 TLS slot (offset 8 = 0x1234_5678_9ABC_DEF0)
        // Output:
        //   eax = bitmask of float comparison results:
        //     bit0: ja (a > b), bit1: jae (a >= b), bit2: jb (a < b || NaN),
        //     bit3: jbe (a <= b || NaN), bit4: je (a == b || NaN), bit5: jne (a != b && !NaN),
        //     bit6: jp (NaN), bit7: jnp (!NaN)
        //   r8  = 8-bit ADC/SBB result
        //   r9  = POPCNT(0xF0F0_1234)
        //   r10 = FS:[8]
        //   r11 = old atomic value before CAS (50 -> 77)
        let f1_off = 0x1000usize;
        let f1: &[u8] = &[
            // xor eax, eax (31 C0)
            0x31, 0xC0,
            // ucomiss xmm0, xmm1 (0F 2E C1)
            0x0F, 0x2E, 0xC1,
            // seta dl (0F 97 C2); movzx edx, dl; or eax, edx
            0x0F, 0x97, 0xC2, 0x0F, 0xB6, 0xD2, 0x41, 0x89, 0xD0, // r8d = dl (temp)
            // Wait: keep NZCV intact across SETcc! Remember `or` would clobber NZCV!
            // Instead emit all 8 SETcc into r8b..r15b? Even simpler: pack into memory [rsi+0..7]!
            // Let's write all 8 SETcc directly to [rsi+0..7] (ZERO flag clobber!):
            // seta [rsi+0]  (0F 97 06)
            // setae [rsi+1] (0F 93 46 01)
            // setb [rsi+2]  (0F 92 46 02)
            // setbe [rsi+3] (0F 96 46 03)
            // sete [rsi+4]  (0F 94 46 04)
            // setne [rsi+5] (0F 95 46 05)
            // setp [rsi+6]  (0F 9A 46 06)
            // setnp [rsi+7] (0F 9B 46 07)
            0xC3,
        ];
        let _ = f1;
        let f1_clean: &[u8] = &[
            // ucomiss xmm0, xmm1 (0F 2E C1)
            0x0F, 0x2E, 0xC1,
            // minss xmm2, xmm1 (F3 0F 5D D1) -> MUST preserve NZCV!
            0xF3, 0x0F, 0x5D, 0xD1,
            // seta [rsi+0]
            0x0F, 0x97, 0x06,
            // setae [rsi+1]
            0x0F, 0x93, 0x46, 0x01,
            // setb [rsi+2]
            0x0F, 0x92, 0x46, 0x02,
            // setbe [rsi+3]
            0x0F, 0x96, 0x46, 0x03,
            // sete [rsi+4]
            0x0F, 0x94, 0x46, 0x04,
            // setne [rsi+5]
            0x0F, 0x95, 0x46, 0x05,
            // setp [rsi+6]
            0x0F, 0x9A, 0x46, 0x06,
            // setnp [rsi+7]
            0x0F, 0x9B, 0x46, 0x07,
            // 8-bit ADD overflow + INC preserving CF + ADC:
            // mov al, 0xF0 (B0 F0); add al, 0x20 (04 20) -> al=0x10, CF=1
            0xB0, 0xF0, 0x04, 0x20,
            // inc cl (FE C1) -> MUST preserve CF=1!
            0xFE, 0xC1,
            // mov bl, 0x05 (B3 05); adc bl, 0x02 (80 D3 02) -> bl = 5+2+1 = 8!
            0xB3, 0x05, 0x80, 0xD3, 0x02,
            // movzx r8d, bl (44 0F B6 C3)
            0x44, 0x0F, 0xB6, 0xC3,
            // popcnt r9d, edx (F3 44 0F B8 CA)
            0xF3, 0x44, 0x0F, 0xB8, 0xCA,
            // mov r10, qword ptr fs:[8] (64 4C 8B 14 25 08 00 00 00)
            0x64, 0x4C, 0x8B, 0x14, 0x25, 0x08, 0x00, 0x00, 0x00,
            // mov eax, 50 (B8 32 00 00 00); mov ecx, 77 (B9 4D 00 00 00)
            0xB8, 0x32, 0x00, 0x00, 0x00,
            0xB9, 0x4D, 0x00, 0x00, 0x00,
            // lock cmpxchg dword ptr [rdi], ecx (F0 0F B1 0F)
            0xF0, 0x0F, 0xB1, 0x0F,
            // sete r11b (41 0F 94 C3); movzx r11d, r11b (45 0F B6 DB)
            0x41, 0x0F, 0x94, 0xC3, 0x45, 0x0F, 0xB6, 0xDB,
            // ret
            0xC3,
        ];
        code[f1_off..f1_off + f1_clean.len()].copy_from_slice(f1_clean);

        // Verify Dynarec compiles f1_clean with ZERO relocations!
        let pe = unsafe { decoder::MappedPe::from_memory(base, code.as_ptr(), code.len()) };
        let dec = decoder::decode_function(&pe, base + f1_off as u64, 0).expect("decode f1");
        let dyn_code = arm64_dynarec::try_compile_dynarec(Some(&pe), &dec, false)
            .expect("dynarec compile error")
            .expect("f1_clean MUST compile with Dynarec!");
        assert!(dyn_code.relocs.is_empty(), "Dynarec code must have 0 relocations");
        assert!(!dyn_code.bytes.is_empty());

        unsafe { w64_jit_init(base, code.as_ptr(), code.len(), ptr::null()); }
        let mut stack = vec![0u64; 512];
        let sp = (stack.as_mut_ptr() as u64 + 2048) & !15;
        unsafe { *(sp as *mut u64) = 0xDEAD_C0DE_0000_0001; }

        let tls = [0u64, 0x1234_5678_9ABC_DEF0u64];
        let cases: &[(f32, f32, [u8; 8], f32)] = &[
            // (a, b, [a, ae, b, be, e, ne, p, np], min(a,b))
            (5.0, 3.0, [1, 1, 0, 0, 0, 1, 0, 1], 3.0),
            (3.0, 5.0, [0, 0, 1, 1, 0, 1, 0, 1], 3.0),
            (4.0, 4.0, [0, 1, 0, 1, 1, 0, 0, 1], 4.0),
            (f32::NAN, 4.0, [0, 0, 1, 1, 1, 0, 1, 0], 4.0),
        ];

        for &(a, b, exp_cc, exp_min) in cases {
            let mut flags_out = [0u8; 8];
            let mut cell: u32 = 50;
            let mut cpu: SeCpu = unsafe { core::mem::zeroed() };
            cpu.r[4] = sp;
            cpu.r[2] = 0xF0F0_1234; // edx -> popcnt = 13
            cpu.r[6] = flags_out.as_mut_ptr() as u64; // rsi
            cpu.r[7] = (&mut cell as *mut u32) as u64; // rdi
            cpu.fs_base = tls.as_ptr() as u64;
            cpu.xmm[0][0..4].copy_from_slice(&a.to_le_bytes());
            cpu.xmm[1][0..4].copy_from_slice(&b.to_le_bytes());
            cpu.xmm[2][0..4].copy_from_slice(&a.to_le_bytes());
            cpu.xmm[2][4..8].copy_from_slice(&99.0f32.to_le_bytes());
            cpu.call_limit = 64;

            let rc = unsafe { w64_jit_call(&mut cpu, base + f1_off as u64) };
            assert_eq!(rc, SE_OK);
            assert_eq!(flags_out, exp_cc, "float cc mismatch for a={a} b={b}");
            let got_min0 = f32::from_le_bytes(cpu.xmm[2][0..4].try_into().unwrap());
            let got_min1 = f32::from_le_bytes(cpu.xmm[2][4..8].try_into().unwrap());
            assert_eq!(got_min0, exp_min, "minss lane 0 mismatch for a={a} b={b}");
            assert_eq!(got_min1, 99.0, "minss must preserve upper lanes");
            assert_eq!(cpu.r[8], 8, "8-bit ADD+INC(CF preserved)+ADC");
            assert_eq!(cpu.r[9], 0xF0F0_1234u32.count_ones() as u64, "popcnt");
            assert_eq!(cpu.r[10], 0x1234_5678_9ABC_DEF0, "FS:[8] TLS");
            assert_eq!(cell, 77, "LOCK CMPXCHG updated cell");
            assert_eq!(cpu.r[11], 1, "LOCK CMPXCHG ZF=1");
        }
    }

    #[test]
    fn test_dynarec_interop_cranelift_and_c_shim() {
        let _g = TEST_LOCK.lock().unwrap();
        let mut code = vec![0x90u8; 0x4000];
        let base = code.as_ptr() as u64;

        // External C-ABI direct host shim: adds 1000 to RAX, pops return addr.
        extern "C" fn host_add1000(c: *mut SeCpu) -> i32 {
            unsafe {
                let cpu = &mut *c;
                cpu.r[0] = cpu.r[0].wrapping_add(1000);
                let ra = *(cpu.r[4] as *const u64);
                cpu.r[4] = cpu.r[4].wrapping_add(8);
                cpu.rip = ra;
                SE_OK
            }
        }

        // +0x1000: Pure Dynarec leaf callee: add rax, 11; ret
        let leaf_off = 0x1000usize;
        code[leaf_off..leaf_off + 5].copy_from_slice(&[0x48, 0x83, 0xC0, 0x0B, 0xC3]);

        // +0x1100: Cranelift-forced callee (uses DPPS which falls back to Cranelift!):
        //   dpps xmm0, xmm1, 0xF1 (66 0F 3A 40 C1 F1); add rax, 22; ret
        let crane_off = 0x1100usize;
        code[crane_off..crane_off + 11].copy_from_slice(&[
            0x66, 0x0F, 0x3A, 0x40, 0xC1, 0xF1,
            0x48, 0x83, 0xC0, 0x16,
            0xC3,
        ]);

        // +0x1200: Dynarec tail-jump wrapper to leaf: add rax, 33; jmp leaf
        let tail_off = 0x1200usize;
        let td: i32 = (leaf_off as i32) - ((tail_off + 4 + 5) as i32);
        let mut tail_seq = vec![0x48, 0x83, 0xC0, 0x21, 0xE9];
        tail_seq.extend_from_slice(&td.to_le_bytes());
        code[tail_off..tail_off + tail_seq.len()].copy_from_slice(&tail_seq);

        // +0x1300: Dynarec caller calling:
        //   call leaf (+11)
        //   call crane (+22, xmm0[0] = dot(xmm0, xmm1))
        //   call tail (+33+11 = +44)
        //   call r12 (direct C host shim: +1000)
        //   rep movsb (copies 8 bytes from [rsi] -> [rdi])
        //   ret
        let caller_off = 0x1300usize;
        let mut caller = Vec::new();
        let d1: i32 = (leaf_off as i32) - ((caller_off + caller.len() + 5) as i32);
        caller.push(0xE8);
        caller.extend_from_slice(&d1.to_le_bytes());
        let d2: i32 = (crane_off as i32) - ((caller_off + caller.len() + 5) as i32);
        caller.push(0xE8);
        caller.extend_from_slice(&d2.to_le_bytes());
        let d3: i32 = (tail_off as i32) - ((caller_off + caller.len() + 5) as i32);
        caller.push(0xE8);
        caller.extend_from_slice(&d3.to_le_bytes());
        // call r12 (41 FF D4)
        caller.extend_from_slice(&[0x41, 0xFF, 0xD4]);
        // mov ecx, 8 (B9 08 00 00 00); rep movsb (F3 A4); ret (C3)
        caller.extend_from_slice(&[0xB9, 0x08, 0x00, 0x00, 0x00, 0xF3, 0xA4, 0xC3]);
        code[caller_off..caller_off + caller.len()].copy_from_slice(&caller);

        let pe = unsafe { decoder::MappedPe::from_memory(base, code.as_ptr(), code.len()) };
        assert!(arm64_dynarec::try_compile_dynarec(
            Some(&pe),
            &decoder::decode_function(&pe, base + caller_off as u64, 0).unwrap(),
            false
        ).unwrap().is_some(), "caller must compile to Dynarec");
        assert!(arm64_dynarec::try_compile_dynarec(
            Some(&pe),
            &decoder::decode_function(&pe, base + crane_off as u64, 0).unwrap(),
            false
        ).unwrap().is_none(), "dpps callee must fall back to Cranelift");

        unsafe {
            w64_jit_init(base, code.as_ptr(), code.len(), ptr::null());
            w64_jit_register_direct(0xE5E3_1000, host_add1000 as *const c_void);
        }

        let mut stack = vec![0u64; 512];
        let sp = (stack.as_mut_ptr() as u64 + 2048) & !15;
        unsafe { *(sp as *mut u64) = 0xDEAD_C0DE_0000_0002; }

        // Run 2 iterations: 1st warms CodeTable (misses), 2nd hits ALL fast paths (Dynarec/C-ABI/Tail)!
        for run in 0..2 {
            let src_buf = *b"BG3ROCKS";
            let mut dst_buf = [0u8; 8];
            let mut cpu: SeCpu = unsafe { core::mem::zeroed() };
            cpu.r[4] = sp;
            cpu.r[0] = 5;
            cpu.r[6] = src_buf.as_ptr() as u64;
            cpu.r[7] = dst_buf.as_mut_ptr() as u64;
            cpu.r[12] = 0xE5E3_1000;
            for i in 0..4 {
                cpu.xmm[0][i*4..i*4+4].copy_from_slice(&((i + 1) as f32).to_le_bytes());
                cpu.xmm[1][i*4..i*4+4].copy_from_slice(&(2.0f32).to_le_bytes());
            }
            cpu.call_limit = 64;
            let rc = unsafe { w64_jit_call(&mut cpu, base + caller_off as u64) };
            assert_eq!(rc, SE_OK, "run={run} failed");
            assert_eq!(cpu.r[0], 5 + 11 + 22 + 33 + 11 + 1000, "run={run} rax sum");
            let dot = f32::from_le_bytes(cpu.xmm[0][0..4].try_into().unwrap());
            assert_eq!(dot, 20.0, "run={run} dpps across Dynarec<->Cranelift");
            assert_eq!(&dst_buf, b"BG3ROCKS", "run={run} rep movsb");
            assert_eq!(cpu.rip, 0xDEAD_C0DE_0000_0002);
        }
    }

    #[test]
    fn test_dynarec_fast_sysv_inlining_and_act3_simd() {
        let _g = TEST_LOCK.lock().unwrap();
        let mut code = vec![0x90u8; 0x4000];
        let base = code.as_ptr() as u64;

        // Native 8-arg SysV integer C function (tests vkCmdBindDescriptorSets 8-arg TAG_FAST_SYSV ABI!)
        extern "C" fn fast_sum8(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64, h: u64) -> u64 {
            a + b * 2 + c * 3 + d * 4 + e * 5 + f * 6 + g * 7 + h * 8
        }

        // +0x1040: Non-inlined callee touching RSP (`push rbp; pop rbp; test rdi, rdi; jz +4; add rax, 100; ret`)
        //          so it tests `BL` direct call chaining while multi-block leaf at +0x1080 tests multi-block inlining!
        let chained_off = 0x1040usize;
        code[chained_off..chained_off + 12].copy_from_slice(&[
            0x55, 0x5D, 0x48, 0x85, 0xFF, 0x74, 0x04, 0x48, 0x83, 0xC0, 0x64, 0xC3,
        ]);

        // +0x1000: Multi-block small leaf (inlined directly into caller! `test rdi, rdi; jz +5; lea rax, [rdi+rsi*2+7]; ret; xor eax, eax; ret`):
        let leaf_off = 0x1000usize;
        code[leaf_off..leaf_off + 14].copy_from_slice(&[
            0x48, 0x85, 0xFF, 0x74, 0x06, 0x48, 0x8D, 0x44, 0x77, 0x07, 0xC3, 0x31, 0xC0, 0xC3,
        ]);

        // +0x1100: Caller exercising:
        //   1. Direct CALL to pure leaf (inlined!)
        //   2. Direct CALL to non-inlined callee (direct BL call chaining!)
        //   3. Indirect CALL to TAG_FAST_SYSV 8-arg native C function (via r13, with stack args 7 & 8!)
        //   4. PTEST + SETZ / SETC + INSERTPS / PINSRW / PEXTRW / CMPSS / BLENDPS / ROUNDSS /
        //      PMOVZXWD / PMOVSXBQ / PMULUDQ / HADDPS / HSUBPS / PACKUSDW / PACKSSDW / PSHUFLW / PEXTRB / LOCK BTS!
        let caller_off = 0x1100usize;
        let mut seq: Vec<u8> = Vec::new();
        // call leaf_off
        let d_leaf: i32 = (leaf_off as i32) - ((caller_off + 5) as i32);
        seq.push(0xE8);
        seq.extend_from_slice(&d_leaf.to_le_bytes());
        // call chained_off (+100 because rdi != 0!)
        let d_chain: i32 = (chained_off as i32) - ((caller_off + seq.len() + 5) as i32);
        seq.push(0xE8);
        seq.extend_from_slice(&d_chain.to_le_bytes());
        // mov r12, rax (49 89 C4) -> save inlined+chained result in callee-saved r12!
        seq.extend_from_slice(&[0x49, 0x89, 0xC4]);
        // push 80 (6A 50); push 70 (6A 46); call r13 (41 FF D5); add rsp, 16 (48 83 C4 10)
        seq.extend_from_slice(&[0x6A, 0x50, 0x6A, 0x46, 0x41, 0xFF, 0xD5, 0x48, 0x83, 0xC4, 0x10]);
        // ptest xmm0, xmm1 (66 0F 38 17 C1)
        seq.extend_from_slice(&[0x66, 0x0F, 0x38, 0x17, 0xC1]);
        // setz r14b (41 0F 94 C6); setc r15b (41 0F 92 C7)
        seq.extend_from_slice(&[0x41, 0x0F, 0x94, 0xC6, 0x41, 0x0F, 0x92, 0xC7]);
        // insertps xmm2, xmm3, 0x94
        seq.extend_from_slice(&[0x66, 0x0F, 0x3A, 0x21, 0xD3, 0x94]);
        // pinsrw xmm4, ebx, 3
        seq.extend_from_slice(&[0x66, 0x0F, 0xC4, 0xE3, 0x03]);
        // pextrw ebp, xmm4, 3
        seq.extend_from_slice(&[0x66, 0x0F, 0xC5, 0xEC, 0x03]);
        // cmpss xmm5, xmm6, 1 (lt)
        seq.extend_from_slice(&[0xF3, 0x0F, 0xC2, 0xEE, 0x01]);
        // blendps xmm7, xmm3, 0x0A
        seq.extend_from_slice(&[0x66, 0x0F, 0x3A, 0x0C, 0xFB, 0x0A]);
        // roundss xmm8, xmm6, 2 (ceil)
        seq.extend_from_slice(&[0x66, 0x44, 0x0F, 0x3A, 0x0A, 0xC6, 0x02]);
        // pmovzxwd xmm9, xmm4
        seq.extend_from_slice(&[0x66, 0x44, 0x0F, 0x38, 0x33, 0xCC]);
        // pmovsxbq xmm10, xmm11
        seq.extend_from_slice(&[0x66, 0x45, 0x0F, 0x38, 0x22, 0xD3]);
        // pmuludq xmm12, xmm13
        seq.extend_from_slice(&[0x66, 0x45, 0x0F, 0xF4, 0xE5]);
        // haddps xmm14, xmm3
        seq.extend_from_slice(&[0xF2, 0x44, 0x0F, 0x7C, 0xF3]);
        // hsubps xmm15, xmm3 (F2 44 0F 7D FB)
        seq.extend_from_slice(&[0xF2, 0x44, 0x0F, 0x7D, 0xFB]);
        // packusdw xmm0, xmm0 (66 0F 38 2B C0)
        seq.extend_from_slice(&[0x66, 0x0F, 0x38, 0x2B, 0xC0]);
        // packssdw xmm1, xmm1 (66 0F 6B C9)
        seq.extend_from_slice(&[0x66, 0x0F, 0x6B, 0xC9]);
        // pshuflw xmm4, xmm4, 0x1B (F2 0F 70 E4 1B) -> reverses low 4 u16 lanes!
        seq.extend_from_slice(&[0xF2, 0x0F, 0x70, 0xE4, 0x1B]);
        // pextrb r10d, xmm4, 0 (66 41 0F 3A 14 E2 00) -> low byte of lane 0 (= 0x78 from 0x5678!)
        seq.extend_from_slice(&[0x66, 0x41, 0x0F, 0x3A, 0x14, 0xE2, 0x00]);
        // ret
        seq.push(0xC3);
        code[caller_off..caller_off + seq.len()].copy_from_slice(&seq);

        let pe = unsafe { decoder::MappedPe::from_memory(base, code.as_ptr(), code.len()) };
        let dec = decoder::decode_function(&pe, base + caller_off as u64, 0).expect("decode");
        let dyn_c = arm64_dynarec::try_compile_dynarec(Some(&pe), &dec, false)
            .expect("dynarec err")
            .expect("caller with Act 3 SIMD + leaf inline + direct BL MUST compile to Dynarec!");
        assert!(dyn_c.relocs.is_empty());
        assert_eq!(dyn_c.direct_branches.len(), 1, "chained_off direct CALL must be recorded for BL patching");

        unsafe {
            w64_jit_init(base, code.as_ptr(), code.len(), ptr::null());
            w64_jit_register_fast_sysv(0xE5E3_2000, fast_sum8 as *const c_void);
        }

        let mut stack = vec![0u64; 512];
        let sp = (stack.as_mut_ptr() as u64 + 2048) & !15;
        unsafe {
            *(sp as *mut u64) = 0xDEAD_C0DE_0000_0003;
            *((sp + 8) as *mut u64) = 70;  // 7th SysV arg
            *((sp + 16) as *mut u64) = 80; // 8th SysV arg
        }

        let set_f = |c: &mut SeCpu, idx: usize, v: [f32; 4]| {
            for i in 0..4 { c.xmm[idx][i*4..i*4+4].copy_from_slice(&v[i].to_le_bytes()); }
        };
        let get_f = |c: &SeCpu, idx: usize| -> [f32; 4] {
            core::array::from_fn(|i| f32::from_le_bytes(c.xmm[idx][i*4..i*4+4].try_into().unwrap()))
        };
        let get_u32 = |c: &SeCpu, idx: usize| -> [u32; 4] {
            core::array::from_fn(|i| u32::from_le_bytes(c.xmm[idx][i*4..i*4+4].try_into().unwrap()))
        };
        let get_u64 = |c: &SeCpu, idx: usize| -> [u64; 2] {
            core::array::from_fn(|i| u64::from_le_bytes(c.xmm[idx][i*8..i*8+8].try_into().unwrap()))
        };

        // Run 2 iterations on BOTH host Cranelift and ARM64 Dynarec to verify TAG_FAST_SYSV + leaf inlining!
        // Note: on non-aarch64 hosts, Cranelift executes the test body, and some SSE4.1 ops below
        // (e.g. insertps/roundss/pmuludq/haddps) are lowered directly in arm64_dynarec.rs rather than Cranelift;
        // so test TAG_FAST_SYSV + leaf inlining unconditionally here and run the full Act 3 SIMD execution on aarch64!
        let simple_off = 0x1300usize;
        let mut simple_seq: Vec<u8> = Vec::new();
        let d_leaf2: i32 = (leaf_off as i32) - ((simple_off + 5) as i32);
        simple_seq.push(0xE8);
        simple_seq.extend_from_slice(&d_leaf2.to_le_bytes());
        simple_seq.extend_from_slice(&[0x49, 0x89, 0xC4]); // mov r12, rax
        simple_seq.extend_from_slice(&[0x6A, 0x50, 0x6A, 0x46, 0x41, 0xFF, 0xD5, 0x48, 0x83, 0xC4, 0x10]); // push 80; push 70; call r13; add rsp, 16
        simple_seq.push(0xC3); // ret
        code[simple_off..simple_off + simple_seq.len()].copy_from_slice(&simple_seq);

        // Verify simple_off also compiles with Dynarec AND inlines leaf_off (no CodeTable call for leaf!)
        let dec_simple = decoder::decode_function(&pe, base + simple_off as u64, 0).expect("decode simple");
        let dyn_simple = arm64_dynarec::try_compile_dynarec(Some(&pe), &dec_simple, false)
            .expect("dynarec simple err")
            .expect("simple caller MUST compile to Dynarec!");
        assert!(dyn_simple.relocs.is_empty());

        for run in 0..2 {
            let mut cpu: SeCpu = unsafe { core::mem::zeroed() };
            cpu.r[4] = sp;
            cpu.r[3] = 0xDEAD_BEEF_1122_3344; // callee-saved rbx
            cpu.r[5] = 0x1111_2222_3333_4444; // callee-saved rbp
            cpu.r[7] = 10; // rdi
            cpu.r[6] = 20; // rsi
            cpu.r[2] = 30; // rdx
            cpu.r[1] = 40; // rcx
            cpu.r[8] = 50; // r8
            cpu.r[9] = 60; // r9
            cpu.r[13] = 0xE5E3_2000;
            cpu.r[14] = 0x5555_6666_7777_8888; // callee-saved r14
            cpu.r[15] = 0x9999_AAAA_BBBB_CCCC; // callee-saved r15
            cpu.call_limit = 64;

            let rc = unsafe { w64_jit_call(&mut cpu, base + simple_off as u64) };
            assert_eq!(rc, SE_OK, "simple run={run}");
            assert_eq!(cpu.r[12], 10 + 20 * 2 + 7, "inlined leaf result");
            assert_eq!(
                cpu.r[0],
                10 + 20 * 2 + 30 * 3 + 40 * 4 + 50 * 5 + 60 * 6 + 70 * 7 + 80 * 8,
                "fast_sysv 8-arg result"
            );
            assert_eq!(cpu.r[3], 0xDEAD_BEEF_1122_3344, "callee-saved rbx preserved across fast_sysv");
            assert_eq!(cpu.r[5], 0x1111_2222_3333_4444, "callee-saved rbp preserved across fast_sysv");
            assert_eq!(cpu.r[14], 0x5555_6666_7777_8888, "callee-saved r14 preserved across fast_sysv");
            assert_eq!(cpu.r[15], 0x9999_AAAA_BBBB_CCCC, "callee-saved r15 preserved across fast_sysv");
            assert_eq!(cpu.rip, 0xDEAD_C0DE_0000_0003);
        }

        #[cfg(target_arch = "aarch64")]
        for run in 0..2 {
            let mut cpu: SeCpu = unsafe { core::mem::zeroed() };
            cpu.r[4] = sp;
            cpu.r[3] = 0x1234_5678; // rbx -> pinsrw uses low 16 bits 0x5678
            cpu.r[7] = 10; // rdi
            cpu.r[6] = 20; // rsi
            cpu.r[2] = 30; // rdx
            cpu.r[1] = 40; // rcx
            cpu.r[8] = 50; // r8
            cpu.r[9] = 60; // r9
            cpu.r[13] = 0xE5E3_2000;
            // xmm0 = 0xFF, xmm1 = 0x0F -> (xmm0&xmm1)!=0 => ZF=0; (~xmm0)&xmm1==0 => CF=1!
            cpu.xmm[0][0] = 0xFF;
            cpu.xmm[1][0] = 0x0F;
            set_f(&mut cpu, 2, [1.0, 2.0, 3.0, 4.0]);
            set_f(&mut cpu, 3, [10.0, 20.0, 30.0, 40.0]);
            // xmm4: u16 lanes [1, 2, 0xFFFF, 0, ...] -> lane 3 set to 0x5678
            cpu.xmm[4][0..2].copy_from_slice(&1u16.to_le_bytes());
            cpu.xmm[4][2..4].copy_from_slice(&2u16.to_le_bytes());
            cpu.xmm[4][4..6].copy_from_slice(&0xFFFFu16.to_le_bytes());
            set_f(&mut cpu, 5, [1.5, 99.0, 88.0, 77.0]);
            set_f(&mut cpu, 6, [2.25, 0.0, 0.0, 0.0]);
            set_f(&mut cpu, 7, [1.0, 2.0, 3.0, 4.0]);
            set_f(&mut cpu, 8, [0.0, 55.0, 66.0, 77.0]);
            cpu.xmm[11][0] = (-5i8) as u8;
            cpu.xmm[11][1] = 42u8;
            // pmuludq: lane0 = 100000 * 200000, lane2 = 300000 * 400000
            for (i, v) in [100_000u32, 999, 300_000, 888].iter().enumerate() {
                cpu.xmm[12][i*4..i*4+4].copy_from_slice(&v.to_le_bytes());
            }
            for (i, v) in [200_000u32, 777, 400_000, 666].iter().enumerate() {
                cpu.xmm[13][i*4..i*4+4].copy_from_slice(&v.to_le_bytes());
            }
            set_f(&mut cpu, 14, [1.0, 2.0, 3.0, 4.0]);
            set_f(&mut cpu, 15, [10.0, 3.0, 8.0, 2.0]);
            cpu.call_limit = 64;

            let rc = unsafe { w64_jit_call(&mut cpu, base + caller_off as u64) };
            assert_eq!(rc, SE_OK, "run={run}");
            assert_eq!(cpu.r[12], 10 + 20 * 2 + 7 + 100, "inlined leaf + direct BL chained result");
            assert_eq!(
                cpu.r[0],
                10 + 20 * 2 + 30 * 3 + 40 * 4 + 50 * 5 + 60 * 6 + 70 * 7 + 80 * 8,
                "fast_sysv 8-arg result"
            );
            assert_eq!(cpu.r[14] & 0xFF, 0, "ptest ZF=0");
            assert_eq!(cpu.r[15] & 0xFF, 1, "ptest CF=1");
            assert_eq!(get_f(&cpu, 2), [1.0, 30.0, 0.0, 4.0], "insertps");
            assert_eq!(cpu.r[5], 0x5678, "pinsrw+pextrw");
            assert_eq!(get_u32(&cpu, 5)[0], 0xFFFF_FFFF, "cmpss lt lane0");
            assert_eq!(get_f(&cpu, 5)[1], 99.0, "cmpss upper preserved");
            assert_eq!(get_f(&cpu, 7), [1.0, 20.0, 3.0, 40.0], "blendps");
            assert_eq!(get_f(&cpu, 8), [3.0, 55.0, 66.0, 77.0], "roundss ceil");
            assert_eq!(get_u32(&cpu, 9), [1, 2, 0xFFFF, 0x5678], "pmovzxwd");
            assert_eq!(get_u64(&cpu, 10), [(-5i64) as u64, 42u64], "pmovsxbq");
            assert_eq!(get_u64(&cpu, 12), [20_000_000_000u64, 120_000_000_000u64], "pmuludq");
            assert_eq!(get_f(&cpu, 14), [3.0, 7.0, 30.0, 70.0], "haddps");
            assert_eq!(get_f(&cpu, 15), [7.0, 6.0, -10.0, -10.0], "hsubps");
            assert_eq!(cpu.r[10], 0x78, "pshuflw + pextrb");
            assert_eq!(u16::from_le_bytes(cpu.xmm[0][0..2].try_into().unwrap()), 0xFF, "packusdw");
            assert_eq!(i16::from_le_bytes(cpu.xmm[1][0..2].try_into().unwrap()), 0x0F, "packssdw");
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (set_f, get_f, get_u32, get_u64);
        }
    }

    #[test]
    fn test_v12_indexed_mem_float_fast_sysv_and_pause() {
        let _g = TEST_LOCK.lock().unwrap();
        let mut code = vec![0x90u8; 0x3000];
        let base = code.as_ptr() as u64;

        // Native float fast-sysv function (tests libm sinf/cosf/atan2f AAPCS64 v0/v1 -> v0 ABI!)
        extern "C" fn fast_fma_f32(a: f32, b: f32) -> f32 {
            a * 3.0 + b
        }

        // +0x1000: exercises 1-insn ARM64 register-offset loads/stores (`[base + idx*scale]`),
        //          sign-extending `movsxd`, SIMD `movss [base + idx*4]`, `pause` (`YIELD`),
        //          and float `fast_sysv_wrapper` (`tags == 0`) via indirect call!
        let fn_off = 0x1000usize;
        let seq: &[u8] = &[
            // mov rax, [rdi + rsi*8]              (48 8B 04 F7)
            0x48, 0x8B, 0x04, 0xF7,
            // mov [rdi + rdx*8], rax              (48 89 04 D7)
            0x48, 0x89, 0x04, 0xD7,
            // movsxd rbx, dword ptr [rcx + rsi*4] (48 63 1C B1) -> callee-saved rbx!
            0x48, 0x63, 0x1C, 0xB1,
            // movss xmm0, dword ptr [r14 + rsi*4] (F3 41 0F 10 04 B6) -> callee-saved r14!
            0xF3, 0x41, 0x0F, 0x10, 0x04, 0xB6,
            // movss xmm1, dword ptr [r14 + rdx*4] (F3 41 0F 10 0C 96)
            0xF3, 0x41, 0x0F, 0x10, 0x0C, 0x96,
            // pause                               (F3 90)
            0xF3, 0x90,
            // call r13                            (41 FF D5) -> fast_fma_f32(xmm0, xmm1) -> xmm0!
            0x41, 0xFF, 0xD5,
            // movss dword ptr [r14 + r15*4], xmm0 (F3 43 0F 11 04 BE) -> callee-saved r14, r15!
            0xF3, 0x43, 0x0F, 0x11, 0x04, 0xBE,
            // shld r12, rbp, 16                   (49 0F A4 EC 10) -> single-insn ARM64 EXTR!
            0x49, 0x0F, 0xA4, 0xEC, 0x10,
            // shrd rbp, r12, 8                    (4C 0F AC E5 08) -> single-insn ARM64 EXTR!
            0x4C, 0x0F, 0xAC, 0xE5, 0x08,
            // ret                                 (C3)
            0xC3,
        ];
        code[fn_off..fn_off + seq.len()].copy_from_slice(seq);

        let pe = unsafe { decoder::MappedPe::from_memory(base, code.as_ptr(), code.len()) };
        let dec = decoder::decode_function(&pe, base + fn_off as u64, 0).expect("decode");
        let dyn_c = arm64_dynarec::try_compile_dynarec(Some(&pe), &dec, false)
            .expect("dynarec err")
            .expect("indexed mem + pause + float call + shld/shrd MUST compile to Dynarec!");
        assert!(dyn_c.relocs.is_empty());

        #[cfg(target_arch = "aarch64")]
        {
            unsafe {
                w64_jit_init(base, code.as_ptr(), code.len(), ptr::null());
                w64_jit_register_fast_sysv(0xE5E3_3000, fast_fma_f32 as *const c_void);
            }
            let mut arr64 = [11u64, 22, 33, 44, 0];
            let arr32 = [10i32, -77, 30, 40];
            let mut arrf = [1.5f32, 2.5, 4.25, 0.0];
            let mut stack = vec![0u64; 256];
            let sp = (stack.as_mut_ptr() as u64 + 1024) & !15;
            unsafe { *(sp as *mut u64) = 0xDEAD_C0DE_0000_0009; }

            let mut cpu: SeCpu = unsafe { core::mem::zeroed() };
            cpu.r[4] = sp;
            cpu.r[5] = 0xABCD_0000_0000_1234;     // rbp (callee-saved)
            cpu.r[7] = arr64.as_mut_ptr() as u64; // rdi
            cpu.r[6] = 1;                         // rsi = index 1
            cpu.r[2] = 2;                         // rdx = index 2
            cpu.r[1] = arr32.as_ptr() as u64;     // rcx
            cpu.r[12] = 0x1122_3344_5566_7788;    // r12 (callee-saved)
            cpu.r[14] = arrf.as_mut_ptr() as u64; // r14 (callee-saved)
            cpu.r[15] = 3;                        // r15 (callee-saved out index 3)
            cpu.r[13] = 0xE5E3_3000;              // r13 = fast_fma_f32
            cpu.call_limit = 64;

            let rc = unsafe { w64_jit_call(&mut cpu, base + fn_off as u64) };
            assert_eq!(rc, SE_OK);
            assert_eq!(arr64[2], 22, "indexed 64-bit load+store");
            assert_eq!(cpu.r[3], (-77i64) as u64, "indexed sign-extending movsxd");
            assert!((arrf[3] - (2.5 * 3.0 + 4.25)).abs() < 1e-6, "float fast_sysv_wrapper + indexed movss store: got {}", arrf[3]);
            // shld r12, rbp, 16 => (0x1122_3344_5566_7788 << 16) | (0xABCD_0000_0000_1234 >> 48) = 0x3344_5566_7788_ABCD
            assert_eq!(cpu.r[12], 0x3344_5566_7788_ABCD, "shld 64-bit EXTR");
            // shrd rbp, r12, 8  => (0xABCD_0000_0000_1234 >> 8) | (0xCD << 56) = 0xCDAB_CD00_0000_0012
            assert_eq!(cpu.r[5], 0xCDAB_CD00_0000_0012, "shrd 64-bit EXTR");
            assert_eq!(cpu.rip, 0xDEAD_C0DE_0000_0009);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = fast_fma_f32 as *const () as usize;
        }
    }
}
