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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

struct JitEngine {
    images: RwLock<Vec<MappedPe>>,
    nt_table: CodeTable,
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

#[no_mangle]
pub unsafe extern "C" fn w64_jit_init(
    image_base: u64,
    image_bytes: *const u8,
    image_size: usize,
    cache_dir: *const c_char,
) -> i32 {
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
pub extern "C" fn w64_jit_stats(compiled_out: *mut u64, cached_out: *mut u64) {
    let eng = engine();
    if !compiled_out.is_null() {
        unsafe { *compiled_out = eng.compiled_count.load(Ordering::Relaxed); }
    }
    if !cached_out.is_null() {
        unsafe { *cached_out = eng.cache_loaded_count.load(Ordering::Relaxed); }
    }
}
