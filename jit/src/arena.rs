//! W^X executable code arena (Android 10-15 SELinux & 16 KiB page safe) +
//! lock-free compiled-function lookup table.

use crate::cpu::SeNtFn64;
use std::collections::HashMap;
use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::sync::Mutex;

pub const CODE_TABLE_SLOTS: usize = 1 << 19; // 524,288 slots (8 MiB — fits inside Snapdragon 8 Elite 12 MiB L2; 31.5% load at 165k funcs, 99.9%+ hit in probes 0..3!)
pub const CODE_TABLE_MASK: usize = CODE_TABLE_SLOTS - 1;
pub const CODE_TABLE_HASH_MUL: u64 = 0x9E37_79B9_7F4A_7C15;
pub const CODE_TABLE_HASH_SHIFT: u32 = 45;
/// Extra trailing linear-probe slots so `slots[h + 0..8]` NEVER wraps or bounds-faults in ARM64 inline probe!
pub const CODE_TABLE_PROBE_PAD: usize = 8;

/// Low-bit pointer tags stored in `CodeTable` slots (`fn_ptr` is always >= 4-byte aligned):
/// - `0`: Direct AArch64 Register-Pinned Dynarec function (no EH)
/// - `TAG_EH (1)`: Cranelift function with `.pdata` EH handler (dispatched via `EH_CALL_HOOK`)
/// - `TAG_C_ABI (2)`: Standard C-ABI function (`extern "C" fn(*mut SeCpu) -> i32`: Cranelift or C shim)
/// - `TAG_FAST_SYSV (3)`: Zero-spill native SysV integer C function (`extern "C" fn(u64..u64) -> u64`)
pub const TAG_EH: usize = 1;
pub const TAG_C_ABI: usize = 2;
pub const TAG_FAST_SYSV: usize = 3;
pub const TAG_MASK: usize = 3;

const CACHE_SLOTS: usize = CODE_TABLE_SLOTS;
const CACHE_MASK: usize = CODE_TABLE_MASK;
const CHUNK_SIZE: usize = 4 * 1024 * 1024; // 4 MiB W^X slabs

#[repr(C)]
struct Slot {
    target: AtomicU64,
    fn_ptr: AtomicPtr<u8>,
}

const _: () = assert!(core::mem::size_of::<Slot>() == 16);

pub struct CodeTable {
    slots: Box<[Slot]>,
    fallback: Mutex<HashMap<u64, usize>>,
}

impl CodeTable {
    pub fn new() -> Self {
        let total = CACHE_SLOTS + CODE_TABLE_PROBE_PAD;
        let mut v = Vec::with_capacity(total);
        for _ in 0..total {
            v.push(Slot {
                target: AtomicU64::new(0),
                fn_ptr: AtomicPtr::new(ptr::null_mut()),
            });
        }
        Self {
            slots: v.into_boxed_slice(),
            fallback: Mutex::new(HashMap::new()),
        }
    }

    #[inline(always)]
    pub fn slots_ptr(&self) -> *const u8 {
        self.slots.as_ptr() as *const u8
    }

    #[inline(always)]
    pub fn hash(target: u64) -> usize {
        ((target.wrapping_mul(CODE_TABLE_HASH_MUL)) >> CODE_TABLE_HASH_SHIFT) as usize & CACHE_MASK
    }

    #[inline(always)]
    fn unpack(raw: usize) -> (SeNtFn64, usize) {
        let tags = raw & TAG_MASK;
        let func: SeNtFn64 = unsafe { core::mem::transmute(raw & !TAG_MASK) };
        (func, tags)
    }

    #[inline(always)]
    pub fn get_tagged(&self, target: u64) -> Option<(SeNtFn64, usize)> {
        let h = Self::hash(target);
        let slot0 = unsafe { self.slots.get_unchecked(h) };
        let k0 = slot0.target.load(Ordering::Relaxed);
        if k0 == target {
            let p = slot0.fn_ptr.load(Ordering::Acquire) as usize;
            if p != 0 {
                return Some(Self::unpack(p));
            }
        } else if k0 == 0 {
            return None;
        }
        self.get_slow_tagged(target, h)
    }

    #[cold]
    #[inline(never)]
    fn get_slow_tagged(&self, target: u64, h: usize) -> Option<(SeNtFn64, usize)> {
        for probe in 1..8 {
            let slot = &self.slots[h + probe];
            let k = slot.target.load(Ordering::Relaxed);
            if k == target {
                let p = slot.fn_ptr.load(Ordering::Acquire) as usize;
                if p != 0 {
                    return Some(Self::unpack(p));
                }
            } else if k == 0 {
                return None;
            }
        }
        self.fallback.lock().unwrap().get(&target).copied().map(Self::unpack)
    }

    pub fn insert_tagged(&self, target: u64, func: SeNtFn64, tags: usize) {
        debug_assert!(((func as usize) & TAG_MASK) == 0);
        let raw = (func as usize) | (tags & TAG_MASK);
        let ptr_val = raw as *mut u8;
        let h = Self::hash(target);
        for probe in 0..8 {
            let slot = &self.slots[h + probe];
            let cur = slot.target.load(Ordering::Relaxed);
            if cur == target {
                slot.fn_ptr.store(ptr_val, Ordering::Release);
                return;
            }
            if cur == 0
                && slot
                    .target
                    .compare_exchange(0, target, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
            {
                slot.fn_ptr.store(ptr_val, Ordering::Release);
                return;
            }
        }
        self.fallback.lock().unwrap().insert(target, raw);
    }

    pub fn clear(&self) {
        for slot in self.slots.iter() {
            slot.fn_ptr.store(ptr::null_mut(), Ordering::Release);
            slot.target.store(0, Ordering::Release);
        }
        self.fallback.lock().unwrap().clear();
    }

    /// Lock-free reverse lookup (signal-handler safe): finds the compiled guest
    /// function VA whose native code address is closest <= `host_pc`.
    pub fn lookup_host_pc(&self, host_pc: usize) -> (u64, usize) {
        let mut best_va = 0u64;
        let mut best_off = usize::MAX;
        for slot in self.slots.iter() {
            let p = (slot.fn_ptr.load(Ordering::Relaxed) as usize) & !TAG_MASK;
            if p != 0 && host_pc >= p {
                let off = host_pc - p;
                if off < best_off && off < 0x100000 {
                    best_off = off;
                    best_va = slot.target.load(Ordering::Relaxed);
                }
            }
        }
        if best_va == 0 { (0, 0) } else { (best_va, best_off) }
    }
}

struct Slab {
    base: *mut u8,
    len: usize,
    used: usize,
}
unsafe impl Send for Slab {}

const CONTIG_RESERVE_SIZE: usize = 256 * 1024 * 1024; // 256 MiB contiguous VA so trampolines + fast_sysv wrappers + sorted cache slab + live funcs stay contiguous!

struct ArenaInner {
    slabs: Vec<Slab>,
    reserve_base: *mut u8,
    reserve_len: usize,
    reserve_used: usize,
}
unsafe impl Send for ArenaInner {}

/// Strict W^X arena: reserves a 128 MiB contiguous VA window so ARM64 direct `BL`/`B`
/// (±128 MiB range) can chain functions across the entire game with ZERO `PROT_WRITE|PROT_EXEC`.
pub struct WxArena {
    inner: Mutex<ArenaInner>,
    page_size: usize,
}

impl WxArena {
    pub fn new() -> Self {
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_size = if ps > 0 { ps as usize } else { 4096 };
        let r = unsafe {
            libc::mmap(
                ptr::null_mut(),
                CONTIG_RESERVE_SIZE,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        let (reserve_base, reserve_len) = if r != libc::MAP_FAILED {
            (r as *mut u8, CONTIG_RESERVE_SIZE)
        } else {
            (ptr::null_mut(), 0)
        };
        Self {
            inner: Mutex::new(ArenaInner {
                slabs: Vec::new(),
                reserve_base,
                reserve_len,
                reserve_used: 0,
            }),
            page_size,
        }
    }

    fn alloc_slab_locked(&self, inner: &mut ArenaInner, min_size: usize, prot: libc::c_int) -> Result<Slab, String> {
        let size = (min_size.max(CHUNK_SIZE) + self.page_size - 1) & !(self.page_size - 1);
        if !inner.reserve_base.is_null() && inner.reserve_used + size <= inner.reserve_len {
            let p = unsafe { inner.reserve_base.add(inner.reserve_used) };
            if unsafe { libc::mprotect(p as *mut _, size, prot) } == 0 {
                inner.reserve_used += size;
                return Ok(Slab { base: p, len: size, used: 0 });
            }
        }
        let p = unsafe {
            libc::mmap(
                ptr::null_mut(),
                size,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(format!("mmap W^X slab failed (size={size})"));
        }
        Ok(Slab {
            base: p as *mut u8,
            len: size,
            used: 0,
        })
    }

    /// Allocate a contiguous `PROT_READ | PROT_WRITE` slab for 2-pass batch cache loading & direct BL/B patching.
    /// Caller MUST call `seal_rx(base, len)` before executing any code in this slab!
    pub fn alloc_rw_batch(&self, total_bytes: usize) -> Result<(*mut u8, usize), String> {
        let size = (total_bytes.max(self.page_size) + self.page_size - 1) & !(self.page_size - 1);
        let mut inner = self.inner.lock().unwrap();
        let slab = self.alloc_slab_locked(&mut inner, size, libc::PROT_READ | libc::PROT_WRITE)?;
        let base = slab.base;
        let len = slab.len;
        // Mark fully used so later `emit`/`emit_live` calls won't touch these pages.
        inner.slabs.push(Slab { base, len, used: len });
        Ok((base, len))
    }

    /// Seal a previously allocated `RW` batch slab to `PROT_READ | PROT_EXEC` + flush I-cache.
    pub fn seal_rx(&self, base: *mut u8, len: usize) -> Result<(), String> {
        if unsafe { libc::mprotect(base as *mut _, len, libc::PROT_READ | libc::PROT_EXEC) } != 0 {
            return Err("mprotect batch RX failed".into());
        }
        clear_icache(base, len);
        Ok(())
    }

    /// Emit machine code bytes aligned to 16 bytes into an executable W^X page.
    pub fn emit(&self, code: &[u8]) -> Result<*const u8, String> {
        if code.is_empty() {
            return Err("empty machine code".into());
        }
        let mut inner = self.inner.lock().unwrap();
        let need = (code.len() + 15) & !15;
        let has_room = inner
            .slabs
            .last()
            .map(|s| s.used + need <= s.len)
            .unwrap_or(false);
        if !has_room {
            let slab = self.alloc_slab_locked(&mut inner, need, libc::PROT_READ | libc::PROT_EXEC)?;
            inner.slabs.push(slab);
        }
        let slab = inner.slabs.last_mut().unwrap();
        let start_off = slab.used;
        let end_off = start_off + need;
        let page_start = start_off & !(self.page_size - 1);
        let page_end = (end_off + self.page_size - 1) & !(self.page_size - 1);
        let prot_ptr = unsafe { slab.base.add(page_start) };
        let prot_len = page_end - page_start;

        if unsafe { libc::mprotect(prot_ptr as *mut _, prot_len, libc::PROT_READ | libc::PROT_WRITE) } != 0 {
            return Err("mprotect RW failed".into());
        }
        let dst = unsafe { slab.base.add(start_off) };
        unsafe {
            ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
            if need > code.len() {
                ptr::write_bytes(dst.add(code.len()), 0, need - code.len());
            }
        }
        if unsafe { libc::mprotect(prot_ptr as *mut _, prot_len, libc::PROT_READ | libc::PROT_EXEC) } != 0 {
            return Err("mprotect RX failed".into());
        }
        clear_icache(dst, code.len());
        slab.used = end_off;
        Ok(dst)
    }

    /// Concurrent-safe W^X emit for multi-threaded runtime: always starts on an unused page,
    /// invokes `patch_fn(host_base, writable_slice)` before sealing `RX` so direct `BL`/`B`
    /// branches to already-compiled functions can be patched with zero `RWX`!
    pub fn emit_live_with_patch<F>(&self, code: &[u8], patch_fn: F) -> Result<*const u8, String>
    where
        F: FnOnce(usize, &mut [u8]),
    {
        if code.is_empty() {
            return Err("empty machine code".into());
        }
        let mut inner = self.inner.lock().unwrap();
        let need = (code.len() + self.page_size - 1) & !(self.page_size - 1);
        let can_fit = inner
            .slabs
            .last()
            .map(|s| {
                let aligned = (s.used + self.page_size - 1) & !(self.page_size - 1);
                aligned + need <= s.len
            })
            .unwrap_or(false);
        if !can_fit {
            let slab = self.alloc_slab_locked(&mut inner, need, libc::PROT_READ | libc::PROT_EXEC)?;
            inner.slabs.push(slab);
        }
        let slab = inner.slabs.last_mut().unwrap();
        let start_off = (slab.used + self.page_size - 1) & !(self.page_size - 1);
        let dst = unsafe { slab.base.add(start_off) };
        if unsafe { libc::mprotect(dst as *mut _, need, libc::PROT_READ | libc::PROT_WRITE) } != 0 {
            return Err("mprotect RW failed".into());
        }
        unsafe {
            ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
            if need > code.len() {
                ptr::write_bytes(dst.add(code.len()), 0, need - code.len());
            }
            let buf = core::slice::from_raw_parts_mut(dst, code.len());
            patch_fn(dst as usize, buf);
        }
        if unsafe { libc::mprotect(dst as *mut _, need, libc::PROT_READ | libc::PROT_EXEC) } != 0 {
            return Err("mprotect RX failed".into());
        }
        clear_icache(dst, code.len());
        slab.used = start_off + need;
        Ok(dst)
    }

    pub fn emit_live(&self, code: &[u8]) -> Result<*const u8, String> {
        self.emit_live_with_patch(code, |_, _| {})
    }
}

#[inline]
fn clear_icache(start: *const u8, len: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        // Explicit ARMv8 D-cache clean to PoU + I-cache invalidate to PoU.
        // Works on all Android ARM64 kernels without needing libgcc __clear_cache.
        let mut ctr: u64;
        core::arch::asm!("mrs {}, ctr_el0", out(reg) ctr, options(nomem, nostack, preserves_flags));
        let dline = 4usize << ((ctr >> 16) & 0xf);
        let iline = 4usize << (ctr & 0xf);
        let s = start as usize;
        let e = s + len;
        let mut p = s & !(dline - 1);
        while p < e {
            core::arch::asm!("dc cvau, {}", in(reg) p, options(nostack, preserves_flags));
            p += dline;
        }
        core::arch::asm!("dsb ish", options(nostack, preserves_flags));
        let mut q = s & !(iline - 1);
        while q < e {
            core::arch::asm!("ic ivau, {}", in(reg) q, options(nostack, preserves_flags));
            q += iline;
        }
        core::arch::asm!("dsb ish; isb", options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (start, len);
    }
}
