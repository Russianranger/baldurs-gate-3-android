//! Persistent ASLR-safe on-device relocatable JIT code cache (`<userdir>/jit_cache/`).
//!
//! Format (`v10`): append-only binary log `<cache_dir>/bg3jit-v10-<arch>-<pe_sha16>.bin`.
//! Each record stores unpatched relocatable machine code + Cranelift `(offset, helper_id)` table
//! + ARM64 Dynarec direct call/tail-jump `(offset|is_tail, target_va)` sites.
//! On warm reload, `open_and_load` reads the file once, packs ALL cached functions 16-byte aligned
//! into a single contiguous `RW` slab, patches Cranelift helper relocs AND chains ~99% of all
//! Dynarec direct CALL/JMP sites into single-instruction hardware `BL`/`B` branches, and seals
//! the slab `PROT_READ | PROT_EXEC` once (100% W^X safe, zero `RWX`!).

use crate::arena::{CodeTable, WxArena, TAG_C_ABI, TAG_EH};
use crate::cpu::SeNtFn64;
#[cfg(target_arch = "aarch64")]
use crate::lower::patch_arm64_direct_branch;
use crate::lower::{patch_relocs, CompiledCode};
use crate::memory::HELPER_COUNT;
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::sync::Mutex;

struct MmapReadOnly {
    ptr: *mut u8,
    len: usize,
}

impl MmapReadOnly {
    fn map_file(f: &File) -> Option<Self> {
        let len = f.metadata().ok()?.len() as usize;
        if len == 0 {
            return None;
        }
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                f.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return None;
        }
        unsafe {
            libc::madvise(ptr, len, libc::MADV_SEQUENTIAL);
        }
        Some(Self {
            ptr: ptr as *mut u8,
            len,
        })
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MmapReadOnly {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::madvise(self.ptr as *mut _, self.len, libc::MADV_DONTNEED);
                libc::munmap(self.ptr as *mut _, self.len);
            }
        }
    }
}

const CACHE_MAGIC: &[u8; 8] = b"BG3JIT01";
const CACHE_VERSION: u32 = 15;
const RECORD_MAGIC: u32 = 0x5245_4332; // "REC2"

pub const FLAG_EH: u32 = 4;
pub const FLAG_DYNAREC: u32 = 8;

#[cfg(target_os = "android")]
extern "C" {
    fn __android_log_write(prio: i32, tag: *const core::ffi::c_char, text: *const core::ffi::c_char) -> i32;
}

pub struct DiskCache {
    path: PathBuf,
    writer: Mutex<Option<File>>,
}

#[allow(dead_code)]
struct ParsedRec {
    src_idx: usize,
    va: u64,
    flags: u32,
    relocs_off: usize,
    reloc_count: usize,
    branches_off: usize,
    branch_count: usize,
    code_off: usize,
    code_len: usize,
    slab_off: usize,
}

pub fn write_header(w: &mut impl Write, pe_size: u64) -> std::io::Result<()> {
    let mut hdr = [0u8; 24];
    hdr[0..8].copy_from_slice(CACHE_MAGIC);
    hdr[8..12].copy_from_slice(&CACHE_VERSION.to_le_bytes());
    hdr[12..16].copy_from_slice(&(HELPER_COUNT as u32).to_le_bytes());
    hdr[16..24].copy_from_slice(&pe_size.to_le_bytes());
    w.write_all(&hdr)
}

pub fn write_record(
    w: &mut impl Write,
    va: u64,
    flags: u32,
    unpatched: &CompiledCode,
) -> std::io::Result<()> {
    let cap = 28
        + unpatched.relocs.len() * 8
        + unpatched.direct_branches.len() * 12
        + unpatched.bytes.len();
    let mut buf = Vec::with_capacity(cap);
    buf.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
    buf.extend_from_slice(&va.to_le_bytes());
    buf.extend_from_slice(&flags.to_le_bytes());
    buf.extend_from_slice(&(unpatched.bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(unpatched.relocs.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(unpatched.direct_branches.len() as u32).to_le_bytes());
    for &(off, id) in &unpatched.relocs {
        buf.extend_from_slice(&off.to_le_bytes());
        buf.extend_from_slice(&id.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
    }
    for &(off, target_va, is_tail) in &unpatched.direct_branches {
        let off_kind = (off & 0x7FFF_FFFF) | if is_tail { 0x8000_0000 } else { 0 };
        buf.extend_from_slice(&off_kind.to_le_bytes());
        buf.extend_from_slice(&target_va.to_le_bytes());
    }
    buf.extend_from_slice(&unpatched.bytes);
    w.write_all(&buf)
}

fn parse_bundle_records(raw: &[u8], pe_size: u64, src_idx: usize, out: &mut Vec<ParsedRec>) -> (bool, u64) {
    if raw.len() < 24
        || &raw[0..8] != CACHE_MAGIC
        || u32::from_le_bytes(raw[8..12].try_into().unwrap()) != CACHE_VERSION
        || u32::from_le_bytes(raw[12..16].try_into().unwrap()) != HELPER_COUNT as u32
        || u64::from_le_bytes(raw[16..24].try_into().unwrap()) != pe_size
    {
        return (false, 0);
    }
    let mut pos = 24usize;
    while pos + 28 <= raw.len() {
        let rmagic = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
        if rmagic != RECORD_MAGIC {
            break;
        }
        let va = u64::from_le_bytes(raw[pos + 4..pos + 12].try_into().unwrap());
        let flags = u32::from_le_bytes(raw[pos + 12..pos + 16].try_into().unwrap());
        let code_len = u32::from_le_bytes(raw[pos + 16..pos + 20].try_into().unwrap()) as usize;
        let reloc_count = u32::from_le_bytes(raw[pos + 20..pos + 24].try_into().unwrap()) as usize;
        let branch_count = u32::from_le_bytes(raw[pos + 24..pos + 28].try_into().unwrap()) as usize;
        if code_len == 0 || code_len > 4 * 1024 * 1024 || reloc_count > 65536 || branch_count > 65536 {
            break;
        }
        let relocs_off = pos + 28;
        let branches_off = relocs_off + reloc_count * 8;
        let code_off = branches_off + branch_count * 12;
        let rec_end = code_off + code_len;
        if rec_end > raw.len() {
            break;
        }
        out.push(ParsedRec {
            src_idx,
            va,
            flags,
            relocs_off,
            reloc_count,
            branches_off,
            branch_count,
            code_off,
            code_len,
            slab_off: 0,
        });
        pos = rec_end;
    }
    (true, pos as u64)
}

/// Load one or more `BG3JIT01` bundles (e.g. embedded ARM64 AOT bundle + on-device disk cache)
/// into a single VA-sorted contiguous RX slab with full Pass-2 direct `BL`/`B` & PLT chaining.
/// Returns `(loaded_count, direct_patched, direct_total, plt_patched)`.
pub fn load_bundles<F>(
    sources: &[&[u8]],
    pe_size: u64,
    arena: &WxArena,
    nt_table: &CodeTable,
    mut resolve_extra_direct: F,
) -> (usize, usize, usize, usize)
where
    F: FnMut(u64) -> Option<usize>,
{
    let mut recs: Vec<ParsedRec> = Vec::new();
    for (idx, raw) in sources.iter().enumerate() {
        let _ = parse_bundle_records(raw, pe_size, idx, &mut recs);
    }
    if recs.is_empty() {
        return (0, 0, 0, 0);
    }

    // Sort by guest VA so functions in the same C++ translation unit sit adjacent in
    // the contiguous RX slab (dramatically improving I-cache/iTLB locality AND keeping
    // ~99.5%+ of direct BL/B calls well inside ARM64's ±128 MiB branch range!).
    recs.sort_by_key(|r| r.va);
    // Deduplicate identical VAs (keeping the last record written).
    if recs.len() > 1 {
        let mut w = 0usize;
        for i in 0..recs.len() {
            if i + 1 < recs.len() && recs[i].va == recs[i + 1].va {
                continue;
            }
            if w != i {
                recs.swap(w, i);
            }
            w += 1;
        }
        recs.truncate(w);
    }
    let mut total_slab_bytes = 0usize;
    for rec in &mut recs {
        rec.slab_off = total_slab_bytes;
        total_slab_bytes += (rec.code_len + 15) & !15;
    }

    let mut loaded = 0usize;
    #[allow(unused_mut)]
    let mut direct_patched = 0usize;
    #[allow(unused_mut)]
    let mut plt_patched = 0usize;
    #[allow(unused_mut)]
    let mut direct_total = 0usize;

    if total_slab_bytes > 0 {
        if let Ok((slab_base, slab_len)) = arena.alloc_rw_batch(total_slab_bytes) {
            let mut dynarec_map: HashMap<u64, usize> = HashMap::with_capacity(recs.len());
            let mut relocs_tmp: Vec<(u32, u16)> = Vec::new();
            let mut ok_count = 0usize;

            // Pass 1: copy all functions 16-byte aligned into contiguous RW slab & populate CodeTable.
            for rec in &recs {
                let raw = sources[rec.src_idx];
                let dst_ptr = unsafe { slab_base.add(rec.slab_off) };
                let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst_ptr, rec.code_len) };
                dst_slice.copy_from_slice(&raw[rec.code_off..rec.code_off + rec.code_len]);
                if rec.reloc_count > 0 {
                    relocs_tmp.clear();
                    for i in 0..rec.reloc_count {
                        let ro = rec.relocs_off + i * 8;
                        let off = u32::from_le_bytes(raw[ro..ro + 4].try_into().unwrap());
                        let id = u16::from_le_bytes(raw[ro + 4..ro + 6].try_into().unwrap());
                        relocs_tmp.push((off, id));
                    }
                    if patch_relocs(dst_slice, &relocs_tmp).is_err() {
                        continue;
                    }
                }
                let func: SeNtFn64 = unsafe { core::mem::transmute(dst_ptr as *const u8) };
                let is_dynarec = (rec.flags & FLAG_DYNAREC) != 0;
                let has_eh = (rec.flags & FLAG_EH) != 0;
                let tags = if is_dynarec {
                    dynarec_map.insert(rec.va, dst_ptr as usize);
                    0
                } else if has_eh {
                    TAG_EH
                } else {
                    TAG_C_ABI
                };
                nt_table.insert_tagged(rec.va, func, tags);
                ok_count += 1;
            }

            // Pass 2: direct PC-relative ARM64 `BL`/`B` call chaining across ALL Dynarec functions
            // AND direct ELF PLT -> `fast_sysv_wrapper` (`tags == 0`) calls!
            #[cfg(target_arch = "aarch64")]
            {
                let mut plt_cache: HashMap<u64, Option<usize>> = HashMap::new();
                for rec in &recs {
                    if (rec.flags & FLAG_DYNAREC) == 0 || rec.branch_count == 0 {
                        continue;
                    }
                    let raw = sources[rec.src_idx];
                    let dst_ptr = unsafe { slab_base.add(rec.slab_off) };
                    let dst_slice = unsafe { core::slice::from_raw_parts_mut(dst_ptr, rec.code_len) };
                    for i in 0..rec.branch_count {
                        let bo = rec.branches_off + i * 12;
                        let off_kind = u32::from_le_bytes(raw[bo..bo + 4].try_into().unwrap());
                        let target_va = u64::from_le_bytes(raw[bo + 4..bo + 12].try_into().unwrap());
                        let patch_off = (off_kind & 0x7FFF_FFFF) as usize;
                        let is_tail = (off_kind & 0x8000_0000) != 0;
                        direct_total += 1;
                        if let Some(&target_host) = dynarec_map.get(&target_va) {
                            let patch_host = (dst_ptr as usize) + patch_off;
                            if patch_arm64_direct_branch(dst_slice, patch_off, patch_host, target_host, is_tail) {
                                direct_patched += 1;
                            }
                        } else {
                            let extra = *plt_cache
                                .entry(target_va)
                                .or_insert_with(|| resolve_extra_direct(target_va));
                            if let Some(target_host) = extra {
                                let patch_host = (dst_ptr as usize) + patch_off;
                                if patch_arm64_direct_branch(dst_slice, patch_off, patch_host, target_host, is_tail) {
                                    direct_patched += 1;
                                    plt_patched += 1;
                                }
                            }
                        }
                    }
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let _ = &mut resolve_extra_direct;
            }

            if arena.seal_rx(slab_base, slab_len).is_ok() {
                loaded = ok_count;
            }
        }
    }
    (loaded, direct_patched, direct_total, plt_patched)
}

impl DiskCache {
    pub fn open_and_load<F>(
        cache_dir: &str,
        pe_sha16: &str,
        pe_size: u64,
        arena: &WxArena,
        nt_table: &CodeTable,
        resolve_extra_direct: F,
    ) -> (Option<Self>, usize)
    where
        F: FnMut(u64) -> Option<usize>,
    {
        Self::open_and_load_with_aot(cache_dir, pe_sha16, pe_size, None, arena, nt_table, resolve_extra_direct)
    }

    pub fn open_and_load_with_aot<F>(
        cache_dir: &str,
        pe_sha16: &str,
        pe_size: u64,
        aot_bundle: Option<&[u8]>,
        arena: &WxArena,
        nt_table: &CodeTable,
        resolve_extra_direct: F,
    ) -> (Option<Self>, usize)
    where
        F: FnMut(u64) -> Option<usize>,
    {
        let mut disk_mmap: Option<MmapReadOnly> = None;
        let mut header_ok = false;
        let mut valid_len = 0u64;
        let mut path = PathBuf::new();

        if !cache_dir.is_empty() {
            let dir = PathBuf::from(cache_dir);
            if fs::create_dir_all(&dir).is_ok() {
                let arch = if cfg!(target_arch = "aarch64") {
                    if crate::lower::aarch64_has_lse() {
                        "aarch64-lse"
                    } else {
                        "aarch64"
                    }
                } else if cfg!(target_arch = "x86_64") {
                    "x86_64"
                } else {
                    "other"
                };
                path = dir.join(format!("bg3jit-v{CACHE_VERSION}-{arch}-{pe_sha16}.bin"));
                // Clean up older cache versions for this binary so storage never accumulates stale caches.
                for old_v in 1..CACHE_VERSION {
                    for old_a in ["aarch64", "aarch64-lse", "x86_64"] {
                        let old_f = dir.join(format!("bg3jit-v{old_v}-{old_a}-{pe_sha16}.bin"));
                        let _ = fs::remove_file(&old_f);
                    }
                }
                if let Ok(f) = File::open(&path) {
                    if let Some(mm) = MmapReadOnly::map_file(&f) {
                        let mut tmp = Vec::new();
                        let (ok, vlen) = parse_bundle_records(mm.as_slice(), pe_size, 0, &mut tmp);
                        header_ok = ok;
                        valid_len = vlen;
                        if ok {
                            disk_mmap = Some(mm);
                        }
                    }
                }
            }
        }

        let mut sources: Vec<&[u8]> = Vec::new();
        let aot_bytes = aot_bundle.map(|s| s.len()).unwrap_or(0);
        if let Some(aot) = aot_bundle {
            if !aot.is_empty() {
                sources.push(aot);
            }
        }
        if let Some(ref mm) = disk_mmap {
            sources.push(mm.as_slice());
        }

        let (loaded, direct_patched, direct_total, plt_patched) =
            load_bundles(&sources, pe_size, arena, nt_table, resolve_extra_direct);
        drop(disk_mmap);

        let writer = if path.as_os_str().is_empty() {
            None
        } else if header_ok {
            let mut f = OpenOptions::new().read(true).write(true).open(&path).ok();
            if let Some(ref mut file) = f {
                let _ = file.set_len(valid_len);
                let _ = file.seek(SeekFrom::End(0));
            }
            f
        } else {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&path)
                .ok();
            if let Some(ref mut file) = f {
                if write_header(file, pe_size).is_err() {
                    f = None;
                }
            }
            f
        };

        let msg = format!(
            "[jit] cache v{CACHE_VERSION} path={} aot_bytes={aot_bytes} loaded={loaded} disk_bytes={valid_len} direct_patched={direct_patched}/{direct_total} plt_patched={plt_patched}",
            path.display()
        );
        eprintln!("{msg}");
        #[cfg(target_os = "android")]
        unsafe {
            let tag = b"BG3JIT\0".as_ptr() as *const core::ffi::c_char;
            if let Ok(cmsg) = std::ffi::CString::new(msg.as_str()) {
                __android_log_write(4, tag, cmsg.as_ptr());
            }
        }

        let dc = if path.as_os_str().is_empty() {
            None
        } else {
            Some(Self {
                path,
                writer: Mutex::new(writer),
            })
        };
        (dc, loaded)
    }

    pub fn append(&self, va: u64, flags: u32, unpatched: &CompiledCode) {
        let Ok(mut guard) = self.writer.lock() else {
            return;
        };
        let Some(ref mut f) = *guard else {
            return;
        };
        if write_record(f, va, flags, unpatched).is_err() {
            *guard = None;
        }
    }

    pub fn path(&self) -> &PathBuf {
        &self.path
    }
}
