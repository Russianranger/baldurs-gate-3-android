//! Host AOT cross-compiler for Baldur's Gate 3 (Linux/Steam Deck ELF64 -> ARM64 AOT bundle).
//!
//! Reads the user's own PC ELF64 binaries (`bin/bg3`, `bin/libOsiris.so`, `bin/libBink2x64.so` —
//! read-only), maps `PT_LOAD` segments at their exact runtime fixed bases (`0x140000000`,
//! `0x150000000`, `0x158000000`), harvests all DWARF `.eh_frame` FDE functions + entry points +
//! `DT_INIT`/`DT_INIT_ARRAY` + exported `STT_FUNC` symbols + direct `CALL` leaf targets, compiles
//! them ahead-of-time in parallel via BG3's register-pinned ARM64 Dynarec (`v15`) with Cranelift
//! ARM64 fallback, and emits a `BG3JIT01` v15 `REC2` bundle linked into `libbg3port.so`
//! (`.rodata.aot_bundle`). At Android startup, `cache.rs` loads the bundle into a single VA-sorted
//! contiguous RX slab with full Pass-2 direct `BL`/`B` + ELF PLT chaining, while any unharvested
//! or dynamic target seamlessly falls back to on-device Lazy JIT.

use bg3jit::arm64_dynarec;
use bg3jit::cache::{write_header, write_record, FLAG_DYNAREC, FLAG_EH};
use bg3jit::decoder::{decode_function, MappedPe};
use bg3jit::lower::{
    aarch64_android_isa, compile_function, compile_function_for_isa, function_needs_arm_tso,
    CompiledCode,
};
use iced_x86::{FlowControl, OpKind};
use std::collections::BTreeSet;
use std::env;
use std::fs::{self, File};
use std::io::BufWriter;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const BG3_BASE: u64 = 0x1_4000_0000;
const OSIRIS_BASE: u64 = 0x1_5000_0000;
const BINK_BASE: u64 = 0x1_5800_0000;

fn rd16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn rd64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

struct VirtualElf64 {
    name: String,
    image: Vec<u8>,
    base: u64,
    seeds: BTreeSet<u64>,
}

/// Map an ELF64 x86-64 binary's `PT_LOAD` segments identically to `runtime/src/elf_loader.c`.
fn map_elf64(name: &str, raw: &[u8], pref_base: u64) -> Result<VirtualElf64, String> {
    if raw.len() < 64 || &raw[0..4] != b"\x7fELF" || raw[4] != 2 || raw[5] != 1 {
        return Err(format!("{name}: not a valid 64-bit little-endian ELF"));
    }
    let e_machine = rd16(raw, 18);
    if e_machine != 62 {
        return Err(format!("{name}: expected EM_X86_64 (62), got {e_machine}"));
    }
    let e_entry = rd64(raw, 24);
    let e_phoff = rd64(raw, 32) as usize;
    let e_phentsize = rd16(raw, 54) as usize;
    let e_phnum = rd16(raw, 56) as usize;
    if e_phentsize < 56 || e_phoff.saturating_add(e_phnum.saturating_mul(e_phentsize)) > raw.len() {
        return Err(format!("{name}: truncated program headers"));
    }

    let mut min_va = u64::MAX;
    let mut max_va = 0u64;
    for i in 0..e_phnum {
        let po = e_phoff + i * e_phentsize;
        let p_type = rd32(raw, po);
        let p_vaddr = rd64(raw, po + 16);
        let p_memsz = rd64(raw, po + 40);
        if p_type == 1 && p_memsz > 0 {
            let lo = p_vaddr & !0xFFFu64;
            let hi = (p_vaddr.saturating_add(p_memsz).saturating_add(0xFFF)) & !0xFFFu64;
            min_va = min_va.min(lo);
            max_va = max_va.max(hi);
        }
    }
    if min_va >= max_va {
        return Err(format!("{name}: no PT_LOAD segments"));
    }
    let span = (max_va - min_va) as usize;
    if span > 1024 * 1024 * 1024 {
        return Err(format!("{name}: PT_LOAD span too large ({span} bytes)"));
    }
    let base = pref_base.wrapping_sub(min_va);
    let mut image = vec![0u8; span];

    let mut dyn_vaddr = 0u64;
    let mut dyn_memsz = 0u64;
    for i in 0..e_phnum {
        let po = e_phoff + i * e_phentsize;
        let p_type = rd32(raw, po);
        let p_offset = rd64(raw, po + 8) as usize;
        let p_vaddr = rd64(raw, po + 16);
        let p_filesz = rd64(raw, po + 32) as usize;
        let p_memsz = rd64(raw, po + 40);
        if p_type == 1 && p_filesz > 0 {
            let dst_off = p_vaddr.wrapping_sub(min_va) as usize;
            if dst_off < span && p_offset < raw.len() {
                let n = p_filesz.min(raw.len() - p_offset).min(span - dst_off);
                image[dst_off..dst_off + n].copy_from_slice(&raw[p_offset..p_offset + n]);
            }
        } else if p_type == 2 {
            dyn_vaddr = p_vaddr;
            dyn_memsz = p_memsz;
        }
    }

    let mut seeds = BTreeSet::new();
    if e_entry != 0 {
        seeds.insert(base.wrapping_add(e_entry));
    }

    // Parse PT_DYNAMIC for DT_INIT, DT_INIT_ARRAY, DT_SYMTAB, DT_HASH/DT_GNU_HASH exports.
    if dyn_vaddr != 0 && dyn_memsz >= 16 {
        let mut dt_init = 0u64;
        let mut dt_init_arr = 0u64;
        let mut dt_init_arr_sz = 0u64;
        let mut dt_symtab = 0u64;
        let mut dt_strtab = 0u64;
        let mut dt_hash = 0u64;
        let mut pos = dyn_vaddr.wrapping_sub(min_va) as usize;
        let end = pos.saturating_add(dyn_memsz as usize).min(span);
        while pos + 16 <= end {
            let tag = rd64(&image, pos) as i64;
            let val = rd64(&image, pos + 8);
            pos += 16;
            match tag {
                0 => break,
                12 => dt_init = val,
                25 => dt_init_arr = val,
                27 => dt_init_arr_sz = val,
                6 => dt_symtab = val,
                5 => dt_strtab = val,
                4 => dt_hash = val,
                _ => {}
            }
        }
        if dt_init != 0 {
            seeds.insert(base.wrapping_add(dt_init));
        }
        if dt_init_arr != 0 && dt_init_arr_sz >= 8 {
            let off = dt_init_arr.wrapping_sub(min_va) as usize;
            let cnt = (dt_init_arr_sz / 8) as usize;
            for i in 0..cnt {
                let o = off + i * 8;
                if o + 8 > span {
                    break;
                }
                let f = rd64(&image, o);
                if f != 0 && f != u64::MAX {
                    seeds.insert(if f >= base { f } else { base.wrapping_add(f) });
                }
            }
        }
        // Scan dynamic symbols for defined STT_FUNC entries.
        if dt_symtab != 0 {
            let sym_off = dt_symtab.wrapping_sub(min_va) as usize;
            let mut nsyms = 0usize;
            if dt_hash != 0 {
                let ho = dt_hash.wrapping_sub(min_va) as usize;
                if ho + 8 <= span {
                    nsyms = rd32(&image, ho + 4) as usize;
                }
            } else if dt_strtab > dt_symtab {
                nsyms = ((dt_strtab - dt_symtab) / 24) as usize;
            }
            nsyms = nsyms.min(200_000);
            for i in 1..nsyms {
                let o = sym_off + i * 24;
                if o + 24 > span {
                    break;
                }
                let st_info = image[o + 4];
                let st_shndx = rd16(&image, o + 6);
                let st_value = rd64(&image, o + 8);
                if st_shndx != 0 && (st_info & 0x0f) == 2 && st_value != 0 {
                    seeds.insert(base.wrapping_add(st_value));
                }
            }
        }
    }

    Ok(VirtualElf64 {
        name: name.to_string(),
        image,
        base,
        seeds,
    })
}

struct AotStats {
    total_candidates: usize,
    compiled_dynarec: usize,
    compiled_cranelift: usize,
    decode_skipped: usize,
    compile_skipped: usize,
    panics_caught: usize,
    code_bytes: u64,
}

fn compile_modules_aot(
    modules: &[VirtualElf64],
    out_path: &Path,
    use_aarch64: bool,
    use_dynarec: bool,
    jobs: usize,
) -> Result<AotStats, String> {
    if modules.is_empty() {
        return Err("no ELF64 modules provided".into());
    }
    let main_span = modules[0].image.len() as u64;
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create output dir: {e}"))?;
    }
    let out_file =
        File::create(out_path).map_err(|e| format!("create {}: {e}", out_path.display()))?;
    let writer = Mutex::new(BufWriter::with_capacity(4 * 1024 * 1024, out_file));
    write_header(&mut *writer.lock().unwrap(), main_span)
        .map_err(|e| format!("write header: {e}"))?;

    let nthreads = jobs.max(1);
    let isa = if use_aarch64 {
        Some(aarch64_android_isa())
    } else {
        None
    };

    let mut total_candidates = 0usize;
    let compiled_dynarec = AtomicUsize::new(0);
    let compiled_cranelift = AtomicUsize::new(0);
    let decode_skipped = AtomicUsize::new(0);
    let compile_skipped = AtomicUsize::new(0);
    let panics_caught = AtomicUsize::new(0);
    let code_bytes = AtomicUsize::new(0);

    for m in modules {
        let pe = unsafe { MappedPe::from_memory(m.base, m.image.as_ptr(), m.image.len()) };

        let mut entries: BTreeSet<u64> = m
            .seeds
            .iter()
            .copied()
            .filter(|&va| pe.contains_code(va))
            .collect();
        for &(lo, _hi) in &pe.pdata {
            if pe.contains_code(lo) {
                entries.insert(lo);
            }
        }

        // Discover direct CALL leaf targets not listed in .eh_frame.
        let initial: Vec<u64> = entries.iter().copied().collect();
        let extra_leaves: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());
        let discover_idx = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..nthreads {
                s.spawn(|| {
                    let mut local = BTreeSet::new();
                    loop {
                        let i = discover_idx.fetch_add(1, Ordering::Relaxed);
                        if i >= initial.len() {
                            break;
                        }
                        let va = initial[i];
                        if let Ok(decoded) = decode_function(&pe, va, 0) {
                            for ins in decoded.instructions.values() {
                                if ins.flow_control() == FlowControl::Call
                                    && ins.op_count() == 1
                                    && matches!(
                                        ins.op0_kind(),
                                        OpKind::NearBranch64 | OpKind::NearBranch32
                                    )
                                {
                                    let t = ins.near_branch_target();
                                    if pe.contains_code(t) && pe.pdata_range_for(t).is_none() {
                                        local.insert(t);
                                    }
                                }
                            }
                        }
                    }
                    if !local.is_empty() {
                        extra_leaves.lock().unwrap().extend(local);
                    }
                });
            }
        });
        for leaf in extra_leaves.into_inner().unwrap() {
            entries.insert(leaf);
        }

        let targets: Vec<u64> = entries.into_iter().collect();
        total_candidates += targets.len();
        eprintln!(
            "[bg3-aot] module={} base=0x{:x} span=0x{:x} code=0x{:x}..0x{:x} fdes={} targets={} target={} dynarec={} jobs={}",
            m.name,
            pe.base,
            pe.size,
            pe.code_lo,
            pe.code_hi,
            pe.pdata.len(),
            targets.len(),
            if use_aarch64 { "aarch64-linux-android" } else { "host" },
            use_aarch64 && use_dynarec,
            nthreads
        );

        let next_idx = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..nthreads {
                s.spawn(|| {
                    let mut batch: Vec<(u64, u32, CompiledCode)> = Vec::with_capacity(64);
                    loop {
                        let i = next_idx.fetch_add(1, Ordering::Relaxed);
                        if i >= targets.len() {
                            break;
                        }
                        let va = targets[i];
                        let has_eh = pe.is_eh_entry(va);
                        let res = catch_unwind(AssertUnwindSafe(|| {
                            let decoded = match decode_function(&pe, va, 0) {
                                Ok(d) => d,
                                Err(_) => return Ok(None),
                            };
                            if use_aarch64 && use_dynarec && !has_eh {
                                let needs_tso = function_needs_arm_tso(&decoded);
                                if let Ok(Some(cc)) =
                                    arm64_dynarec::try_compile_dynarec(Some(&pe), &decoded, needs_tso)
                                {
                                    return Ok(Some((cc, true)));
                                }
                            }
                            let cc = match isa {
                                Some(target_isa) => {
                                    compile_function_for_isa(&decoded, 0, true, target_isa)
                                }
                                None => compile_function(&decoded, 0, true),
                            };
                            match cc {
                                Ok(c) => Ok(Some((c, false))),
                                Err(_) => Err(()),
                            }
                        }));
                        match res {
                            Ok(Ok(Some((cc, is_dyn)))) => {
                                let len = cc.bytes.len();
                                let mut flags = 0u32;
                                if has_eh {
                                    flags |= FLAG_EH;
                                }
                                if is_dyn {
                                    flags |= FLAG_DYNAREC;
                                    compiled_dynarec.fetch_add(1, Ordering::Relaxed);
                                } else {
                                    compiled_cranelift.fetch_add(1, Ordering::Relaxed);
                                }
                                batch.push((va, flags, cc));
                                code_bytes.fetch_add(len, Ordering::Relaxed);
                                let done = compiled_dynarec.load(Ordering::Relaxed)
                                    + compiled_cranelift.load(Ordering::Relaxed);
                                if done % 20_000 == 0 {
                                    eprintln!("[bg3-aot] progress: {done} functions compiled...");
                                }
                            }
                            Ok(Ok(None)) => {
                                decode_skipped.fetch_add(1, Ordering::Relaxed);
                            }
                            Ok(Err(())) => {
                                compile_skipped.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(_) => {
                                panics_caught.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        if batch.len() >= 64 {
                            let mut w = writer.lock().unwrap();
                            for (bva, bflags, bcc) in batch.drain(..) {
                                let _ = write_record(&mut *w, bva, bflags, &bcc);
                            }
                        }
                    }
                    if !batch.is_empty() {
                        let mut w = writer.lock().unwrap();
                        for (bva, bflags, bcc) in batch.drain(..) {
                            let _ = write_record(&mut *w, bva, bflags, &bcc);
                        }
                    }
                });
            }
        });
    }

    {
        use std::io::Write;
        let mut w = writer.lock().unwrap();
        w.flush().map_err(|e| format!("flush output: {e}"))?;
    }

    Ok(AotStats {
        total_candidates,
        compiled_dynarec: compiled_dynarec.load(Ordering::Relaxed),
        compiled_cranelift: compiled_cranelift.load(Ordering::Relaxed),
        decode_skipped: decode_skipped.load(Ordering::Relaxed),
        compile_skipped: compile_skipped.load(Ordering::Relaxed),
        panics_caught: panics_caught.load(Ordering::Relaxed),
        code_bytes: code_bytes.load(Ordering::Relaxed) as u64,
    })
}

fn usage() -> ! {
    eprintln!(
        "usage: bg3-aot <game-dir | bin-dir | bg3> <output.bin> [--target aarch64|host] [--jobs N] [--no-dynarec]"
    );
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 2 {
        usage();
    }
    let input = PathBuf::from(&args[0]);
    let output = PathBuf::from(&args[1]);
    let mut use_aarch64 = true;
    let mut use_dynarec = true;
    let mut jobs = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--target" => {
                i += 1;
                let t = args.get(i).unwrap_or_else(|| usage());
                use_aarch64 = match t.as_str() {
                    "aarch64" | "arm64" => true,
                    "host" => false,
                    _ => usage(),
                };
            }
            "--jobs" => {
                i += 1;
                jobs = args
                    .get(i)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or_else(|| usage());
            }
            "--no-dynarec" => {
                use_dynarec = false;
            }
            _ => usage(),
        }
        i += 1;
    }

    let (bg3_path, bin_dir) = if input.is_file() {
        let dir = input.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
        (input.clone(), dir)
    } else if input.is_dir() {
        let direct = input.join("bg3");
        let sub_bin = input.join("bin").join("bg3");
        if direct.is_file() {
            (direct, input.clone())
        } else if sub_bin.is_file() {
            (sub_bin, input.join("bin"))
        } else {
            eprintln!("[bg3-aot] bin/bg3 not found in {}", input.display());
            std::process::exit(1);
        }
    } else {
        eprintln!("[bg3-aot] path does not exist: {}", input.display());
        std::process::exit(1);
    };

    let t0 = Instant::now();
    let bg3_raw = fs::read(&bg3_path).unwrap_or_else(|e| {
        eprintln!("[bg3-aot] failed to read {}: {e}", bg3_path.display());
        std::process::exit(1);
    });
    let mut modules = Vec::new();
    match map_elf64("bg3", &bg3_raw, BG3_BASE) {
        Ok(m) => modules.push(m),
        Err(e) => {
            eprintln!("[bg3-aot] error: {e}");
            std::process::exit(1);
        }
    }
    for &(dll, fixed_base) in &[("libOsiris.so", OSIRIS_BASE), ("libBink2x64.so", BINK_BASE)] {
        let p = bin_dir.join(dll);
        if p.is_file() {
            match fs::read(&p).and_then(|raw| {
                map_elf64(dll, &raw, fixed_base)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
            }) {
                Ok(m) => modules.push(m),
                Err(e) => eprintln!("[bg3-aot] warning: skipping {dll}: {e}"),
            }
        }
    }

    match compile_modules_aot(&modules, &output, use_aarch64, use_dynarec, jobs) {
        Ok(st) => {
            let total_ok = st.compiled_dynarec + st.compiled_cranelift;
            let out_len = fs::metadata(&output).map(|m| m.len()).unwrap_or(0);
            eprintln!(
                "[bg3-aot] done in {:.1}s: modules={} compiled={}/{} (dynarec={}, cranelift={}, decode_skip={}, compile_skip={}, panics={}) code={:.1} MiB bundle={:.1} MiB -> {}",
                t0.elapsed().as_secs_f64(),
                modules.len(),
                total_ok,
                st.total_candidates,
                st.compiled_dynarec,
                st.compiled_cranelift,
                st.decode_skipped,
                st.compile_skipped,
                st.panics_caught,
                st.code_bytes as f64 / (1024.0 * 1024.0),
                out_len as f64 / (1024.0 * 1024.0),
                output.display()
            );
            if total_ok == 0 {
                eprintln!("[bg3-aot] error: 0 functions compiled");
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("[bg3-aot] error: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bg3jit::arena::{CodeTable, WxArena};
    use bg3jit::cache::load_bundles;

    fn wr16(b: &mut [u8], o: usize, v: u16) {
        b[o..o + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn wr32(b: &mut [u8], o: usize, v: u32) {
        b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn wr64(b: &mut [u8], o: usize, v: u64) {
        b[o..o + 8].copy_from_slice(&v.to_le_bytes());
    }

    /// Build a minimal valid x86-64 ELF64 binary with one RX `PT_LOAD` segment containing two
    /// functions (`0x1000` calls `0x1020` via `CALL rel32`).
    fn synthetic_elf64() -> Vec<u8> {
        let mut raw = vec![0u8; 0x2000];
        // ELF64 header
        raw[0..4].copy_from_slice(b"\x7fELF");
        raw[4] = 2; // ELFCLASS64
        raw[5] = 1; // ELFDATA2LSB
        raw[6] = 1; // EV_CURRENT
        wr16(&mut raw, 16, 3); // ET_DYN (PIE)
        wr16(&mut raw, 18, 62); // EM_X86_64
        wr32(&mut raw, 20, 1); // EV_CURRENT
        wr64(&mut raw, 24, 0x1000); // e_entry
        wr64(&mut raw, 32, 64); // e_phoff
        wr16(&mut raw, 52, 64); // e_ehsize
        wr16(&mut raw, 54, 56); // e_phentsize
        wr16(&mut raw, 56, 1); // e_phnum

        // Phdr 0: PT_LOAD (0..0x2000, RX)
        let ph = 64;
        wr32(&mut raw, ph, 1); // PT_LOAD
        wr32(&mut raw, ph + 4, 5); // PF_R | PF_X
        wr64(&mut raw, ph + 8, 0); // p_offset
        wr64(&mut raw, ph + 16, 0); // p_vaddr
        wr64(&mut raw, ph + 24, 0); // p_paddr
        wr64(&mut raw, ph + 32, 0x2000); // p_filesz
        wr64(&mut raw, ph + 40, 0x2000); // p_memsz
        wr64(&mut raw, ph + 48, 0x1000); // p_align

        raw[0x1000..0x2000].fill(0xCC);
        // fn1 at 0x1000: call +0x1b (0x1020); add eax, 1; ret
        let fn1: &[u8] = &[0xE8, 0x1B, 0x00, 0x00, 0x00, 0x83, 0xC0, 0x01, 0xC3];
        raw[0x1000..0x1000 + fn1.len()].copy_from_slice(fn1);
        // fn2 at 0x1020: mov eax, 41; ret
        let fn2: &[u8] = &[0xB8, 41, 0, 0, 0, 0xC3];
        raw[0x1020..0x1020 + fn2.len()].copy_from_slice(fn2);
        raw
    }

    #[test]
    fn aot_cross_compiles_elf64_to_aarch64_dynarec_and_host_roundtrip() {
        let elf = synthetic_elf64();
        let m = map_elf64("bg3", &elf, BG3_BASE).expect("map_elf64 failed");
        let tmp_arm = env::temp_dir().join("bg3_aot_test_arm64.bin");
        let st_arm = compile_modules_aot(&[m], &tmp_arm, true, true, 2)
            .expect("aarch64 AOT Dynarec compile failed");
        assert_eq!(st_arm.compiled_dynarec + st_arm.compiled_cranelift, 2);
        assert!(st_arm.compiled_dynarec >= 1, "expected ARM64 Dynarec path to emit code");
        let arm_bytes = fs::read(&tmp_arm).unwrap();
        assert_eq!(&arm_bytes[0..8], b"BG3JIT01");
        let _ = fs::remove_file(&tmp_arm);

        let m2 = map_elf64("bg3", &elf, BG3_BASE).expect("map_elf64 failed");
        let tmp_host = env::temp_dir().join("bg3_aot_test_host.bin");
        let st_host = compile_modules_aot(&[m2], &tmp_host, false, false, 2)
            .expect("host AOT compile failed");
        assert_eq!(st_host.compiled_cranelift, 2);
        let host_bytes = fs::read(&tmp_host).unwrap();
        let arena = WxArena::new();
        let table = CodeTable::new();
        let (loaded, _, _, _) = load_bundles(
            &[&host_bytes],
            elf.len() as u64,
            &arena,
            &table,
            |_| None,
        );
        assert_eq!(loaded, 2);
        assert!(table.get_tagged(BG3_BASE + 0x1000).is_some());
        assert!(table.get_tagged(BG3_BASE + 0x1020).is_some());
        let _ = fs::remove_file(&tmp_host);
    }
}
