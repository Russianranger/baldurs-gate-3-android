//! PE64 `.pdata` unwind-range parser & `iced-x86` CFG function decoder.
//! Operates directly on the user's mapped PE image in RAM (zero game bytes in repo).

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, OpKind};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

fn read_uleb128(slice: &[u8], pos: &mut usize) -> Option<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let b = *slice.get(*pos)?;
        *pos += 1;
        val |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            return Some(val);
        }
        shift += 7;
        if shift >= 64 {
            return None;
        }
    }
}

fn read_sleb128(slice: &[u8], pos: &mut usize) -> Option<i64> {
    let mut val = 0i64;
    let mut shift = 0u32;
    loop {
        let b = *slice.get(*pos)?;
        *pos += 1;
        val |= ((b & 0x7f) as i64) << shift;
        shift += 7;
        if (b & 0x80) == 0 {
            if shift < 64 && (b & 0x40) != 0 {
                val |= !0i64 << shift;
            }
            return Some(val);
        }
        if shift >= 64 {
            return None;
        }
    }
}

/// Decode one DWARF `.eh_frame` / `.eh_frame_hdr` encoded pointer value.
fn read_eh_ptr(slice: &[u8], pos: &mut usize, enc: u8, base: u64, datarel_va: u64) -> Option<u64> {
    if enc == 0xff {
        return None;
    }
    let field_va = base.wrapping_add(*pos as u64);
    let raw: i64 = match enc & 0x0f {
        0x00 => {
            // absptr (64-bit on x86-64)
            let b: [u8; 8] = slice.get(*pos..*pos + 8)?.try_into().ok()?;
            *pos += 8;
            u64::from_le_bytes(b) as i64
        }
        0x01 => read_uleb128(slice, pos)? as i64,
        0x02 => {
            let b: [u8; 2] = slice.get(*pos..*pos + 2)?.try_into().ok()?;
            *pos += 2;
            u16::from_le_bytes(b) as i64
        }
        0x03 => {
            let b: [u8; 4] = slice.get(*pos..*pos + 4)?.try_into().ok()?;
            *pos += 4;
            u32::from_le_bytes(b) as i64
        }
        0x04 => {
            let b: [u8; 8] = slice.get(*pos..*pos + 8)?.try_into().ok()?;
            *pos += 8;
            u64::from_le_bytes(b) as i64
        }
        0x09 => read_sleb128(slice, pos)?,
        0x0a => {
            let b: [u8; 2] = slice.get(*pos..*pos + 2)?.try_into().ok()?;
            *pos += 2;
            i16::from_le_bytes(b) as i64
        }
        0x0b => {
            let b: [u8; 4] = slice.get(*pos..*pos + 4)?.try_into().ok()?;
            *pos += 4;
            i32::from_le_bytes(b) as i64
        }
        0x0c => {
            let b: [u8; 8] = slice.get(*pos..*pos + 8)?.try_into().ok()?;
            *pos += 8;
            i64::from_le_bytes(b)
        }
        _ => return None,
    };
    let mut val = match enc & 0x70 {
        0x00 => raw as u64,
        0x10 => field_va.wrapping_add(raw as u64),   // DW_EH_PE_pcrel
        0x30 => datarel_va.wrapping_add(raw as u64), // DW_EH_PE_datarel
        _ => raw as u64,
    };
    if (enc & 0x80) != 0 && val >= base {
        let off = (val - base) as usize;
        if let Some(b) = slice.get(off..off + 8) {
            val = u64::from_le_bytes(b.try_into().unwrap());
        }
    }
    Some(val)
}

fn read_eh_range(slice: &[u8], pos: &mut usize, enc: u8) -> Option<u64> {
    match enc & 0x0f {
        0x00 | 0x04 | 0x0c => {
            let b: [u8; 8] = slice.get(*pos..*pos + 8)?.try_into().ok()?;
            *pos += 8;
            Some(u64::from_le_bytes(b))
        }
        0x03 | 0x0b => {
            let b: [u8; 4] = slice.get(*pos..*pos + 4)?.try_into().ok()?;
            *pos += 4;
            Some(u32::from_le_bytes(b) as u64)
        }
        0x02 | 0x0a => {
            let b: [u8; 2] = slice.get(*pos..*pos + 2)?.try_into().ok()?;
            *pos += 2;
            Some(u16::from_le_bytes(b) as u64)
        }
        0x01 => read_uleb128(slice, pos),
        0x09 => read_sleb128(slice, pos).map(|v| v as u64),
        _ => None,
    }
}

fn parse_cie_fde_encoding(slice: &[u8], cie_off: usize, base: u64, datarel_va: u64) -> u8 {
    let mut pos = cie_off;
    let Some(b4) = slice.get(pos..pos + 4) else { return 0x1b; };
    let len32 = u32::from_le_bytes(b4.try_into().unwrap());
    pos += 4;
    if len32 == 0xffffffff {
        pos += 8;
    }
    // Skip CIE_id (4 bytes == 0) + version (1 byte)
    let Some(&ver) = slice.get(pos + 4) else { return 0x1b; };
    pos += 5;
    let aug_start = pos;
    while pos < slice.len() && slice[pos] != 0 {
        pos += 1;
    }
    let aug = &slice[aug_start..pos];
    if pos < slice.len() {
        pos += 1;
    }
    // code_alignment_factor, data_alignment_factor, return_address_register
    if read_uleb128(slice, &mut pos).is_none() { return 0x1b; }
    if read_sleb128(slice, &mut pos).is_none() { return 0x1b; }
    if ver == 1 {
        pos += 1;
    } else if read_uleb128(slice, &mut pos).is_none() {
        return 0x1b;
    }
    if aug.first() == Some(&b'z') {
        let _ = read_uleb128(slice, &mut pos); // aug_data_len
        for &ch in &aug[1..] {
            match ch {
                b'L' => {
                    pos += 1;
                }
                b'P' => {
                    let Some(&penc) = slice.get(pos) else { break; };
                    pos += 1;
                    let _ = read_eh_ptr(slice, &mut pos, penc, base, datarel_va);
                }
                b'R' => {
                    if let Some(&renc) = slice.get(pos) {
                        return renc;
                    }
                }
                b'S' => {}
                _ => break,
            }
        }
    }
    0x00
}

#[derive(Clone, Debug)]
pub struct MappedPe {
    pub base: u64,
    pub bytes: *const u8,
    pub size: usize,
    /// Sorted non-overlapping `(lo, hi)` `.pdata` RUNTIME_FUNCTION ranges (absolute VAs).
    pub pdata: Vec<(u64, u64)>,
    /// Function start VAs whose `.pdata` unwind info carries UNW_FLAG_EHANDLER or UNW_FLAG_UHANDLER.
    pub eh_funcs: HashSet<u64>,
    pub code_lo: u64,
    pub code_hi: u64,
}
unsafe impl Send for MappedPe {}
unsafe impl Sync for MappedPe {}

impl MappedPe {
    /// Parse PE64 headers directly from the mapped image in memory.
    pub unsafe fn from_memory(base: u64, bytes: *const u8, size: usize) -> Self {
        let mut pdata = Vec::new();
        let mut eh_funcs = HashSet::new();
        let mut code_lo = base.saturating_add(0x1000);
        let mut code_hi = base.saturating_add(size as u64);

        let slice = core::slice::from_raw_parts(bytes, size);
        if size >= 64 && &slice[0..4] == b"\x7fELF" && slice[4] == 2 && slice[5] == 1 {
            // ELF64 little-endian: parse PT_LOAD (PF_X) and PT_GNU_EH_FRAME (.eh_frame_hdr).
            let e_phoff = u64::from_le_bytes(slice[32..40].try_into().unwrap()) as usize;
            let e_phentsize = u16::from_le_bytes(slice[54..56].try_into().unwrap()) as usize;
            let e_phnum = u16::from_le_bytes(slice[56..58].try_into().unwrap()) as usize;
            let mut min_x = u64::MAX;
            let mut max_x = 0u64;
            let mut eh_hdr_off: Option<usize> = None;

            for i in 0..e_phnum {
                let po = e_phoff.saturating_add(i.saturating_mul(e_phentsize));
                if po + 56 > size {
                    break;
                }
                let p_type = u32::from_le_bytes(slice[po..po + 4].try_into().unwrap());
                let p_flags = u32::from_le_bytes(slice[po + 4..po + 8].try_into().unwrap());
                let p_vaddr = u64::from_le_bytes(slice[po + 16..po + 24].try_into().unwrap());
                let p_memsz = u64::from_le_bytes(slice[po + 40..po + 48].try_into().unwrap());
                if p_type == 1 && (p_flags & 1) != 0 && p_memsz > 0 {
                    min_x = min_x.min(base.wrapping_add(p_vaddr));
                    max_x = max_x.max(base.wrapping_add(p_vaddr).wrapping_add(p_memsz));
                } else if p_type == 0x6474_e550 && (p_vaddr as usize) < size {
                    eh_hdr_off = Some(p_vaddr as usize);
                }
            }
            if min_x < max_x {
                code_lo = min_x;
                code_hi = max_x;
            }
            if let Some(hdr_off) = eh_hdr_off {
                if hdr_off + 12 <= size && slice[hdr_off] == 1 {
                    let eh_ptr_enc = slice[hdr_off + 1];
                    let cnt_enc = slice[hdr_off + 2];
                    let tbl_enc = slice[hdr_off + 3];
                    let datarel_va = base.wrapping_add(hdr_off as u64);
                    let mut pos = hdr_off + 4;
                    let _eh_frame_va = read_eh_ptr(slice, &mut pos, eh_ptr_enc, base, datarel_va);
                    let fde_count = read_eh_ptr(slice, &mut pos, cnt_enc, base, datarel_va).unwrap_or(0) as usize;
                    if fde_count > 0 && fde_count <= 2_000_000 {
                        pdata.reserve(fde_count);
                        let mut cie_cache: HashMap<usize, u8> = HashMap::new();
                        for _ in 0..fde_count {
                            let Some(init_loc) = read_eh_ptr(slice, &mut pos, tbl_enc, base, datarel_va) else { break; };
                            let Some(fde_va) = read_eh_ptr(slice, &mut pos, tbl_enc, base, datarel_va) else { break; };
                            let mut range = 0u64;
                            if fde_va >= base {
                                let fde_off = (fde_va - base) as usize;
                                if fde_off + 16 <= size {
                                    let len32 = u32::from_le_bytes(slice[fde_off..fde_off + 4].try_into().unwrap());
                                    if len32 != 0 && len32 != 0xffffffff {
                                        let cie_rel = u32::from_le_bytes(slice[fde_off + 4..fde_off + 8].try_into().unwrap()) as usize;
                                        if cie_rel != 0 && fde_off + 4 >= cie_rel {
                                            let cie_off = fde_off + 4 - cie_rel;
                                            let fde_enc = *cie_cache.entry(cie_off).or_insert_with(|| {
                                                parse_cie_fde_encoding(slice, cie_off, base, datarel_va)
                                            });
                                            let mut fpos = fde_off + 8;
                                            if let Some(pc_beg) = read_eh_ptr(slice, &mut fpos, fde_enc, base, datarel_va) {
                                                if let Some(pc_rng) = read_eh_range(slice, &mut fpos, fde_enc) {
                                                    if pc_rng > 0 {
                                                        pdata.push((pc_beg, pc_beg.wrapping_add(pc_rng)));
                                                        range = pc_rng;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if range == 0 && init_loc >= code_lo && init_loc < code_hi {
                                // Fallback entry if FDE length couldn't be read
                                pdata.push((init_loc, init_loc.wrapping_add(4096).min(code_hi)));
                            }
                        }
                        pdata.sort_unstable_by_key(|&(lo, _)| lo);
                    }
                }
            }
        } else if size >= 0x40 && &slice[0..2] == b"MZ" {
            let e_lfanew = u32::from_le_bytes(slice[0x3c..0x40].try_into().unwrap()) as usize;
            if e_lfanew + 24 + 240 <= size && &slice[e_lfanew..e_lfanew + 4] == b"PE\0\0" {
                let num_sec = u16::from_le_bytes(slice[e_lfanew + 6..e_lfanew + 8].try_into().unwrap()) as usize;
                let opt_size = u16::from_le_bytes(slice[e_lfanew + 20..e_lfanew + 22].try_into().unwrap()) as usize;
                let opt = e_lfanew + 24;
                let magic = u16::from_le_bytes(slice[opt..opt + 2].try_into().unwrap());
                if magic == 0x20b && opt + 112 + 32 <= size {
                    // DataDirectory[3] = Exception Directory (.pdata)
                    let dd_off = opt + 112 + 3 * 8;
                    let exc_rva = u32::from_le_bytes(slice[dd_off..dd_off + 4].try_into().unwrap()) as usize;
                    let exc_sz = u32::from_le_bytes(slice[dd_off + 4..dd_off + 8].try_into().unwrap()) as usize;
                    if exc_rva > 0 && exc_rva + exc_sz <= size {
                        let count = exc_sz / 12;
                        pdata.reserve(count);
                        for i in 0..count {
                            let off = exc_rva + i * 12;
                            let beg = u32::from_le_bytes(slice[off..off + 4].try_into().unwrap()) as u64;
                            let end = u32::from_le_bytes(slice[off + 4..off + 8].try_into().unwrap()) as u64;
                            let unw = u32::from_le_bytes(slice[off + 8..off + 12].try_into().unwrap()) as usize;
                            if beg < end && (end as usize) <= size {
                                pdata.push((base + beg, base + end));
                                if unw > 0 && unw < size {
                                    let flags = (slice[unw] >> 3) & 0x1f;
                                    if (flags & 0x03) != 0 {
                                        eh_funcs.insert(base + beg);
                                    }
                                }
                            }
                        }
                        pdata.sort_unstable_by_key(|&(lo, _)| lo);
                    }
                    // Find executable section bounds
                    let sec_off = opt + opt_size;
                    let mut min_x = u64::MAX;
                    let mut max_x = 0u64;
                    for s in 0..num_sec {
                        let o = sec_off + s * 40;
                        if o + 40 > size {
                            break;
                        }
                        let vsize = u32::from_le_bytes(slice[o + 8..o + 12].try_into().unwrap()) as u64;
                        let rva = u32::from_le_bytes(slice[o + 12..o + 16].try_into().unwrap()) as u64;
                        let chars = u32::from_le_bytes(slice[o + 36..o + 40].try_into().unwrap());
                        if (chars & 0x2000_0000) != 0 {
                            min_x = min_x.min(base + rva);
                            max_x = max_x.max(base + rva + vsize);
                        }
                    }
                    if min_x < max_x {
                        code_lo = min_x;
                        code_hi = max_x;
                    }
                }
            }
        }

        Self {
            base,
            bytes,
            size,
            pdata,
            eh_funcs,
            code_lo,
            code_hi,
        }
    }

    #[inline]
    pub fn contains_code(&self, va: u64) -> bool {
        va >= self.code_lo && va < self.code_hi
    }

    #[inline]
    pub fn is_eh_entry(&self, va: u64) -> bool {
        self.eh_funcs.contains(&va)
    }

    /// Return the `.pdata` `[lo, hi)` span containing `va`, if any.
    pub fn pdata_range_for(&self, va: u64) -> Option<(u64, u64)> {
        let idx = self.pdata.partition_point(|&(lo, _)| lo <= va);
        if idx == 0 {
            return None;
        }
        let (lo, hi) = self.pdata[idx - 1];
        if va >= lo && va < hi {
            Some((lo, hi))
        } else {
            None
        }
    }

    #[inline]
    pub fn slice_from(&self, va: u64, max_len: usize) -> Option<&[u8]> {
        if va < self.base {
            return None;
        }
        let off = (va - self.base) as usize;
        if off >= self.size {
            return None;
        }
        let avail = (self.size - off).min(max_len);
        Some(unsafe { core::slice::from_raw_parts(self.bytes.add(off), avail) })
    }
}

#[derive(Debug)]
pub struct DecodedFunction {
    pub entry: u64,
    pub bound_lo: u64,
    pub bound_hi: u64,
    pub instructions: BTreeMap<u64, Instruction>,
    /// Basic-block entry PCs (entry + all internal branch targets + post-branch fallthroughs).
    pub block_starts: BTreeSet<u64>,
}

/// Decode a bounded CFG starting at `entry` using `iced-x86`.
pub fn decode_function(pe: &MappedPe, entry: u64, stop_pc: u64) -> Result<DecodedFunction, String> {
    if !pe.contains_code(entry) {
        return Err(format!("entry 0x{entry:x} outside code range 0x{:x}..0x{:x}", pe.code_lo, pe.code_hi));
    }

    // Use `.pdata` range if available; otherwise a bounded 64 KiB leaf window.
    let (bound_lo, bound_hi) = if let Some((lo, hi)) = pe.pdata_range_for(entry) {
        (lo, hi.min(pe.code_hi))
    } else {
        (entry, entry.saturating_add(65536).min(pe.code_hi))
    };

    const MAX_INSNS: usize = 32768;
    let mut instructions: BTreeMap<u64, Instruction> = BTreeMap::new();
    let mut block_starts: BTreeSet<u64> = BTreeSet::new();
    let mut queue: VecDeque<u64> = VecDeque::new();

    block_starts.insert(entry);
    queue.push_back(entry);

    while let Some(mut pc) = queue.pop_front() {
        while !instructions.contains_key(&pc) {
            if pc < bound_lo || pc >= bound_hi {
                break;
            }
            if instructions.len() >= MAX_INSNS {
                return Err(format!("instruction budget exceeded at 0x{entry:x}"));
            }
            let Some(bytes) = pe.slice_from(pc, 15) else {
                break;
            };
            let mut dec = Decoder::with_ip(64, bytes, pc, DecoderOptions::NONE);
            let ins = dec.decode();
            if ins.is_invalid() || ins.len() == 0 {
                break;
            }
            let next_pc = ins.next_ip();
            instructions.insert(pc, ins);

            // Cold-prefix checkpoint terminates this block explicitly.
            if stop_pc != 0 && pc == stop_pc {
                break;
            }

            match ins.flow_control() {
                FlowControl::Next => {
                    pc = next_pc;
                }
                FlowControl::UnconditionalBranch => {
                    if ins.op_count() == 1
                        && matches!(ins.op0_kind(), OpKind::NearBranch64 | OpKind::NearBranch32 | OpKind::NearBranch16)
                    {
                        let target = ins.near_branch_target();
                        if target >= bound_lo && target < bound_hi {
                            block_starts.insert(target);
                            if !instructions.contains_key(&target) {
                                queue.push_back(target);
                            }
                        }
                    }
                    break;
                }
                FlowControl::ConditionalBranch => {
                    let target = ins.near_branch_target();
                    if target >= bound_lo && target < bound_hi {
                        block_starts.insert(target);
                        if !instructions.contains_key(&target) {
                            queue.push_back(target);
                        }
                    }
                    if next_pc >= bound_lo && next_pc < bound_hi {
                        block_starts.insert(next_pc);
                        if !instructions.contains_key(&next_pc) {
                            queue.push_back(next_pc);
                        }
                    }
                    break;
                }
                FlowControl::Call | FlowControl::IndirectCall => {
                    // Calls return to next_pc (unless the callee doesn't return; safe to decode fallthrough).
                    if next_pc >= bound_lo && next_pc < bound_hi {
                        block_starts.insert(next_pc);
                        pc = next_pc;
                    } else {
                        break;
                    }
                }
                FlowControl::Interrupt => {
                    // Treat single mid-function `int3` (e.g. Unity DebugBreak) as fallthrough,
                    // while stopping at multi-byte `0xCC` inter-function padding.
                    if ins.mnemonic() == iced_x86::Mnemonic::Int3
                        && next_pc >= bound_lo
                        && next_pc < bound_hi
                        && pe.slice_from(next_pc, 1).map(|b| b[0] != 0xCC).unwrap_or(false)
                    {
                        pc = next_pc;
                    } else {
                        break;
                    }
                }
                FlowControl::Return | FlowControl::IndirectBranch | FlowControl::Exception => {
                    break;
                }
                FlowControl::XbeginXabortXend => {
                    pc = next_pc;
                }
            }
        }
    }

    if !instructions.contains_key(&entry) {
        return Err(format!("failed to decode entry instruction at 0x{entry:x}"));
    }

    Ok(DecodedFunction {
        entry,
        bound_lo,
        bound_hi,
        instructions,
        block_starts,
    })
}
