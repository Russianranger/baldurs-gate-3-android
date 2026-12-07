//! Clean-room AArch64 (ARMv8.1-A + LSE + NEON) machine-code assembler for the
//! BG3 Direct Dynarec backend. Zero external dependencies, zero relocations.

#![allow(dead_code)]

/// ARM64 condition codes (4-bit `cond` field).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Cond {
    Eq = 0x0, // Z == 1
    Ne = 0x1, // Z == 0
    Cs = 0x2, // C == 1 (HS: unsigned >= after SUBS, or CF == 1 after ADDS)
    Cc = 0x3, // C == 0 (LO: unsigned <  after SUBS, or CF == 0 after ADDS)
    Mi = 0x4, // N == 1 (SF == 1)
    Pl = 0x5, // N == 0 (SF == 0)
    Vs = 0x6, // V == 1 (OF == 1, or NaN after FCMP)
    Vc = 0x7, // V == 0 (OF == 0, or ordered after FCMP)
    Hi = 0x8, // C == 1 && Z == 0 (unsigned >  after SUBS)
    Ls = 0x9, // C == 0 || Z == 1 (unsigned <= after SUBS)
    Ge = 0xA, // N == V (signed >=)
    Lt = 0xB, // N != V (signed <)
    Gt = 0xC, // Z == 0 && N == V (signed >)
    Le = 0xD, // Z == 1 || N != V (signed <=)
    Al = 0xE,
}

impl Cond {
    #[inline]
    pub fn invert(self) -> Self {
        match self {
            Cond::Eq => Cond::Ne,
            Cond::Ne => Cond::Eq,
            Cond::Cs => Cond::Cc,
            Cond::Cc => Cond::Cs,
            Cond::Mi => Cond::Pl,
            Cond::Pl => Cond::Mi,
            Cond::Vs => Cond::Vc,
            Cond::Vc => Cond::Vs,
            Cond::Hi => Cond::Ls,
            Cond::Ls => Cond::Hi,
            Cond::Ge => Cond::Lt,
            Cond::Lt => Cond::Ge,
            Cond::Gt => Cond::Le,
            Cond::Le => Cond::Gt,
            Cond::Al => Cond::Al,
        }
    }
}

pub const XZR: u32 = 31;
pub const SP: u32 = 31;
pub const FP: u32 = 29;
pub const LR: u32 = 30;

#[derive(Copy, Clone, Debug)]
enum FixupKind {
    B26,          // B / BL: imm26 at bits [25:0]
    Cond19,       // B.cond / CBZ / CBNZ: imm19 at bits [23:5]
    Tbz14,        // TBZ / TBNZ: imm14 at bits [18:5]
    LdrLit19,     // LDR Xt/Qt, [pc, #imm19*4]
    Adr21,        // ADR Xd, [pc, #simm21] (byte offset, ±1 MiB)
}

#[derive(Copy, Clone, Debug)]
struct Fixup {
    word_idx: usize,
    target_label: usize,
    kind: FixupKind,
}

pub struct Arm64Asm {
    words: Vec<u32>,
    labels: Vec<Option<usize>>, // label id -> word_idx
    fixups: Vec<Fixup>,
    lit64: Vec<(u64, usize)>,   // (value, label_id)
}

impl Arm64Asm {
    pub fn new(cap_words: usize) -> Self {
        Self {
            words: Vec::with_capacity(cap_words),
            labels: Vec::new(),
            fixups: Vec::new(),
            lit64: Vec::new(),
        }
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.words.len()
    }

    #[inline]
    pub fn emit(&mut self, w: u32) {
        self.words.push(w);
    }

    #[inline]
    pub fn cur_byte_off(&self) -> u32 {
        (self.words.len() * 4) as u32
    }

    pub fn new_label(&mut self) -> usize {
        let id = self.labels.len();
        self.labels.push(None);
        id
    }

    pub fn bind(&mut self, label: usize) {
        debug_assert!(self.labels[label].is_none(), "label {label} bound twice");
        self.labels[label] = Some(self.words.len());
    }

    /// Emit PC-relative `LDR Xt, [pc, #lit]` loading an arbitrary 64-bit constant from
    /// the function-tail literal pool (1 instruction on the hot path!).
    pub fn ldr_lit64(&mut self, rt: u32, val: u64) {
        // Deduplicate identical 64-bit literals within a function.
        let label = if let Some(&(_, lbl)) = self.lit64.iter().find(|&&(v, _)| v == val) {
            lbl
        } else {
            let lbl = self.new_label();
            self.lit64.push((val, lbl));
            lbl
        };
        let idx = self.words.len();
        self.emit(0x5800_0000 | (rt & 31));
        self.fixups.push(Fixup {
            word_idx: idx,
            target_label: label,
            kind: FixupKind::LdrLit19,
        });
    }

    /// Finalize literal pool + resolve all branch/literal fixups into raw little-endian bytes.
    pub fn finish(mut self) -> Result<Vec<u8>, String> {
        if !self.lit64.is_empty() {
            // Align literal pool to 8 bytes (even word count).
            if (self.words.len() & 1) != 0 {
                self.nop();
            }
            let lits = core::mem::take(&mut self.lit64);
            for (val, lbl) in lits {
                self.bind(lbl);
                self.emit(val as u32);
                self.emit((val >> 32) as u32);
            }
        }

        for fx in &self.fixups {
            let Some(tgt) = self.labels[fx.target_label] else {
                return Err(format!("arm64_asm: unbound label {}", fx.target_label));
            };
            let delta = (tgt as isize) - (fx.word_idx as isize);
            let w = &mut self.words[fx.word_idx];
            match fx.kind {
                FixupKind::B26 => {
                    if delta < -(1 << 25) || delta >= (1 << 25) {
                        return Err(format!("arm64_asm: B26 out of range delta={delta}"));
                    }
                    *w |= (delta as u32) & 0x03ff_ffff;
                }
                FixupKind::Cond19 | FixupKind::LdrLit19 => {
                    if delta < -(1 << 18) || delta >= (1 << 18) {
                        return Err(format!("arm64_asm: imm19 out of range delta={delta}"));
                    }
                    *w |= ((delta as u32) & 0x7_ffff) << 5;
                }
                FixupKind::Tbz14 => {
                    if delta < -(1 << 13) || delta >= (1 << 13) {
                        return Err(format!("arm64_asm: Tbz14 out of range delta={delta}"));
                    }
                    *w |= ((delta as u32) & 0x3fff) << 5;
                }
                FixupKind::Adr21 => {
                    let byte_delta = delta * 4;
                    if byte_delta < -(1 << 20) || byte_delta >= (1 << 20) {
                        return Err(format!("arm64_asm: Adr21 out of range byte_delta={byte_delta}"));
                    }
                    let imm = (byte_delta as u32) & 0x1f_ffff;
                    let immlo = imm & 3;
                    let immhi = (imm >> 2) & 0x7_ffff;
                    *w |= (immlo << 29) | (immhi << 5);
                }
            }
        }

        let mut bytes = Vec::with_capacity(self.words.len() * 4);
        for w in self.words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        Ok(bytes)
    }

    // ------------------------------------------------------------------
    // Misc / Barriers / System
    // ------------------------------------------------------------------
    #[inline] pub fn nop(&mut self) { self.emit(0xD503_201F); }
    #[inline] pub fn dmb_ish(&mut self) { self.emit(0xD503_3BBF); }
    #[inline] pub fn mrs_nzcv(&mut self, rt: u32) { self.emit(0xD53B_4200 | (rt & 31)); }
    #[inline] pub fn msr_nzcv(&mut self, rt: u32) { self.emit(0xD51B_4200 | (rt & 31)); }

    // ------------------------------------------------------------------
    // Branches
    // ------------------------------------------------------------------
    pub fn b(&mut self, label: usize) {
        let idx = self.words.len();
        self.emit(0x1400_0000);
        self.fixups.push(Fixup { word_idx: idx, target_label: label, kind: FixupKind::B26 });
    }
    pub fn bl(&mut self, label: usize) {
        let idx = self.words.len();
        self.emit(0x9400_0000);
        self.fixups.push(Fixup { word_idx: idx, target_label: label, kind: FixupKind::B26 });
    }
    pub fn b_cond(&mut self, cond: Cond, label: usize) {
        let idx = self.words.len();
        self.emit(0x5400_0000 | (cond as u32));
        self.fixups.push(Fixup { word_idx: idx, target_label: label, kind: FixupKind::Cond19 });
    }
    pub fn cbz(&mut self, sf: bool, rt: u32, label: usize) {
        let idx = self.words.len();
        self.emit(((sf as u32) << 31) | 0x3400_0000 | (rt & 31));
        self.fixups.push(Fixup { word_idx: idx, target_label: label, kind: FixupKind::Cond19 });
    }
    pub fn cbnz(&mut self, sf: bool, rt: u32, label: usize) {
        let idx = self.words.len();
        self.emit(((sf as u32) << 31) | 0x3500_0000 | (rt & 31));
        self.fixups.push(Fixup { word_idx: idx, target_label: label, kind: FixupKind::Cond19 });
    }
    pub fn tbz(&mut self, rt: u32, bit: u32, label: usize) {
        let idx = self.words.len();
        let b5 = (bit >> 5) & 1;
        let b40 = bit & 31;
        self.emit((b5 << 31) | 0x3600_0000 | (b40 << 19) | (rt & 31));
        self.fixups.push(Fixup { word_idx: idx, target_label: label, kind: FixupKind::Tbz14 });
    }
    pub fn tbnz(&mut self, rt: u32, bit: u32, label: usize) {
        let idx = self.words.len();
        let b5 = (bit >> 5) & 1;
        let b40 = bit & 31;
        self.emit((b5 << 31) | 0x3700_0000 | (b40 << 19) | (rt & 31));
        self.fixups.push(Fixup { word_idx: idx, target_label: label, kind: FixupKind::Tbz14 });
    }
    #[inline] pub fn br(&mut self, rn: u32) { self.emit(0xD61F_0000 | ((rn & 31) << 5)); }
    #[inline] pub fn blr(&mut self, rn: u32) { self.emit(0xD63F_0000 | ((rn & 31) << 5)); }
    #[inline] pub fn ret(&mut self) { self.emit(0xD65F_03C0); }
    #[inline] pub fn yield_hint(&mut self) { self.emit(0xD503_203F); }
    pub fn adr(&mut self, rd: u32, label: usize) {
        let idx = self.words.len();
        self.emit(0x1000_0000 | (rd & 31));
        self.fixups.push(Fixup { word_idx: idx, target_label: label, kind: FixupKind::Adr21 });
    }

    // ------------------------------------------------------------------
    // Moves & Constants
    // ------------------------------------------------------------------
    #[inline]
    pub fn movz(&mut self, sf: bool, rd: u32, imm16: u16, shift: u32) {
        let hw = (shift / 16) & 3;
        self.emit(((sf as u32) << 31) | 0x5280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd & 31));
    }
    #[inline]
    pub fn movn(&mut self, sf: bool, rd: u32, imm16: u16, shift: u32) {
        let hw = (shift / 16) & 3;
        self.emit(((sf as u32) << 31) | 0x1280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd & 31));
    }
    #[inline]
    pub fn movk(&mut self, sf: bool, rd: u32, imm16: u16, shift: u32) {
        let hw = (shift / 16) & 3;
        self.emit(((sf as u32) << 31) | 0x7280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd & 31));
    }

    /// Materialize any 64-bit constant cleanly (1-2 insns inline, else 1-insn literal pool load).
    pub fn mov_imm64(&mut self, rd: u32, val: u64) {
        if val <= 0xffff {
            self.movz(true, rd, val as u16, 0);
            return;
        }
        let inv = !val;
        if inv <= 0xffff {
            self.movn(true, rd, inv as u16, 0);
            return;
        }
        // Check if 2 halfwords suffice (e.g. 32-bit values)
        let h0 = (val & 0xffff) as u16;
        let h1 = ((val >> 16) & 0xffff) as u16;
        let h2 = ((val >> 32) & 0xffff) as u16;
        let h3 = ((val >> 48) & 0xffff) as u16;
        let nz = (h0 != 0) as u32 + (h1 != 0) as u32 + (h2 != 0) as u32 + (h3 != 0) as u32;
        if nz <= 2 {
            let mut first = true;
            for (i, &h) in [h0, h1, h2, h3].iter().enumerate() {
                if h != 0 {
                    if first {
                        self.movz(true, rd, h, (i as u32) * 16);
                        first = false;
                    } else {
                        self.movk(true, rd, h, (i as u32) * 16);
                    }
                }
            }
            return;
        }
        self.ldr_lit64(rd, val);
    }

    pub fn mov_imm32(&mut self, rd: u32, val: u32) {
        if val <= 0xffff {
            self.movz(false, rd, val as u16, 0);
        } else if (!val) <= 0xffff {
            self.movn(false, rd, (!val) as u16, 0);
        } else {
            self.movz(false, rd, val as u16, 0);
            self.movk(false, rd, (val >> 16) as u16, 16);
        }
    }

    #[inline]
    pub fn mov_reg(&mut self, sf: bool, rd: u32, rm: u32) {
        if sf && rd == rm {
            return;
        }
        // ORR Rd, XZR, Rm (NOTE: if rd==SP or rm==SP, use ADD Rd, Rm, #0 instead!)
        debug_assert!(rd != SP && rm != SP);
        self.orr_reg(sf, rd, XZR, rm);
    }

    #[inline]
    pub fn mov_sp(&mut self, rd: u32, rn: u32) {
        self.add_imm(true, rd, rn, 0, false);
    }

    // ------------------------------------------------------------------
    // Add / Sub / Compare (Immediate & Register)
    // ------------------------------------------------------------------
    #[inline]
    pub fn add_imm(&mut self, sf: bool, rd: u32, rn: u32, imm12: u32, lsl12: bool) {
        debug_assert!(imm12 < 4096);
        self.emit(
            ((sf as u32) << 31)
                | 0x1100_0000
                | ((lsl12 as u32) << 22)
                | (imm12 << 10)
                | ((rn & 31) << 5)
                | (rd & 31),
        );
    }
    #[inline]
    pub fn adds_imm(&mut self, sf: bool, rd: u32, rn: u32, imm12: u32, lsl12: bool) {
        debug_assert!(imm12 < 4096);
        self.emit(
            ((sf as u32) << 31)
                | 0x3100_0000
                | ((lsl12 as u32) << 22)
                | (imm12 << 10)
                | ((rn & 31) << 5)
                | (rd & 31),
        );
    }
    #[inline]
    pub fn sub_imm(&mut self, sf: bool, rd: u32, rn: u32, imm12: u32, lsl12: bool) {
        debug_assert!(imm12 < 4096);
        self.emit(
            ((sf as u32) << 31)
                | 0x5100_0000
                | ((lsl12 as u32) << 22)
                | (imm12 << 10)
                | ((rn & 31) << 5)
                | (rd & 31),
        );
    }
    #[inline]
    pub fn subs_imm(&mut self, sf: bool, rd: u32, rn: u32, imm12: u32, lsl12: bool) {
        debug_assert!(imm12 < 4096);
        self.emit(
            ((sf as u32) << 31)
                | 0x7100_0000
                | ((lsl12 as u32) << 22)
                | (imm12 << 10)
                | ((rn & 31) << 5)
                | (rd & 31),
        );
    }
    #[inline] pub fn cmp_imm(&mut self, sf: bool, rn: u32, imm12: u32) { self.subs_imm(sf, XZR, rn, imm12, false); }
    #[inline] pub fn cmn_imm(&mut self, sf: bool, rn: u32, imm12: u32) { self.adds_imm(sf, XZR, rn, imm12, false); }

    /// Add arbitrary signed 64-bit immediate to `rn` -> `rd` using `tmp` if needed.
    pub fn add_i64(&mut self, sf: bool, rd: u32, rn: u32, imm: i64, tmp: u32) {
        if imm == 0 {
            if sf { if rd != rn { self.mov_reg(true, rd, rn); } } else { self.mov_reg(false, rd, rn); }
            return;
        }
        if imm > 0 && imm < 4096 {
            self.add_imm(sf, rd, rn, imm as u32, false);
        } else if imm < 0 && (-imm) < 4096 {
            self.sub_imm(sf, rd, rn, (-imm) as u32, false);
        } else if imm > 0 && imm < (4096 * 4096) {
            let hi = (imm as u32) >> 12;
            let lo = (imm as u32) & 0xfff;
            self.add_imm(sf, rd, rn, hi, true);
            if lo != 0 {
                self.add_imm(sf, rd, rd, lo, false);
            }
        } else if imm < 0 && (-imm) < (4096 * 4096) {
            let v = (-imm) as u32;
            let hi = v >> 12;
            let lo = v & 0xfff;
            self.sub_imm(sf, rd, rn, hi, true);
            if lo != 0 {
                self.sub_imm(sf, rd, rd, lo, false);
            }
        } else {
            self.mov_imm64(tmp, imm as u64);
            self.add_reg(sf, rd, rn, tmp);
        }
    }

    #[inline]
    pub fn add_reg_lsl(&mut self, sf: bool, rd: u32, rn: u32, rm: u32, shift: u32) {
        self.emit(
            ((sf as u32) << 31)
                | 0x0B00_0000
                | ((rm & 31) << 16)
                | ((shift & 63) << 10)
                | ((rn & 31) << 5)
                | (rd & 31),
        );
    }
    #[inline] pub fn add_reg(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) { self.add_reg_lsl(sf, rd, rn, rm, 0); }
    #[inline]
    pub fn adds_reg(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) {
        self.emit(((sf as u32) << 31) | 0x2B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }
    #[inline]
    pub fn sub_reg(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) {
        self.emit(((sf as u32) << 31) | 0x4B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }
    #[inline]
    pub fn subs_reg(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) {
        self.emit(((sf as u32) << 31) | 0x6B00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }
    #[inline] pub fn cmp_reg(&mut self, sf: bool, rn: u32, rm: u32) { self.subs_reg(sf, XZR, rn, rm); }
    #[inline]
    pub fn adc(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) {
        self.emit(((sf as u32) << 31) | 0x1A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }
    #[inline]
    pub fn adcs(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) {
        self.emit(((sf as u32) << 31) | 0x3A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }
    #[inline]
    pub fn sbc(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) {
        self.emit(((sf as u32) << 31) | 0x5A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }
    #[inline]
    pub fn sbcs(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) {
        self.emit(((sf as u32) << 31) | 0x7A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31));
    }
    #[inline] pub fn neg(&mut self, sf: bool, rd: u32, rm: u32) { self.sub_reg(sf, rd, XZR, rm); }
    #[inline] pub fn negs(&mut self, sf: bool, rd: u32, rm: u32) { self.subs_reg(sf, rd, XZR, rm); }

    // ------------------------------------------------------------------
    // Logic (Register) & Bitfields / Shifts
    // ------------------------------------------------------------------
    #[inline] pub fn and_reg(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) { self.emit(((sf as u32) << 31) | 0x0A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn bic_reg(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) { self.emit(((sf as u32) << 31) | 0x0A20_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn orr_reg(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) { self.emit(((sf as u32) << 31) | 0x2A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn mvn_reg(&mut self, sf: bool, rd: u32, rm: u32) { self.emit(((sf as u32) << 31) | 0x2A20_0000 | ((rm & 31) << 16) | (XZR << 5) | (rd & 31)); }
    #[inline] pub fn eor_reg(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) { self.emit(((sf as u32) << 31) | 0x4A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn ands_reg(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) { self.emit(((sf as u32) << 31) | 0x6A00_0000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn tst_reg(&mut self, sf: bool, rn: u32, rm: u32) { self.ands_reg(sf, XZR, rn, rm); }

    /// `ANDS XZR, Xn, #3` (exact N=1, immr=0, imms=1 -> mask 0b11).
    #[inline] pub fn tst_imm3(&mut self, rn: u32) { self.emit(0xF240_0400 | ((rn & 31) << 5) | XZR); }
    /// `AND Xd, Xn, #3`
    #[inline] pub fn and_imm3(&mut self, rd: u32, rn: u32) { self.emit(0x9240_0400 | ((rn & 31) << 5) | (rd & 31)); }
    /// `AND Xd, Xn, #~3` (strip low 2 tag bits: N=1, immr=62, imms=61).
    #[inline] pub fn bic_imm3(&mut self, rd: u32, rn: u32) { self.emit(0x927E_F400 | ((rn & 31) << 5) | (rd & 31)); }
    /// `AND Xd, Xn, #mask` for `(1 << bits) - 1` (1 <= bits <= 63) via UBFX!
    #[inline] pub fn zero_extend_bits(&mut self, sf: bool, rd: u32, rn: u32, bits: u32) { self.ubfx(sf, rd, rn, 0, bits); }

    #[inline]
    pub fn ubfm(&mut self, sf: bool, rd: u32, rn: u32, immr: u32, imms: u32) {
        let n = sf as u32;
        self.emit((n << 31) | 0x5300_0000 | (n << 22) | ((immr & 63) << 16) | ((imms & 63) << 10) | ((rn & 31) << 5) | (rd & 31));
    }
    #[inline]
    pub fn sbfm(&mut self, sf: bool, rd: u32, rn: u32, immr: u32, imms: u32) {
        let n = sf as u32;
        self.emit((n << 31) | 0x1300_0000 | (n << 22) | ((immr & 63) << 16) | ((imms & 63) << 10) | ((rn & 31) << 5) | (rd & 31));
    }
    #[inline]
    pub fn bfm(&mut self, sf: bool, rd: u32, rn: u32, immr: u32, imms: u32) {
        let n = sf as u32;
        self.emit((n << 31) | 0x3300_0000 | (n << 22) | ((immr & 63) << 16) | ((imms & 63) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline] pub fn ubfx(&mut self, sf: bool, rd: u32, rn: u32, lsb: u32, width: u32) { self.ubfm(sf, rd, rn, lsb, lsb + width - 1); }
    #[inline] pub fn sbfx(&mut self, sf: bool, rd: u32, rn: u32, lsb: u32, width: u32) { self.sbfm(sf, rd, rn, lsb, lsb + width - 1); }
    /// Insert low `width` bits of `rn` into `rd` starting at bit `lsb`.
    #[inline]
    pub fn bfi(&mut self, sf: bool, rd: u32, rn: u32, lsb: u32, width: u32) {
        let reg_bits = if sf { 64 } else { 32 };
        let immr = (reg_bits - lsb) % reg_bits;
        self.bfm(sf, rd, rn, immr, width - 1);
    }

    #[inline]
    pub fn lsl_imm(&mut self, sf: bool, rd: u32, rn: u32, shift: u32) {
        let bits = if sf { 64 } else { 32 };
        let s = shift % bits;
        if s == 0 { self.mov_reg(sf, rd, rn); return; }
        self.ubfm(sf, rd, rn, bits - s, bits - 1 - s);
    }
    #[inline]
    pub fn lsr_imm(&mut self, sf: bool, rd: u32, rn: u32, shift: u32) {
        let bits = if sf { 64 } else { 32 };
        let s = shift % bits;
        if s == 0 { self.mov_reg(sf, rd, rn); return; }
        self.ubfm(sf, rd, rn, s, bits - 1);
    }
    #[inline]
    pub fn asr_imm(&mut self, sf: bool, rd: u32, rn: u32, shift: u32) {
        let bits = if sf { 64 } else { 32 };
        let s = shift % bits;
        if s == 0 { self.mov_reg(sf, rd, rn); return; }
        self.sbfm(sf, rd, rn, s, bits - 1);
    }
    #[inline]
    pub fn ror_imm(&mut self, sf: bool, rd: u32, rn: u32, shift: u32) {
        let bits = if sf { 64 } else { 32 };
        let s = shift % bits;
        if s == 0 { self.mov_reg(sf, rd, rn); return; }
        let n = sf as u32;
        self.emit((n << 31) | 0x1380_0000 | (n << 22) | ((rn & 31) << 16) | ((s & 63) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    /// `EXTR Rd, Rn, Rm, #lsb` (extracts 64/32 bits from `Rn:Rm >> lsb` — exact 1-insn `SHLD`/`SHRD`!).
    #[inline]
    pub fn extr(&mut self, sf: bool, rd: u32, rn: u32, rm: u32, lsb: u32) {
        let bits = if sf { 64 } else { 32 };
        let s = lsb % bits;
        let n = sf as u32;
        self.emit((n << 31) | 0x1380_0000 | (n << 22) | ((rm & 31) << 16) | ((s & 63) << 10) | ((rn & 31) << 5) | (rd & 31));
    }

    #[inline] pub fn lslv(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) { self.emit(((sf as u32) << 31) | 0x1AC0_2000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn lsrv(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) { self.emit(((sf as u32) << 31) | 0x1AC0_2400 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn asrv(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) { self.emit(((sf as u32) << 31) | 0x1AC0_2800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn rorv(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) { self.emit(((sf as u32) << 31) | 0x1AC0_2C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)); }

    // ------------------------------------------------------------------
    // Multiply / Divide / Bit-scan / Conditional Select
    // ------------------------------------------------------------------
    #[inline] pub fn mul(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) { self.emit(((sf as u32) << 31) | 0x1B00_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn smulh(&mut self, rd: u32, rn: u32, rm: u32) { self.emit(0x9B40_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn umulh(&mut self, rd: u32, rn: u32, rm: u32) { self.emit(0x9BC0_7C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn udiv(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) { self.emit(((sf as u32) << 31) | 0x1AC0_0800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn sdiv(&mut self, sf: bool, rd: u32, rn: u32, rm: u32) { self.emit(((sf as u32) << 31) | 0x1AC0_0C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn msub(&mut self, sf: bool, rd: u32, rn: u32, rm: u32, ra: u32) { self.emit(((sf as u32) << 31) | 0x1B00_8000 | ((rm & 31) << 16) | ((ra & 31) << 10) | ((rn & 31) << 5) | (rd & 31)); }

    #[inline] pub fn rbit(&mut self, sf: bool, rd: u32, rn: u32) { self.emit(((sf as u32) << 31) | 0x5AC0_0000 | ((rn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn rev(&mut self, sf: bool, rd: u32, rn: u32) { let opc = if sf { 0x0C00 } else { 0x0800 }; self.emit(((sf as u32) << 31) | 0x5AC0_0000 | opc | ((rn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn clz(&mut self, sf: bool, rd: u32, rn: u32) { self.emit(((sf as u32) << 31) | 0x5AC0_1000 | ((rn & 31) << 5) | (rd & 31)); }

    #[inline]
    pub fn csel(&mut self, sf: bool, rd: u32, rn: u32, rm: u32, cond: Cond) {
        self.emit(((sf as u32) << 31) | 0x1A80_0000 | ((rm & 31) << 16) | ((cond as u32) << 12) | ((rn & 31) << 5) | (rd & 31));
    }
    #[inline]
    pub fn cset(&mut self, sf: bool, rd: u32, cond: Cond) {
        // CSINC Rd, XZR, XZR, invert(cond)
        let inv = cond.invert() as u32;
        self.emit(((sf as u32) << 31) | 0x1A80_0400 | (XZR << 16) | (inv << 12) | (XZR << 5) | (rd & 31));
    }

    // ------------------------------------------------------------------
    // Loads & Stores (GPR)
    // ------------------------------------------------------------------
    /// Unsigned scaled-offset load: `size` in {1, 2, 4, 8}.
    pub fn ldr_uimm(&mut self, rt: u32, rn: u32, byte_off: u32, size: u32) {
        let (sz_bits, shift) = match size {
            1 => (0u32, 0u32),
            2 => (1, 1),
            4 => (2, 2),
            8 => (3, 3),
            _ => unreachable!(),
        };
        let imm12 = byte_off >> shift;
        debug_assert!((byte_off & ((1 << shift) - 1)) == 0 && imm12 < 4096);
        self.emit((sz_bits << 30) | 0x3940_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    /// Unsigned scaled-offset sign-extending load into 64-bit `Xt`: `size` in {1, 2, 4}.
    pub fn ldrs_uimm(&mut self, rt: u32, rn: u32, byte_off: u32, size: u32) {
        let (op, shift) = match size {
            1 => (0x3980_0000u32, 0u32), // LDRSB Xt
            2 => (0x7980_0000u32, 1u32), // LDRSH Xt
            4 => (0xB980_0000u32, 2u32), // LDRSW Xt
            _ => unreachable!(),
        };
        let imm12 = byte_off >> shift;
        debug_assert!((byte_off & ((1 << shift) - 1)) == 0 && imm12 < 4096);
        self.emit(op | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    /// Unsigned scaled-offset store: `size` in {1, 2, 4, 8}.
    pub fn str_uimm(&mut self, rt: u32, rn: u32, byte_off: u32, size: u32) {
        let (sz_bits, shift) = match size {
            1 => (0u32, 0u32),
            2 => (1, 1),
            4 => (2, 2),
            8 => (3, 3),
            _ => unreachable!(),
        };
        let imm12 = byte_off >> shift;
        debug_assert!((byte_off & ((1 << shift) - 1)) == 0 && imm12 < 4096);
        self.emit((sz_bits << 30) | 0x3900_0000 | (imm12 << 10) | ((rn & 31) << 5) | (rt & 31));
    }

    /// 1-insn register-offset load: `LDR Rt, [Rn, Rm, LSL #(scaled ? log2(size) : 0)]` (`size` in {1,2,4,8}).
    pub fn ldr_reg(&mut self, rt: u32, rn: u32, rm: u32, size: u32, scaled: bool) {
        let sz_bits = match size { 1 => 0u32, 2 => 1, 4 => 2, 8 => 3, _ => unreachable!() };
        let s_bit = if scaled && size > 1 { 1u32 << 12 } else { 0 };
        self.emit((sz_bits << 30) | 0x3860_6800 | s_bit | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
    }

    /// 1-insn register-offset sign-extending load into 64-bit `Xt`: `size` in {1,2,4}.
    pub fn ldrs_reg(&mut self, rt: u32, rn: u32, rm: u32, size: u32, scaled: bool) {
        let op = match size {
            1 => 0x38A0_6800u32, // LDRSB Xt
            2 => 0x78A0_6800u32, // LDRSH Xt
            4 => 0xB8A0_6800u32, // LDRSW Xt
            _ => unreachable!(),
        };
        let s_bit = if scaled && size > 1 { 1u32 << 12 } else { 0 };
        self.emit(op | s_bit | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
    }

    /// 1-insn register-offset store: `STR Rt, [Rn, Rm, LSL #(scaled ? log2(size) : 0)]` (`size` in {1,2,4,8}).
    pub fn str_reg(&mut self, rt: u32, rn: u32, rm: u32, size: u32, scaled: bool) {
        let sz_bits = match size { 1 => 0u32, 2 => 1, 4 => 2, 8 => 3, _ => unreachable!() };
        let s_bit = if scaled && size > 1 { 1u32 << 12 } else { 0 };
        self.emit((sz_bits << 30) | 0x3820_6800 | s_bit | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
    }

    /// 1-insn SIMD/FP register-offset load: `LDR S/D/Q Vt, [Rn, Rm, LSL #(scaled ? log2(bytes) : 0)]`.
    pub fn ldr_v_reg(&mut self, vt: u32, rn: u32, rm: u32, bytes: u32, scaled: bool) {
        let op = match bytes {
            4 => 0xBC60_6800u32,  // LDR St
            8 => 0xFC60_6800u32,  // LDR Dt
            16 => 0x3CE0_6800u32, // LDR Qt
            _ => unreachable!(),
        };
        let s_bit = if scaled { 1u32 << 12 } else { 0 };
        self.emit(op | s_bit | ((rm & 31) << 16) | ((rn & 31) << 5) | (vt & 31));
    }

    /// 1-insn SIMD/FP register-offset store: `STR S/D/Q Vt, [Rn, Rm, LSL #(scaled ? log2(bytes) : 0)]`.
    pub fn str_v_reg(&mut self, vt: u32, rn: u32, rm: u32, bytes: u32, scaled: bool) {
        let op = match bytes {
            4 => 0xBC20_6800u32,  // STR St
            8 => 0xFC20_6800u32,  // STR Dt
            16 => 0x3CA0_6800u32, // STR Qt
            _ => unreachable!(),
        };
        let s_bit = if scaled { 1u32 << 12 } else { 0 };
        self.emit(op | s_bit | ((rm & 31) << 16) | ((rn & 31) << 5) | (vt & 31));
    }

    /// Signed unscaled 9-bit offset load (`LDUR`): `simm9` in [-256, 255].
    pub fn ldur(&mut self, rt: u32, rn: u32, simm9: i32, size: u32) {
        let sz_bits = match size { 1 => 0u32, 2 => 1, 4 => 2, 8 => 3, _ => unreachable!() };
        debug_assert!((-256..=255).contains(&simm9));
        self.emit((sz_bits << 30) | 0x3840_0000 | (((simm9 as u32) & 0x1ff) << 12) | ((rn & 31) << 5) | (rt & 31));
    }

    /// Signed unscaled 9-bit offset sign-extending load into 64-bit `Xt`: `size` in {1, 2, 4}.
    pub fn ldurs(&mut self, rt: u32, rn: u32, simm9: i32, size: u32) {
        let op = match size {
            1 => 0x3880_0000u32, // LDURSB Xt
            2 => 0x7880_0000u32, // LDURSH Xt
            4 => 0xB880_0000u32, // LDURSW Xt
            _ => unreachable!(),
        };
        debug_assert!((-256..=255).contains(&simm9));
        self.emit(op | (((simm9 as u32) & 0x1ff) << 12) | ((rn & 31) << 5) | (rt & 31));
    }

    /// Signed unscaled 9-bit offset store (`STUR`): `simm9` in [-256, 255].
    pub fn stur(&mut self, rt: u32, rn: u32, simm9: i32, size: u32) {
        let sz_bits = match size { 1 => 0u32, 2 => 1, 4 => 2, 8 => 3, _ => unreachable!() };
        debug_assert!((-256..=255).contains(&simm9));
        self.emit((sz_bits << 30) | 0x3800_0000 | (((simm9 as u32) & 0x1ff) << 12) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `LDR Xt, [Xn], #simm9` (post-index, e.g. guest POP/RET).
    #[inline]
    pub fn ldr64_post(&mut self, rt: u32, rn: u32, simm9: i32) {
        debug_assert!((-256..=255).contains(&simm9));
        self.emit(0xF840_0400 | (((simm9 as u32) & 0x1ff) << 12) | ((rn & 31) << 5) | (rt & 31));
    }
    /// `STR Xt, [Xn, #simm9]!` (pre-index, e.g. guest PUSH/CALL).
    #[inline]
    pub fn str64_pre(&mut self, rt: u32, rn: u32, simm9: i32) {
        debug_assert!((-256..=255).contains(&simm9));
        self.emit(0xF800_0C00 | (((simm9 as u32) & 0x1ff) << 12) | ((rn & 31) << 5) | (rt & 31));
    }

    /// `LDP Xt1, Xt2, [Xn, #off]` (signed offset, multiple of 8, [-512..504]).
    #[inline]
    pub fn ldp64(&mut self, rt1: u32, rt2: u32, rn: u32, byte_off: i32) {
        let imm7 = ((byte_off >> 3) as u32) & 0x7f;
        self.emit(0xA940_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31));
    }
    /// `STP Xt1, Xt2, [Xn, #off]`
    #[inline]
    pub fn stp64(&mut self, rt1: u32, rt2: u32, rn: u32, byte_off: i32) {
        let imm7 = ((byte_off >> 3) as u32) & 0x7f;
        self.emit(0xA900_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31));
    }
    /// `STP Xt1, Xt2, [Xn, #off]!` (pre-index)
    #[inline]
    pub fn stp64_pre(&mut self, rt1: u32, rt2: u32, rn: u32, byte_off: i32) {
        let imm7 = ((byte_off >> 3) as u32) & 0x7f;
        self.emit(0xA980_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31));
    }
    /// `LDP Xt1, Xt2, [Xn], #off` (post-index)
    #[inline]
    pub fn ldp64_post(&mut self, rt1: u32, rt2: u32, rn: u32, byte_off: i32) {
        let imm7 = ((byte_off >> 3) as u32) & 0x7f;
        self.emit(0xA8C0_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31));
    }
    /// `LDP Dt1, Dt2, [Xn, #off]` (64-bit FP regs d8..d15 save/restore)
    #[inline]
    pub fn ldp_d(&mut self, rt1: u32, rt2: u32, rn: u32, byte_off: i32) {
        let imm7 = ((byte_off >> 3) as u32) & 0x7f;
        self.emit(0x6D40_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31));
    }
    /// `STP Dt1, Dt2, [Xn, #off]`
    #[inline]
    pub fn stp_d(&mut self, rt1: u32, rt2: u32, rn: u32, byte_off: i32) {
        let imm7 = ((byte_off >> 3) as u32) & 0x7f;
        self.emit(0x6D00_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31));
    }

    // ------------------------------------------------------------------
    // ARMv8.1 LSE Atomics (1/2/4/8B SeqCst) & LDAR/STLR
    // ------------------------------------------------------------------
    pub fn ldar(&mut self, rt: u32, rn: u32, size: u32) {
        let sz = match size { 1 => 0u32, 2 => 1, 4 => 2, 8 => 3, _ => unreachable!() };
        self.emit((sz << 30) | 0x08DF_FC00 | ((rn & 31) << 5) | (rt & 31));
    }
    pub fn stlr(&mut self, rt: u32, rn: u32, size: u32) {
        let sz = match size { 1 => 0u32, 2 => 1, 4 => 2, 8 => 3, _ => unreachable!() };
        self.emit((sz << 30) | 0x089F_FC00 | ((rn & 31) << 5) | (rt & 31));
    }
    /// LSE SeqCst atomic RMW: `opc`: 0=LDADDAL, 1=LDCLRAL, 2=LDEORAL, 3=LDSETAL, 8=SWPAL.
    pub fn lse_rmw_al(&mut self, opc: u32, rs: u32, rt: u32, rn: u32, size: u32) {
        let sz = match size { 1 => 0u32, 2 => 1, 4 => 2, 8 => 3, _ => unreachable!() };
        // A=1 (bit 23), R=1 (bit 22) -> 0x38E0_0000
        self.emit((sz << 30) | 0x38E0_0000 | ((rs & 31) << 16) | ((opc & 0xf) << 12) | ((rn & 31) << 5) | (rt & 31));
    }
    /// LSE SeqCst `CASAL Ws/Xs, Wt/Xt, [Xn]` (compares [Xn] with `rs`, swaps `rt`, writes old to `rs`).
    pub fn casal(&mut self, rs: u32, rt: u32, rn: u32, size: u32) {
        let sz = match size { 1 => 0u32, 2 => 1, 4 => 2, 8 => 3, _ => unreachable!() };
        self.emit((sz << 30) | 0x08E0_FC00 | ((rs & 31) << 16) | ((rn & 31) << 5) | (rt & 31));
    }

    // ------------------------------------------------------------------
    // FP / NEON 128-bit Loads & Stores
    // ------------------------------------------------------------------
    /// `LDR Qt, [Xn, #uimm]` (byte_off must be multiple of 16).
    #[inline]
    pub fn ldr_q_uimm(&mut self, vt: u32, rn: u32, byte_off: u32) {
        debug_assert!((byte_off & 15) == 0 && (byte_off >> 4) < 4096);
        self.emit(0x3DC0_0000 | ((byte_off >> 4) << 10) | ((rn & 31) << 5) | (vt & 31));
    }
    /// `STR Qt, [Xn, #uimm]` (byte_off must be multiple of 16).
    #[inline]
    pub fn str_q_uimm(&mut self, vt: u32, rn: u32, byte_off: u32) {
        debug_assert!((byte_off & 15) == 0 && (byte_off >> 4) < 4096);
        self.emit(0x3D80_0000 | ((byte_off >> 4) << 10) | ((rn & 31) << 5) | (vt & 31));
    }
    /// `LDUR Qt, [Xn, #simm9]` (works for ANY byte offset in [-256..255], e.g. SeCpu.xmm at +152!).
    #[inline]
    pub fn ldur_q(&mut self, vt: u32, rn: u32, simm9: i32) {
        debug_assert!((-256..=255).contains(&simm9));
        self.emit(0x3CC0_0000 | (((simm9 as u32) & 0x1ff) << 12) | ((rn & 31) << 5) | (vt & 31));
    }
    /// `STUR Qt, [Xn, #simm9]`
    #[inline]
    pub fn stur_q(&mut self, vt: u32, rn: u32, simm9: i32) {
        debug_assert!((-256..=255).contains(&simm9));
        self.emit(0x3C80_0000 | (((simm9 as u32) & 0x1ff) << 12) | ((rn & 31) << 5) | (vt & 31));
    }
    #[inline]
    pub fn ldr_s_uimm(&mut self, vt: u32, rn: u32, byte_off: u32) {
        debug_assert!((byte_off & 3) == 0 && (byte_off >> 2) < 4096);
        self.emit(0xBD40_0000 | ((byte_off >> 2) << 10) | ((rn & 31) << 5) | (vt & 31));
    }
    #[inline]
    pub fn str_s_uimm(&mut self, vt: u32, rn: u32, byte_off: u32) {
        debug_assert!((byte_off & 3) == 0 && (byte_off >> 2) < 4096);
        self.emit(0xBD00_0000 | ((byte_off >> 2) << 10) | ((rn & 31) << 5) | (vt & 31));
    }
    #[inline]
    pub fn ldr_d_uimm(&mut self, vt: u32, rn: u32, byte_off: u32) {
        debug_assert!((byte_off & 7) == 0 && (byte_off >> 3) < 4096);
        self.emit(0xFD40_0000 | ((byte_off >> 3) << 10) | ((rn & 31) << 5) | (vt & 31));
    }
    #[inline]
    pub fn str_d_uimm(&mut self, vt: u32, rn: u32, byte_off: u32) {
        debug_assert!((byte_off & 7) == 0 && (byte_off >> 3) < 4096);
        self.emit(0xFD00_0000 | ((byte_off >> 3) << 10) | ((rn & 31) << 5) | (vt & 31));
    }
    #[inline]
    pub fn ldur_s(&mut self, vt: u32, rn: u32, simm9: i32) {
        debug_assert!((-256..=255).contains(&simm9));
        self.emit(0xBC40_0000 | (((simm9 as u32) & 0x1ff) << 12) | ((rn & 31) << 5) | (vt & 31));
    }
    #[inline]
    pub fn stur_s(&mut self, vt: u32, rn: u32, simm9: i32) {
        debug_assert!((-256..=255).contains(&simm9));
        self.emit(0xBC00_0000 | (((simm9 as u32) & 0x1ff) << 12) | ((rn & 31) << 5) | (vt & 31));
    }
    #[inline]
    pub fn ldur_d(&mut self, vt: u32, rn: u32, simm9: i32) {
        debug_assert!((-256..=255).contains(&simm9));
        self.emit(0xFC40_0000 | (((simm9 as u32) & 0x1ff) << 12) | ((rn & 31) << 5) | (vt & 31));
    }
    #[inline]
    pub fn stur_d(&mut self, vt: u32, rn: u32, simm9: i32) {
        debug_assert!((-256..=255).contains(&simm9));
        self.emit(0xFC00_0000 | (((simm9 as u32) & 0x1ff) << 12) | ((rn & 31) << 5) | (vt & 31));
    }

    // ------------------------------------------------------------------
    // Scalar Floating-Point (f32 `dbl=false` / f64 `dbl=true`)
    // ------------------------------------------------------------------
    #[inline] pub fn fmov_to_v(&mut self, dbl: bool, vd: u32, rn: u32) { let op = if dbl { 0x9E67_0000 } else { 0x1E27_0000 }; self.emit(op | ((rn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fmov_from_v(&mut self, dbl: bool, rd: u32, vn: u32) { let op = if dbl { 0x9E66_0000 } else { 0x1E26_0000 }; self.emit(op | ((vn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn fadd_sc(&mut self, dbl: bool, vd: u32, vn: u32, vm: u32) { self.emit(0x1E20_2800 | ((dbl as u32) << 22) | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fsub_sc(&mut self, dbl: bool, vd: u32, vn: u32, vm: u32) { self.emit(0x1E20_3800 | ((dbl as u32) << 22) | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fmul_sc(&mut self, dbl: bool, vd: u32, vn: u32, vm: u32) { self.emit(0x1E20_0800 | ((dbl as u32) << 22) | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fdiv_sc(&mut self, dbl: bool, vd: u32, vn: u32, vm: u32) { self.emit(0x1E20_1800 | ((dbl as u32) << 22) | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fsqrt_sc(&mut self, dbl: bool, vd: u32, vn: u32) { self.emit(0x1E21_C000 | ((dbl as u32) << 22) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fcmp_sc(&mut self, dbl: bool, vn: u32, vm: u32) { self.emit(0x1E20_2000 | ((dbl as u32) << 22) | ((vm & 31) << 16) | ((vn & 31) << 5)); }
    #[inline] pub fn fcsel_sc(&mut self, dbl: bool, vd: u32, vn: u32, vm: u32, cond: Cond) { self.emit(0x1E20_0C00 | ((dbl as u32) << 22) | ((vm & 31) << 16) | ((cond as u32) << 12) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn scvtf_sc(&mut self, sf64: bool, dbl: bool, vd: u32, rn: u32) { self.emit(((sf64 as u32) << 31) | 0x1E22_0000 | ((dbl as u32) << 22) | ((rn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fcvtzs_sc(&mut self, sf64: bool, dbl: bool, rd: u32, vn: u32) { self.emit(((sf64 as u32) << 31) | 0x1E38_0000 | ((dbl as u32) << 22) | ((vn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn fcvtns_sc(&mut self, sf64: bool, dbl: bool, rd: u32, vn: u32) { self.emit(((sf64 as u32) << 31) | 0x1E20_0000 | ((dbl as u32) << 22) | ((vn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn fcvt_s_to_d(&mut self, vd: u32, vn: u32) { self.emit(0x1E22_C000 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fcvt_d_to_s(&mut self, vd: u32, vn: u32) { self.emit(0x1E62_4000 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn frintn_sc(&mut self, dbl: bool, vd: u32, vn: u32) { self.emit(0x1E24_4000 | ((dbl as u32) << 22) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn frintp_sc(&mut self, dbl: bool, vd: u32, vn: u32) { self.emit(0x1E24_C000 | ((dbl as u32) << 22) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn frintm_sc(&mut self, dbl: bool, vd: u32, vn: u32) { self.emit(0x1E25_4000 | ((dbl as u32) << 22) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn frintz_sc(&mut self, dbl: bool, vd: u32, vn: u32) { self.emit(0x1E25_C000 | ((dbl as u32) << 22) | ((vn & 31) << 5) | (vd & 31)); }

    // ------------------------------------------------------------------
    // 128-bit NEON SIMD (Vector)
    // ------------------------------------------------------------------
    #[inline] pub fn mov_v(&mut self, vd: u32, vn: u32) { if vd != vn { self.orr_v(vd, vn, vn); } }
    #[inline] pub fn and_v(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4E20_1C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn bic_v(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4E60_1C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn orr_v(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4EA0_1C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn eor_v(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x6E20_1C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn movi_zero_v(&mut self, vd: u32) { self.eor_v(vd, vd, vd); }

    /// Insert element from `vn[src_idx]` into `vd[dst_idx]`: `lane_bytes` in {2, 4, 8}.
    #[inline]
    pub fn ins_v_elem(&mut self, vd: u32, dst_idx: u32, vn: u32, src_idx: u32, lane_bytes: u32) {
        let (imm5, imm4) = match lane_bytes {
            2 => ((dst_idx << 2) | 0b00010, src_idx << 1),
            4 => ((dst_idx << 3) | 0b00100, src_idx << 2),
            8 => ((dst_idx << 4) | 0b01000, src_idx << 3),
            _ => unreachable!(),
        };
        self.emit(0x6E00_0400 | ((imm5 & 31) << 16) | ((imm4 & 15) << 11) | ((vn & 31) << 5) | (vd & 31));
    }

    /// Vector 128-bit FP arithmetic (`dbl=false` -> `4S`, `dbl=true` -> `2D`).
    #[inline] pub fn fadd_v(&mut self, dbl: bool, vd: u32, vn: u32, vm: u32) { self.emit(0x4E20_D400 | ((dbl as u32) << 22) | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fsub_v(&mut self, dbl: bool, vd: u32, vn: u32, vm: u32) { self.emit(0x4EA0_D400 | ((dbl as u32) << 22) | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fmul_v(&mut self, dbl: bool, vd: u32, vn: u32, vm: u32) { self.emit(0x6E20_DC00 | ((dbl as u32) << 22) | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fdiv_v(&mut self, dbl: bool, vd: u32, vn: u32, vm: u32) { self.emit(0x6E20_FC00 | ((dbl as u32) << 22) | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fsqrt_v(&mut self, dbl: bool, vd: u32, vn: u32) { self.emit(0x6EA1_F800 | ((dbl as u32) << 22) | ((vn & 31) << 5) | (vd & 31)); }

    /// Vector 128-bit integer add/sub: `sz` 0=16B, 1=8H, 2=4S, 3=2D.
    #[inline] pub fn add_v(&mut self, sz: u32, vd: u32, vn: u32, vm: u32) { self.emit(0x4E20_8400 | ((sz & 3) << 22) | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn sub_v(&mut self, sz: u32, vd: u32, vn: u32, vm: u32) { self.emit(0x6E20_8400 | ((sz & 3) << 22) | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn cmeq_v(&mut self, sz: u32, vd: u32, vn: u32, vm: u32) { self.emit(0x6E20_8C00 | ((sz & 3) << 22) | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn cmgt_v(&mut self, sz: u32, vd: u32, vn: u32, vm: u32) { self.emit(0x4E20_3400 | ((sz & 3) << 22) | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }

    /// `CNT Vd.8B, Vn.8B` + `ADDV Bd, Vn.8B` + `UMOV Wd, Vn.B[0]` for fast hardware POPCNT!
    #[inline] pub fn cnt_8b(&mut self, vd: u32, vn: u32) { self.emit(0x0E20_5800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn addv_8b(&mut self, vd: u32, vn: u32) { self.emit(0x0E31_B800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn umov_b0(&mut self, rd: u32, vn: u32) { self.emit(0x0E01_3C00 | ((vn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn umov_w(&mut self, rd: u32, vn: u32, idx: u32) { let imm5 = (idx << 3) | 0b00100; self.emit(0x0E00_3C00 | ((imm5 & 31) << 16) | ((vn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn umov_x(&mut self, rd: u32, vn: u32, idx: u32) { let imm5 = (idx << 4) | 0b01000; self.emit(0x4E00_3C00 | ((imm5 & 31) << 16) | ((vn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn ins_w_gpr(&mut self, vd: u32, idx: u32, rn: u32) { let imm5 = (idx << 3) | 0b00100; self.emit(0x4E00_1C00 | ((imm5 & 31) << 16) | ((rn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn ins_x_gpr(&mut self, vd: u32, idx: u32, rn: u32) { let imm5 = (idx << 4) | 0b01000; self.emit(0x4E00_1C00 | ((imm5 & 31) << 16) | ((rn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn zip1_4s(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4E80_3800 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn zip2_4s(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4E80_7800 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn zip1_2d(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4EC0_3800 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn zip2_2d(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4EC0_7800 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn scvtf_4s(&mut self, vd: u32, vn: u32) { self.emit(0x4E21_D800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fcvtzs_4s(&mut self, vd: u32, vn: u32) { self.emit(0x4EA1_B800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fcvtns_4s(&mut self, vd: u32, vn: u32) { self.emit(0x4E21_A800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fcmgt_4s(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x6EA0_E400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fcmeq_4s(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4E20_E400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fcmge_4s(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x6E20_E400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fcmgt_2d(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x6EE0_E400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fcmeq_2d(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4E60_E400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fcmge_2d(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x6E60_E400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn bsl_v(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x6E60_1C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn not_v(&mut self, vd: u32, vn: u32) { self.emit(0x6E20_5800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn ext_16b(&mut self, vd: u32, vn: u32, vm: u32, imm4: u32) { self.emit(0x6E00_0000 | ((vm & 31) << 16) | ((imm4 & 15) << 11) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn mul_4s(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4EA0_9C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn smin_4s(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4EA0_6C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn smax_4s(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4EA0_6400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn umin_4s(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x6EA0_6C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn umax_4s(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x6EA0_6400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn abs_4s(&mut self, vd: u32, vn: u32) { self.emit(0x4EA0_B800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn dup_4s_elem(&mut self, vd: u32, vn: u32, idx: u32) { let imm5 = (idx << 3) | 0b00100; self.emit(0x4E00_0400 | ((imm5 & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn dup_2d_elem(&mut self, vd: u32, vn: u32, idx: u32) { let imm5 = (idx << 4) | 0b01000; self.emit(0x4E00_0400 | ((imm5 & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn trn1_4s(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4E80_2800 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn trn2_4s(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4E80_6800 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn uzp1_4s(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4E80_1800 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn uzp2_4s(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4E80_5800 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn tbl1_16b(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4E00_0000 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn frintn_4s(&mut self, vd: u32, vn: u32) { self.emit(0x4E21_8800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn frintm_4s(&mut self, vd: u32, vn: u32) { self.emit(0x4E21_9800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn frintp_4s(&mut self, vd: u32, vn: u32) { self.emit(0x4EA1_8800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn frintz_4s(&mut self, vd: u32, vn: u32) { self.emit(0x4EA1_9800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn shl_v_imm(&mut self, immh_immb: u32, vd: u32, vn: u32) { self.emit(0x4F00_5400 | ((immh_immb & 0x3ff) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn sshr_v_imm(&mut self, immh_immb: u32, vd: u32, vn: u32) { self.emit(0x4F00_0400 | ((immh_immb & 0x3ff) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn ushr_v_imm(&mut self, immh_immb: u32, vd: u32, vn: u32) { self.emit(0x6F00_0400 | ((immh_immb & 0x3ff) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn dup_4s_gpr(&mut self, vd: u32, rn: u32) { self.emit(0x4E04_0C00 | ((rn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn dup_2d_gpr(&mut self, vd: u32, rn: u32) { self.emit(0x4E08_0C00 | ((rn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn addv_4s(&mut self, vd: u32, vn: u32) { self.emit(0x4EB1_B800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fcvtl_2d_2s(&mut self, vd: u32, vn: u32) { self.emit(0x0E61_7800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn fcvtn_2s_2d(&mut self, vd: u32, vn: u32) { self.emit(0x0E61_6800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn zip1_16b(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4E00_3800 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn zip2_16b(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4E00_7800 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn zip1_8h(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4E40_3800 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn zip2_8h(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x4E40_7800 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn umaxv_4s(&mut self, vd: u32, vn: u32) { self.emit(0x6EB0_A800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn ins_h_gpr(&mut self, vd: u32, idx: u32, rn: u32) { let imm5 = (idx << 2) | 0b00010; self.emit(0x4E00_1C00 | ((imm5 & 31) << 16) | ((rn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn umov_h(&mut self, rd: u32, vn: u32, idx: u32) { let imm5 = (idx << 2) | 0b00010; self.emit(0x0E00_3C00 | ((imm5 & 31) << 16) | ((vn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn uxtl_8h(&mut self, vd: u32, vn: u32) { self.emit(0x2F08_A400 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn uxtl_4s(&mut self, vd: u32, vn: u32) { self.emit(0x2F10_A400 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn uxtl_2d(&mut self, vd: u32, vn: u32) { self.emit(0x2F20_A400 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn sxtl_8h(&mut self, vd: u32, vn: u32) { self.emit(0x0F08_A400 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn sxtl_4s(&mut self, vd: u32, vn: u32) { self.emit(0x0F10_A400 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn sxtl_2d(&mut self, vd: u32, vn: u32) { self.emit(0x0F20_A400 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn umull_2d(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x2EA0_C000 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn faddp_4s(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x6E20_D400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn faddp_2d(&mut self, vd: u32, vn: u32, vm: u32) { self.emit(0x6E60_D400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn umov_b(&mut self, rd: u32, vn: u32, idx: u32) { let imm5 = (idx << 1) | 0b00001; self.emit(0x0E00_3C00 | ((imm5 & 31) << 16) | ((vn & 31) << 5) | (rd & 31)); }
    #[inline] pub fn sqxtun_4h(&mut self, vd: u32, vn: u32) { self.emit(0x2E61_2800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn sqxtun2_8h(&mut self, vd: u32, vn: u32) { self.emit(0x6E61_2800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn sqxtn_4h(&mut self, vd: u32, vn: u32) { self.emit(0x0E61_4800 | ((vn & 31) << 5) | (vd & 31)); }
    #[inline] pub fn sqxtn2_8h(&mut self, vd: u32, vn: u32) { self.emit(0x4E61_4800 | ((vn & 31) << 5) | (vd & 31)); }
}
