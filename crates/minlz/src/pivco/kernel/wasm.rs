// Copyright 2026 MinIO Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! SIMD128 pivco kernels, for `wasm32` built with `-C target-feature=+simd128`.
//!
//! `i8x16_swizzle` is PSHUFB: 16 lanes, index `& 15`, and a zero lane where the index has
//! bit 7 set. The merge kernels are therefore the AVX2 ones at 16 lanes: one table add
//! builds the 16 shuffle indices of a step, one swizzle per child, and an OR.
//!
//! Only the merges are SIMD here; the flat unpacks and the encoder kernels still run the
//! portable code, which the op check in [`exec_with`](super::generic_exec::exec_with) calls.

use core::arch::wasm32::*;

use super::generic_exec::{Kernels, exec_with};
use super::generic_pack::nat_pack;
use super::{Program, vert_split};

/// `shuf0[m]`: R lanes index R, L lanes hold 0xFF minus their L index, bytes 8..15 popcount.
/// `shuf1[m]`: the same for lanes 8..15 relative to the low byte's popcount, low half zero.
/// These are the AVX2 tables (`g_x86_merge_shuf0/shuf1`).
const fn merge_tabs() -> [[[u8; 16]; 256]; 2] {
    let mut t = [[[0u8; 16]; 256]; 2];
    let mut m = 0;
    while m < 256 {
        let pop = (m as u32).count_ones() as u8;
        let (mut rs, mut rc) = (0u8, 0u8);
        let mut i = 0;
        while i < 8 {
            if m >> i & 1 != 0 {
                (t[0][m][i], rs) = (rs, rs + 1);
            } else {
                (t[0][m][i], rc) = (255 - rc, rc + 1);
            }
            t[0][m][8 + i] = pop;
            i += 1;
        }
        (rs, rc) = (0, 0);
        i = 0;
        while i < 8 {
            if m >> i & 1 != 0 {
                (t[1][m][8 + i], rs) = (rs, rs + 1);
            } else {
                (t[1][m][8 + i], rc) = (247 - rc, rc + 1);
            }
            i += 1;
        }
        m += 1;
    }
    t
}

/// A 16-byte-aligned table row, so the table loads are single aligned vector loads.
#[repr(C, align(16))]
pub(super) struct Row<const N: usize>(pub(super) [[u8; 16]; N]);

pub(super) static SHUF0: Row<256> = Row(merge_tabs()[0]);
pub(super) static SHUF1: Row<256> = Row(merge_tabs()[1]);

/// The running 16-bit bitmap mask of a step and its two children.
pub(super) struct Merge;

#[inline(always)]
unsafe fn ld16(p: *const u8) -> v128 {
    // SAFETY: the caller guarantees 16 readable bytes.
    unsafe { v128_load(p.cast()) }
}

#[inline(always)]
unsafe fn st16(p: *mut u8, v: v128) {
    // SAFETY: the caller guarantees 16 writable bytes.
    unsafe { v128_store(p.cast(), v) }
}

/// The 16 shuffle indices of a merge step with bitmap mask `m`.
#[inline(always)]
fn merge_idx(m: u16) -> v128 {
    // SAFETY: both rows hold 256 16-byte entries.
    unsafe {
        i8x16_add(
            ld16(SHUF0.0[usize::from(m as u8)].as_ptr()),
            ld16(SHUF1.0[usize::from(m >> 8)].as_ptr()),
        )
    }
}

/// `out[j] = bit j ? r[j - nr] : l[nl + j]`, 16 lanes.
#[inline(always)]
unsafe fn merge16(m: u16, l: *const u8, r: *const u8) -> v128 {
    let x = merge_idx(m);
    // SAFETY: the caller guarantees 16 readable bytes at both children.
    unsafe {
        let y = i8x16_swizzle(ld16(r), x);
        let z = i8x16_swizzle(ld16(l), v128_not(x));
        v128_or(y, z)
    }
}

/// `out[j] = bit j ? r[j - nr] : c`, 16 lanes.
#[inline(always)]
unsafe fn merge_cv16(m: u16, r: *const u8, c: v128) -> v128 {
    let x = merge_idx(m);
    // SAFETY: the caller guarantees 16 readable bytes at r.
    unsafe {
        let y = i8x16_swizzle(ld16(r), x);
        // L lanes are the ones whose index has bit 7 set, as in the table.
        v128_bitselect(c, y, i8x16_lt(x, i8x16_splat(0)))
    }
}

/// `out[j] = bit j ? q : p`, 16 lanes.
#[inline(always)]
fn merge_cc16(m: u16, p: v128, q: v128) -> v128 {
    let bits = i64x2_splat(0x8040_2010_0804_0201u64 as i64);
    let v = u32x4_splat(u32::from(m));
    // Lane j takes bit j of m: byte j/8 of m in lanes 8j..8j+7, then one bit per lane.
    let spread = i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1>(v, v);
    let mask = i8x16_eq(v128_and(spread, bits), bits);
    v128_bitselect(q, p, mask)
}

/// The inverse of `vert_pack` for SIMD128 lanes: 16 code fields of `d` bits per lane are cut
/// out of the `d` columns with uniform shifts and mapped through `lut` with `i8x16_swizzle`.
fn vert_unpack<const LN: usize>(out: &mut [u8], src: &[u8], d: u8, lut: &[u8]) {
    let du = usize::from(d);
    let mask = u8x16_splat(((1u32 << d) - 1) as u8);
    // The 16-byte rows of the code-to-symbol table, loaded once per op. A d below 4 has a
    // shorter table, whose one row loads 16 bytes: R2S_LEN pads that much past any first rank.
    let rows = (lut.len() / 16).max(1);
    let mut tabs = [i8x16_splat(0); 8];
    // SAFETY: lut holds 2^d <= 128 bytes at a first rank of the padded R2S table.
    unsafe {
        for (c, t) in tabs[..rows].iter_mut().enumerate() {
            *t = ld16(lut.as_ptr().add(16 * c));
        }
    }
    for (o, blk) in out.chunks_exact_mut(8 * LN).zip(src.chunks_exact(LN * du)) {
        let (op, bp) = (o.as_mut_ptr(), blk.as_ptr());
        for q in (0..LN).step_by(16) {
            // The d columns of these 16 lanes, then one vector per code position.
            let mut cols = [i8x16_splat(0); 8];
            for (j, col) in cols[..du].iter_mut().enumerate() {
                // SAFETY: the block holds LN*d bytes, and j*LN + q + 16 <= LN*d.
                *col = unsafe { ld16(bp.add(j * LN + q)) };
            }
            for s in 0..8 {
                let bit = s * du;
                let (b0, r0) = (bit >> 3, (bit & 7) as u32);
                let lo = u8x16_shr(cols[b0], r0);
                let v = if r0 + du as u32 > 8 {
                    v128_or(lo, u8x16_shl(cols[b0 + 1], 8 - r0))
                } else {
                    lo
                };
                let code = v128_and(v, mask);
                let sym = map16(code, &tabs[..rows]);
                // SAFETY: out holds 8*LN bytes and s*LN + q + 16 <= 8*LN.
                unsafe { st16(op.add(s * LN + q), sym) };
            }
        }
    }
}

/// Maps the low 4 bits of each lane of `code` through the 16-byte rows of `tabs`.
#[inline(always)]
fn map16(code: v128, tabs: &[v128]) -> v128 {
    let lo = v128_and(code, u8x16_splat(15));
    let mut acc = i8x16_swizzle(tabs[0], lo);
    if tabs.len() > 1 {
        let hi = u8x16_shr(code, 4);
        for (c, t) in tabs[1..].iter().enumerate() {
            let m = i8x16_eq(hi, u8x16_splat(c as u8 + 1));
            acc = v128_bitselect(i8x16_swizzle(*t, lo), acc, m);
        }
    }
    acc
}

/// The `t` (1..=15) low bitmap bits at `bm`, read exactly.
#[inline(always)]
fn tail_bits(bm: &[u8], t: usize) -> u16 {
    let m = if t > 8 {
        u16::from_le_bytes([bm[0], bm[1]])
    } else {
        u16::from(bm[0])
    };
    m & ((1u16 << t) - 1)
}

/// Stores the `n` (1..=16) low bytes of `v` at `p`, writing nothing past them.
#[inline(always)]
unsafe fn store_exact(p: *mut u8, n: usize, v: v128) {
    let mut b = [0u8; 16];
    // SAFETY: the caller guarantees 16 writable bytes at p; b is 16 bytes, and n <= 16.
    unsafe {
        v128_store(b.as_mut_ptr().cast(), v);
        core::ptr::copy_nonoverlapping(b.as_ptr(), p, n);
    }
}

/// The SIMD128 kernels behind [`Tier::Wasm`](super::Tier::Wasm).
impl Kernels for Merge {
    unsafe fn merge_vv(out: *mut u8, k: usize, bm: &[u8], l: *const u8, r: *const u8) -> usize {
        let (mut j, mut nl, mut nr) = (0, 0, 0);
        // SAFETY: 16 outputs are stored while j + 16 <= k, and each step's 16-byte loads at
        // the cursors end at most 15 bytes past the k bytes of a child (ARENA_SLACK).
        unsafe {
            while k - j >= 16 {
                let m = u16::from_le_bytes([bm[j / 8], bm[j / 8 + 1]]);
                let v = merge16(m, l.add(nl), r.add(nr));
                st16(out.add(j), v);
                let pc = m.count_ones() as usize;
                (j, nl, nr) = (j + 16, nl + 16 - pc, nr + pc);
            }
            let t = k - j;
            if t > 0 {
                let m = tail_bits(&bm[j / 8..], t);
                let v = merge16(m, l.add(nl), r.add(nr));
                nr += m.count_ones() as usize;
                store_exact(out.add(j), t, v);
            }
        }
        nr
    }

    unsafe fn merge_cv(out: *mut u8, k: usize, bm: &[u8], r: *const u8, c: u8) -> usize {
        let cv = i8x16_splat(c as i8);
        let (mut j, mut nr) = (0, 0);
        // SAFETY: as for merge_vv, without the left child.
        unsafe {
            while k - j >= 16 {
                let m = u16::from_le_bytes([bm[j / 8], bm[j / 8 + 1]]);
                let v = merge_cv16(m, r.add(nr), cv);
                st16(out.add(j), v);
                nr += m.count_ones() as usize;
                j += 16;
            }
            let t = k - j;
            if t > 0 {
                let m = tail_bits(&bm[j / 8..], t);
                let v = merge_cv16(m, r.add(nr), cv);
                nr += m.count_ones() as usize;
                store_exact(out.add(j), t, v);
            }
        }
        nr
    }

    fn merge_cc(out: &mut [u8], bm: &[u8], p: u8, q: u8) {
        let (pv, qv) = (i8x16_splat(p as i8), i8x16_splat(q as i8));
        let k = out.len();
        let (mut j, o) = (0, out.as_mut_ptr());
        // SAFETY: 16 outputs are stored while j + 16 <= k, and the tail exactly.
        unsafe {
            while k - j >= 16 {
                let m = u16::from_le_bytes([bm[j / 8], bm[j / 8 + 1]]);
                st16(o.add(j), merge_cc16(m, pv, qv));
                j += 16;
            }
            let t = k - j;
            if t > 0 {
                let m = tail_bits(&bm[j / 8..], t);
                store_exact(o.add(j), t, merge_cc16(m, pv, qv));
            }
        }
    }

    fn vert_unpack<const LN: usize>(out: &mut [u8], src: &[u8], d: u8, lut: &[u8]) {
        vert_unpack::<LN>(out, src, d, lut)
    }

    fn nat_unpack(out: &mut [u8], src: &[u8], d: u8, lut: &[u8]) {
        super::generic_exec::Generic::nat_unpack(out, src, d, lut)
    }
}

/// Packs the codes of a flat region; see [`Tier::pack`](super::Tier::pack). The vertical parts
/// run 16 lanes at a time: the codes of a lane become the bytes of a 64-bit word, and each byte
/// is the sum of the one to four code fields that cover it.
pub(super) fn pack(dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    let n = ranks.len();
    if n == 0 || !(2..=7).contains(&d) {
        return super::generic_pack::pack_generic(dst, ranks, d, base);
    }
    let du = usize::from(d);
    let dst = &mut dst[..(n * du).div_ceil(8)];
    let (n512, n128) = vert_split(n, d);
    if n512 > 0 {
        vert_pack::<64>(dst, &ranks[..n512], d, base);
    }
    let (dst, ranks) = (&mut dst[n512 * du / 8..], &ranks[n512..]);
    if n128 > 0 {
        vert_pack::<16>(dst, &ranks[..n128], d, base);
    }
    nat_pack(&mut dst[n128 * du / 8..], &ranks[n128..], d, base);
}

/// Packs `ranks.len()`, a multiple of 8*LN, codes into LN-lane vertical blocks.
fn vert_pack<const LN: usize>(dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    let du = usize::from(d);
    let mask = u8x16_splat(((1u32 << d) - 1) as u8);
    let bias = u8x16_splat(base);
    // Which codes reach each of the d output bytes, and by how many bits: code s starts at bit
    // s*d of the lane's word, so it lands in byte j shifted by s*d - 8j.
    let mut plan = [[(0u8, 0i8); 8]; 8];
    let mut plan_n = [0usize; 8];
    for (j, (row, n)) in plan[..du].iter_mut().zip(&mut plan_n).enumerate() {
        for s in 0..8 {
            let sh = (s * du) as i32 - (8 * j) as i32;
            if (-7..=7).contains(&sh) {
                row[*n] = (s as u8, sh as i8);
                *n += 1;
            }
        }
    }
    for (blk, src) in dst.chunks_exact_mut(LN * du).zip(ranks.chunks_exact(8 * LN)) {
        let (bp, sp) = (blk.as_mut_ptr(), src.as_ptr());
        for q in (0..LN).step_by(16) {
            // The 8 codes of each lane, minus base and masked to d bits.
            let mut codes = [i8x16_splat(0); 8];
            for (s, c) in codes.iter_mut().enumerate() {
                // SAFETY: src holds 8*LN ranks, and s*LN + q + 16 <= 8*LN.
                let v = unsafe { ld16(sp.add(s * LN + q)) };
                *c = v128_and(u8x16_sub(v, bias), mask);
            }
            for j in 0..du {
                let mut acc = i8x16_splat(0);
                for &(s, sh) in &plan[j][..plan_n[j]] {
                    let c = codes[usize::from(s)];
                    let v = if sh >= 0 {
                        u8x16_shl(c, sh as u32)
                    } else {
                        u8x16_shr(c, (-sh) as u32)
                    };
                    acc = v128_or(acc, v);
                }
                // SAFETY: blk holds LN*d bytes, and j*LN + q + 16 <= LN*d.
                unsafe { st16(bp.add(j * LN + q), acc) };
            }
        }
    }
}

/// Runs `p` with the SIMD128 merges. The op checks are the portable executor's, so a
/// malformed op fails closed here too.
pub(super) fn exec(p: &mut Program<'_>) -> Result<(), usize> {
    exec_with::<Merge>(p)
}

// ---------------------------------------------------------------------------------------
// Partitions (the encoder's node split).

/// `CTAB[m]` are the lanes of the 8 ranks selected by mask `m`, in order, then 0x80 (which
/// `i8x16_swizzle` turns into a zero), so one swizzle compacts one side of a step.
const fn ctabs() -> [[u8; 16]; 256] {
    let mut t = [[0x80u8; 16]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut q, mut k) = (0, 0);
        while k < 8 {
            if m >> k & 1 != 0 {
                t[m][q] = k as u8;
                q += 1;
            }
            k += 1;
        }
        m += 1;
    }
    t
}

pub(super) static CTAB: Row<256> = Row(ctabs());

/// The compaction index vector of mask `m`.
#[inline(always)]
fn ctab(m: u8) -> v128 {
    // SAFETY: the table holds 256 16-byte rows.
    unsafe { ld16(CTAB.0[usize::from(m)].as_ptr()) }
}

/// Writes the bitmap of `rank > thr` and returns how many ranks are above it.
pub(super) fn part_none(ranks: &[u8], bm: &mut [u8], thr: u8) -> usize {
    let n = ranks.len();
    let j = n & !15;
    let t = u8x16_splat(thr);
    let (mut nr, mut i) = (0, 0);
    // SAFETY: 16 ranks are read while i + 16 <= j <= n, and their 2 bitmap bytes are written
    // while i/8 + 2 <= ceil(n/8).
    unsafe {
        while i < j {
            let v = ld16(ranks.as_ptr().add(i));
            let bits = i8x16_bitmask(u8x16_gt(v, t)) as u16;
            bm[i / 8..i / 8 + 2].copy_from_slice(&bits.to_le_bytes());
            nr += bits.count_ones() as usize;
            i += 16;
        }
    }
    nr + super::generic::part_none_generic(&ranks[j..], &mut bm[j / 8..], thr)
}

/// Writes the bitmap of `rank > thr` and the above-threshold ranks, in order, to `right`.
pub(super) fn part_right(ranks: &[u8], right: &mut [u8], bm: &mut [u8], thr: u8) -> usize {
    let n = ranks.len();
    let j = n & !7;
    let t = u8x16_splat(thr);
    let (mut nr, mut i) = (0, 0);
    let (rp, wp) = (ranks.as_ptr(), right.as_mut_ptr());
    // SAFETY: 8 ranks are read while i + 8 <= j, 8 rights are stored at nr + 8 <= n (the
    // caller passes RANK_SLACK more), and the bitmap byte at i/8 is in range.
    unsafe {
        while i < j {
            let v = v128_load64_zero(rp.add(i).cast());
            let bits = i8x16_bitmask(u8x16_gt(v, t)) as u8;
            *bm.get_unchecked_mut(i / 8) = bits;
            let c = i8x16_swizzle(v, ctab(bits));
            wp.add(nr)
                .cast::<u64>()
                .write_unaligned(i64x2_extract_lane::<0>(c) as u64);
            nr += bits.count_ones() as usize;
            i += 8;
        }
    }
    nr + super::generic::part_right_generic(&ranks[j..], &mut right[nr..], &mut bm[j / 8..], thr)
}

/// Like [`part_right`], and compacts the ranks at or below `thr` in place into `ranks[..nr_left]`.
pub(super) fn part_full(ranks: &mut [u8], right: &mut [u8], bm: &mut [u8], thr: u8) -> usize {
    let n = ranks.len();
    let j = n & !7;
    let t = u8x16_splat(thr);
    let (mut nl, mut nr, mut i) = (0, 0, 0);
    let (rp, wp) = (ranks.as_mut_ptr(), right.as_mut_ptr());
    // SAFETY: 8 ranks are read while i + 8 <= j; the left ranks are stored at nl + 8 <= i + 8,
    // so they land on ranks already read; the rights at nr + 8 <= n with RANK_SLACK.
    unsafe {
        while i < j {
            let v = v128_load64_zero(rp.add(i).cast());
            let bits = i8x16_bitmask(u8x16_gt(v, t)) as u8;
            *bm.get_unchecked_mut(i / 8) = bits;
            let pc = bits.count_ones() as usize;
            let c = i8x16_swizzle(v, ctab(bits));
            wp.add(nr)
                .cast::<u64>()
                .write_unaligned(i64x2_extract_lane::<0>(c) as u64);
            let l = i8x16_swizzle(v, ctab(!bits));
            rp.add(nl)
                .cast::<u64>()
                .write_unaligned(i64x2_extract_lane::<0>(l) as u64);
            nr += pc;
            nl += 8 - pc;
            i += 8;
        }
    }
    let tr = super::generic::part_full_generic(&mut ranks[j..], &mut right[nr..], &mut bm[j / 8..], thr);
    // The tail's lefts sit at ranks[j..n - tr]; move them after the vector ones.
    ranks.copy_within(j..n - tr, j - nr);
    nr + tr
}
