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

//! SIMD128 stream statistics of SIMD blocks, for `wasm32` built with
//! `-C target-feature=+simd128`.
//!
//! Each pass is 16 lanes of one-bit classifications plus exact sums: `i8x16_bitmask` turns a
//! comparison into the lane mask in one instruction, and `i32x4_dot_i16x8` with a vector of
//! ones sums 16 widened bytes into four 32-bit lanes, exact for every byte value.

use core::arch::wasm32::*;

#[inline(always)]
unsafe fn ld16(p: *const u8) -> v128 {
    // SAFETY: the caller guarantees 16 readable bytes.
    unsafe { v128_load(p.cast()) }
}

/// The sum of the 16 bytes of `v` as a vector of four 32-bit lanes.
#[inline(always)]
fn sum16(v: v128, acc: v128) -> v128 {
    let ones = i16x8_splat(1);
    let lo = i32x4_dot_i16x8(i16x8_extend_low_u8x16(v), ones);
    let hi = i32x4_dot_i16x8(i16x8_extend_high_u8x16(v), ones);
    i32x4_add(acc, i32x4_add(lo, hi))
}

#[inline(always)]
fn hsum(v: v128) -> usize {
    (i32x4_extract_lane::<0>(v)
        + i32x4_extract_lane::<1>(v)
        + i32x4_extract_lane::<2>(v)
        + i32x4_extract_lane::<3>(v)) as usize
}

/// Returns the summed match length codes of `b`, the operations with literals, the repeats and
/// the escaped matches over the first `b.len() & !15` bytes, and whether every token there is at
/// most 135 (Go `simdTokStatsAVX2`).
pub(crate) fn tok_stats(b: &[u8]) -> (usize, usize, usize, usize, usize, bool) {
    let n = b.len() & !15;
    let (mut out, mut lit, mut rep, mut esc) = (i32x4_splat(0), 0usize, 0usize, 0usize);
    let mut bad = false;
    let p = b.as_ptr();
    let mut i = 0;
    // SAFETY: 16 tokens are read while i + 16 <= n.
    unsafe {
        while i < n {
            let v = ld16(p.add(i));
            // Shifting a bit to lane bit 7 makes i8x16_bitmask count it.
            lit += i8x16_bitmask(u8x16_shl(v, 6)).count_ones() as usize;
            rep += i8x16_bitmask(u8x16_shl(v, 7)).count_ones() as usize;
            // Tokens 132..135 have bits 7 and 2 set.
            esc += i8x16_bitmask(v128_and(u8x16_shl(v, 5), v)).count_ones() as usize;
            bad |= i8x16_bitmask(u8x16_gt(v, u8x16_splat(135))) != 0;
            out = sum16(u8x16_shr(v, 2), out);
            i += 16;
        }
    }
    (hsum(out), lit, rep, esc, n, !bad)
}

/// Returns the sum of the literal lengths and how many are 33 over the first `b.len() & !15`
/// bytes, and whether every length there is 1 to 33. The sum is exact for any bytes.
pub(crate) fn ll_stats(b: &[u8]) -> (usize, usize, usize, bool) {
    let n = b.len() & !15;
    let (mut sum, mut esc) = (i32x4_splat(0), 0usize);
    let mut bad = false;
    let p = b.as_ptr();
    let (one, max) = (u8x16_splat(1), u8x16_splat(33));
    let mut i = 0;
    // SAFETY: 16 lengths are read while i + 16 <= n.
    unsafe {
        while i < n {
            let v = ld16(p.add(i));
            sum = sum16(v, sum);
            esc += i8x16_bitmask(i8x16_eq(v, u8x16_splat(33))).count_ones() as usize;
            bad |= i8x16_bitmask(v128_or(u8x16_lt(v, one), u8x16_gt(v, max))) != 0;
            i += 16;
        }
    }
    (hsum(sum), esc, n, !bad)
}

/// Returns the raw offset bits of the symbols over the first `b.len() & !15` bytes, and whether
/// every symbol there is 1 to 175.
pub(crate) fn off_stats(b: &[u8]) -> (usize, usize, bool) {
    let n = b.len() & !15;
    let mut bits = i32x4_splat(0);
    let mut bad = false;
    let p = b.as_ptr();
    let (one, max) = (u8x16_splat(1), u8x16_splat(175));
    let mut i = 0;
    // SAFETY: 16 symbols are read while i + 16 <= n.
    unsafe {
        while i < n {
            let v = ld16(p.add(i));
            // The raw bits of symbol s are max(s >> 3 - 1, 0).
            bits = sum16(u8x16_sub_sat(u8x16_shr(v, 3), u8x16_splat(1)), bits);
            bad |= i8x16_bitmask(v128_or(u8x16_lt(v, one), u8x16_gt(v, max))) != 0;
            i += 16;
        }
    }
    (hsum(bits), n, !bad)
}

// ---------------------------------------------------------------------------------------
// Operation loop.

use super::decode::Chunk;
use super::{MAX_LEN, OFF_TAB};

/// Returns the `nb` raw bits of `raw` at bit `pos`.
#[inline(always)]
unsafe fn raw_bits(raw: *const u8, pos: usize, nb: usize) -> usize {
    // SAFETY: the caller guarantees 8 readable bytes from byte pos >> 3.
    let v = unsafe { core::ptr::read_unaligned(raw.add(pos >> 3).cast::<u64>()) };
    ((v >> (pos & 7)) & ((1 << nb) - 1)) as usize
}

/// Copies 32 bytes, both halves loaded before either is stored, as the portable loop's
/// `load256`/`store256` pair does: overlapping matches need every source byte of a step to be
/// the value before the step.
#[inline(always)]
unsafe fn copy32(dst: *mut u8, src: *const u8) {
    // SAFETY: the caller guarantees 32 readable and 32 writable bytes.
    unsafe {
        let (a, b) = (ld16(src), ld16(src.add(16)));
        v128_store(dst.cast(), a);
        v128_store(dst.add(16).cast(), b);
    }
}

/// Runs the first `n` operations of `c`, which has neither delta literals nor the no-overlap
/// flag, as [`exec_go`](super::exec::exec_go) does, through raw pointers.
///
/// The portable loop indexes slices so a broken memory rule panics; the rules in
/// [`exec`](super::exec) already guarantee the slack the vector tiers rely on, so a tier that
/// checks them once per chunk can drop the per-operation bounds checks, which also keeps them
/// from blocking hoists.
///
/// # Safety
///
/// As for [`Tier::exec`](super::exec::Tier::exec): the caller keeps memory rules 1 and 2 and
/// passes a `c` whose counts are at least what its first `n` tokens read.
pub(super) unsafe fn exec(dst: &mut [u8], lits: &[u8], c: &Chunk, n: usize, st: &mut [usize; 4]) {
    let (mut d, mut l, mut last) = (st[0], st[1], st[2]);
    let (mut li, mut oi, mut gi, mut pos) = (0, 0, 0, 0);
    let (dp, lp) = (dst.as_mut_ptr(), lits.as_ptr());
    let (tokp, llp, offp, escp, rawp) = (
        c.tok.as_ptr(),
        c.ll.as_ptr(),
        c.offc.as_ptr(),
        c.esc.as_ptr(),
        c.raw.as_ptr(),
    );
    // SAFETY: the caller's counts cover every stream read below, and rules 1 and 2 cover the
    // copies' read and write slack; the cursors stay inside dst and lits.
    unsafe {
        for k in 0..n {
            let t = *tokp.add(k);
            let lit = (t as usize >> 1) & 1;
            let nrep = (t as usize & 1) ^ 1;
            let mut ll = *llp.add(li) as usize & lit.wrapping_neg();
            li += lit;
            let ot = *OFF_TAB.get_unchecked(*offp.add(oi) as usize);
            oi += nrep;
            let nb = (ot >> 24) as usize;
            let o = (ot & 0xffffff) as usize + raw_bits(rawp, pos, nb);
            pos += nb & nrep.wrapping_neg();
            copy32(dp.add(d), lp.add(l));
            if ll > MAX_LEN {
                ll += *escp.add(gi) as usize;
                gi += 1;
                let mut j = 32;
                while j < ll {
                    copy32(dp.add(d + j), lp.add(l + j));
                    j += 32;
                }
            }
            d += ll;
            l += ll;
            if nrep != 0 {
                last = o;
            }
            let r = last.min(d);
            let mut ml = (t >> 2) as usize;
            if ml > MAX_LEN {
                ml += *escp.add(gi) as usize;
                gi += 1;
                if r < MAX_LEN {
                    st[3] = 1;
                }
            }
            if r < ml.min(MAX_LEN) {
                for j in 0..ml {
                    *dp.add(d + j) = *dp.add(d - r + j);
                }
            } else {
                let mut j = 0;
                while j < ml.max(1) {
                    copy32(dp.add(d + j), dp.add(d - r + j));
                    j += 32;
                }
            }
            d += ml;
        }
    }
    st[..3].copy_from_slice(&[d, l, last]);
}
