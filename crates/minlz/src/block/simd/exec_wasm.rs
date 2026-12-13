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
// Operation loops.

use super::{MAX_LEN, OFF_TAB};

/// [`OFF_TAB`] packed for the wasm loops: raw-bit mask in the low 32 bits, bit count in bits
/// 32..40, base offset in bits 40..64. Saves the `(1 << nb) - 1` shift/sub per operation.
static OFF_TAB_WASM: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut s = 0;
    while s < 256 {
        let v = OFF_TAB[s] as u64;
        let nb = v >> 24;
        t[s] = ((1u64 << nb) - 1) | (nb << 32) | ((v & 0xffffff) << 40);
        s += 1;
    }
    t
};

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

/// Adds 32 delta-reference bytes at `dst - r` (with `r < 32`) to `(a, b)` and stores to `dst`.
#[cold]
#[inline(never)]
unsafe fn store_delta_short(dst: *mut u8, r: usize, a: v128, b: v128) {
    let mut lv = [0u8; 32];
    // SAFETY: r <= d (so dst - r is in bounds), and dst has 32 writable bytes (rule 1).
    unsafe {
        v128_store(lv.as_mut_ptr().cast(), a);
        v128_store(lv.as_mut_ptr().add(16).cast(), b);
        let rs = dst.sub(r);
        let period = r.max(1);
        let mut k = 0;
        for v in &mut lv {
            *v = v.wrapping_add(*rs.add(k));
            k += 1;
            if k == period {
                k = 0;
            }
        }
        copy32(dst, lv.as_ptr());
    }
}

/// Copies the remaining `32..ll` literals of an escaped literal run (`ll == 33 + esc`).
#[cold]
#[inline(never)]
unsafe fn copy_lit_long(dst: *mut u8, lits: *const u8, escp: *const u8, gi: &mut usize) -> usize {
    // SAFETY: the caller's stream counts cover esc[*gi], and rules 1 & 2 cover the 32-byte copies.
    unsafe {
        let e = *escp.add(*gi) as usize;
        *gi += 1;
        let ll = (MAX_LEN + 1) + e;
        let mut j = 32;
        while j < ll {
            copy32(dst.add(j), lits.add(j));
            j += 32;
        }
        ll
    }
}

/// Copies the remaining `32..ml` bytes of an escaped flat match (`r >= 32`).
#[cold]
#[inline(never)]
unsafe fn copy_match_long_flat(
    dst: *mut u8,
    src: *const u8,
    escp: *const u8,
    gi: &mut usize,
) -> usize {
    // SAFETY: rules 1 & 4 cover the 32-byte copies; r >= 32 so forward 32-byte copies match.
    unsafe {
        let e = *escp.add(*gi) as usize;
        *gi += 1;
        let ml = (MAX_LEN + 1) + e;
        let mut j = 32;
        while j < ml {
            copy32(dst.add(j), src.add(j));
            j += 32;
        }
        ml
    }
}

/// Slow path of non-flat match copy: escaped match lengths (`ml > 32`) or overlapping matches
/// (`r < ml`). Matches `exec_go` byte-for-byte including setting `err = 1` on `ml > 32 && r < 32`.
#[cold]
#[inline(never)]
unsafe fn copy_match_slow(
    dst: *mut u8,
    r: usize,
    mut ml: usize,
    escp: *const u8,
    gi: &mut usize,
    err: &mut usize,
) -> usize {
    // SAFETY: r <= d keeps src in dst; rules 1 & 3 cover esc and dst writes.
    unsafe {
        if ml > MAX_LEN {
            ml += *escp.add(*gi) as usize;
            *gi += 1;
            if r < MAX_LEN {
                *err = 1;
            }
        }
        let src = dst.sub(r);
        if r < ml.min(MAX_LEN) {
            for j in 0..ml {
                *dst.add(j) = *src.add(j);
            }
        } else {
            let mut j = 0;
            while j < ml {
                copy32(dst.add(j), src.add(j));
                j += 32;
            }
        }
        ml
    }
}

/// Runs `n` operations through raw pointers, specialized on `DELTA` and `FLAT`.
///
/// # Safety
///
/// As for [`ExecFlatFn`](super::exec::ExecFlatFn); `pos` is 0 when `!FLAT`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn exec_loop<const DELTA: bool, const FLAT: bool>(
    dst: *mut u8,
    lits: *const u8,
    tokp: *const u8,
    llp: *const u8,
    offp: *const u8,
    rawp: *const u8,
    escp: *const u8,
    n: usize,
    mut pos: usize,
    st: &mut [usize; 4],
) {
    let (mut d, mut l, mut last) = (st[0], st[1], st[2]);
    let (mut li, mut oi, mut gi) = (0usize, 0usize, 0usize);
    // SAFETY: the caller checked c.readable() and keeps memory rules 1 and 2.
    unsafe {
        for k in 0..n {
            let t = *tokp.add(k);
            let lit = (t as usize >> 1) & 1;
            let nrep = (t as usize & 1) ^ 1;
            let mut ll = *llp.add(li) as usize & lit.wrapping_neg();
            li += lit;
            let ot = *OFF_TAB_WASM.get_unchecked(*offp.add(oi) as usize);
            oi += nrep;
            let nb = ((ot >> 32) & 0xff) as usize;
            let rw = rawp.add(pos >> 3).cast::<u64>().read_unaligned() >> (pos & 7);
            let o = (ot >> 40) as usize + ((rw as u32 & ot as u32) as usize);
            pos += nb & nrep.wrapping_neg();

            let (la, lb) = (ld16(lits.add(l)), ld16(lits.add(l + 16)));
            if DELTA {
                let r = if FLAT {
                    last.max(MAX_LEN).min(d)
                } else {
                    last.min(d)
                };
                if FLAT || r >= MAX_LEN {
                    let rf = dst.add(d - r);
                    v128_store(dst.add(d).cast(), i8x16_add(la, ld16(rf)));
                    v128_store(dst.add(d + 16).cast(), i8x16_add(lb, ld16(rf.add(16))));
                } else {
                    store_delta_short(dst.add(d), r, la, lb);
                }
            } else {
                v128_store(dst.add(d).cast(), la);
                v128_store(dst.add(d + 16).cast(), lb);
            }
            if ll > MAX_LEN {
                ll = copy_lit_long(dst.add(d), lits.add(l), escp, &mut gi);
            }
            d += ll;
            l += ll;
            if nrep != 0 {
                last = o;
            }
            let mut ml = (t >> 2) as usize;
            if FLAT {
                let r = last.max(ml.min(MAX_LEN)).min(d);
                let dp = dst.add(d);
                let sp = dst.add(d - r);
                copy32(dp, sp);
                if ml > MAX_LEN {
                    ml = copy_match_long_flat(dp, sp, escp, &mut gi);
                }
            } else {
                let r = last.min(d);
                if ml <= MAX_LEN && r >= ml {
                    copy32(dst.add(d), dst.add(d - r));
                } else {
                    ml = copy_match_slow(dst.add(d), r, ml, escp, &mut gi, &mut st[3]);
                }
            }
            d += ml;
        }
    }
    st[..3].copy_from_slice(&[d, l, last]);
}

/// Runs the first `n` operations of a chunk (non-flat, plain literals).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn exec_wasm(
    dst: *mut u8,
    lits: *const u8,
    tok: *const u8,
    ll: *const u8,
    offc: *const u8,
    raw: *const u8,
    esc: *const u8,
    n: usize,
    st: &mut [usize; 4],
) {
    // SAFETY: as the caller guarantees.
    unsafe { exec_loop::<false, false>(dst, lits, tok, ll, offc, raw, esc, n, 0, st) }
}

/// Runs the first `n` operations of a chunk (non-flat, delta literals).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn exec_delta_wasm(
    dst: *mut u8,
    lits: *const u8,
    tok: *const u8,
    ll: *const u8,
    offc: *const u8,
    raw: *const u8,
    esc: *const u8,
    n: usize,
    st: &mut [usize; 4],
) {
    // SAFETY: as the caller guarantees.
    unsafe { exec_loop::<true, false>(dst, lits, tok, ll, offc, raw, esc, n, 0, st) }
}

/// Runs `n` operations of a flat chunk from bit `pos` of `raw` (plain literals).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn exec_flat_wasm(
    dst: *mut u8,
    lits: *const u8,
    tok: *const u8,
    ll: *const u8,
    offc: *const u8,
    raw: *const u8,
    esc: *const u8,
    n: usize,
    pos: usize,
    st: &mut [usize; 4],
) {
    // SAFETY: as the caller guarantees.
    unsafe { exec_loop::<false, true>(dst, lits, tok, ll, offc, raw, esc, n, pos, st) }
}

/// Runs `n` operations of a flat chunk from bit `pos` of `raw` (delta literals).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn exec_flat_delta_wasm(
    dst: *mut u8,
    lits: *const u8,
    tok: *const u8,
    ll: *const u8,
    offc: *const u8,
    raw: *const u8,
    esc: *const u8,
    n: usize,
    pos: usize,
    st: &mut [usize; 4],
) {
    // SAFETY: as the caller guarantees.
    unsafe { exec_loop::<true, true>(dst, lits, tok, ll, offc, raw, esc, n, pos, st) }
}
