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
// Batched operation loops (8-token NEON-style expansion + paired raw-bit loads).

use super::{MAX_LEN, OFF_TAB};

/// [`OFF_TAB`] packed for the batched wasm loops: raw-bit mask in the low 32 bits, bit count in
/// bits 32..40, base offset in bits 40..64. Entry 0 is all zeros: expanded repeat tokens get
/// symbol 0, so `nb = 0` and `o = 0` (leaving `last` unchanged when `o == 0`).
static OFF_TAB_WASM: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut s = 1;
    while s < 256 {
        let v = OFF_TAB[s] as u64;
        let nb = v >> 24;
        t[s] = ((1u64 << nb) - 1) | (nb << 32) | ((v & 0xffffff) << 40);
        s += 1;
    }
    t
};

#[repr(C, align(16))]
struct PermTab([[u8; 16]; 16]);

/// Swizzle index tables repeating `0..r` across bytes `0..16` and `16..32`, for `1 <= r < 16`.
const fn perm_tabs() -> ([[u8; 16]; 16], [[u8; 16]; 16]) {
    let mut p0 = [[0u8; 16]; 16];
    let mut p1 = [[0u8; 16]; 16];
    let mut r = 1usize;
    while r < 16 {
        let mut i = 0usize;
        while i < 16 {
            p0[r][i] = (i % r) as u8;
            p1[r][i] = ((16 + i) % r) as u8;
            i += 1;
        }
        r += 1;
    }
    (p0, p1)
}

static PERM0: PermTab = PermTab(perm_tabs().0);
static PERM1: PermTab = PermTab(perm_tabs().1);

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

/// Expands the active bytes (where byte `i` of `f` is 1, else 0) from `*p` into 8 lanes of a `u64`
/// (with 0 for inactive lanes) and advances `*p` by the count of active lanes.
///
/// # Safety
/// `*p` must be readable for 8 bytes (memory rule 3).
#[inline(always)]
unsafe fn expand8(f: u64, p: &mut *const u8) -> u64 {
    const ONES: u64 = 0x0101_0101_0101_0101;
    let c = f.wrapping_mul(ONES);
    let idx = c.wrapping_sub(f) | ((f ^ ONES) << 7);
    // SAFETY: *p has 8 readable bytes; valid indices are 0..=7, inactive lanes are >= 0x80 (zeroed).
    unsafe {
        let v = v128_load64_zero((*p).cast());
        *p = p.add((c >> 56) as usize);
        let iv = i64x2(idx as i64, 0);
        i64x2_extract_lane::<0>(i8x16_swizzle(v, iv)) as u64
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
/// (`r < ml`). Uses `PERM0`/`PERM1` swizzles for `1 <= r < 16` and two 16-byte steps for
/// `16 <= r < 32` when `ml <= 32`. Matches `exec_go` byte-for-byte including `err = 1`.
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
    // SAFETY: r <= d keeps src in dst; rules 1 & 3 cover esc and dst writes (SLACK >= 64).
    unsafe {
        if ml <= MAX_LEN {
            if r == 0 {
                // Degenerate zero-offset overlap (unreachable on valid streams): no-op copy.
            } else if r < 16 {
                let v = ld16(dst.sub(r));
                v128_store(dst.cast(), i8x16_swizzle(v, ld16(PERM0.0[r].as_ptr())));
                v128_store(
                    dst.add(16).cast(),
                    i8x16_swizzle(v, ld16(PERM1.0[r].as_ptr())),
                );
            } else {
                // 16 <= r < ml <= 32: first 16 bytes do not overlap; second 16 read from <= dst+16.
                let a = ld16(dst.sub(r));
                v128_store(dst.cast(), a);
                let b = ld16(dst.sub(r - 16));
                v128_store(dst.add(16).cast(), b);
            }
            return ml;
        }
        ml += *escp.add(*gi) as usize;
        *gi += 1;
        if r < MAX_LEN {
            *err = 1;
            let src = dst.sub(r);
            for j in 0..ml {
                *dst.add(j) = *src.add(j);
            }
        } else {
            let src = dst.sub(r);
            let mut j = 0;
            while j < ml {
                copy32(dst.add(j), src.add(j));
                j += 32;
            }
        }
        ml
    }
}

/// Runs one expanded operation; when `LOAD_RAW` is true, refreshes `*rw` from `rawp` at `pos`
/// (57+ valid bits, enough for two consecutive offsets since max `nb = 20`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn step_op<const DELTA: bool, const FLAT: bool, const LOAD_RAW: bool>(
    dst: *mut u8,
    lits: *const u8,
    rawp: *const u8,
    escp: *const u8,
    d: &mut usize,
    l: &mut usize,
    last: &mut usize,
    gi: &mut usize,
    pos: &mut usize,
    rw: &mut u64,
    err: &mut usize,
    ml_in: usize,
    mut ll: usize,
    sym: usize,
) {
    // SAFETY: caller checked c.readable() and keeps memory rules 1-4.
    unsafe {
        if LOAD_RAW {
            *rw = rawp.add(*pos >> 3).cast::<u64>().read_unaligned() >> (*pos & 7);
        }
        let ot = *OFF_TAB_WASM.get_unchecked(sym);
        let nb = ((ot >> 32) & 0xff) as usize;
        let o = (ot >> 40) as usize + ((*rw as u32 & ot as u32) as usize);
        *pos += nb;
        if LOAD_RAW {
            *rw >>= nb;
        }

        let cur_d = *d;
        let cur_l = *l;
        let (la, lb) = (ld16(lits.add(cur_l)), ld16(lits.add(cur_l + 16)));
        if DELTA {
            let r = if FLAT {
                (*last).max(MAX_LEN).min(cur_d)
            } else {
                (*last).min(cur_d)
            };
            if FLAT || r >= MAX_LEN {
                let rf = dst.add(cur_d - r);
                v128_store(dst.add(cur_d).cast(), i8x16_add(la, ld16(rf)));
                v128_store(dst.add(cur_d + 16).cast(), i8x16_add(lb, ld16(rf.add(16))));
            } else {
                store_delta_short(dst.add(cur_d), r, la, lb);
            }
        } else {
            v128_store(dst.add(cur_d).cast(), la);
            v128_store(dst.add(cur_d + 16).cast(), lb);
        }
        if ll > MAX_LEN {
            ll = copy_lit_long(dst.add(cur_d), lits.add(cur_l), escp, gi);
        }
        let nd = cur_d + ll;
        *l = cur_l + ll;
        if o != 0 {
            *last = o;
        }
        let mut ml = ml_in;
        if FLAT {
            let r = (*last).max(ml.min(MAX_LEN)).min(nd);
            let dp = dst.add(nd);
            let sp = dst.add(nd - r);
            copy32(dp, sp);
            if ml > MAX_LEN {
                ml = copy_match_long_flat(dp, sp, escp, gi);
            }
        } else {
            let r = (*last).min(nd);
            if ml <= MAX_LEN && r >= ml {
                copy32(dst.add(nd), dst.add(nd - r));
            } else {
                ml = copy_match_slow(dst.add(nd), r, ml, escp, gi, err);
            }
        }
        *d = nd + ml;
    }
}

/// Runs `n` operations in 8-token batches (2-op inner pairs sharing one 64-bit raw load).
///
/// # Safety
///
/// As for [`ExecFlatFn`](super::exec::ExecFlatFn); `pos` is 0 when `!FLAT`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn exec_loop<const DELTA: bool, const FLAT: bool>(
    dst: *mut u8,
    lits: *const u8,
    mut tokp: *const u8,
    mut llp: *const u8,
    mut offp: *const u8,
    rawp: *const u8,
    escp: *const u8,
    mut left: usize,
    mut pos: usize,
    st: &mut [usize; 4],
) {
    const ONES: u64 = 0x0101_0101_0101_0101;
    let (mut d, mut l, mut last) = (st[0], st[1], st[2]);
    let (mut gi, mut rw, mut err) = (0usize, 0u64, st[3]);
    // SAFETY: memory rule 3 guarantees tok is readable 7 bytes past last op, and ll/offc 8 bytes
    // past the values consumed before each batch.
    unsafe {
        while left >= 8 {
            let mut tw = tokp.cast::<u64>().read_unaligned();
            tokp = tokp.add(8);
            let mut lw = expand8((tw >> 1) & ONES, &mut llp);
            let mut sw = expand8(!tw & ONES, &mut offp);
            for _ in 0..4 {
                step_op::<DELTA, FLAT, true>(
                    dst,
                    lits,
                    rawp,
                    escp,
                    &mut d,
                    &mut l,
                    &mut last,
                    &mut gi,
                    &mut pos,
                    &mut rw,
                    &mut err,
                    (tw as u8 >> 2) as usize,
                    (lw as u8) as usize,
                    (sw as u8) as usize,
                );
                step_op::<DELTA, FLAT, false>(
                    dst,
                    lits,
                    rawp,
                    escp,
                    &mut d,
                    &mut l,
                    &mut last,
                    &mut gi,
                    &mut pos,
                    &mut rw,
                    &mut err,
                    ((tw >> 8) as u8 >> 2) as usize,
                    ((lw >> 8) as u8) as usize,
                    ((sw >> 8) as u8) as usize,
                );
                tw >>= 16;
                lw >>= 16;
                sw >>= 16;
            }
            left -= 8;
        }
        if left > 0 {
            let mut tw = tokp.cast::<u64>().read_unaligned();
            let mut lw = expand8((tw >> 1) & ONES, &mut llp);
            let mut sw = expand8(!tw & ONES, &mut offp);
            while left > 0 {
                step_op::<DELTA, FLAT, true>(
                    dst,
                    lits,
                    rawp,
                    escp,
                    &mut d,
                    &mut l,
                    &mut last,
                    &mut gi,
                    &mut pos,
                    &mut rw,
                    &mut err,
                    (tw as u8 >> 2) as usize,
                    (lw as u8) as usize,
                    (sw as u8) as usize,
                );
                tw >>= 8;
                lw >>= 8;
                sw >>= 8;
                left -= 1;
            }
        }
    }
    st[0] = d;
    st[1] = l;
    st[2] = last;
    st[3] = err;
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
