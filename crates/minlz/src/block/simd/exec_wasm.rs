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
