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

use core::mem::MaybeUninit;

use super::kernel::{
    KIND_BOTH, KIND_FLAT, KIND_FULL, KIND_LEAF_LEFT, R2S_LEN, Rec,
};
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
use super::kernel::{load64, store64};
use super::{ERR_CODE_LEN, ERR_KRAFT, ERR_NO_SYMBOLS, Error, MAX_CODE_LEN};

/// Decode-only view of [`Table`]: omits `lens` (256 B) and `s2r` (256 B) that decoding never
/// reads, shrinking each decoder cache slot by 512 bytes (~32% smaller cache footprint).
#[derive(Clone)]
pub(crate) struct DecodeTable {
    /// Rank to symbol, zero padded.
    pub(super) r2s: [u8; R2S_LEN],
    /// Pre-order schedule.
    pub(super) sched: [Rec; 255],
    /// 0 for an invalid table.
    pub(super) nsched: u16,
    /// Leaves; 2 for a single-symbol table.
    pub(super) nranks: u16,
}

impl Default for DecodeTable {
    fn default() -> Self {
        DecodeTable {
            r2s: [0; R2S_LEN],
            sched: [Rec::default(); 255],
            nsched: 0,
            nranks: 0,
        }
    }
}

impl DecodeTable {
    #[inline]
    pub(crate) fn valid(&self) -> bool {
        self.nsched != 0
    }

    pub(crate) fn set_lengths_simd(&mut self, lens: &[u8; 256]) -> Result<(), Error> {
        self.nsched = 0;
        if any_len_ge_16(lens) {
            return Err(ERR_CODE_LEN);
        }
        build_core(
            &mut self.r2s,
            &mut self.sched,
            &mut self.nsched,
            &mut self.nranks,
            None,
            lens,
            true,
        )
    }
}

/// Code lengths and the coding tree derived from them. The tree is a pure function of the
/// lengths, so encoder and decoder agree on it.
///
/// The default value is invalid. A built Table may be cloned and shared by many Encoders
/// and Decoders.
#[derive(Clone, Debug)]
pub struct Table {
    pub(super) lens: [u8; 256],
    /// Symbol to rank; 0xFF for unused symbols when nranks < 256.
    pub(super) s2r: [u8; 256],
    /// Rank to symbol, zero padded.
    pub(super) r2s: [u8; R2S_LEN],
    /// Pre-order schedule.
    pub(super) sched: [Rec; 255],
    /// 0 for an invalid table.
    pub(super) nsched: u16,
    /// Leaves; 2 for a single-symbol table.
    pub(super) nranks: u16,
}

impl Default for Table {
    fn default() -> Self {
        Table {
            lens: [0; 256],
            s2r: [0; 256],
            r2s: [0; R2S_LEN],
            sched: [Rec::default(); 255],
            nsched: 0,
            nranks: 0,
        }
    }
}

/// 2^bit same-length symbols under one subtree root at depth.
#[derive(Clone, Copy, Default)]
struct Chunk {
    depth: u8,
    bit: u8,
    idx: u8,
}

/// An internal node of the build walk, waiting for its right child.
#[derive(Clone, Copy, Default)]
struct Open {
    this: u16,
    lrank: u16,
    rrec: u16,
    rrank: u16,
    depth: u8,
    right: bool,
}

/// Reports whether any byte in `lens` has a high nibble set (`>= 16`).
#[inline(always)]
fn any_len_ge_16(lens: &[u8; 256]) -> bool {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        use core::arch::wasm32::{u8x16_splat, v128_and, v128_any_true, v128_load, v128_or};
        let p = lens.as_ptr();
        // SAFETY: lens has 256 bytes = 16 * 16 bytes.
        unsafe {
            let mut acc = v128_load(p.cast());
            for i in 1..16 {
                acc = v128_or(acc, v128_load(p.add(16 * i).cast()));
            }
            v128_any_true(v128_and(acc, u8x16_splat(0xF0)))
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    {
        let or = lens
            .as_chunks::<8>()
            .0
            .iter()
            .fold(0, |a, c| a | load64(c, 0));
        or & 0xF0F0F0F0F0F0F0F0 != 0
    }
}

impl Table {
    /// Builds the table from code lengths, which must be 0..=[`MAX_CODE_LEN`] and form a
    /// complete prefix code. A lone used symbol may have any length 1..=MAX_CODE_LEN.
    /// On error the table is invalid.
    pub fn set_lengths(&mut self, lens: &[u8; 256]) -> Result<(), Error> {
        // Neighboring blocks of one kind of record split their symbols the same way, so the
        // schedule is often already the one asked for: a 256-byte compare is a small fraction
        // of a build, and the table is a pure function of the lengths.
        if self.nsched != 0 && self.lens == *lens {
            return Ok(());
        }
        self.nsched = 0;
        if any_len_ge_16(lens) {
            return Err(ERR_CODE_LEN);
        }
        self.lens = *lens;
        self.build_inner(lens, true, false)
    }

    /// Variant of [`Table::set_lengths`] for the MinLZ SIMD decoder: rejects a lone symbol
    /// whose length is not 1 (avoiding a separate `used`/`sum` scan in the caller), and skips
    /// populating `s2r` and `self.lens` when `build_s2r` is false.
    pub(crate) fn set_lengths_simd(
        &mut self,
        lens: &[u8; 256],
        build_s2r: bool,
    ) -> Result<(), Error> {
        self.nsched = 0;
        if any_len_ge_16(lens) {
            return Err(ERR_CODE_LEN);
        }
        if build_s2r {
            self.lens = *lens;
        }
        self.build_inner(lens, build_s2r, true)
    }

    /// Reports whether the table is built.
    #[inline]
    pub fn valid(&self) -> bool {
        self.nsched != 0
    }

    /// Returns the code lengths.
    #[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
    pub fn lens(&self) -> &[u8; 256] {
        &self.lens
    }

    /// Returns the schedule records.
    #[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
    pub fn recs(&self) -> &[Rec] {
        &self.sched[..usize::from(self.nsched)]
    }

    /// Returns the zero padded rank-to-symbol table.
    #[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
    pub fn r2s(&self) -> &[u8; R2S_LEN] {
        &self.r2s
    }

    /// Returns the symbol-to-rank table; 0xFF for unused symbols when there are fewer
    /// than 256 ranks.
    #[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
    pub fn s2r(&self) -> &[u8; 256] {
        &self.s2r
    }

    /// Returns the number of ranks (leaves); 2 for a single-symbol table.
    #[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
    pub fn nranks(&self) -> usize {
        usize::from(self.nranks)
    }

    /// Returns the encoded size of a block with `h`, the counts of symbols 0 to h.len()-1,
    /// at most 256, which must sum to 1..=[`MAX_BLOCK_SIZE`](super::MAX_BLOCK_SIZE).
    /// It returns `None` if the table is not built or a counted symbol has no code.
    pub fn block_size(&self, h: &[u64]) -> Option<usize> {
        if !self.valid() {
            return None;
        }
        // Every record codes a range of ranks, so prefix sums of the rank counts give the
        // symbol count of each node. Counts sum to at most MAX_BLOCK_SIZE (65535), so u32
        // halves the stack zeroing and uses native 32-bit ops on wasm32.
        let nr = usize::from(self.nranks);
        let mut cum = [MaybeUninit::<u32>::uninit(); 260];
        // SAFETY: cum[..nr + 1] is zeroed before any read/update; nr <= 256 so (nr + 4) <= 260.
        let c: &mut [u32] = unsafe {
            let p = cum.as_mut_ptr().cast::<u32>();
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
            {
                use core::arch::wasm32::{i32x4_splat, v128_store};
                let z = i32x4_splat(0);
                let mut i = 0;
                while i <= nr {
                    v128_store(p.add(i).cast(), z);
                    i += 4;
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
            core::ptr::write_bytes(p, 0, nr + 1);
            core::slice::from_raw_parts_mut(p, nr + 1)
        };
        let n_h = h.len();
        debug_assert!(n_h <= 256);
        // SAFETY: n_h <= 256 == self.lens.len() == self.s2r.len(); whenever lens[s] != 0 in a
        // valid Table, s2r[s] < nr so s2r[s] + 1 <= nr < c.len().
        unsafe {
            let lp = self.lens.as_ptr();
            let sp = self.s2r.as_ptr();
            let cp = c.as_mut_ptr();
            let hp = h.as_ptr();
            for s in 0..n_h {
                let f = *hp.add(s);
                if f != 0 {
                    if *lp.add(s) == 0 {
                        return None;
                    }
                    let slot = cp.add(usize::from(*sp.add(s)) + 1);
                    *slot += f as u32;
                }
            }
            let mut acc = 0u32;
            for r in 1..=nr {
                acc += *cp.add(r);
                *cp.add(r) = acc;
            }
        }
        Some(self.node_size(c, 0, 0, nr))
    }

    /// Branch-free variant of [`Table::block_size`] when the caller already verified via `cost`
    /// that `self.valid()` holds and every symbol with `h[s] != 0` has a code in `self`.
    /// Unused symbols (`s2r[s] == 0xFF`) have `h[s] == 0`, so accumulating into `cum[256]` is a
    /// safe no-op without per-symbol `if f != 0` branch mispredictions or `lens` loads.
    pub(crate) fn block_size_checked(&self, h: &[u64]) -> usize {
        debug_assert!(self.valid() && h.len() <= 256);
        let nr = usize::from(self.nranks);
        let mut cum = [MaybeUninit::<u32>::uninit(); 260];
        // SAFETY: `cum[..nr + 1]` and `cum[256]` are zeroed before any read/update; `nr <= 256`.
        let c: &mut [u32] = unsafe {
            let p = cum.as_mut_ptr().cast::<u32>();
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
            {
                use core::arch::wasm32::{i32x4_splat, v128_store};
                let z = i32x4_splat(0);
                let mut i = 0;
                while i <= nr {
                    v128_store(p.add(i).cast(), z);
                    i += 4;
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
            core::ptr::write_bytes(p, 0, nr + 1);
            *p.add(256) = 0;
            let sp = self.s2r.as_ptr();
            let hp = h.as_ptr();
            let n_h = h.len();
            let mut s = 0usize;
            while s + 4 <= n_h {
                *p.add(usize::from(*sp.add(s)) + 1) += *hp.add(s) as u32;
                *p.add(usize::from(*sp.add(s + 1)) + 1) += *hp.add(s + 1) as u32;
                *p.add(usize::from(*sp.add(s + 2)) + 1) += *hp.add(s + 2) as u32;
                *p.add(usize::from(*sp.add(s + 3)) + 1) += *hp.add(s + 3) as u32;
                s += 4;
            }
            while s < n_h {
                *p.add(usize::from(*sp.add(s)) + 1) += *hp.add(s) as u32;
                s += 1;
            }
            let mut acc = 0u32;
            for r in 1..=nr {
                acc += *p.add(r);
                *p.add(r) = acc;
            }
            core::slice::from_raw_parts_mut(p, nr + 1)
        };
        self.node_size(c, 0, 0, nr)
    }

    /// Returns the size of the regions the encoder walk writes for record rec, which codes
    /// the ranks lo..hi-1. Loops iteratively down `KIND_LEAF_LEFT` spines and right tails.
    fn node_size(&self, cum: &[u32], mut rec: usize, mut lo: usize, hi: usize) -> usize {
        let mut total = 0usize;
        loop {
            let n = (cum[hi] - cum[lo]) as usize;
            if n == 0 {
                return total;
            }
            let r = self.sched[rec];
            let bm = (n + 7) >> 3;
            match r.kind() {
                KIND_FLAT => return total + ((n * usize::from(r.flat_depth()) + 7) >> 3),
                KIND_BOTH => return total + bm,
                KIND_LEAF_LEFT => {
                    total += 2 + bm;
                    rec += 1;
                    lo += 1;
                }
                _ => {
                    let mid = usize::from(r.param) + 1;
                    total += 2 + bm;
                    if cum[mid] != cum[lo] {
                        total += self.node_size(cum, rec + 1, lo, mid);
                    }
                    rec += usize::from(r.right);
                    lo = mid;
                }
            }
        }
    }

    /// Ports upstream `pivco_build_decode_core` and the tail of `pivco_build_codec_table`
    /// (`src/huffman_table.c`) on the lengths `l`, which must all be below 16.
    fn build_inner(
        &mut self,
        l: &[u8; 256],
        build_s2r: bool,
        single_len1: bool,
    ) -> Result<(), Error> {
        build_core(
            &mut self.r2s,
            &mut self.sched,
            &mut self.nsched,
            &mut self.nranks,
            if build_s2r { Some(&mut self.s2r) } else { None },
            l,
            single_len1,
        )
    }
}

/// Shared schedule/rank-table builder used by both [`Table`] and decode-only [`DecodeTable`].
fn build_core(
    r2s: &mut [u8; R2S_LEN],
    sched: &mut [Rec; 255],
    nsched: &mut u16,
    nranks: &mut u16,
    mut s2r_opt: Option<&mut [u8; 256]>,
    l: &[u8; 256],
    single_len1: bool,
) -> Result<(), Error> {
    let build_s2r = s2r_opt.is_some();
        // uses 4 quarters): neighboring symbols often share a length, and every counter or
        // cursor update waits for the previous one of its segment and length.
        // The segments only span the symbols up to the last 8 with a length: small alphabets
        // leave the rest 0, and symbols of length 0 are never placed.
        let lp = l.as_ptr();
        let mut q = 32usize;
        // SAFETY: `8 * q - 8` stays inside `0..256` while `q > 1`.
        unsafe {
            while q > 1 && lp.add(8 * q - 8).cast::<u64>().read_unaligned() == 0 {
                q -= 1;
            }
        }
        let mut h = [[0u8; 16]; 8];
        let hp = h.as_mut_ptr().cast::<u8>();
        // SAFETY: 8 * q <= 256 = l.len(), so s * q + i < 256; each bucket index is masked `& 15`
        // so `s * 16 + bucket < 128`.
        unsafe {
            let (p0, p1, p2, p3) = (lp, lp.add(q), lp.add(2 * q), lp.add(3 * q));
            let (p4, p5, p6, p7) = (lp.add(4 * q), lp.add(5 * q), lp.add(6 * q), lp.add(7 * q));
            for i in 0..q {
                *hp.add(usize::from(*p0.add(i) & 15)) += 1;
                *hp.add(16 + usize::from(*p1.add(i) & 15)) += 1;
                *hp.add(32 + usize::from(*p2.add(i) & 15)) += 1;
                *hp.add(48 + usize::from(*p3.add(i) & 15)) += 1;
                *hp.add(64 + usize::from(*p4.add(i) & 15)) += 1;
                *hp.add(80 + usize::from(*p5.add(i) & 15)) += 1;
                *hp.add(96 + usize::from(*p6.add(i) & 15)) += 1;
                *hp.add(112 + usize::from(*p7.add(i) & 15)) += 1;
            }
            // The symbols past the segments have length 0.
            *hp = (*hp).wrapping_add((256 - 8 * q) as u8);
        }
        let mut count = [0u16; 16];
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
        {
            use core::arch::wasm32::{
                i16x8_add, u16x8_extend_high_u8x16, u16x8_extend_low_u8x16, v128_load, v128_store,
            };
            // SAFETY: `h` is 8 * 16 bytes; `count` is 16 * 2 bytes (2 v128s).
            // Each segment count is <= 32 except `h[0][0]` which may reach 248 + 8 = 256 (wraps u8
            // only if all 256 lengths are 0 -> caught below since `n == 0` anyway!).
            unsafe {
                let mut lo = u16x8_extend_low_u8x16(v128_load(hp.cast()));
                let mut hi = u16x8_extend_high_u8x16(v128_load(hp.cast()));
                for s in 1..8 {
                    let v = v128_load(hp.add(16 * s).cast());
                    lo = i16x8_add(lo, u16x8_extend_low_u8x16(v));
                    hi = i16x8_add(hi, u16x8_extend_high_u8x16(v));
                }
                v128_store(count.as_mut_ptr().cast(), lo);
                v128_store(count.as_mut_ptr().add(8).cast(), hi);
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
        {
            for ln in 0..16 {
                count[ln] = (u16::from(h[0][ln])
                    + u16::from(h[1][ln])
                    + u16::from(h[2][ln])
                    + u16::from(h[3][ln])
                    + u16::from(h[4][ln])
                    + u16::from(h[5][ln])
                    + u16::from(h[6][ln])
                    + u16::from(h[7][ln])) as u16;
            }
        }
        let mut base = [0u8; 16]; // first item of each length
        let (mut n, mut kraft) = (0usize, 0usize);
        for ln in 1..=MAX_CODE_LEN {
            let c = usize::from(count[ln]);
            base[ln] = n as u8;
            n += c;
            kraft += c << (MAX_CODE_LEN - ln);
        }
        if count[12] | count[13] | count[14] | count[15] != 0 {
            return Err(ERR_CODE_LEN); // lengths 12..15
        }
        if n == 0 {
            return Err(ERR_NO_SYMBOLS);
        }
        if n == 1 {
            if single_len1 && count[1] != 1 {
                return Err(ERR_CODE_LEN);
            }
            // Find the lone used symbol without building `cur`/`items`.
            let mut s = 0u8;
            // SAFETY: 8 * q <= 256 = l.len().
            unsafe {
                for i in 0..8 * q {
                    if *lp.add(i) != 0 {
                        s = i as u8;
                        break;
                    }
                }
            }
            if let Some(s2r) = s2r_opt.as_deref_mut() {
                *s2r = [0xFF; 256];
                s2r[usize::from(s)] = 0;
                *r2s = [0; R2S_LEN];
            } else {
                r2s[..64].fill(0);
            }
            sched[0] = Rec {
                op: KIND_BOTH,
                param: 0,
                right: 0,
            };
            r2s[0] = s;
            r2s[1] = s;
            (*nranks, *nsched) = (2, 1);
            return Ok(());
        }
        if kraft != 1 << MAX_CODE_LEN {
            return Err(ERR_KRAFT);
        }

        // Cursors into items: per length in ascending symbol order, unused symbols last.
        // Segment k's cursors are base plus the counts of segments 0..k-1, added bytewise.
        let mut cur: MaybeUninit<[[u8; 16]; 8]> = MaybeUninit::uninit();
        let cp = cur.as_mut_ptr().cast::<u8>();
        // SAFETY: every byte of cur[0..8] is written before cur is read below.
        unsafe {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
            {
                use core::arch::wasm32::{i8x16_add, v128_load, v128_store};
                base[0] = n as u8;
                let mut b = v128_load(base.as_ptr().cast());
                for k in 0..8 {
                    v128_store(cp.add(16 * k).cast(), b);
                    b = i8x16_add(b, v128_load(hp.add(16 * k).cast()));
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
            {
                let (mut b0, mut b1, mut z) = (load64(&base, 0), load64(&base, 8), n as u8);
                let c16 = cur.as_mut_ptr().cast::<[u8; 16]>();
                for (k, hk) in h.iter().enumerate() {
                    let c = &mut *c16.add(k);
                    store64(c, 0, b0);
                    store64(c, 8, b1);
                    c[0] = z;
                    z = z.wrapping_add(hk[0]);
                    b0 = b0.wrapping_add(load64(hk, 0));
                    b1 = b1.wrapping_add(load64(hk, 8));
                }
            }
        }
        let mut items: [MaybeUninit<u8>; 256] = [MaybeUninit::uninit(); 256];
        let ip = items.as_mut_ptr().cast::<u8>();
        // SAFETY: 8 * q <= 256, every cursor index is masked `& 15` (< 128), and every cursor byte
        // is < 256 so `ip.add(pa)` is in bounds. Every slot in items[..n] is written.
        unsafe {
            let (p0, p1, p2, p3) = (lp, lp.add(q), lp.add(2 * q), lp.add(3 * q));
            let (p4, p5, p6, p7) = (lp.add(4 * q), lp.add(5 * q), lp.add(6 * q), lp.add(7 * q));
            for i in 0..q {
                let (a, b, c, d) = (
                    usize::from(*p0.add(i) & 15),
                    16 + usize::from(*p1.add(i) & 15),
                    32 + usize::from(*p2.add(i) & 15),
                    48 + usize::from(*p3.add(i) & 15),
                );
                let (pa, pb, pc, pd) = (*cp.add(a), *cp.add(b), *cp.add(c), *cp.add(d));
                *ip.add(usize::from(pa)) = i as u8;
                *ip.add(usize::from(pb)) = (q + i) as u8;
                *ip.add(usize::from(pc)) = (2 * q + i) as u8;
                *ip.add(usize::from(pd)) = (3 * q + i) as u8;
                *cp.add(a) = pa.wrapping_add(1);
                *cp.add(b) = pb.wrapping_add(1);
                *cp.add(c) = pc.wrapping_add(1);
                *cp.add(d) = pd.wrapping_add(1);
                let (a, b, c, d) = (
                    64 + usize::from(*p4.add(i) & 15),
                    80 + usize::from(*p5.add(i) & 15),
                    96 + usize::from(*p6.add(i) & 15),
                    112 + usize::from(*p7.add(i) & 15),
                );
                let (pa, pb, pc, pd) = (*cp.add(a), *cp.add(b), *cp.add(c), *cp.add(d));
                *ip.add(usize::from(pa)) = (4 * q + i) as u8;
                *ip.add(usize::from(pb)) = (5 * q + i) as u8;
                *ip.add(usize::from(pc)) = (6 * q + i) as u8;
                *ip.add(usize::from(pd)) = (7 * q + i) as u8;
                *cp.add(a) = pa.wrapping_add(1);
                *cp.add(b) = pb.wrapping_add(1);
                *cp.add(c) = pc.wrapping_add(1);
                *cp.add(d) = pd.wrapping_add(1);
            }
        }
        // SAFETY: items[..n] was initialized by the n used symbols above.
        let items: &[u8] = unsafe { core::slice::from_raw_parts(ip, n) };

        if let Some(s2r) = s2r_opt.as_deref_mut() {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
            {
                use core::arch::wasm32::{i8x16_splat, v128_store};
                let ff = i8x16_splat(-1);
                let p = s2r.as_mut_ptr();
                // SAFETY: s2r has 256 bytes = 16 * 16 bytes.
                unsafe {
                    for i in 0..16 {
                        v128_store(p.add(16 * i).cast(), ff);
                    }
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
            {
                *s2r = [0xFF; 256];
            }
        }

        // Each length splits into chunks by the set bits of its count, largest first,
        // taking that length's symbols in order. A count of at most 256 has at most 8 set bits.
        let mut chunks: [MaybeUninit<Chunk>; MAX_CODE_LEN * 8] =
            [MaybeUninit::uninit(); MAX_CODE_LEN * 8];
        let (mut nc, mut idx) = (0usize, 0usize);
        for ln in 1..=MAX_CODE_LEN as u8 {
            let mut c = count[usize::from(ln)];
            while c != 0 {
                let b = (15 - c.leading_zeros()) as u8;
                let d = if b > 0 { ln - b } else { ln };
                // SAFETY: each length contributes at most 8 chunks, so nc < MAX_CODE_LEN * 8.
                unsafe {
                    chunks.get_unchecked_mut(nc).write(Chunk {
                        depth: d,
                        bit: b,
                        idx: idx as u8,
                    });
                }
                nc += 1;
                idx += 1 << b;
                c &= !(1 << b);
            }
        }
        // SAFETY: chunks[..nc] was just initialized.
        let chunks: &mut [Chunk] =
            unsafe { core::slice::from_raw_parts_mut(chunks.as_mut_ptr().cast(), nc) };
        // Stable sort by depth; generation order is already nearly sorted.
        let chp = chunks.as_mut_ptr();
        // SAFETY: `i < nc` and `j <= i < nc`, so every `chp.add(...)` is in bounds.
        unsafe {
            for i in 1..nc {
                let x = *chp.add(i);
                let mut j = i;
                while j > 0 && (*chp.add(j - 1)).depth > x.depth {
                    *chp.add(j) = *chp.add(j - 1);
                    j -= 1;
                }
                *chp.add(j) = x;
            }
        }

        // C dc_gen as a loop: a pre-order walk over the depth-sorted chunks, where each
        // open internal node waits on the stack for its right child. A complete code
        // guarantees that the next chunk is never shallower than the current node.
        let mut stack: [MaybeUninit<Open>; MAX_CODE_LEN] = [MaybeUninit::uninit(); MAX_CODE_LEN];
        let (mut sp, mut nrec, mut rank, mut depth) = (0usize, 0usize, 0usize, 0u8);
        let r2s_p = r2s.as_mut_ptr();
        let sched_p = sched.as_mut_ptr();
        let s2r_p = s2r_opt
            .as_deref_mut()
            .map_or(core::ptr::null_mut(), |s| s.as_mut_ptr());
        // SAFETY: a valid complete code of <= 256 symbols has depth <= MAX_CODE_LEN,
        // nrec <= 255, rank <= 256, and every chunk slice lies inside items[..n].
        unsafe {
            for c in chunks.iter() {
                while depth < c.depth {
                    stack.get_unchecked_mut(sp).write(Open {
                        this: nrec as u16,
                        lrank: rank as u16,
                        rrec: 0,
                        rrank: 0,
                        depth,
                        right: false,
                    });
                    sp += 1;
                    nrec += 1;
                    depth += 1;
                }
                if c.bit == 0 {
                    let s = *items.get_unchecked(usize::from(c.idx)); // a leaf has no record
                    *r2s_p.add(rank) = s;
                    if build_s2r {
                        *s2r_p.add(usize::from(s)) = rank as u8;
                    }
                    rank += 1;
                } else {
                    let op = if c.bit > 1 {
                        KIND_FLAT | c.bit << 2
                    } else {
                        KIND_BOTH
                    };
                    *sched_p.add(nrec) = Rec {
                        op,
                        param: rank as u8,
                        right: 0,
                    };
                    nrec += 1;
                    let clen = 1usize << c.bit;
                    let src = items.as_ptr().add(usize::from(c.idx));
                    let dst = r2s_p.add(rank);
                    // Power-of-two chunk copy (clen in {2,4,8,16,32,64,128}): avoids V8 TurboFan
                    // emitting a C++ `wasm_memory_copy` runtime call on every chunk.
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
                    {
                        use core::arch::wasm32::{v128_load, v128_store};
                        match clen {
                            2 => dst
                                .cast::<u16>()
                                .write_unaligned(src.cast::<u16>().read_unaligned()),
                            4 => dst
                                .cast::<u32>()
                                .write_unaligned(src.cast::<u32>().read_unaligned()),
                            8 => dst
                                .cast::<u64>()
                                .write_unaligned(src.cast::<u64>().read_unaligned()),
                            _ => {
                                let mut j = 0;
                                while j < clen {
                                    v128_store(dst.add(j).cast(), v128_load(src.add(j).cast()));
                                    j += 16;
                                }
                            }
                        }
                    }
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
                    core::ptr::copy_nonoverlapping(src, dst, clen);
                    if build_s2r {
                        for i in 0..clen {
                            *s2r_p.add(usize::from(*src.add(i))) = (rank + i) as u8;
                        }
                    }
                    rank += clen;
                }
                while sp > 0 {
                    let f = stack.get_unchecked_mut(sp - 1).assume_init_mut();
                    if !f.right {
                        (f.right, f.rrec, f.rrank) = (true, nrec as u16, rank as u16);
                        depth = f.depth + 1;
                        break;
                    }
                    // Only a left child can be a lone leaf: depth d's only singleton chunk is
                    // length d's bit-0 chunk, which sorts first among depth-d chunks.
                    let op = if f.rrec == f.this + 1 && f.rrank == f.lrank + 1 {
                        KIND_LEAF_LEFT
                    } else {
                        KIND_FULL
                    };
                    *sched_p.add(usize::from(f.this)) = Rec {
                        op,
                        param: (f.rrank - 1) as u8,
                        right: (f.rrec - f.this) as u8,
                    };
                    sp -= 1;
                }
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
        {
            use core::arch::wasm32::{i8x16_splat, v128_store};
            let z = i8x16_splat(0);
            // SAFETY: `rank <= 256` and `R2S_LEN == 320 == 256 + 64`, so `rank + 64 <= R2S_LEN`.
            unsafe {
                if !build_s2r {
                    let p = r2s_p.add(rank);
                    v128_store(p.cast(), z);
                    v128_store(p.add(16).cast(), z);
                    v128_store(p.add(32).cast(), z);
                    v128_store(p.add(48).cast(), z);
                } else {
                    let mut p = r2s_p.add(rank);
                    let end = r2s_p.add(R2S_LEN);
                    while p.add(16) <= end {
                        v128_store(p.cast(), z);
                        p = p.add(16);
                    }
                    while p < end {
                        *p = 0;
                        p = p.add(1);
                    }
                }
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
        if build_s2r {
            r2s[rank..].fill(0);
        } else {
            r2s[rank..(rank + 64).min(R2S_LEN)].fill(0);
        }
        (*nranks, *nsched) = (rank as u16, nrec as u16);
        Ok(())
}
