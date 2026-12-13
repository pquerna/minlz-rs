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

use super::kernel::{HIST_SCRATCH, KIND_BOTH, KIND_FLAT, KIND_LEAF_LEFT, RANK_SLACK, Tier};
use super::{Error, MAX_BLOCK_SIZE, MAX_CODE_LEN, Table};

/// One bitmap staging slot per depth of internal nodes, 0..MAX_CODE_LEN.
const STAGE_SLOTS: usize = MAX_CODE_LEN;

/// The shortest input that [`Encoder::histogram`] counts with a kernel: a plain loop beats
/// the kernels' fixed cost below it.
pub(super) const HIST_DIRECT: usize = 512;

// Right ranks stack up along a path through the nodes that write them, FULL and LEAF_LEFT,
// which are at most MAX_CODE_LEN-2 deep: at most n per node.
const RS: usize = MAX_BLOCK_SIZE + RANK_SLACK;
const TS: usize = (MAX_CODE_LEN - 1) * MAX_BLOCK_SIZE + RANK_SLACK;
const BS: usize = MAX_BLOCK_SIZE.div_ceil(8) + RANK_SLACK;

/// The alignment of the coders' scratch, as Go's page-aligned allocations: the vector
/// kernels' 32-byte accesses otherwise split cache lines, which made AVX2 blocks up to
/// 1.5x slower.
pub(super) const SCRATCH_ALIGN: usize = 64;

/// Codes blocks. The default value is ready to use and allocates its scratch, sized for
/// [`MAX_BLOCK_SIZE`], on first use.
#[derive(Default)]
pub struct Encoder {
    pub(super) tier: Tier,
    /// Set by the test and benchmark tier pins, which a per-block re-read must not undo.
    pinned: bool,
    /// Gather output and root partition input, then the right-child ranks of the walk,
    /// then the bitmap staging slots; empty until first use.
    slab: Vec<u8>,
    /// Cached `SCRATCH_ALIGN` offset inside `slab`.
    slab_off: usize,
    pub(super) hscratch: Vec<u8>,
}

impl Encoder {
    /// Returns an Encoder with its scratch allocated that runs the kernels of `tier`; for
    /// tests and benchmarks.
    #[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
    pub fn with_tier(tier: Tier) -> Self {
        let mut e = Self::default();
        e.setup();
        e.tier = tier;
        e.pinned = true;
        e
    }

    fn setup(&mut self) {
        // The tier is re-read per block: `cpu::disable` and `cpu::force_generic` change it, and a
        // cached tier would keep the kernels it took on first use. A pinned tier must hold.
        if !self.pinned {
            self.tier = Tier::best();
        }
        if !self.slab.is_empty() {
            return;
        }
        self.slab = vec![0; RS + TS + STAGE_SLOTS * BS + SCRATCH_ALIGN];
        self.slab_off = self
            .slab
            .as_ptr()
            .align_offset(SCRATCH_ALIGN)
            .min(SCRATCH_ALIGN);
    }

    /// Adds the byte counts of `src` to `hist`.
    pub fn histogram(&mut self, hist: &mut [u64; 256], src: &[u8]) {
        if src.len() < HIST_DIRECT {
            for &b in src {
                let h = &mut hist[usize::from(b)];
                *h = h.wrapping_add(1);
            }
            return;
        }
        self.setup();
        if !self.tier.hist_uses_scratch() && src.len() <= u16::MAX as usize {
            histogram_u16(hist, src);
            return;
        }
        if self.hscratch.is_empty() && self.tier.hist_uses_scratch() {
            self.hscratch = vec![0; HIST_SCRATCH];
        }
        // The kernels count in u32.
        for s in src.chunks(u32::MAX as usize) {
            let mut c = [0u32; 256];
            self.tier.histogram(&mut c, s, &mut self.hscratch);
            for (h, &v) in hist.iter_mut().zip(&c) {
                *h = h.wrapping_add(u64::from(v));
            }
        }
    }

    /// Sets `hist[..syms]` to the byte counts of `src` (whose values must be `< syms`).
    /// Avoids pre-zeroing `hist[..syms]` and skips merging `syms..256` on the common `u16` path.
    pub(crate) fn histogram_set(&mut self, hist: &mut [u64; 256], src: &[u8], syms: usize) {
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        if src.len() <= u16::MAX as usize {
            if syms <= 64 && src.len() >= 128 {
                histogram_set_u16::<64>(hist, src, syms);
                return;
            }
            if src.len() >= 384 {
                histogram_set_u16::<256>(hist, src, syms);
                return;
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
            {
                use core::arch::wasm32::{i8x16_splat, v128_store};
                let z = i8x16_splat(0);
                let hp = hist.as_mut_ptr();
                let mut i = 0usize;
                // SAFETY: `syms <= 256 == hist.len()`, each `v128_store` zeroes two `u64`s.
                unsafe {
                    while i + 2 <= syms {
                        v128_store(hp.add(i).cast(), z);
                        i += 2;
                    }
                    if i < syms {
                        *hp.add(i) = 0;
                    }
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
            hist[..syms].fill(0);
            let (chunks, rest) = src.as_chunks::<4>();
            for s in chunks {
                hist[usize::from(s[0])] += 1;
                hist[usize::from(s[1])] += 1;
                hist[usize::from(s[2])] += 1;
                hist[usize::from(s[3])] += 1;
            }
            for &b in rest {
                hist[usize::from(b)] += 1;
            }
            return;
        }
        self.setup();
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if !self.tier.hist_uses_scratch() && src.len() <= u16::MAX as usize {
            if syms <= 64 && src.len() >= 128 {
                histogram_set_u16::<64>(hist, src, syms);
                return;
            }
            if src.len() >= 384 {
                histogram_set_u16::<256>(hist, src, syms);
                return;
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
            {
                use core::arch::wasm32::{i8x16_splat, v128_store};
                let z = i8x16_splat(0);
                let hp = hist.as_mut_ptr();
                let mut i = 0usize;
                // SAFETY: `syms <= 256 == hist.len()`, each `v128_store` zeroes two `u64`s.
                unsafe {
                    while i + 2 <= syms {
                        v128_store(hp.add(i).cast(), z);
                        i += 2;
                    }
                    if i < syms {
                        *hp.add(i) = 0;
                    }
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
            hist[..syms].fill(0);
            let (chunks, rest) = src.as_chunks::<4>();
            for s in chunks {
                hist[usize::from(s[0])] += 1;
                hist[usize::from(s[1])] += 1;
                hist[usize::from(s[2])] += 1;
                hist[usize::from(s[3])] += 1;
            }
            for &b in rest {
                hist[usize::from(b)] += 1;
            }
            return;
        }
        hist[..syms].fill(0);
        self.histogram(hist, src);
    }

    /// Writes the block that codes `src` with `t` to `dst`, which must be exactly
    /// [`Table::block_size`] of the symbol counts of `src`; it panics if it is not.
    ///
    /// It returns [`Error::BlockSize`] unless 1 <= src.len() <= [`MAX_BLOCK_SIZE`],
    /// [`Error::InvalidTable`] if `t` is not built and [`Error::SymbolNotInTable`] if `src`
    /// has a symbol without a code.
    pub fn encode(&mut self, dst: &mut [u8], src: &[u8], t: &Table) -> Result<(), Error> {
        let n = src.len();
        if n == 0 || n > MAX_BLOCK_SIZE {
            return Err(Error::BlockSize);
        }
        if !t.valid() {
            return Err(Error::InvalidTable);
        }
        self.setup();
        let tier = self.tier;
        let off = self.slab_off;
        let (ranks, rest) = self.slab[off..].split_at_mut(RS);
        let (tmp, stage) = rest.split_at_mut(TS);
        // Unused symbols map to rank 0xFF, which is a real rank only in a full table.
        if tier.gather(ranks, src, &t.s2r) == 0xFF && t.nranks < 256 {
            return Err(Error::SymbolNotInTable);
        }
        let mut w = EncWalk {
            tier,
            t,
            stage,
            out: dst,
            pos: 0,
        };
        w.node(0, &mut ranks[..n], tmp, 0);
        assert!(w.pos == w.out.len(), "pivco: dst is not the block size");
        Ok(())
    }

    /// Like [`Encoder::encode`], when the caller has already verified via [`Table::block_size`]
    /// that `t` is valid, `1 <= src.len() <= MAX_BLOCK_SIZE`, and every byte of `src` is `< syms`
    /// and has a code in `t`. Skips the per-byte `max` check during gather on wasm/generic.
    pub(crate) fn encode_checked(&mut self, dst: &mut [u8], src: &[u8], t: &Table, syms: usize) {
        let n = src.len();
        debug_assert!(n > 0 && n <= MAX_BLOCK_SIZE && t.valid());
        self.setup();
        let tier = self.tier;
        let off = self.slab_off;
        let (ranks, rest) = self.slab[off..].split_at_mut(RS);
        let (tmp, stage) = rest.split_at_mut(TS);
        match tier {
            Tier::Wasm | Tier::Generic => gather_no_max(ranks, src, &t.s2r, syms, tier),
            _ => {
                let _ = tier.gather(ranks, src, &t.s2r);
            }
        }
        let mut w = EncWalk {
            tier,
            t,
            stage,
            out: dst,
            pos: 0,
        };
        w.node(0, &mut ranks[..n], tmp, 0);
        debug_assert_eq!(w.pos, w.out.len(), "pivco: dst is not the block size");
    }
}

/// Fast symbol-to-rank gather without tracking the maximum rank (for callers that already
/// verified every symbol in `src` has a code). Uses 3-row `i8x16_swizzle` on wasm32 SIMD128
/// when `syms <= 48` (e.g. `LL`), and 8x-unrolled unchecked loads otherwise.
fn gather_no_max(ranks: &mut [u8], src: &[u8], s2r: &[u8; 256], syms: usize, tier: Tier) {
    let n = src.len();
    let (mut rp, mut sp) = (ranks.as_mut_ptr(), src.as_ptr());
    let mut i = 0usize;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    if tier == Tier::Wasm && syms <= 48 {
        use core::arch::wasm32::{
            i8x16_sub, i8x16_swizzle, u8x16_splat, v128_load, v128_or, v128_store,
        };
        // SAFETY: s2r has 256 bytes (>= 48); every byte in src is < syms <= 48; i + 16 <= n.
        unsafe {
            let s2p = s2r.as_ptr();
            let t0 = v128_load(s2p.cast());
            let t1 = v128_load(s2p.add(16).cast());
            let t2 = v128_load(s2p.add(32).cast());
            let s16 = u8x16_splat(16);
            while i + 16 <= n {
                let v = v128_load(sp.cast());
                let r0 = i8x16_swizzle(t0, v);
                let v1 = i8x16_sub(v, s16);
                let r1 = i8x16_swizzle(t1, v1);
                let r2 = i8x16_swizzle(t2, i8x16_sub(v1, s16));
                v128_store(rp.cast(), v128_or(v128_or(r0, r1), r2));
                sp = sp.add(16);
                rp = rp.add(16);
                i += 16;
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    let _ = (syms, tier);
    // SAFETY: i + 8 <= n <= ranks.len(); s2r has 256 entries so every u8 is in bounds.
    unsafe {
        while i + 8 <= n {
            *rp = *s2r.get_unchecked(usize::from(*sp));
            *rp.add(1) = *s2r.get_unchecked(usize::from(*sp.add(1)));
            *rp.add(2) = *s2r.get_unchecked(usize::from(*sp.add(2)));
            *rp.add(3) = *s2r.get_unchecked(usize::from(*sp.add(3)));
            *rp.add(4) = *s2r.get_unchecked(usize::from(*sp.add(4)));
            *rp.add(5) = *s2r.get_unchecked(usize::from(*sp.add(5)));
            *rp.add(6) = *s2r.get_unchecked(usize::from(*sp.add(6)));
            *rp.add(7) = *s2r.get_unchecked(usize::from(*sp.add(7)));
            sp = sp.add(8);
            rp = rp.add(8);
            i += 8;
        }
        while i < n {
            *rp = *s2r.get_unchecked(usize::from(*sp));
            sp = sp.add(1);
            rp = rp.add(1);
            i += 1;
        }
    }
}

/// 4-way `u16` histogram merged directly into `hist` for inputs up to `u16::MAX` bytes
/// (every pivco block): halves stack zeroing (2 KB vs 5 KB) and removes the intermediate
/// `[u32; 256]` copy/merge pass.
fn histogram_u16(hist: &mut [u64; 256], src: &[u8]) {
    let mut c = [[0u16; 256]; 4];
    let (chunks, rest) = src.as_chunks::<16>();
    for s in chunks {
        c[0][usize::from(s[0])] += 1;
        c[1][usize::from(s[1])] += 1;
        c[2][usize::from(s[2])] += 1;
        c[3][usize::from(s[3])] += 1;
        c[0][usize::from(s[4])] += 1;
        c[1][usize::from(s[5])] += 1;
        c[2][usize::from(s[6])] += 1;
        c[3][usize::from(s[7])] += 1;
        c[0][usize::from(s[8])] += 1;
        c[1][usize::from(s[9])] += 1;
        c[2][usize::from(s[10])] += 1;
        c[3][usize::from(s[11])] += 1;
        c[0][usize::from(s[12])] += 1;
        c[1][usize::from(s[13])] += 1;
        c[2][usize::from(s[14])] += 1;
        c[3][usize::from(s[15])] += 1;
    }
    for &b in rest {
        c[0][usize::from(b)] += 1;
    }
    for (i, h) in hist.iter_mut().enumerate() {
        let sum = u32::from(c[0][i])
            + u32::from(c[1][i])
            + u32::from(c[2][i])
            + u32::from(c[3][i]);
        *h = h.wrapping_add(u64::from(sum));
    }
}

/// 4-way `u16` histogram writing directly into `hist[..syms]` (for `M` a power of two >= `syms`).
fn histogram_set_u16<const M: usize>(hist: &mut [u64; 256], src: &[u8], syms: usize) {
    if src.len() < 128 {
        hist[..syms].fill(0);
        for &b in src {
            hist[usize::from(b) & (M - 1)] += 1;
        }
        return;
    }
    let mut c_u: [core::mem::MaybeUninit<[u16; M]>; 4] =
        [const { core::mem::MaybeUninit::uninit() }; 4];
    // SAFETY: zeroing all `4 * M * 2` bytes initializes `c` with a flat SIMD loop instead of
    // calling C++ `wasm_memory_fill` on wasm32+simd128.
    let c: &mut [[u16; M]; 4] = unsafe {
        let p = c_u.as_mut_ptr().cast::<u8>();
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
        {
            use core::arch::wasm32::{i8x16_splat, v128_store};
            let z = i8x16_splat(0);
            let total = 4 * M * 2;
            let mut off = 0usize;
            while off < total {
                v128_store(p.add(off).cast(), z);
                v128_store(p.add(off + 16).cast(), z);
                v128_store(p.add(off + 32).cast(), z);
                v128_store(p.add(off + 48).cast(), z);
                off += 64;
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
        {
            core::ptr::write_bytes(p, 0, 4 * M * 2);
        }
        &mut *c_u.as_mut_ptr().cast::<[[u16; M]; 4]>()
    };
    let mask = M - 1;
    let (chunks, rest) = src.as_chunks::<16>();
    for s in chunks {
        c[0][usize::from(s[0]) & mask] += 1;
        c[1][usize::from(s[1]) & mask] += 1;
        c[2][usize::from(s[2]) & mask] += 1;
        c[3][usize::from(s[3]) & mask] += 1;
        c[0][usize::from(s[4]) & mask] += 1;
        c[1][usize::from(s[5]) & mask] += 1;
        c[2][usize::from(s[6]) & mask] += 1;
        c[3][usize::from(s[7]) & mask] += 1;
        c[0][usize::from(s[8]) & mask] += 1;
        c[1][usize::from(s[9]) & mask] += 1;
        c[2][usize::from(s[10]) & mask] += 1;
        c[3][usize::from(s[11]) & mask] += 1;
        c[0][usize::from(s[12]) & mask] += 1;
        c[1][usize::from(s[13]) & mask] += 1;
        c[2][usize::from(s[14]) & mask] += 1;
        c[3][usize::from(s[15]) & mask] += 1;
    }
    for &b in rest {
        c[0][usize::from(b) & mask] += 1;
    }
    let mut i = 0usize;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        use core::arch::wasm32::{
            i16x8_add, u32x4_extend_high_u16x8, u32x4_extend_low_u16x8, u64x2_extend_high_u32x4,
            u64x2_extend_low_u32x4, v128_load, v128_store,
        };
        // SAFETY: src.len() <= u16::MAX so the sum of all 4 counters fits in u16; i + 8 <= syms <= M.
        unsafe {
            let (p0, p1, p2, p3) = (
                c[0].as_ptr(),
                c[1].as_ptr(),
                c[2].as_ptr(),
                c[3].as_ptr(),
            );
            let hp = hist.as_mut_ptr();
            while i + 8 <= syms {
                let s01 = i16x8_add(v128_load(p0.add(i).cast()), v128_load(p1.add(i).cast()));
                let s23 = i16x8_add(v128_load(p2.add(i).cast()), v128_load(p3.add(i).cast()));
                let s = i16x8_add(s01, s23);
                let lo32 = u32x4_extend_low_u16x8(s);
                let hi32 = u32x4_extend_high_u16x8(s);
                v128_store(hp.add(i).cast(), u64x2_extend_low_u32x4(lo32));
                v128_store(hp.add(i + 2).cast(), u64x2_extend_high_u32x4(lo32));
                v128_store(hp.add(i + 4).cast(), u64x2_extend_low_u32x4(hi32));
                v128_store(hp.add(i + 6).cast(), u64x2_extend_high_u32x4(hi32));
                i += 8;
            }
        }
    }
    while i < syms {
        let sum = u32::from(c[0][i])
            + u32::from(c[1][i])
            + u32::from(c[2][i])
            + u32::from(c[3][i]);
        hist[i] = u64::from(sum);
        i += 1;
    }
}

/// The state of one block's encode walk.
struct EncWalk<'a> {
    tier: Tier,
    t: &'a Table,
    stage: &'a mut [u8],
    /// Regions are written at out[pos..].
    out: &'a mut [u8],
    pos: usize,
}

impl EncWalk<'_> {
    /// Ports upstream `codec_encode_node` (`src/pivco_huffman_codec.c`): the K_right header
    /// in pre-order, the children larger first, the bitmap in post-order. `ranks` are the
    /// subtree's symbol ranks; `tmp` is scratch for the right ranks of this and all deeper
    /// nodes.
    fn node(&mut self, rec: usize, ranks: &mut [u8], tmp: &mut [u8], depth: usize) {
        let n = ranks.len();
        if n == 0 {
            return;
        }
        let (tier, r) = (self.tier, self.t.sched[rec]);
        let kind = r.kind();
        if kind == KIND_FLAT {
            let d = r.flat_depth();
            let tb = (n * usize::from(d)).div_ceil(8);
            tier.pack(&mut self.out[self.pos..self.pos + tb], ranks, d, r.param);
            self.pos += tb;
            return;
        }
        if kind == KIND_BOTH {
            // Leaf pair has no children. Wasm and Generic part_none write exactly nb bytes
            // with no RANK_SLACK overhang, so write directly to out (skip staging + copy).
            let nb = n.div_ceil(8);
            if matches!(tier, Tier::Wasm | Tier::Generic) {
                tier.part_none(ranks, &mut self.out[self.pos..self.pos + nb], r.param);
            } else {
                let bm = &mut self.stage[depth * BS..(depth + 1) * BS];
                tier.part_none(ranks, bm, r.param);
                self.out[self.pos..self.pos + nb].copy_from_slice(&bm[..nb]);
            }
            self.pos += nb;
            return;
        }
        let bm = &mut self.stage[depth * BS..(depth + 1) * BS];
        let nr = match kind {
            KIND_LEAF_LEFT => tier.part_right(ranks, tmp, bm, r.param),
            _ => tier.part_full(ranks, tmp, bm, r.param),
        };
        let nl = n - nr;
        self.out[self.pos..self.pos + 2].copy_from_slice(&(nr as u16).to_le_bytes());
        self.pos += 2;
        // The right ranks are tmp[..nr]; deeper nodes stack theirs after them.
        let (rr, sub) = tmp.split_at_mut(nr);
        let right = rec + usize::from(r.right);
        if kind == KIND_LEAF_LEFT {
            if nr > 0 {
                self.node(rec + 1, rr, sub, depth + 1);
            }
        } else if nr > nl {
            if nr > 0 {
                self.node(right, rr, sub, depth + 1);
            }
            if nl > 0 {
                self.node(rec + 1, &mut ranks[..nl], sub, depth + 1);
            }
        } else {
            if nl > 0 {
                self.node(rec + 1, &mut ranks[..nl], sub, depth + 1);
            }
            if nr > 0 {
                self.node(right, rr, sub, depth + 1);
            }
        }
        let nb = n.div_ceil(8);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
        {
            use core::arch::wasm32::{v128_load, v128_store};
            assert!(self.pos + nb <= self.out.len() && depth * BS + nb <= self.stage.len());
            // SAFETY: bounds checked above; stage and out do not overlap.
            unsafe {
                let mut sp = self.stage.as_ptr().add(depth * BS);
                let mut dp = self.out.as_mut_ptr().add(self.pos);
                let end16 = dp.add(nb & !15);
                while dp < end16 {
                    v128_store(dp.cast(), v128_load(sp.cast()));
                    sp = sp.add(16);
                    dp = dp.add(16);
                }
                let mut rem = nb & 15;
                if rem >= 8 {
                    dp.cast::<u64>()
                        .write_unaligned(sp.cast::<u64>().read_unaligned());
                    sp = sp.add(8);
                    dp = dp.add(8);
                    rem -= 8;
                }
                if rem >= 4 {
                    dp.cast::<u32>()
                        .write_unaligned(sp.cast::<u32>().read_unaligned());
                    sp = sp.add(4);
                    dp = dp.add(4);
                    rem -= 4;
                }
                if rem >= 2 {
                    dp.cast::<u16>()
                        .write_unaligned(sp.cast::<u16>().read_unaligned());
                    sp = sp.add(2);
                    dp = dp.add(2);
                    rem -= 2;
                }
                if rem != 0 {
                    *dp = *sp;
                }
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
        self.out[self.pos..self.pos + nb].copy_from_slice(&self.stage[depth * BS..][..nb]);
        self.pos += nb;
    }
}
