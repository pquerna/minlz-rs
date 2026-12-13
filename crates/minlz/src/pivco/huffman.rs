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

//! Code lengths from a histogram: a port of upstream `pivco_build_table`
//! (`src/huffman_table.c`) with `PIVCO_EFFORT_PLAIN`. Every tie rule below is load-bearing
//! for upstream's lengths.

use core::mem::MaybeUninit;

use super::MAX_CODE_LEN;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Leaf {
    pub(super) freq: u64,
    pub(super) sym: u8,
}

/// Zeroes 256 bytes at `p` without calling C++ `wasm_memory_fill` on wasm32+simd128.
///
/// # Safety
/// `p` must be valid for writes of 256 bytes.
#[inline(always)]
unsafe fn zero_256_ptr(p: *mut u8) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        use core::arch::wasm32::{i8x16_splat, v128_store};
        let z = i8x16_splat(0);
        // SAFETY: caller guarantees `p` is valid for writes of 256 bytes.
        unsafe {
            let mut off = 0usize;
            while off < 256 {
                v128_store(p.add(off).cast(), z);
                off += 16;
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    {
        // SAFETY: caller guarantees `p` is valid for writes of 256 bytes.
        unsafe {
            core::ptr::write_bytes(p, 0, 256);
        }
    }
}

/// Sets `lens` to the Huffman code lengths of `hist`, the counts of symbols 0 to
/// hist.len()-1, at most 256, limited to [`MAX_CODE_LEN`].
///
/// A lone used symbol gets length 1. It returns false, with `lens` all zero, if `hist` is
/// all zero. The lengths are upstream's wherever upstream is defined; upstream overruns an
/// array when the unlimited Huffman tree is deeper than 63, where these are still a
/// complete code.
pub fn build_lengths(hist: &[u64], lens: &mut [u8; 256]) -> bool {
    assert!(hist.len() <= 256, "pivco: histogram length exceeds 256");
    // SAFETY: `lens` is a valid 256-byte buffer.
    unsafe {
        zero_256_ptr(lens.as_mut_ptr());
    }
    let mut leaves: [MaybeUninit<u32>; 256] = [MaybeUninit::uninit(); 256];
    let mut used: [MaybeUninit<u8>; 256] = [MaybeUninit::uninit(); 256];
    let mut n = 0usize;
    let mut bits = 0u64;
    for (s, &f) in hist.iter().enumerate() {
        // Branch-free append: the slot is overwritten unless f != 0.
        let idx = usize::from(n as u8);
        leaves[idx].write(((f as u32) << 8) | (s as u32));
        used[idx].write(s as u8);
        n += ((f | f.wrapping_neg()) >> 63) as usize;
        bits |= f;
    }
    match n {
        0 => return false,
        1 => {
            // SAFETY: n == 1 so used[0] was written above.
            lens[usize::from(unsafe { used[0].assume_init() })] = 1;
            return true;
        }
        _ => {}
    }
    // Every real MinLZ block has max frequency <= 65535 < 2^23, so packed u32 leaves
    // `(freq << 8) | sym` and u32 node sums (<= 256 * (2^23 - 1) < 2^31) cannot overflow.
    if bits >= (1u64 << 23) {
        return build_lengths_u64(hist, lens);
    }
    // SAFETY: leaves[..n] and used[..n] were written above, and n <= 256.
    let (l, used_s) = unsafe {
        (
            core::slice::from_raw_parts_mut(leaves.as_mut_ptr().cast::<u32>(), n),
            core::slice::from_raw_parts(used.as_ptr().cast::<u8>(), n),
        )
    };
    sort_leaves_u32(l, bits as u32);

    // Two-queue Huffman: leaves 0..n-1 in (freq, sym) order, internal nodes appended in
    // creation order. A leaf wins ties, reproducing a heap ordered by (freq, node index).
    let mut nfreq: [MaybeUninit<u32>; 511] = [MaybeUninit::uninit(); 511];
    let mut parent: [MaybeUninit<u16>; 511] = [MaybeUninit::uninit(); 511];
    for (f, &x) in nfreq[..n].iter_mut().zip(l.iter()) {
        f.write(x >> 8);
    }
    let (mut li, mut ih, mut ni) = (0usize, n, n);
    // SAFETY: li < n and ih < ni <= 2*n - 1 <= 511; every slot read was initialized.
    unsafe {
        for _ in 0..n - 1 {
            let a = if li < n
                && (ih == ni
                    || nfreq.get_unchecked(li).assume_init()
                        <= nfreq.get_unchecked(ih).assume_init())
            {
                li += 1;
                li - 1
            } else {
                ih += 1;
                ih - 1
            };
            let b = if li < n
                && (ih == ni
                    || nfreq.get_unchecked(li).assume_init()
                        <= nfreq.get_unchecked(ih).assume_init())
            {
                li += 1;
                li - 1
            } else {
                ih += 1;
                ih - 1
            };
            let sum = nfreq.get_unchecked(a).assume_init() + nfreq.get_unchecked(b).assume_init();
            nfreq.get_unchecked_mut(ni).write(sum);
            parent.get_unchecked_mut(a).write(ni as u16);
            parent.get_unchecked_mut(b).write(ni as u16);
            ni += 1;
        }
        let mut depth: [MaybeUninit<u8>; 511] = [MaybeUninit::uninit(); 511];
        depth.get_unchecked_mut(ni - 1).write(0);
        for i in (0..ni - 1).rev() {
            let p = usize::from(parent.get_unchecked(i).assume_init());
            let d = depth.get_unchecked(p).assume_init() + 1;
            depth.get_unchecked_mut(i).write(d);
        }
        let mut max_len = 0u8;
        for (i, &x) in l.iter().enumerate() {
            let d = depth.get_unchecked(i).assume_init();
            lens[(x & 0xff) as usize] = d;
            max_len = max_len.max(d);
        }
        if usize::from(max_len) > MAX_CODE_LEN {
            limit_lengths(lens, used_s);
        }
    }
    true
}

/// 64-bit fallback for [`build_lengths`] when any frequency is `>= 2^23`.
#[cold]
fn build_lengths_u64(hist: &[u64], lens: &mut [u8; 256]) -> bool {
    let mut leaves = [Leaf::default(); 256];
    let mut used = [0u8; 256];
    let mut n = 0usize;
    let mut bits = 0u64;
    for (s, &f) in hist.iter().enumerate() {
        leaves[usize::from(n as u8)] = Leaf {
            freq: f,
            sym: s as u8,
        };
        used[usize::from(n as u8)] = s as u8;
        n += ((f | f.wrapping_neg()) >> 63) as usize;
        bits |= f;
    }
    let l = &mut leaves[..n];
    sort_leaves(l, bits);

    let mut nfreq = [0u64; 511];
    let mut parent = [0u16; 511];
    for (f, x) in nfreq.iter_mut().zip(l.iter()) {
        *f = x.freq;
    }
    let (mut li, mut ih, mut ni) = (0, n, n);
    for _ in 0..n - 1 {
        let a = if li < n && (ih == ni || nfreq[li] <= nfreq[ih]) {
            li += 1;
            li - 1
        } else {
            ih += 1;
            ih - 1
        };
        let b = if li < n && (ih == ni || nfreq[li] <= nfreq[ih]) {
            li += 1;
            li - 1
        } else {
            ih += 1;
            ih - 1
        };
        nfreq[ni] = nfreq[a].wrapping_add(nfreq[b]);
        (parent[a], parent[b]) = (ni as u16, ni as u16);
        ni += 1;
    }
    let mut depth = [0u8; 511];
    let mut max_len = 0;
    for i in (0..ni - 1).rev() {
        depth[i] = depth[usize::from(parent[i])] + 1;
    }
    for (x, &d) in l.iter().zip(&depth) {
        lens[usize::from(x.sym)] = d;
        max_len = max_len.max(d);
    }
    if usize::from(max_len) > MAX_CODE_LEN {
        limit_lengths(lens, &used[..n]);
    }
    true
}

/// Stably sorts packed `(freq << 8) | sym` leaves (already in ascending `sym` order) by `freq`.
fn sort_leaves_u32(l: &mut [u32], bits: u32) {
    let len = l.len();
    if len <= 40 {
        for i in 1..len {
            let cur = l[i];
            let mut j = i;
            // Comparing full u32 is identical to stable sort by freq because sym is ascending.
            while j > 0 && l[j - 1] > cur {
                l[j] = l[j - 1];
                j -= 1;
            }
            l[j] = cur;
        }
        return;
    }
    let npass = (32 - bits.leading_zeros() as usize).div_ceil(8);
    let mut cnt_u: [MaybeUninit<[u8; 256]>; 3] = [const { MaybeUninit::uninit() }; 3];
    // SAFETY: `npass <= 3` because caller ensures `bits < 1 << 23`; each plane in `0..npass`
    // is zeroed via `zero_256_ptr` before converting to `&mut [[u8; 256]]`.
    let cnt = unsafe {
        for plane in &mut cnt_u[..npass] {
            zero_256_ptr(plane.as_mut_ptr().cast::<u8>());
        }
        core::slice::from_raw_parts_mut(cnt_u.as_mut_ptr().cast::<[u8; 256]>(), npass)
    };
    match npass {
        1 => {
            let c0 = &mut cnt[0];
            for &x in l.iter() {
                let b = &mut c0[((x >> 8) & 0xff) as usize];
                *b = b.wrapping_add(1);
            }
        }
        2 => {
            let (c0, rest) = cnt.split_at_mut(1);
            let (c0, c1) = (&mut c0[0], &mut rest[0]);
            for &x in l.iter() {
                let b0 = &mut c0[((x >> 8) & 0xff) as usize];
                *b0 = b0.wrapping_add(1);
                let b1 = &mut c1[((x >> 16) & 0xff) as usize];
                *b1 = b1.wrapping_add(1);
            }
        }
        _ => {
            let (c0, rest) = cnt.split_at_mut(1);
            let (c1, rest) = rest.split_at_mut(1);
            let (c0, c1, c2) = (&mut c0[0], &mut c1[0], &mut rest[0]);
            for &x in l.iter() {
                let b0 = &mut c0[((x >> 8) & 0xff) as usize];
                *b0 = b0.wrapping_add(1);
                let b1 = &mut c1[((x >> 16) & 0xff) as usize];
                *b1 = b1.wrapping_add(1);
                let b2 = &mut c2[(x >> 24) as usize];
                *b2 = b2.wrapping_add(1);
            }
        }
    }
    let mut tmp: [MaybeUninit<u32>; 256] = [MaybeUninit::uninit(); 256];
    let mut pos_u: [MaybeUninit<u16>; 256] = [MaybeUninit::uninit(); 256];
    let mut in_tmp = false;
    for (p, cp) in cnt.iter().enumerate() {
        let (mut sum, mut dom, mut dom_count) = (0u16, 0u8, 0u8);
        for (k, &c) in cp.iter().enumerate() {
            pos_u[k].write(sum);
            sum += u16::from(c);
            if c > dom_count {
                (dom, dom_count) = (k as u8, c);
            }
        }
        // All elements share the same byte in this plane: skip the identity scatter.
        if usize::from(dom_count) == len || sum == 0 {
            continue;
        }
        // SAFETY: all 256 entries of `pos_u` were just initialized above.
        let pos = unsafe { &mut *pos_u.as_mut_ptr().cast::<[u16; 256]>() };
        let sh = 8 * p + 8;
        if !in_tmp {
            scatter_u32(l, &mut tmp[..len], pos, sh, dom, dom_count, len);
        } else {
            // SAFETY: tmp[..len] was fully initialized by the preceding scatter into tmp.
            let src = unsafe { core::slice::from_raw_parts(tmp.as_ptr().cast::<u32>(), len) };
            // SAFETY: l has the same layout as [MaybeUninit<u32>].
            let dst = unsafe {
                core::slice::from_raw_parts_mut(l.as_mut_ptr().cast::<MaybeUninit<u32>>(), len)
            };
            scatter_u32(src, dst, pos, sh, dom, dom_count, len);
        }
        in_tmp = !in_tmp;
    }
    if in_tmp {
        // SAFETY: tmp[..len] was just initialized by the last scatter.
        let src = unsafe { core::slice::from_raw_parts(tmp.as_ptr().cast::<u32>(), len) };
        l.copy_from_slice(src);
    }
}

#[inline(always)]
fn scatter_u32(
    src: &[u32],
    dst: &mut [MaybeUninit<u32>],
    pos: &mut [u16; 256],
    sh: usize,
    dom: u8,
    dom_count: u8,
    len: usize,
) {
    debug_assert_eq!(src.len(), len);
    debug_assert_eq!(dst.len(), len);
    // SAFETY: caller verified `sum == len` (no bin wrapped to 0) and `pos` is the exclusive
    // prefix sum of bin counts for `src`, so every written cursor is strictly `< len == dst.len()`.
    unsafe {
        if usize::from(dom_count) >= len / 2 {
            let mut d = pos[usize::from(dom)];
            for &x in src {
                let k = (x >> sh) as u8;
                if k == dom {
                    dst.get_unchecked_mut(usize::from(d)).write(x);
                    d += 1;
                } else {
                    let pk = &mut pos[usize::from(k)];
                    dst.get_unchecked_mut(usize::from(*pk)).write(x);
                    *pk += 1;
                }
            }
        } else {
            for &x in src {
                let pk = &mut pos[usize::from((x >> sh) as u8)];
                dst.get_unchecked_mut(usize::from(*pk)).write(x);
                *pk += 1;
            }
        }
    }
}

/// Sorts `l` stably by freq. `bits` is the OR of all frequencies.
/// Any stable sort gives the same order; this mirrors C's choice for speed.
pub(super) fn sort_leaves(l: &mut [Leaf], bits: u64) {
    if l.len() <= 40 {
        for i in 1..l.len() {
            let cur = l[i];
            let mut j = i;
            while j > 0 && l[j - 1].freq > cur.freq {
                l[j] = l[j - 1];
                j -= 1;
            }
            l[j] = cur;
        }
        return;
    }
    // LSD radix over the bytes present in bits. All planes are counted in one pass so
    // that runs into one bin of one plane overlap the other planes' work.
    let npass = (64 - bits.leading_zeros() as usize).div_ceil(8);
    // u8 counts as in C: only a bin holding all 256 leaves wraps (to 0), and then every
    // cursor is 0, which is still the right scatter.
    let mut cnt = [[0u8; 256]; 8];
    for x in l.iter() {
        for (p, c) in cnt[..npass].iter_mut().enumerate() {
            let b = &mut c[usize::from((x.freq >> (8 * p)) as u8)];
            *b = b.wrapping_add(1);
        }
    }
    let len = l.len();
    let mut tmp = [Leaf::default(); 256];
    let (mut src, mut dst): (&mut [Leaf], &mut [Leaf]) = (l, &mut tmp[..len]);
    for (p, cp) in cnt[..npass].iter().enumerate() {
        let mut pos = [0u16; 256];
        let (mut sum, mut dom, mut dom_count) = (0u16, 0u8, 0u8);
        for (k, &c) in cp.iter().enumerate() {
            pos[k] = sum;
            sum += u16::from(c);
            if c > dom_count {
                (dom, dom_count) = (k as u8, c);
            }
        }
        let sh = 8 * p;
        if usize::from(dom_count) >= len / 2 {
            // A bin with most leaves keeps its cursor in a register instead of chaining
            // through pos on every leaf.
            let mut d = pos[usize::from(dom)];
            for x in src.iter() {
                let k = (x.freq >> sh) as u8;
                if k == dom {
                    dst[usize::from(d)] = *x;
                    d += 1;
                } else {
                    let pk = &mut pos[usize::from(k)];
                    dst[usize::from(*pk)] = *x;
                    *pk += 1;
                }
            }
        } else {
            for x in src.iter() {
                let pk = &mut pos[usize::from((x.freq >> sh) as u8)];
                dst[usize::from(*pk)] = *x;
                *pk += 1;
            }
        }
        core::mem::swap(&mut src, &mut dst);
    }
    if npass % 2 == 1 {
        dst.copy_from_slice(src);
    }
}

/// C `limit_code_lengths` with max_len = [`MAX_CODE_LEN`]: DEFLATE-style count adjustment,
/// then relabeling by (clamped original length, symbol value).
/// `used` lists the symbols with a length, ascending.
fn limit_lengths(lens: &mut [u8; 256], used: &[u8]) {
    const M: usize = MAX_CODE_LEN;
    // Lengths above m are counted together; C counts them per length (in an array of 64,
    // which overflows for depths above 63) and then lumps them into m.
    let cl = |lens: &[u8; 256], s: u8| usize::from(lens[usize::from(s)].min(M as u8 + 1));
    let mut c4 = [[0u8; M + 2]; 4];
    let (q, rest) = used.as_chunks::<4>();
    for u in q {
        c4[0][cl(lens, u[0])] += 1;
        c4[1][cl(lens, u[1])] += 1;
        c4[2][cl(lens, u[2])] += 1;
        c4[3][cl(lens, u[3])] += 1;
    }
    for &s in rest {
        c4[0][cl(lens, s)] += 1;
    }
    let mut count = [0usize; M + 2];
    for l in 1..=M + 1 {
        count[l.min(M)] += c4.iter().map(|c| usize::from(c[l])).sum::<usize>();
    }
    // Relabel order: by clamped original length, then symbol. Its bin sizes are the
    // counts before adjustment.
    let mut start = [0usize; M + 1];
    let mut sum = 0;
    for l in 1..=M {
        (start[l], sum) = (sum, sum + count[l]);
    }

    let mut kraft = 0;
    for (i, &c) in count.iter().enumerate().take(M + 1).skip(1) {
        kraft += c << (M - i);
    }
    const TARGET: usize = 1 << M;
    while kraft > TARGET {
        // Some length below m is in use: otherwise kraft = count[m] <= 256.
        let mut best = M - 1;
        while count[best] == 0 {
            best -= 1;
        }
        count[best] -= 1;
        count[best + 1] += 1;
        kraft -= 1 << (M - best - 1);
    }
    // C's search loop here always takes its first candidate (m -> m-1, +1).
    while kraft < TARGET && count[M] > 0 {
        count[M] -= 1;
        count[M - 1] += 1;
        kraft += 1;
        if kraft < TARGET {
            if count[M] < 2 {
                break;
            }
            count[M] -= 1;
            count[M - 1] += 1;
            kraft += 1;
        }
    }

    let mut order = [0u8; 256];
    for &s in used {
        let c = usize::from(lens[usize::from(s)]).min(M);
        order[start[c]] = s;
        start[c] += 1;
    }
    let mut si = 0;
    for (l, &c) in count.iter().enumerate().take(M + 1).skip(1) {
        for _ in 0..c {
            lens[usize::from(order[si])] = l as u8;
            si += 1;
        }
    }
}
