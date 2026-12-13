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

use super::encode::SCRATCH_ALIGN;
use super::kernel::{
    ARENA_SLACK, FLAG_DST, KIND_BOTH, KIND_FLAT, KIND_LEAF_LEFT, OP_CC, OP_COPY, OP_CV, OP_V512,
    OP_VV, Op, Program, R2S_LEN, Rec, Tier, load64, vert_split,
};
use super::{
    DecodeTable, ERR_GEOMETRY, ERR_MERGE, ERR_PADDING, ERR_SINGLE, ERR_SPLIT, ERR_TRAILING,
    ERR_TRUNCATED, Error, MAX_BLOCK_SIZE, Table,
};

/// Holds the children of any block: with K_right <= K checked, upstream's placement keeps
/// every buffer inside 2N.
const ARENA_SIZE: usize = 2 * MAX_BLOCK_SIZE + ARENA_SLACK;
/// One op per record plus two for each of at most 64 flats split by layout.
const MAX_OPS: usize = 384;

#[cfg(any(test, fuzzing))]
thread_local! {
    /// The tier the last block decoded on this thread was set to run, so that code that forces a
    /// tier can check it. The kernels of a tier the CPU lacks run the generic ones.
    pub(crate) static RAN: core::cell::Cell<Option<Tier>> = const { core::cell::Cell::new(None) };
}

/// Decodes blocks. The default value is ready to use and allocates its scratch on first
/// use.
#[derive(Default)]
pub struct Decoder {
    pub(super) tier: Tier,
    /// Set by the test and benchmark tier pins, which a per-block re-read must not undo.
    pinned: bool,
    /// Child buffers of one block; empty until first use.
    arena: Vec<u8>,
    ops: Vec<Op>,
}

impl Decoder {
    /// Returns a Decoder with its scratch allocated that runs the kernels of `tier`; for
    /// tests and benchmarks.
    #[cfg_attr(not(feature = "unstable-internals"), allow(dead_code))]
    pub fn with_tier(tier: Tier) -> Self {
        let mut d = Self::default();
        d.setup();
        d.tier = tier;
        d.pinned = true;
        d
    }

    /// Makes the decoder run the kernels of `tier` from now on, as [`Decoder::with_tier`] does
    /// for a new one.
    #[cfg(any(test, fuzzing))]
    pub(crate) fn set_tier(&mut self, tier: Tier) {
        self.setup();
        self.tier = tier;
        self.pinned = true;
    }

    fn setup(&mut self) {
        // Re-read per block, as the encoder does: `cpu::disable` and `cpu::force_generic`
        // change the tier between blocks, and a cached one would keep the kernels it took on
        // first use. A pinned tier is the tests' and the fuzzer's, which must hold.
        if !self.pinned {
            self.tier = Tier::best();
        }
        if self.arena.is_empty() {
            self.arena = vec![0; ARENA_SIZE + SCRATCH_ALIGN];
            self.ops = vec![Op::default(); MAX_OPS];
        }
    }

    /// Decodes the block `src`, coded with `t`, to the dst.len() symbols of `dst`.
    /// `src` must be exactly the block.
    ///
    /// It returns [`Error::BlockSize`] unless 1 <= dst.len() <= [`MAX_BLOCK_SIZE`],
    /// [`Error::InvalidTable`] if `t` is not built, and [`Error::Corrupt`] if `src` is not
    /// exactly a block of dst.len() symbols as [`Encoder::encode`](super::Encoder::encode)
    /// writes it. On error, `dst` holds unspecified bytes.
    pub fn decode(&mut self, dst: &mut [u8], src: &[u8], t: &Table) -> Result<(), Error> {
        if !t.valid() {
            return Err(Error::InvalidTable);
        }
        self.decode_parts(dst, src, &t.sched, &t.r2s)
    }

    /// Like [`Decoder::decode`], taking a decode-only [`DecodeTable`].
    #[inline]
    pub(crate) fn decode_slim(
        &mut self,
        dst: &mut [u8],
        src: &[u8],
        t: &DecodeTable,
    ) -> Result<(), Error> {
        if !t.valid() {
            return Err(Error::InvalidTable);
        }
        self.decode_parts(dst, src, &t.sched, &t.r2s)
    }

    #[inline(always)]
    fn decode_parts(
        &mut self,
        dst: &mut [u8],
        src: &[u8],
        sched: &[Rec; 255],
        r2s: &[u8; R2S_LEN],
    ) -> Result<(), Error> {
        let n = dst.len();
        if n == 0 || n > MAX_BLOCK_SIZE {
            return Err(Error::BlockSize);
        }
        self.setup();
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
        if self.tier == Tier::Wasm {
            let off = self
                .arena
                .as_ptr()
                .align_offset(SCRATCH_ALIGN)
                .min(SCRATCH_ALIGN);
            #[cfg(any(test, fuzzing))]
            RAN.set(Some(self.tier));
            // SAFETY: caller verified table validity, `1 <= n <= MAX_BLOCK_SIZE`, and
            // `arena[off..off+ARENA_SIZE]` holds `2 * MAX_BLOCK_SIZE + ARENA_SLACK`.
            let err = unsafe {
                super::kernel::wasm::decode_direct(
                    dst,
                    src,
                    &mut self.arena[off..off + ARENA_SIZE],
                    sched,
                    r2s,
                )
            };
            return if err == 0 {
                Ok(())
            } else {
                Err(plan_err(err))
            };
        }
        let mut pl = Planner {
            sched,
            r2s,
            input: src,
            ops: &mut self.ops,
            nops: 0,
            pos: 0,
        };
        let err = pl.node(0, n as u32, 0, 0, FLAG_DST);
        if err != 0 {
            return Err(plan_err(err));
        }
        if pl.pos != src.len() {
            return Err(ERR_TRAILING);
        }
        let nops = pl.nops;
        let off = self
            .arena
            .as_ptr()
            .align_offset(SCRATCH_ALIGN)
            .min(SCRATCH_ALIGN);
        let mut p = Program {
            ops: &self.ops[..nops],
            input: src,
            arena: &mut self.arena[off..off + ARENA_SIZE],
            dst,
            r2s: Some(r2s),
        };
        #[cfg(any(test, fuzzing))]
        RAN.set(Some(self.tier));
        // SAFETY: Planner just built p.ops from a validated Table and verified every input slice,
        // padding bit, kr <= k, and layout split against src, dst, arena, and r2s.
        unsafe { self.tier.exec_planned(&mut p) }.map_err(|_| ERR_MERGE)
    }
}

const PE_TRUNCATED: u8 = 1;
const PE_SPLIT: u8 = 2;
const PE_PADDING: u8 = 3;
const PE_SINGLE: u8 = 4;
const PE_GEOMETRY: u8 = 5;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
const PE_MERGE: u8 = 6;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
const PE_TRAILING: u8 = 7;

#[cold]
fn plan_err(code: u8) -> Error {
    match code {
        PE_TRUNCATED => ERR_TRUNCATED,
        PE_SPLIT => ERR_SPLIT,
        PE_PADDING => ERR_PADDING,
        PE_SINGLE => ERR_SINGLE,
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
        PE_MERGE => ERR_MERGE,
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
        PE_TRAILING => ERR_TRAILING,
        _ => ERR_GEOMETRY,
    }
}

/// Parses and validates a block and turns it into kernel ops, in upstream's post-order and
/// with its buffer placement (`pivco_decode` and `codec_decode_subtree` in
/// `src/pivco_huffman_codec.c`). All ops run once the whole block is parsed.
struct Planner<'a> {
    sched: &'a [Rec; 255],
    r2s: &'a [u8; R2S_LEN],
    /// The block.
    input: &'a [u8],
    ops: &'a mut [Op],
    nops: usize,
    /// Read cursor in input.
    pos: usize,
}

impl<'a> Planner<'a> {
    /// Plans the subtree of record rec holding k symbols, decoded to out with tmp as the
    /// ping-pong partner. `fl` is `FLAG_DST` for the root and 0 for all deeper nodes.
    /// Returns 0 on success or a `PE_*` error code (avoids returning a 12-byte `Result<(), Error>`
    /// through the Wasm shadow stack on every recursive call).
    fn node(&mut self, rec: usize, k: u32, out: u32, tmp: u32, fl: u8) -> u8 {
        if k == 0 {
            return 0;
        }
        // SAFETY: `t.valid()` guarantees every reachable `rec < nsched <= 255 = sched.len()`
        // and every `r.param: u8` satisfies `param + 1 < 320 = R2S_LEN`. All `input`/`ops`
        // accesses below are preceded by explicit bounds checks returning `PE_*`.
        unsafe {
            let r = *self.sched.get_unchecked(rec);
            let root = fl != 0;
            let kind = r.kind();
            if kind == KIND_FLAT {
                return self.flat(r, k, out, fl);
            }
            if kind == KIND_BOTH {
                let nb = ((k as usize) + 7) >> 3;
                if self.input.len() - self.pos < nb {
                    return PE_TRUNCATED;
                }
                let at = self.pos;
                self.pos += nb;
                let s = k & 7;
                if s != 0 && (*self.input.as_ptr().add(self.pos - 1) >> s) != 0 {
                    return PE_PADDING;
                }
                let idx = usize::from(r.param);
                let (p, q) = (
                    *self.r2s.get_unchecked(idx),
                    *self.r2s.get_unchecked(idx + 1),
                );
                // Equal leaves mean a single-symbol table, whose bitmap upstream writes as zeros.
                if p == q && ones(self.input.get_unchecked(at..self.pos)) != 0 {
                    return PE_SINGLE;
                }
                if self.nops >= self.ops.len() {
                    return PE_GEOMETRY;
                }
                *self.ops.get_unchecked_mut(self.nops) = Op {
                    kind: OP_CC,
                    flags: fl,
                    d: 0,
                    p,
                    q,
                    k,
                    kr: 0,
                    bm: at as u32,
                    out,
                    l: 0,
                    r: 0,
                };
                self.nops += 1;
                return 0;
            }
            if self.input.len() - self.pos < 2 {
                return PE_TRUNCATED;
            }
            let ip = self.input.as_ptr().add(self.pos);
            let kr = u32::from(u16::from_le_bytes([*ip, *ip.add(1)]));
            self.pos += 2;
            if kr > k {
                return PE_SPLIT;
            }
            let kl = k - kr;
            let (opk, p, l, rr) = if kind == KIND_LEAF_LEFT {
                // The right child decodes in place into the tail of out.
                let (rr, tmp) = if root { (0, kr) } else { (out + kl, tmp) };
                if kr != 0 {
                    let e = self.node(rec + 1, kr, rr, tmp, 0);
                    if e != 0 {
                        return e;
                    }
                }
                (OP_CV, *self.r2s.get_unchecked(usize::from(r.param)), 0, rr)
            } else {
                // The larger child (first on the wire, ties left) decodes in place at
                // out+ksmall, the smaller one into tmp with out as its partner.
                let right_first = kr > kl;
                let (mut first, mut second, mut kf, mut ks) =
                    (rec + usize::from(r.right), rec + 1, kr, kl);
                if !right_first {
                    (first, second, kf, ks) = (second, first, kl, kr);
                }
                let (fo, ft, so, st) = if root {
                    (0, kf, kf, k)
                } else {
                    (out + ks, tmp, tmp, out)
                };
                if kf != 0 {
                    let e = self.node(first, kf, fo, ft, 0);
                    if e != 0 {
                        return e;
                    }
                }
                if ks != 0 {
                    let e = self.node(second, ks, so, st, 0);
                    if e != 0 {
                        return e;
                    }
                }
                let (l, rr) = if right_first { (so, fo) } else { (fo, so) };
                (OP_VV, 0, l, rr)
            };
            let nb = ((k as usize) + 7) >> 3;
            if self.input.len() - self.pos < nb {
                return PE_TRUNCATED;
            }
            let at = self.pos as u32;
            self.pos += nb;
            let s = k & 7;
            if s != 0 && (*self.input.as_ptr().add(self.pos - 1) >> s) != 0 {
                return PE_PADDING;
            }
            if self.nops >= self.ops.len() {
                return PE_GEOMETRY;
            }
            *self.ops.get_unchecked_mut(self.nops) = Op {
                kind: opk,
                flags: fl,
                d: 0,
                p,
                q: 0,
                k,
                kr,
                bm: at,
                out,
                l,
                r: rr,
            };
            self.nops += 1;
            0
        }
    }

    /// Reads a flat region and emits one op per layout part: 512-code and 128-code
    /// vertical blocks, then a natural tail; a depth-8 flat is the identity code.
    #[inline(always)]
    unsafe fn flat(&mut self, r: Rec, k: u32, mut out: u32, fl: u8) -> u8 {
        let d = u32::from(r.flat_depth());
        let bits = k * d;
        let tb = ((bits as usize) + 7) >> 3;
        if self.input.len() - self.pos < tb {
            return PE_TRUNCATED;
        }
        let mut bm = self.pos as u32;
        self.pos += tb;
        let s = bits & 7;
        // SAFETY: explicit bounds checks precede every unchecked access below.
        unsafe {
            if s != 0 && (*self.input.as_ptr().add(self.pos - 1) >> s) != 0 {
                return PE_PADDING;
            }
            if d == 8 {
                if self.nops >= self.ops.len() {
                    return PE_GEOMETRY;
                }
                *self.ops.get_unchecked_mut(self.nops) = Op {
                    kind: OP_COPY,
                    flags: fl,
                    d: 8,
                    p: r.param,
                    q: 0,
                    k,
                    kr: 0,
                    bm,
                    out,
                    l: 0,
                    r: 0,
                };
                self.nops += 1;
                return 0;
            }
            let (n512, n128) = vert_split(k as usize, d as u8);
            let ns = [n512 as u32, n128 as u32, k - n512 as u32 - n128 as u32];
            for (i, &n) in ns.iter().enumerate() {
                if n == 0 {
                    continue;
                }
                if self.nops >= self.ops.len() {
                    return PE_GEOMETRY;
                }
                *self.ops.get_unchecked_mut(self.nops) = Op {
                    kind: OP_V512 + i as u8,
                    flags: fl,
                    d: d as u8,
                    p: r.param,
                    q: 0,
                    k: n,
                    kr: 0,
                    bm,
                    out,
                    l: 0,
                    r: 0,
                };
                self.nops += 1;
                bm += (n * d) >> 3;
                out += n;
            }
        }
        0
    }
}

/// Returns the number of set bits in b.
#[cold]
fn ones(b: &[u8]) -> u32 {
    let (c, rest) = b.as_chunks::<8>();
    let n: u32 = c.iter().map(|w| load64(w, 0).count_ones()).sum();
    n + rest.iter().map(|x| x.count_ones()).sum::<u32>()
}
