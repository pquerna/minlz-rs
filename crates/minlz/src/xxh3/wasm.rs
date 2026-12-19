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

//! SIMD128 stripe loop for builds with WebAssembly SIMD enabled.

use core::arch::wasm32::*;
use core::mem::transmute;

use super::{KEY, Kernel, PRIME32_1, STRIPE, key};

pub(super) struct Wasm;

impl Kernel for Wasm {
    type Acc = [v128; 4];
    // Four independent vectors already provide four add chains. Splitting would
    // need sixteen live vectors before accounting for keys and products.
    const SPLIT: bool = false;

    #[inline(always)]
    unsafe fn load(a: &[u64; 8]) -> Self::Acc {
        // SAFETY: equal sizes, all bit patterns valid, wasm lanes are little-endian.
        unsafe { transmute::<[u64; 8], Self::Acc>(*a) }
    }

    #[inline(always)]
    unsafe fn store(acc: Self::Acc, a: &mut [u64; 8]) {
        // SAFETY: inverse of load, with the same layout guarantees.
        *a = unsafe { transmute::<Self::Acc, [u64; 8]>(acc) };
    }

    #[inline(always)]
    unsafe fn zero() -> Self::Acc {
        [u64x2_splat(0); 4]
    }

    #[inline(always)]
    unsafe fn add(a: Self::Acc, b: Self::Acc) -> Self::Acc {
        core::array::from_fn(|i| u64x2_add(a[i], b[i]))
    }

    #[inline(always)]
    unsafe fn stripe(acc: &mut Self::Acc, p: &[u8; STRIPE], k: &[u8; STRIPE]) {
        for i in [0, 2] {
            // SAFETY: both adjacent 16-byte loads lie within each 64-byte stripe.
            let (a, b, ka, kb) = unsafe {
                let data = p.as_ptr().add(16 * i);
                let secret = k.as_ptr().add(16 * i);
                (
                    v128_load(data.cast()),
                    v128_load(data.add(16).cast()),
                    v128_load(secret.cast()),
                    v128_load(secret.add(16).cast()),
                )
            };
            // Transpose once for four products, using both halves of each shuffle.
            let x = v128_xor(a, ka);
            let y = v128_xor(b, kb);
            let lo = i32x4_shuffle::<0, 2, 4, 6>(x, y);
            let hi = i32x4_shuffle::<1, 3, 5, 7>(x, y);
            let pa = u64x2_extmul_low_u32x4(lo, hi);
            let pb = u64x2_extmul_high_u32x4(lo, hi);
            acc[i] = u64x2_add(acc[i], u64x2_add(pa, i64x2_shuffle::<1, 0>(a, a)));
            acc[i + 1] = u64x2_add(acc[i + 1], u64x2_add(pb, i64x2_shuffle::<1, 0>(b, b)));
        }
    }

    #[inline(always)]
    unsafe fn scramble(acc: &mut Self::Acc) {
        let k = key(KEY.len() - STRIPE);
        for (i, a) in acc.iter_mut().enumerate() {
            // SAFETY: i < 4, so the unaligned load fits within the key stripe.
            let secret = unsafe { v128_load(k.as_ptr().add(16 * i).cast()) };
            let x = v128_xor(v128_xor(*a, u64x2_shr(*a, 47)), secret);
            *a = u64x2_mul(x, u64x2_splat(PRIME32_1));
        }
    }
}
