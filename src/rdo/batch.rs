/*
 * // Copyright (c) Radzivon Bartoshyk 12/2026. All rights reserved.
 * //
 * // Redistribution and use in source and binary forms, with or without modification,
 * // are permitted provided that the following conditions are met:
 * //
 * // 1.  Redistributions of source code must retain the above copyright notice, this
 * // list of conditions and the following disclaimer.
 * //
 * // 2.  Redistributions in binary form must reproduce the above copyright notice,
 * // this list of conditions and the following disclaimer in the documentation
 * // and/or other materials provided with the distribution.
 * //
 * // 3.  Neither the name of the copyright holder nor the names of its
 * // contributors may be used to endorse or promote products derived from
 * // this software without specific prior written permission.
 * //
 * // THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * // AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * // IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * // DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * // FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * // DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * // SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * // CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * // OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * // OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
//! Common setup and traceback for four independent AC searches.

use super::{AlignedBlock, LANES, PREFIX_BOUND_SCALE, Trellis, traceback};
#[cfg(all(feature = "neon", target_arch = "aarch64"))]
#[path = "neon.rs"]
mod kernel;
#[cfg(all(feature = "avx2", target_arch = "x86_64"))]
#[path = "avx2.rs"]
mod kernel;
use kernel::{Costs, search_four, zero_costs};

/// One byte lookup per lane. The largest price is 3 ZRLs, a symbol
/// (at most 16 bits each), and 15 amplitude bits, so this is exact.
pub(super) struct Prices {
    bits: [[u8; 16]; 64],
    minimum: [u8; 16],
}

impl Prices {
    pub(super) const EMPTY: Self = Self {
        bits: [[0; 16]; 64],
        minimum: [0; 16],
    };

    pub(super) fn new(prices: &super::AcPrices) -> Self {
        let mut bits = Self::EMPTY.bits;
        let mut minimum = Self::EMPTY.minimum;
        for (size, min) in minimum.iter_mut().enumerate().skip(1) {
            *min = prices.min_after_zero[size] as u8;
            for (run, row) in bits.iter_mut().enumerate() {
                row[size] = prices.nonzero(run, size as u8) as u8;
            }
        }
        Self { bits, minimum }
    }
}

/// Initialized once per component. Only the DC state and positions already
/// visited in this batch are read, so no clearing is needed between batches.
pub(super) struct Scratch {
    costs: [Costs; 64],
    savings: [Costs; 64],
    steps: [[u32; LANES]; 64],
    end: [u32; LANES],
}

impl Scratch {
    pub(super) fn new() -> Self {
        let zero = zero_costs();
        Self {
            costs: [zero; 64],
            savings: [zero; 64],
            steps: [[0; LANES]; 64],
            end: [0; LANES],
        }
    }

    #[inline]
    pub(super) fn trace(
        &self,
        lane: usize,
        dc: i16,
        counts: Option<&mut [u32; 257]>,
    ) -> AlignedBlock {
        traceback(dc, self.end[lane] as usize, counts, |k| {
            let step = self.steps[k][lane];
            (k, (step >> 16) as i16, (step & 63) as usize)
        })
    }
}

#[inline]
pub(super) fn search(
    _kernel: super::BatchSearch,
    t: &mut Trellis,
    len: usize,
    scale: impl Fn(usize) -> f32,
) -> bool {
    let union = t.nonzero.iter().fold(0, |u, &m| u | m);
    if len != LANES || union == 0 {
        return false;
    }
    // A position costs a full vector even when just one block opens a
    // state. Choose the measured crossover for each kernel in half lanes.
    let active: u32 = t.nonzero.iter().map(|m| m.count_ones()).sum();
    if 2 * active < kernel::MIN_HALF_LANES * union.count_ones() || !t.nonnegative_weights {
        return false;
    }
    let lambda = core::array::from_fn(|i| t.lambda * scale(i));
    if !lambda.iter().all(|&l| l.is_finite() && l >= 0.0)
        || !t.prefix[63].iter().all(|p| p.is_finite())
    {
        return false;
    }
    // SAFETY: BatchSearch is issued only for CPUs supporting this kernel.
    unsafe { search_four(t, union, &lambda) }
}
