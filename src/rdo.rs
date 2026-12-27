/*
 * // Copyright (c) Radzivon Bartoshyk 10/2026. All rights reserved.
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
//! Rate-distortion optimized quantization.
//!
//! A block's AC levels are chosen by a dynamic program over the zigzag scan
//! whose state is the position of the last nonzero level. The rate is the real
//! JPEG structure: one run/size symbol plus `size` extra bits per nonzero,
//! a ZRL symbol per 16 skipped zeros and an EOB symbol when the block ends
//! early. Symbol prices estimate the final rate using Huffman code lengths fitted to
//! a plain first pass; final tables are refitted after RDO.
//! Distortion is squared error in quantizer units, mildly tilted toward the
//! pixel domain: the quantization table is the perceptual weighting.

use crate::encoder::AlignedBlock;
use crate::huffman::HuffmanTable;
use crate::quantization::QuantizationTable;
use crate::writer::ZIGZAG;
use alloc::vec::Vec;

#[cfg(any(
    all(feature = "neon", target_arch = "aarch64"),
    all(feature = "avx2", target_arch = "x86_64")
))]
mod batch;

/// Only CPU selection can construct this token. A scalar encoder holds None.
#[derive(Clone, Copy)]
pub(crate) struct BatchSearch(());

impl BatchSearch {
    pub(crate) fn for_cpu(_cpu: crate::simd::CpuFeatures) -> Option<Self> {
        #[cfg(all(feature = "avx2", target_arch = "x86_64"))]
        if _cpu.avx2() {
            return Some(Self(()));
        }
        cfg!(all(feature = "neon", target_arch = "aarch64")).then_some(Self(()))
    }
}

/// Options for rate-distortion optimized quantization
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RdoOptions {
    /// Rate price per bit in quantizer-unit² of distortion.
    ///
    /// Larger values trade quality for bytes. `0.0` keeps the plain rounding quantizer.
    pub lambda: f32,

    /// Multiplier on the distortion of subsampled chroma components
    pub chroma_weight: f32,

    /// Multiplier on the distortion of full-resolution (4:4:4) chroma components
    pub chroma_weight_full: f32,

    /// Exponent of the per-position distortion weight `(step / mean step)^(2·gamma)`
    ///
    /// `0.0` measures error in quantizer units (the table is the perceptual
    /// weighting), `1.0` measures plain squared pixel error.
    pub distortion_power: f32,

    /// Blend toward the 4×4-tile perceptual weights.
    pub tile_weights: f32,

    /// Apply the tile weights to subsampled chroma components too
    pub tile_chroma: bool,

    /// Apply the tile weights to full-resolution (4:4:4) chroma components too.
    pub tile_chroma_full: bool,

    /// Adaptive quantization strength: each block's λ is scaled by
    /// `(activity / median activity)^(aq_strength / 2)`, clamped to
    /// `[aq_min, aq_max]`, so busy blocks drop more levels and flat blocks
    /// keep more. `0.0` disables it.
    pub aq_strength: f32,

    /// Lowest per-block λ scale (protection of flat blocks)
    pub aq_min: f32,

    /// Highest per-block λ scale (`1.0` = protect-only, never coarsen)
    pub aq_max: f32,

    /// Apply the per-block λ scale to chroma blocks too (from their own activity)
    pub aq_chroma: bool,

    /// Brightness tilt of the luma λ scale: `× (mean / 128)^b` from the block's
    /// DC. `0.0` disables it.
    pub aq_brightness: f32,

    /// Upper limit of the brightness factor (`1.0` = protect dark blocks only)
    pub aq_brightness_max: f32,

    /// Clip continuation of white luma pixels before the DCT
    pub clip: crate::clip::ClipOptions,
}

impl Default for RdoOptions {
    fn default() -> Self {
        RdoOptions {
            lambda: 0.05,
            chroma_weight: 3.0,
            chroma_weight_full: 1.0,
            distortion_power: 0.35,
            tile_weights: 0.5,
            tile_chroma: true,
            tile_chroma_full: false,
            aq_strength: 0.75,
            aq_min: 0.5,
            aq_max: 2.0,
            aq_chroma: true,
            aq_brightness: 0.5,
            aq_brightness_max: 8.0,
            clip: crate::clip::ClipOptions::default(),
        }
    }
}

/// Bit prices of the AC symbols of one Huffman table destination
pub(crate) struct AcPrices {
    symbol: [f32; 256],
    min_after_zero: [f32; 32],
    #[cfg(any(
        all(feature = "neon", target_arch = "aarch64"),
        all(feature = "avx2", target_arch = "x86_64")
    ))]
    packed: batch::Prices,
}

impl AcPrices {
    /// Prices from symbol counts: code lengths of the table those counts would
    /// produce, with every unseen symbol counted once so it gets a long code
    /// instead of none.
    pub fn from_frequencies(freq: &[u32; 257]) -> AcPrices {
        let mut smoothed = *freq;
        for f in smoothed.iter_mut().take(256) {
            *f = (*f).max(1);
        }
        let table = HuffmanTable::new_optimized(smoothed);
        let mut symbol = [0f32; 256];
        for (s, price) in symbol.iter_mut().enumerate() {
            *price = table.get_for_value(s as u8).0 as f32;
        }
        let mut prices = AcPrices {
            symbol,
            min_after_zero: [0.0; 32],
            #[cfg(any(
                all(feature = "neon", target_arch = "aarch64"),
                all(feature = "avx2", target_arch = "x86_64")
            ))]
            packed: batch::Prices::EMPTY,
        };
        // Every longer positive run adds ZRLs to one of runs 1..=16.
        for size in 0..32 {
            prices.min_after_zero[size] = (1..=16)
                .map(|run| prices.nonzero(run, size as u8))
                .fold(f32::INFINITY, f32::min);
        }
        #[cfg(any(
            all(feature = "neon", target_arch = "aarch64"),
            all(feature = "avx2", target_arch = "x86_64")
        ))]
        {
            prices.packed = batch::Prices::new(&prices);
        }
        prices
    }

    #[inline]
    fn eob(&self) -> f32 {
        self.symbol[0x00]
    }

    #[inline]
    fn zrl(&self) -> f32 {
        self.symbol[0xF0]
    }

    /// Bits of a nonzero level of `size` bits after `run` zeros
    #[inline]
    fn nonzero(&self, run: usize, size: u8) -> f32 {
        (run >> 4) as f32 * self.zrl()
            + self.symbol[((run & 15) << 4) | size as usize]
            + size as f32
    }
}

/// AC energy of a block of DCT coefficients
pub(crate) fn block_activity(coefficients: &AlignedBlock) -> f32 {
    coefficients.data[1..]
        .iter()
        .map(|&c| {
            let c = c as f32;
            c * c
        })
        .sum()
}

/// Lowest median activity AQ measures against: a pixel standard deviation of
/// one level (activity is `64² ·` variance).
///
/// Blocks below it mask nothing: their λ is never raised, and they are left
/// out of the median. Images that are largely flat (graphics, white pages,
/// black sky around a planet or asteroid) would otherwise pull the median
/// down to the flat background, rank every textured block as busy and
/// coarsen all of the actual content by the full `aq_max`; and a median of
/// zero would raise smooth gradients until they collapse into DC-only blocks,
/// i.e. banding.
const AQ_MIN_MEDIAN_ACTIVITY: f32 = 4096.0;

/// Per-block λ scales from block activities, relative to the median activity
/// of the blocks with content: `(activity / median)^(aq_strength / 2)`,
/// clamped to `[aq_min, aq_max]`
pub(crate) fn aq_lambda_scales(activities: &[f32], options: &RdoOptions) -> Vec<f32> {
    let mut selected = Vec::with_capacity(activities.len());
    selected.extend(
        activities
            .iter()
            .copied()
            .filter(|&a| a >= AQ_MIN_MEDIAN_ACTIVITY),
    );
    let middle = selected.len() / 2;
    let median = if selected.is_empty() {
        AQ_MIN_MEDIAN_ACTIVITY
    } else {
        *selected
            .select_nth_unstable_by(middle, |a, b| a.partial_cmp(b).unwrap())
            .1
    };
    selected.clear();
    selected.resize(activities.len(), 0.0);
    let (lo, hi) = (options.aq_min.min(options.aq_max), options.aq_max);
    let exponent = options.aq_strength * 0.5;
    // Reuse the selection's allocation for the scales, in original block order.
    for (scale, &a) in selected.iter_mut().zip(activities) {
        *scale = if a <= 0.0 {
            lo
        } else {
            pow_no_libm(a / median, exponent).clamp(lo, hi)
        };
    }
    selected
}

/// Per-position distortion weights in zigzag order for one component
pub(crate) fn distortion_weights(
    table: &QuantizationTable,
    options: &RdoOptions,
    channel_weight: f32,
    tiled: bool,
) -> [f32; 64] {
    let mean = (1..64).map(|z| table.step(z)).sum::<f32>() / 63.0;
    let mut weights = [channel_weight; 64];
    if options.distortion_power != 0.0 {
        for (k, &z) in ZIGZAG.iter().enumerate().skip(1) {
            weights[k] = channel_weight
                * pow_no_libm(
                    table.step(z as usize) / mean,
                    2.0 * options.distortion_power,
                );
        }
    }
    if options.tile_weights != 0.0 && tiled {
        // Pixel SSE is step² times the quantizer-unit error.
        let mut tile = [0f32; 64];
        for (k, &z) in ZIGZAG.iter().enumerate().skip(1) {
            let step = table.step(z as usize) / mean;
            tile[k] = TILE4_WEIGHTS[z as usize] * step * step;
        }
        let scale = weights[1..].iter().sum::<f32>() / tile[1..].iter().sum::<f32>();
        let t = options.tile_weights;
        for k in 1..64 {
            weights[k] = pow_no_libm(weights[k], 1.0 - t) * pow_no_libm(tile[k] * scale, t);
        }
    }
    weights
}

/// Pixel-SSE weight of each 8×8 DCT position (natural order) under the 4×4-tile
/// weighted DCT error metric of hpvca (`cost::DISTORTION_WEIGHTS`: DC 1.8,
/// first AC 1.0, (1,1) 0.8, (0,2) 0.4, higher 0.2): `diag(Bᵀ Q B)` with `B`
/// the orthonormal 8-point DCT split into two 4-sample tiles.
#[rustfmt::skip]
#[allow(clippy::approx_constant)] // Empirical weights, not logarithm constants.
static TILE4_WEIGHTS: [f32; 64] = [
    1.8000, 1.6531, 1.0000, 0.9153, 0.4000, 0.4897, 0.2000, 0.3419,
    1.6531, 1.5255, 0.9606, 0.8663, 0.3642, 0.4571, 0.2000, 0.3290,
    1.0000, 0.9606, 0.8000, 0.6565, 0.2000, 0.3107, 0.2000, 0.2723,
    0.9153, 0.8663, 0.6565, 0.5634, 0.2202, 0.3010, 0.2000, 0.2613,
    0.4000, 0.3642, 0.2000, 0.2202, 0.2000, 0.2090, 0.2000, 0.2065,
    0.4897, 0.4571, 0.3107, 0.3010, 0.2090, 0.2322, 0.2000, 0.2192,
    0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000, 0.2000,
    0.3419, 0.3290, 0.2723, 0.2613, 0.2065, 0.2192, 0.2000, 0.2111,
];

/// `base.powf(exp)` for positive `base` without a math library
pub(crate) fn pow_no_libm(base: f32, exp: f32) -> f32 {
    // exp2(exp * log2(base)) via the IEEE representation plus short series.
    let bits = base.to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 127;
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000); // in [1, 2)
    // ln(m) = 2·atanh(s), s = (m − 1) / (m + 1) ≤ 1/3, four terms are within 1e-5
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let ln_m = 2.0 * s * (1.0 + s2 * (1.0 / 3.0 + s2 * (0.2 + s2 * (1.0 / 7.0))));
    let log2_m = ln_m * core::f32::consts::LOG2_E;
    let y = exp * (e as f32 + log2_m);
    let yi = y.floor_();
    let yf = y - yi;
    // 2^yf on [0, 1)
    let p = 1.0
        + yf * (core::f32::consts::LN_2
            + yf * (0.240_226_5 + yf * (0.055_504_1 + yf * (0.009_618_1 + yf * 0.001_333_3))));
    f32::from_bits(((yi as i32 + 127) as u32) << 23) * p
}

trait Floor {
    fn floor_(self) -> f32;
}

impl Floor for f32 {
    #[inline]
    fn floor_(self) -> f32 {
        let i = self as i32 as f32;
        if i > self { i - 1.0 } else { i }
    }
}

#[inline]
fn size_of(level: i32) -> u8 {
    (32 - level.leading_zeros()) as u8
}

#[inline]
fn dc_only_block(dc: i16) -> AlignedBlock {
    let mut block = AlignedBlock::default();
    block.data[0] = dc;
    block
}

/// Each SIMD lane prepares one block. Prefix sums run in zigzag order within
/// each lane, so every addition rounds exactly as in the single-block search.
pub(crate) const LANES: usize = 4;

// Rounding allowance for the predecessor bound, derived in search().
const PREFIX_BOUND_SCALE: f32 = 1.0 - 2.0 * f32::EPSILON;

/// Scratch space shared by the batches of one component. Each lane has
/// its own rate multiplier and independent path through the trellis.
pub(crate) struct Trellis<'a> {
    table: &'a QuantizationTable,
    prices: &'a AcPrices,
    weights: &'a [f32; 64],
    lambda: f32,
    nonnegative_weights: bool,
    dc: [i16; LANES],
    ideal: [[f32; LANES]; 64],
    prefix: [[f32; LANES]; 64],
    nonzero: [u64; LANES],
    #[cfg(any(
        all(feature = "neon", target_arch = "aarch64"),
        all(feature = "avx2", target_arch = "x86_64")
    ))]
    simd: batch::Scratch,
}

impl<'a> Trellis<'a> {
    pub(crate) fn new(
        table: &'a QuantizationTable,
        prices: &'a AcPrices,
        weights: &'a [f32; 64],
        lambda: f32,
    ) -> Self {
        Self {
            table,
            prices,
            weights,
            lambda,
            nonnegative_weights: weights.iter().all(|&w| w >= 0.0),
            dc: [0; LANES],
            ideal: [[0.0; LANES]; 64],
            prefix: [[0.0; LANES]; 64],
            nonzero: [0; LANES],
            #[cfg(any(
                all(feature = "neon", target_arch = "aarch64"),
                all(feature = "avx2", target_arch = "x86_64")
            ))]
            simd: batch::Scratch::new(),
        }
    }

    pub(crate) fn prepare(&mut self, blocks: &[AlignedBlock]) {
        debug_assert!((1..=LANES).contains(&blocks.len()));
        for (dc, block) in self.dc.iter_mut().zip(blocks) {
            *dc = self.table.quantize(block.data[0], 0);
        }
        if blocks
            .iter()
            .all(|b| self.table.all_ac_round_to_zero(&b.data))
        {
            self.nonzero = [0; LANES];
            return;
        }
        self.prepare_ac(blocks, |b, z| b.data[z] as f32);
    }

    /// Q2 coefficients use the same steps as the original JPEG samples.
    pub(crate) fn prepare_precise(&mut self, blocks: &[[i32; 64]]) {
        debug_assert!((1..=LANES).contains(&blocks.len()));
        for (dc, block) in self.dc.iter_mut().zip(blocks) {
            *dc = self.table.quantize_precise(block[0], 0);
        }
        if blocks
            .iter()
            .all(|b| self.table.all_precise_ac_round_to_zero(b))
        {
            self.nonzero = [0; LANES];
            return;
        }
        self.prepare_ac(blocks, |b, z| b[z] as f32 * 0.25);
    }

    #[inline]
    fn prepare_ac<T>(&mut self, blocks: &[T], coefficient: impl Fn(&T, usize) -> f32) {
        // Repeat the first input in unused lanes of a short final batch.
        // Only the real lanes are searched and counted.
        let inputs: [&T; LANES] = core::array::from_fn(|i| blocks.get(i).unwrap_or(&blocks[0]));
        // Keep the shared inputs outside the lane loop so the compiler
        // can broadcast each weight and update all four prefixes together.
        let table = self.table;
        let weights = self.weights;
        let mut sum = [0.0; LANES];
        let mut halves = [[0u32; LANES]; 2];
        let mut mask = [0u32; LANES];
        for (k, &z) in ZIGZAG.iter().enumerate().skip(1) {
            let z = usize::from(z) & 63;
            let step = table.step(z);
            let weight = weights[k];
            for lane in 0..LANES {
                let x = coefficient(inputs[lane], z) / step;
                self.ideal[k][lane] = x;
                sum[lane] += weight * x * x;
                self.prefix[k][lane] = sum[lane];
                // Same test as (abs(x) + 0.5) as i32 != 0. Keep the mask
                // lanes 32 bits wide to match the floating-point lanes.
                mask[lane] |= u32::from(x.abs() + 0.5 >= 1.0) << (k & 31);
            }
            if k & 31 == 31 {
                halves[k / 32] = mask;
                mask = [0; LANES];
            }
        }
        self.nonzero =
            core::array::from_fn(|i| u64::from(halves[0][i]) | (u64::from(halves[1][i]) << 32));
    }

    /// Search dense groups together. Defer traceback to the caller's lane
    /// loop, which knows which blocks contribute to the final AC histogram.
    #[inline]
    pub(crate) fn search_batch(
        &mut self,
        _kernel: Option<BatchSearch>,
        len: usize,
        scale: impl Fn(usize) -> f32,
    ) -> impl Fn(usize, Option<&mut [u32; 257]>) -> AlignedBlock {
        #[cfg(any(
            all(feature = "neon", target_arch = "aarch64"),
            all(feature = "avx2", target_arch = "x86_64")
        ))]
        let vectorized = _kernel.is_some_and(|kernel| batch::search(kernel, self, len, &scale));
        move |lane, counts| {
            debug_assert!(lane < len);
            #[cfg(any(
                all(feature = "neon", target_arch = "aarch64"),
                all(feature = "avx2", target_arch = "x86_64")
            ))]
            if vectorized {
                return self.simd.trace(lane, self.dc[lane], counts);
            }
            self.quantize(lane, scale(lane), counts)
        }
    }

    #[inline]
    fn quantize(
        &self,
        lane: usize,
        lambda_scale: f32,
        final_ac: Option<&mut [u32; 257]>,
    ) -> AlignedBlock {
        if self.nonzero[lane] == 0 {
            if let Some(freq) = final_ac {
                freq[0] += 1;
            }
            return dc_only_block(self.dc[lane]);
        }
        search(self, lane, self.lambda * lambda_scale, final_ac)
    }
}

/// Choose between zero, the rounded magnitude and one below it.
/// A level rounding to zero never opens a state.
fn search(
    trellis: &Trellis<'_>,
    lane: usize,
    lambda: f32,
    final_ac: Option<&mut [u32; 257]>,
) -> AlignedBlock {
    let prices = trellis.prices;
    let weights = trellis.weights;
    let prefix = &trellis.prefix;
    let dc = trellis.dc[lane];

    // For nonnegative costs we can bound all older paths together. Preserve
    // the original tail-only comparisons for out-of-range RDO settings.
    let use_cost_bound = lambda.is_finite()
        && lambda >= 0.0
        && prefix[63][lane].is_finite()
        && trellis.nonnegative_weights;
    let bound_lambda = if use_cost_bound { lambda } else { 0.0 };

    // A completed state never changes. Keep its prefix, cost and traceback
    // beside its position; `from` indexes the predecessor state.
    // State zero represents a path with no nonzero AC coefficients yet.
    #[derive(Clone, Copy)]
    struct State {
        position: u8,
        from: u8,
        level: i16,
        prefix: f32,
        cost: f32,
        max_saving: f32,
    }
    let mut reachable = [State {
        position: 0,
        from: 0,
        level: 0,
        prefix: 0.0,
        cost: 0.0,
        max_saving: 0.0,
    }; 64];
    let mut reachable_len = 1;
    let mut max_saving = 0.0f32;

    let mut remaining = trellis.nonzero[lane];
    while remaining != 0 {
        let k = remaining.trailing_zeros() as usize;
        remaining &= remaining - 1;
        let x = trellis.ideal[k][lane];
        let ax = x.abs();
        let rounded = (ax + 0.5) as i32;
        // Within one size category the rate and future state are identical,
        // and rounding minimizes squared error. A lower level can help only
        // when it crosses a category boundary (2, 4, 8, ...).
        let size = size_of(rounded);
        let d = ax - rounded as f32;
        let distortion = weights[k] * d * d;
        let zeros = prefix[k - 1][lane];

        // With zero cost Z and predecessor prefix P and cost C, the path
        // starts at C + (Z - P). Bound this for all remaining predecessors
        // by Z - max(P - C), including the initial state's saving of zero.
        // Both Z - P and any positive P - C are at most Z. Reserve 2 eps
        // for rounding those differences and the scaling itself (each at
        // most 0.5 eps * Z, with subnormal differences exact). The actual
        // cost below retains its original order of operations.
        let low = if use_cost_bound {
            zeros * PREFIX_BOUND_SCALE
        } else {
            zeros
        };
        let path_cost = |p: &State, distortion, size| {
            let run = k - usize::from(p.position) - 1;
            p.cost + (zeros - p.prefix) + distortion + lambda * prices.nonzero(run, size)
        };

        // Price the newest state first, as in the reverse scan. Every
        // remaining predecessor must skip at least one coefficient.
        let mut predecessors = &reachable[..reachable_len];
        let newest = if use_cost_bound {
            predecessors.split_off_last()
        } else {
            None
        };
        let initial = |d, size| newest.map_or(f32::INFINITY, |p| path_cost(p, d, size));
        let min_rate = bound_lambda * prices.min_after_zero[usize::from(size)];
        let mut best = initial(distortion, size);
        let mut best_from = reachable_len - 1;
        let mut l = rounded;
        if rounded >= 2 && (rounded as u32).is_power_of_two() {
            // Both candidates in one pass over the predecessors. The lower level
            // keeps its own best and wins only when strictly cheaper, matching
            // two sequential passes; its bound also includes the rounded best.
            let lower = rounded - 1;
            let lower_size = size - 1;
            let dl = ax - lower as f32;
            let lower_distortion = weights[k] * dl * dl;
            let lower_min_rate = bound_lambda * prices.min_after_zero[usize::from(lower_size)];
            let mut lower_best = initial(lower_distortion, lower_size);
            let mut lower_from = best_from;
            for (i, predecessor) in predecessors.iter().enumerate().rev() {
                let bound = low - predecessor.max_saving;
                let keep_rounded = bound + distortion + min_rate < best;
                let keep_lower = bound + lower_distortion + lower_min_rate < best.min(lower_best);
                if !keep_rounded && !keep_lower {
                    break;
                }
                if keep_rounded {
                    let cost = path_cost(predecessor, distortion, size);
                    if cost < best {
                        best = cost;
                        best_from = i;
                    }
                }
                if keep_lower {
                    let cost = path_cost(predecessor, lower_distortion, lower_size);
                    if cost < lower_best {
                        lower_best = cost;
                        lower_from = i;
                    }
                }
            }
            if lower_best < best {
                best = lower_best;
                best_from = lower_from;
                l = lower;
            }
        } else {
            for (i, predecessor) in predecessors.iter().enumerate().rev() {
                let bound = low - predecessor.max_saving;
                if bound + distortion + min_rate >= best {
                    break;
                }
                let cost = path_cost(predecessor, distortion, size);
                if cost < best {
                    best = cost;
                    best_from = i;
                }
            }
        }
        max_saving = if use_cost_bound {
            max_saving.max(prefix[k][lane] - best)
        } else {
            prefix[k][lane]
        };
        reachable[reachable_len] = State {
            position: k as u8,
            from: best_from as u8,
            level: (if x < 0.0 { -l } else { l }) as i16,
            prefix: prefix[k][lane],
            cost: best,
            max_saving,
        };
        reachable_len += 1;
    }

    // Close the block: zeros after the last nonzero plus an EOB unless it sits at 63.
    let mut end = 0;
    let mut end_cost = f32::INFINITY;
    for (i, state) in reachable[..reachable_len].iter().enumerate() {
        if state.cost == f32::INFINITY {
            continue;
        }
        let tail = prefix[63][lane] - state.prefix;
        let eob = if state.position < 63 {
            lambda * prices.eob()
        } else {
            0.0
        };
        let cost = state.cost + tail + eob;
        if cost < end_cost {
            end_cost = cost;
            end = i;
        }
    }

    traceback(dc, end, final_ac, |i| {
        let state = reachable[i];
        (
            usize::from(state.position),
            state.level,
            usize::from(state.from),
        )
    })
}

/// Each step supplies the zigzag position, emitted level and predecessor.
/// The scalar search indexes compact states, SIMD indexes positions directly.
#[inline]
fn traceback(
    dc: i16,
    mut i: usize,
    final_ac: Option<&mut [u32; 257]>,
    step: impl Fn(usize) -> (usize, i16, usize),
) -> AlignedBlock {
    let mut out = dc_only_block(dc);
    if let Some(freq) = final_ac {
        // Count each selected nonzero's run after finding its predecessor.
        // Histogram additions commute, so traceback can visit them backwards.
        // Use emitted i16 values, including wrapped levels for extreme inputs.
        let mut next = 64;
        let mut next_size = 0;
        while i > 0 {
            let (k, value, from) = step(i);
            out.data[k] = value;
            if value != 0 {
                if next < 64 {
                    let run = next - k - 1;
                    freq[0xF0] += (run >> 4) as u32;
                    freq[((run & 15) << 4) | next_size] += 1;
                } else if k < 63 {
                    freq[0] += 1;
                }
                next = k;
                next_size = size_of(i32::from(value.unsigned_abs() & 0x7fff)) as usize;
            }
            i = from;
        }
        if next < 64 {
            let run = next - 1;
            freq[0xF0] += (run >> 4) as u32;
            freq[((run & 15) << 4) | next_size] += 1;
        } else {
            freq[0] += 1;
        }
        return out;
    }
    while i > 0 {
        let (k, value, from) = step(i);
        out.data[k] = value;
        i = from;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{QuantizationTableType, StepTuning};

    // Try both levels and every predecessor, keeping whole paths so the
    // oracle is independent of pruning, candidate masks and traceback.
    fn exhaustive_ac(
        x: &[f32; 64],
        weights: &[f32; 64],
        prices: &AcPrices,
        lambda: f32,
    ) -> [i16; 64] {
        let mut prefix = [0.0; 64];
        let mut costs = [f32::INFINITY; 64];
        let mut paths = [[0; 64]; 64];
        costs[0] = 0.0;
        for k in 1..64 {
            prefix[k] = prefix[k - 1] + weights[k] * x[k] * x[k];
            let rounded = (x[k].abs() + 0.5) as i32;
            for level in ((rounded - 1).max(1)..=rounded).rev() {
                let d = x[k].abs() - level as f32;
                let distortion = weights[k] * d * d;
                for j in (0..k).rev() {
                    let tail = prefix[k - 1] - prefix[j];
                    let bits = prices.nonzero(k - j - 1, size_of(level));
                    let cost = costs[j] + tail + distortion + lambda * bits;
                    if cost < costs[k] {
                        costs[k] = cost;
                        paths[k] = paths[j];
                        paths[k][k] = (if x[k] < 0.0 { -level } else { level }) as i16;
                    }
                }
            }
        }
        let mut best = f32::INFINITY;
        let mut end = 0;
        for k in 0..64 {
            let eob = if k == 63 { 0.0 } else { lambda * prices.eob() };
            let cost = costs[k] + (prefix[63] - prefix[k]) + eob;
            if cost < best {
                best = cost;
                end = k;
            }
        }
        paths[end]
    }

    #[test]
    fn pruned_trellis_matches_exhaustive_ac() {
        let kernel = BatchSearch::for_cpu(crate::simd::CpuFeatures::detect());
        let table = QuantizationTable::new_with_quality_tuned(
            &QuantizationTableType::Default,
            100,
            true,
            &StepTuning::PLAIN,
        );
        let mut seed = 0xa971_51e3u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for pattern in 0..3 {
            let mut freq = [1; 257];
            match pattern {
                0 => freq[..16].fill(1000),
                1 => freq[0xf0] = 10000,
                _ => freq[..256].fill_with(|| random() % 1000),
            }
            let prices = AcPrices::from_frequencies(&freq);
            for case in 0..64 {
                let mut x = [0.0; 64];
                let mut weights = [1.0; 64];
                if case == 0 {
                    // With lambda 0.025 and pattern 0, omitting the rounding
                    // margin loses a winning path after the large first AC.
                    x[1] = 1023.0;
                    x[2] = -0.9375;
                    x[14] = 0.875;
                    x[15] = -0.5625;
                    x[20] = -0.90625;
                } else {
                    for k in 1..64 {
                        x[k] = match case % 4 {
                            0 => (random() % 11) as f32 * 0.5 - 2.5,
                            1 if random() % 8 != 0 => 0.0,
                            _ => (random() % 513) as f32 / 32.0 - 8.0,
                        };
                        if case % 2 != 0 {
                            weights[k] = (random() % 4096) as f32 / 1024.0;
                        }
                    }
                }
                let mut block = [0; 64];
                for (k, &z) in ZIGZAG.iter().enumerate() {
                    block[usize::from(z)] = (x[k] * 32.0) as i32;
                }
                for lambda in [0.0, 0.025, 0.05, 0.125, 0.5, 4.0] {
                    let mut trellis = Trellis::new(&table, &prices, &weights, lambda);
                    trellis.prepare_precise(&[block; LANES]);
                    let scalar = trellis.quantize(0, 1.0, None);
                    let actual = trellis.search_batch(kernel, LANES, |_| 1.0)(0, None);
                    assert_eq!(actual.data, scalar.data);
                    assert_eq!(
                        actual.data,
                        exhaustive_ac(&x, &weights, &prices, lambda),
                        "pattern={pattern} case={case} lambda={lambda}"
                    );
                }
            }
        }
    }

    #[test]
    fn trellis_lanes_match_independent_search_across_batches() {
        let kernel = BatchSearch::for_cpu(crate::simd::CpuFeatures::detect());
        let table = QuantizationTable::new_with_quality_tuned(
            &QuantizationTableType::Default,
            75,
            true,
            &StepTuning::PLAIN,
        );
        let prices = AcPrices::from_frequencies(&[1; 257]);
        let weights = distortion_weights(&table, &RdoOptions::default(), 1.0, true);
        let mut trellis = Trellis::new(&table, &prices, &weights, 0.05);
        let mut blocks = [AlignedBlock::default(); LANES];
        for (lane, block) in blocks.iter_mut().enumerate() {
            block.data[0] = 128 * (lane as i16 + 1);
        }
        // One DC-only lane, both sides of the mask split, a final nonzero
        // without EOB and a dense block. Rotate them through short batches.
        for (lane, k) in [(1, 31), (1, 63), (2, 1), (2, 32)] {
            let z = usize::from(ZIGZAG[k]);
            blocks[lane].data[z] = -3 * table.step(z) as i16;
        }
        for z in 1..64 {
            blocks[3].data[z] = (z as i16 % 9 - 4) * table.step(z) as i16;
        }
        for len in [4, 3, 2, 1, 1, 4] {
            let precise = blocks.map(|block| block.data.map(|c| i32::from(c) * 4 + 1));
            for q2 in [false, true] {
                if q2 {
                    trellis.prepare_precise(&precise[..len]);
                } else {
                    trellis.prepare(&blocks[..len]);
                }
                let scales = [0.5, 1.0, 1.5, 2.0];
                let quantize = trellis.search_batch(kernel, len, |i| scales[..len][i]);
                for lane in 0..len {
                    let scale = scales[lane];
                    let x = ZIGZAG.map(|z| {
                        let z = usize::from(z);
                        let c = if q2 {
                            precise[lane][z] as f32 * 0.25
                        } else {
                            blocks[lane].data[z] as f32
                        };
                        c / table.step(z)
                    });
                    let mut expected = exhaustive_ac(&x, &weights, &prices, 0.05 * scale);
                    expected[0] = if q2 {
                        table.quantize_precise(precise[lane][0], 0)
                    } else {
                        table.quantize(blocks[lane].data[0], 0)
                    };
                    let mut counts = [0; 257];
                    let actual = quantize(lane, Some(&mut counts));
                    assert_eq!(actual.data, expected, "len={len} lane={lane} q2={q2}");
                    assert_eq!(counts[0], u32::from(expected[63] == 0));
                }
            }
            blocks.rotate_left(1);
        }
    }

    #[cfg(any(
        all(feature = "neon", target_arch = "aarch64"),
        all(feature = "avx2", target_arch = "x86_64")
    ))]
    #[test]
    fn four_block_search_matches_scalar_levels_and_histograms() {
        let table = QuantizationTable::new_with_quality_tuned(
            &QuantizationTableType::Default,
            100,
            true,
            &StepTuning::PLAIN,
        );
        let mut freq = [1; 257];
        freq[..16].fill(1000);
        let prices = AcPrices::from_frequencies(&freq);
        let weights = [1.0; 64];
        let search = BatchSearch::for_cpu(crate::simd::CpuFeatures::detect());
        let Some(kernel) = search else {
            return;
        };
        let mut t = Trellis::new(&table, &prices, &weights, 0.125);
        let scales = [0.0, 0.2, 1.0, 8.0];
        // Half steps exercise ties. A long gap tests ZRLs. Each lane
        // has different missing positions, signs and category changes.
        let mut blocks = [[0i32; 64]; LANES];
        for round in 0..16 {
            for (lane, block) in blocks.iter_mut().enumerate() {
                for (k, &z) in ZIGZAG.iter().enumerate() {
                    let v = (k + lane * 5 + round) % 11;
                    block[z as usize] = if (7..40).contains(&k) && round % 2 == 0 {
                        0
                    } else {
                        [0, 16, -16, 48, -48, 64, -96, 112, -240, 256, 32736][v]
                    };
                }
            }
            if round == 15 {
                // A DC-only lane beside the largest table size, including
                // its power-of-two boundary and both coefficient signs.
                blocks[0].fill(0);
                blocks[2][1] = 32767 * 32;
                blocks[3][1] = -16384 * 32;
            }
            t.prepare_precise(&blocks);
            assert!(batch::search(kernel, &mut t, LANES, |i| scales[i]));
            for (lane, scale) in scales.into_iter().enumerate() {
                let mut scalar_counts = [0; 257];
                let mut simd_counts = [0; 257];
                let expected = t.quantize(lane, scale, Some(&mut scalar_counts));
                let actual = t.simd.trace(lane, t.dc[lane], Some(&mut simd_counts));
                assert_eq!(actual.data, expected.data, "round={round} lane={lane}");
                assert_eq!(simd_counts, scalar_counts);
            }
        }
        assert!(!batch::search(kernel, &mut t, LANES, |_| -1.0));
        assert!(!batch::search(kernel, &mut t, LANES, |_| f32::NAN));
        blocks[2][1] = 32768 * 32;
        t.prepare_precise(&blocks);
        assert!(!batch::search(kernel, &mut t, LANES, |_| 1.0));
    }

    #[test]
    fn aq_median_ignores_flat_background() {
        // 70% black sky around textured content: the content's own median
        // block must keep λ unscaled instead of being coarsened to aq_max.
        let activities: Vec<f32> = (0..100)
            .map(|i| {
                if i < 70 {
                    0.0
                } else {
                    4096.0 * (6.0 + (i % 5) as f32)
                }
            })
            .collect();
        let options = RdoOptions::default();
        let scales = aq_lambda_scales(&activities, &options);
        let mut content = scales[70..].to_vec();
        content.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(
            (content[content.len() / 2] - 1.0).abs() < 1e-6,
            "{content:?}"
        );
        assert!(scales[..70].iter().all(|&s| s == options.aq_min));
    }

    #[test]
    fn aq_does_not_coarsen_gradients_on_flat_images() {
        // 60% pure white blocks put the median at zero; the rest are a smooth
        // ramp with half a level of deviation (activity 64² · 0.25).
        let activities: Vec<f32> = (0..100)
            .map(|i| if i < 60 { 0.0 } else { 1024.0 })
            .collect();
        let scales = aq_lambda_scales(&activities, &RdoOptions::default());
        assert!(
            scales[60..].iter().all(|&s| s <= 1.0),
            "{:?}",
            &scales[60..]
        );
    }
}
