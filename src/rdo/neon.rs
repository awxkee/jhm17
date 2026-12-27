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
//! Four independent AC searches in zigzag order, one block per NEON lane.
use super::{LANES, PREFIX_BOUND_SCALE, Trellis};
use core::arch::aarch64::*;

pub(super) const MIN_HALF_LANES: u32 = 4;

pub(super) type Costs = float32x4_t;
pub(super) fn zero_costs() -> Costs {
    // SAFETY: NEON is baseline on AArch64.
    unsafe { vdupq_n_f32(0.0) }
}

#[inline]
#[target_feature(enable = "neon")]
fn load(x: &[f32; LANES]) -> float32x4_t {
    // SAFETY: the input holds four f32 values.
    unsafe { vld1q_f32(x.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn lookup(row: &[u8; 16], size: uint32x4_t) -> float32x4_t {
    // The unused bytes of each size index read row[0], which is zero.
    // SAFETY: the row is exactly one vector.
    let table = unsafe { vld1q_u8(row.as_ptr()) };
    let bits = vqtbl1q_u8(table, vreinterpretq_u8_u32(size));
    vcvtq_f32_u32(vreinterpretq_u32_u8(bits))
}

#[target_feature(enable = "neon")]
pub(super) fn search_four(t: &mut Trellis, mut remaining: u64, lambda: &[f32; LANES]) -> bool {
    let prices = &t.prices.packed;
    let lambda = load(lambda);
    let eob = vmulq_n_f32(lambda, t.prices.eob());
    let zero = vdupq_n_f32(0.);
    let zeroi = vdupq_n_u32(0);
    let inf = vdupq_n_f32(f32::INFINITY);
    let total = load(&t.prefix[63]);
    let mut end_cost = vaddq_f32(total, eob);
    let mut end = zeroi;
    let scratch = &mut t.simd;
    let mut max_save = zero;
    let mut max_level = zeroi;
    let mut previous = 1u64; // DC is always reachable.

    while remaining != 0 {
        let k = remaining.trailing_zeros() as usize;
        remaining &= remaining - 1;
        let x = load(&t.ideal[k]);
        let a = vabsq_f32(x);
        let rounded = vcvtq_u32_f32(vaddq_f32(a, vdupq_n_f32(0.5)));
        max_level = vmaxq_u32(max_level, rounded);
        let lower = vsubq_u32(rounded, vdupq_n_u32(1));
        let dual = vandq_u32(
            vcgtq_u32(rounded, vdupq_n_u32(1)),
            vceqzq_u32(vandq_u32(rounded, lower)),
        );
        let size = vsubq_u32(vdupq_n_u32(32), vclzq_u32(rounded));
        let lower_size = vsubq_u32(size, vdupq_n_u32(1));

        // Infinite distortion makes a missing state unreachable in just
        // that lane. Match scalar rounding, including both multiplies.
        let weight = vdupq_n_f32(t.weights[k]);
        let distortion = |level| {
            let d = vsubq_f32(a, vcvtq_f32_u32(level));
            vmulq_f32(vmulq_f32(weight, d), d)
        };
        let rounded_dist = vbslq_f32(vcgtq_u32(rounded, zeroi), distortion(rounded), inf);
        let lower_dist = vbslq_f32(dual, distortion(lower), inf);
        let zeros = load(&t.prefix[k - 1]);
        let low = vmulq_n_f32(zeros, PREFIX_BOUND_SCALE);
        let rounded_rate = vmulq_f32(lambda, lookup(&prices.minimum, size));
        let lower_rate = vmulq_f32(lambda, lookup(&prices.minimum, lower_size));
        // A single lower bound covers both candidates. Even when the
        // minimum distortion and rate come from different levels it can
        // only underestimate their costs. Compare with the rounded best
        // so an older rounded level may still tie and beat a lower one.
        let min_rate = vminq_f32(rounded_rate, vbslq_f32(dual, lower_rate, inf));
        let min_distortion = vminq_f32(rounded_dist, lower_dist);
        let mut best = inf;
        let mut lower_best = inf;
        let mut from = zeroi;
        let mut lower_from = zeroi;
        let mut scan = previous;
        loop {
            // Newest first, strict comparisons retain the nearest tied
            // predecessor. Every lane uses the same run at this position.
            // p and the run are both in 0..64. The masks let LLVM
            // omit bounds checks in this loop.
            let p = (63 - scan.leading_zeros() as usize) & 63;
            scan ^= 1u64 << p;
            let base = vaddq_f32(scratch.costs[p], vsubq_f32(zeros, load(&t.prefix[p])));
            let row = &prices.bits[(k - p - 1) & 63];
            let rounded_cost = vaddq_f32(
                vaddq_f32(base, rounded_dist),
                vmulq_f32(lambda, lookup(row, size)),
            );
            let lower_cost = vaddq_f32(
                vaddq_f32(base, lower_dist),
                vmulq_f32(lambda, lookup(row, lower_size)),
            );
            let pred = vdupq_n_u32(p as u32);
            from = vbslq_u32(vcltq_f32(rounded_cost, best), pred, from);
            lower_from = vbslq_u32(vcltq_f32(lower_cost, lower_best), pred, lower_from);
            best = vminq_f32(rounded_cost, best);
            lower_best = vminq_f32(lower_cost, lower_best);
            if scan == 0 {
                break;
            }
            // Savings at p cover strictly older states, all with positive
            // runs. Stop once every lane can prune both levels.
            let bound = vsubq_f32(low, scratch.savings[p]);
            let keep = vcltq_f32(vaddq_f32(vaddq_f32(bound, min_distortion), min_rate), best);
            if vmaxvq_u32(keep) == 0 {
                break;
            }
        }
        // A true comparison mask is -1. Only a strictly cheaper lower
        // level wins. Pack the signed level and predecessor for traceback.
        let down = vcltq_f32(lower_best, best);
        let level = vaddq_u32(rounded, down);
        let neg = vcltzq_f32(x);
        let signed = vsubq_u32(veorq_u32(level, neg), neg);
        let pred = vbslq_u32(down, lower_from, from);
        let path = vorrq_u32(vshlq_n_u32::<16>(signed), pred);
        // SAFETY: each step has room for four packed u32 values.
        unsafe { vst1q_u32(scratch.steps[k].as_mut_ptr(), path) };
        best = vminq_f32(best, lower_best);
        let prefix = load(&t.prefix[k]);
        scratch.savings[k] = max_save;
        max_save = vmaxq_f32(max_save, vsubq_f32(prefix, best));
        scratch.costs[k] = best;
        previous |= 1u64 << k;

        // Closing in forward order keeps the earliest end on a tie.
        let tail = vsubq_f32(total, prefix);
        let cost = vaddq_f32(vaddq_f32(best, tail), if k == 63 { zero } else { eob });
        end = vbslq_u32(vcltq_f32(cost, end_cost), vdupq_n_u32(k as u32), end);
        end_cost = vminq_f32(cost, end_cost);
    }
    // TBL returns zero for out-of-range indices. Discard any such batch
    // before emitting levels or updating histograms, and use scalar prices.
    if vmaxvq_u32(max_level) >= 1 << 15 {
        return false;
    }
    // SAFETY: end holds four u32 indices.
    unsafe { vst1q_u32(scratch.end.as_mut_ptr(), end) };
    true
}
