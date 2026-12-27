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
//! Four independent blocks in both halves of a YMM register. The low
//! half prices rounded levels and the high half prices the level below.
use super::{LANES, PREFIX_BOUND_SCALE, Trellis};
use core::arch::x86_64::*;

pub(super) const MIN_HALF_LANES: u32 = 3;

pub(super) type Costs = __m128;
pub(super) fn zero_costs() -> Costs {
    // SAFETY: SSE is baseline on x86-64.
    unsafe { _mm_setzero_ps() }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load(x: &[f32; LANES]) -> __m128 {
    // SAFETY: the input holds four f32 values.
    unsafe { _mm_loadu_ps(x.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn lookup(row: &[u8; 16], sizes: __m256i) -> __m256 {
    // Each size's three high bytes read row[0] (zero). Both halves of
    // the shuffle use the same 16 prices since the run is shared.
    // SAFETY: a row has exactly 16 bytes.
    let bytes = unsafe { _mm_loadu_si128(row.as_ptr().cast()) };
    _mm256_cvtepi32_ps(_mm256_shuffle_epi8(
        _mm256_broadcastsi128_si256(bytes),
        sizes,
    ))
}

#[target_feature(enable = "avx2")]
pub(super) fn search_four(t: &mut Trellis, mut remaining: u64, lambda: &[f32; LANES]) -> bool {
    let prices = &t.prices.packed;
    let lambda4 = load(lambda);
    let lambda = _mm256_set_m128(lambda4, lambda4);
    let eob = _mm_mul_ps(lambda4, _mm_set1_ps(t.prices.eob()));
    let zero = _mm_setzero_ps();
    let inf = _mm256_set1_ps(f32::INFINITY);
    let total = load(&t.prefix[63]);
    let mut end_cost = _mm_add_ps(total, eob);
    let mut end = _mm_setzero_si128();
    let scratch = &mut t.simd;
    let mut max_save = zero;
    let mut max_level = _mm_setzero_si128();
    let mut previous = 1u64;

    while remaining != 0 {
        let k = remaining.trailing_zeros() as usize;
        remaining &= remaining - 1;
        let x = load(&t.ideal[k]);
        let a = _mm_andnot_ps(_mm_set1_ps(-0.0), x);
        let rounded = _mm_cvttps_epi32(_mm_add_ps(a, _mm_set1_ps(0.5)));
        max_level = _mm_max_epi32(max_level, rounded);
        let one = _mm_set1_epi32(1);
        let lower = _mm_sub_epi32(rounded, one);
        let valid = _mm_cmpgt_epi32(rounded, _mm_setzero_si128());
        let dual = _mm_and_si128(
            _mm_cmpgt_epi32(rounded, one),
            _mm_cmpeq_epi32(_mm_and_si128(rounded, lower), _mm_setzero_si128()),
        );
        // Only powers of two above one can change size by going down.
        let mask = _mm256_castsi256_ps(_mm256_set_m128i(dual, valid));
        let magnitude = _mm_cvtepi32_ps(rounded);
        // Nonzero magnitudes in the 15-bit table convert exactly to f32.
        // Their exponent plus one is the JPEG size.
        let size = _mm_sub_epi32(
            _mm_srli_epi32::<23>(_mm_castps_si128(magnitude)),
            _mm_set1_epi32(126),
        );
        let sizes = _mm256_set_m128i(_mm_sub_epi32(size, one), size);
        let level = _mm256_set_m128(_mm_cvtepi32_ps(lower), magnitude);
        let d = _mm256_sub_ps(_mm256_set_m128(a, a), level);
        let dist = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(t.weights[k]), d), d);
        // Inactive candidates cannot open a state in their lane.
        let dist = _mm256_blendv_ps(inf, dist, mask);
        let zeros = load(&t.prefix[k - 1]);
        let low = _mm_mul_ps(zeros, _mm_set1_ps(PREFIX_BOUND_SCALE));
        let min_rate = _mm256_mul_ps(lambda, lookup(&prices.minimum, sizes));
        let mut best = inf;
        let mut from = _mm256_setzero_ps();
        let mut scan = previous;
        loop {
            // Strict comparisons in reverse order keep the newest tied predecessor.
            let p = (63 - scan.leading_zeros() as usize) & 63;
            scan ^= 1u64 << p;
            let base = _mm_add_ps(scratch.costs[p], _mm_sub_ps(zeros, load(&t.prefix[p])));
            let row = &prices.bits[(k - p - 1) & 63];
            let cost = _mm256_add_ps(
                _mm256_add_ps(_mm256_set_m128(base, base), dist),
                _mm256_mul_ps(lambda, lookup(row, sizes)),
            );
            let pred = _mm256_castsi256_ps(_mm256_set1_epi32(p as i32));
            from = _mm256_blendv_ps(from, pred, _mm256_cmp_ps::<_CMP_LT_OQ>(cost, best));
            best = _mm256_min_ps(cost, best);
            if scan == 0 {
                break;
            }
            // All older runs are positive. Every candidate has to be
            // unable to improve its own best before we stop the scan.
            let bound = _mm_sub_ps(low, scratch.savings[p]);
            let bound = _mm256_add_ps(_mm256_add_ps(_mm256_set_m128(bound, bound), dist), min_rate);
            if _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(bound, best)) == 0 {
                break;
            }
        }
        // On a tie between levels retain the rounded level and its path.
        let rounded_cost = _mm256_castps256_ps128(best);
        let lower_cost = _mm256_extractf128_ps::<1>(best);
        let down = _mm_cmplt_ps(lower_cost, rounded_cost);
        let best = _mm_min_ps(rounded_cost, lower_cost);
        let level = _mm_add_epi32(rounded, _mm_castps_si128(down));
        // The sign bit of the original float also gives the signed
        // integer sign needed by PSIGND for every nonzero candidate.
        let signed = _mm_sign_epi32(level, _mm_castps_si128(x));
        let pred = _mm_blendv_ps(
            _mm256_castps256_ps128(from),
            _mm256_extractf128_ps::<1>(from),
            down,
        );
        let path = _mm_or_si128(_mm_slli_epi32::<16>(signed), _mm_castps_si128(pred));
        // SAFETY: each step has room for four packed u32 values.
        unsafe { _mm_storeu_si128(scratch.steps[k].as_mut_ptr().cast(), path) };
        let prefix = load(&t.prefix[k]);
        scratch.savings[k] = max_save;
        max_save = _mm_max_ps(max_save, _mm_sub_ps(prefix, best));
        scratch.costs[k] = best;
        previous |= 1u64 << k;
        let tail = _mm_sub_ps(total, prefix);
        let cost = _mm_add_ps(_mm_add_ps(best, tail), if k == 63 { zero } else { eob });
        let win = _mm_cmplt_ps(cost, end_cost);
        end = _mm_blendv_epi8(end, _mm_set1_epi32(k as i32), _mm_castps_si128(win));
        end_cost = _mm_min_ps(cost, end_cost);
    }
    // A larger size would wrap the shuffle index. Discard the whole
    // batch before tracing any paths or updating the final counts.
    if _mm_movemask_epi8(_mm_cmpgt_epi32(max_level, _mm_set1_epi32(32767))) != 0 {
        return false;
    }
    // SAFETY: end holds four u32 indices.
    unsafe { _mm_storeu_si128(scratch.end.as_mut_ptr().cast(), end) };
    true
}
