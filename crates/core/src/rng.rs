//! Deterministic pseudo-random number generation for the simulation.
//!
//! Deliberately not `rand::Rng`: the sim needs *reproducible* sequences from a
//! seed so runs can be replayed and tested, with no dependency on wall-clock or
//! OS entropy. This is xorshift64\* — fast, small, and fully determined by its seed.

/// Seedable PRNG producing a deterministic sequence for a given seed.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Create an RNG from a seed. A seed of 0 would stall xorshift, so it is
    /// remapped to a fixed non-zero constant.
    pub fn new(seed: u64) -> Self {
        // xorshift has a degenerate all-zero state; splitmix64-style scrambling
        // guarantees any input seed lands on a usable one.
        let mut s = seed;
        s ^= s >> 30;
        s = s.wrapping_mul(0xbf58476d1ce4e5b9);
        s ^= s >> 27;
        s = s.wrapping_mul(0x94d049bb133111eb);
        s ^= s >> 31;
        Self { state: if s == 0 { 0x9E3779B97F4A7C15 } else { s } }
    }

    /// Next raw 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    /// Uniform `f32` in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        // 24 bits of mantissa is enough for gameplay randomness and avoids the
        // precision loss of using all 64 bits.
        let v = (self.next_u64() >> 40) as f32;
        v / (1 << 24) as f32
    }

    /// Uniform `f32` in `[low, high)`.
    pub fn range_f32(&mut self, low: f32, high: f32) -> f32 {
        if high <= low {
            return low;
        }
        low + self.next_f32() * (high - low)
    }

    /// Uniform integer in `[0, max)` — used for picking spawn spokes.
    pub fn below(&mut self, max: u16) -> u16 {
        if max == 0 {
            return 0;
        }
        (self.next_u64() % max as u64) as u16
    }

    /// True with probability `chance`.
    pub fn chance(&mut self, chance: f32) -> bool {
        self.next_f32() < chance.max(0.0)
    }
}

impl Default for Rng {
    fn default() -> Self {
        // Golden-ratio constant: a well-distributed non-zero seed.
        Self::new(0x9E37_79B9_7F4A_7C15)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_produces_same_sequence() {
        let mut a = Rng::new(12345);
        let mut b = Rng::new(12345);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn different_seeds_diverge() {
        let mut a = Rng::new(1);
        let mut b = Rng::new(2);
        let same = (0..20).filter(|_| a.next_u64() == b.next_u64()).count();
        assert_eq!(same, 0, "distinct seeds must not collide");
    }

    #[test]
    fn zero_seed_is_not_degenerate() {
        // A raw xorshift with state 0 stays at 0 forever; the seed scramble must fix this.
        let mut r = Rng::new(0);
        let first = r.next_u64();
        assert_ne!(first, 0);
        assert_ne!(r.next_u64(), 0);
    }

    #[test]
    fn next_f32_stays_in_unit_range() {
        let mut r = Rng::new(7);
        for _ in 0..1000 {
            let v = r.next_f32();
            assert!((0.0..1.0).contains(&v), "out of range: {v}");
        }
    }

    #[test]
    fn range_f32_respects_bounds() {
        let mut r = Rng::new(99);
        for _ in 0..500 {
            let v = r.range_f32(-5.0, 5.0);
            assert!((-5.0..5.0).contains(&v), "out of range: {v}");
        }
    }

    #[test]
    fn inverted_range_returns_low() {
        let mut r = Rng::new(3);
        assert_eq!(r.range_f32(10.0, 5.0), 10.0);
    }

    #[test]
    fn below_respects_max() {
        let mut r = Rng::new(42);
        for _ in 0..500 {
            assert!(r.below(16) < 16);
        }
        // Zero max must not divide by zero.
        assert_eq!(r.below(0), 0);
    }

    #[test]
    fn chance_is_bounded() {
        let mut r = Rng::new(5);
        assert!(!r.chance(0.0));
        for _ in 0..100 {
            assert!(r.chance(1.0));
        }
    }

    #[test]
    fn distribution_is_roughly_uniform() {
        // Sanity check that low bits are not degenerate: bucketed counts should be
        // broadly even across 8 buckets over many samples.
        let mut r = Rng::new(2024);
        let mut buckets = [0u32; 8];
        for _ in 0..8000 {
            buckets[(r.next_f32() * 8.0) as usize] += 1;
        }
        for (i, b) in buckets.iter().enumerate() {
            assert!(*b > 500, "bucket {i} underfilled: {b}");
            assert!(*b < 1500, "bucket {i} overfilled: {b}");
        }
    }
}