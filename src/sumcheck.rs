use ark_bls12_381::Fr;
use ark_ff::{One, UniformRand};
use ark_std::rand::Rng;

// General sum-check for Claim = sum_{w in {0,1}^v} g(w), for any g: F^v -> F
// with degree <= d in each variable. d must be a true bound: if it's understated,
// d+1 evaluations don't pin down g_i and soundness is lost.
// Variable i is point[i]; cube points put bit j of w at point[j].
pub struct Prover<G: Fn(&[Fr]) -> Fr> {
    g: G,
    v: usize,
    d: usize,
    challenges: Vec<Fr>, // r_0..r_{i-1}, bound so far
}

// the point (prefix..., bits of w) with `bits` boolean coordinates appended
fn with_cube_suffix(prefix: &[Fr], w: usize, bits: usize) -> Vec<Fr> {
    let mut pt = prefix.to_vec();
    pt.extend((0..bits).map(|j| Fr::from(((w >> j) & 1) as u64)));
    pt
}

// G is the general oracle access to g, queried once at a random point
impl<G: Fn(&[Fr]) -> Fr> Prover<G> {
    pub fn new(g: G, v: usize, d: usize) -> Self {
        assert!(v >= 1 && d >= 1);
        Self {
            g,
            v,
            d,
            challenges: Vec::new(),
        }
    }

    // sum of g(prefix, w) over every boolean w filling the remaining v - prefix.len() variables
    fn sum_over_cube(&self, prefix: &[Fr]) -> Fr {
        let free = self.v - prefix.len();
        (0..1usize << free)
            .map(|w| (self.g)(&with_cube_suffix(prefix, w, free)))
            .sum()
    }

    // the big computation the verifier doesn't want to do
    pub fn claim(&self) -> Fr {
        self.sum_over_cube(&[])
    }

    // round i message: g_i(0), g_i(1), ..., g_i(d), where
    // g_i(X) = sum_w g(r_0, ..., r_{i-1}, X, w)
    // d+1 values determine g_i since it has degree <= d
    pub fn round_poly(&self) -> Vec<Fr> {
        (0..=self.d)
            .map(|t| {
                let x = Fr::from(t as u64);
                let prefix = [self.challenges.as_slice(), &[x]].concat(); // (r_0, ..., r_{i-1}, t)
                self.sum_over_cube(&prefix)
            })
            .collect()
    }

    pub fn bind(&mut self, r: Fr) {
        self.challenges.push(r);
    }
}

// Lagrange interpolation on nodes 0..=d: the degree-d polynomial through evals, at r
fn eval_at(evals: &[Fr], r: Fr) -> Fr {
    (0..evals.len())
        .map(|j| {
            let (num, den) =
                (0..evals.len())
                    .filter(|&k| k != j)
                    .fold((Fr::one(), Fr::one()), |(n, dd), k| {
                        (
                            n * (r - Fr::from(k as u64)),
                            dd * (Fr::from(j as u64) - Fr::from(k as u64)),
                        )
                    });
            evals[j] * num / den
        })
        .sum()
}

// The verifier fixes v, d and its own oracle access to g; nothing is taken from the prover.
pub struct Verifier<G: Fn(&[Fr]) -> Fr> {
    g: G,
    v: usize,
    d: usize,
    expected: Fr,        // the claim, then g_{i-1}(r_{i-1}): what g_i(0) + g_i(1) must equal
    challenges: Vec<Fr>, // r_0..r_{i-1}
}

impl<G: Fn(&[Fr]) -> Fr> Verifier<G> {
    pub fn new(g: G, v: usize, d: usize, claim: Fr) -> Self {
        Self { g, v, d, expected: claim, challenges: Vec::new() }
    }

    // check the round message g_i(0..=d); on success reply with the challenge r_i, on failure None
    pub fn receive(&mut self, evals: &[Fr], rng: &mut impl Rng) -> Option<Fr> {
        if evals.len() != self.d + 1 || evals[0] + evals[1] != self.expected {
            return None;
        }
        let r = Fr::rand(rng);
        self.expected = eval_at(evals, r);
        self.challenges.push(r);
        Some(r)
    }

    // after v rounds: the one query to g, at the random point (r_0, ..., r_{v-1})
    pub fn finish(&self) -> bool {
        self.challenges.len() == self.v && self.expected == (self.g)(&self.challenges)
    }
}

// run the v rounds between the two parties
pub fn run_protocol<P, V>(p: &mut Prover<P>, ver: &mut Verifier<V>, rng: &mut impl Rng) -> bool
where
    P: Fn(&[Fr]) -> Fr,
    V: Fn(&[Fr]) -> Fr,
{
    for _ in 0..ver.v {
        match ver.receive(&p.round_poly(), rng) {
            Some(r) => p.bind(r),
            None => return false,
        }
    }
    ver.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mle::eval_mle_on_value;
    use ark_ff::Zero;

    fn run(g: impl Fn(&[Fr]) -> Fr + Copy, v: usize, d: usize) {
        let rng = &mut ark_std::test_rng();

        let mut p = Prover::new(g, v, d);
        let c = p.claim();
        assert!(run_protocol(&mut p, &mut Verifier::new(g, v, d, c), rng));

        let mut p = Prover::new(g, v, d);
        assert!(!run_protocol(&mut p, &mut Verifier::new(g, v, d, c + Fr::one()), rng));
    }

    #[test]
    fn mle_of_stream() {
        let stream: Vec<Fr> = (0..1u64 << 6).map(Fr::from).collect();
        run(|r: &[Fr]| eval_mle_on_value(&stream, r), 6, 1);
    }

    #[test]
    fn degree_two_polynomial() {
        // g = x0^2 * x1 + 3*x2*x3^2 + x4
        run(
            |x: &[Fr]| x[0] * x[0] * x[1] + Fr::from(3u64) * x[2] * x[3] * x[3] + x[4],
            5,
            2,
        );
    }

    #[test]
    fn interpolation_matches() {
        // p(t) = 2t^2 + 5t + 7
        let p = |t: Fr| Fr::from(2u64) * t * t + Fr::from(5u64) * t + Fr::from(7u64);
        let evals: Vec<Fr> = (0..3u64).map(|t| p(Fr::from(t))).collect();
        let r = Fr::from(123456789u64);
        assert_eq!(eval_at(&evals, r), p(r));
        assert!(eval_at(&[Fr::zero(), Fr::zero()], r).is_zero());
    }
}
