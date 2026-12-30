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

// What the verifier talks to: any prover that sends round messages and binds challenges.
pub trait SumcheckProver {
    fn claim(&self) -> Fr;
    fn round_poly(&self) -> Vec<Fr>;
    fn bind(&mut self, r: Fr);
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
}

impl<G: Fn(&[Fr]) -> Fr> SumcheckProver for Prover<G> {
    // the big computation the verifier doesn't want to do
    fn claim(&self) -> Fr {
        self.sum_over_cube(&[])
    }

    // round i message: g_i(0), g_i(1), ..., g_i(d), where
    // g_i(X) = sum_w g(r_0, ..., r_{i-1}, X, w)
    // d+1 values determine g_i since it has degree <= d
    fn round_poly(&self) -> Vec<Fr> {
        (0..=self.d)
            .map(|t| {
                let x = Fr::from(t as u64);
                let prefix = [self.challenges.as_slice(), &[x]].concat(); // (r_0, ..., r_{i-1}, t)
                self.sum_over_cube(&prefix)
            })
            .collect()
    }

    fn bind(&mut self, r: Fr) {
        self.challenges.push(r);
    }
}

// Fast prover for g = H~, the MLE of a table on {0,1}^v (d = 1): O(2^v) total, no calls to g.
// The table always holds H~(r_0, ..., r_{i-1}, w) for boolean w; the current variable is bit 0.
pub struct BinaryHypercubeProver {
    table: Vec<Fr>,
}

impl BinaryHypercubeProver {
    pub fn new(table: &[Fr]) -> Self {
        // zero-pad to 2^v, matching eval_mle_on_value's treatment of short streams
        let mut table = table.to_vec();
        table.resize(table.len().next_power_of_two(), Fr::from(0u64));
        Self { table }
    }
}

impl SumcheckProver for BinaryHypercubeProver {
    fn claim(&self) -> Fr {
        self.table.iter().sum()
    }

    // g_i(0) = sum of even entries (bit 0 = 0), g_i(1) = sum of odd entries (bit 0 = 1)
    fn round_poly(&self) -> Vec<Fr> {
        let g0 = self.table.iter().step_by(2).sum();
        let g1 = self.table.iter().skip(1).step_by(2).sum();
        vec![g0, g1]
    }

    fn bind(&mut self, r: Fr) {
        self.table = bind_table(&self.table, r);
    }
}

// bind bit 0 of a multilinear table to r: H~(r, rest) = H~(0, rest) + r * (H~(1, rest) - H~(0, rest))
pub fn bind_table(table: &[Fr], r: Fr) -> Vec<Fr> {
    table
        .chunks(2)
        .map(|p| p[0] + r * (p[1] - p[0]))
        .collect()
}

// Lagrange interpolation on nodes 0..=d: the degree-d polynomial through evals, at r
pub fn eval_at(evals: &[Fr], r: Fr) -> Fr {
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
    expected: Fr, // the claim, then g_{i-1}(r_{i-1}): what g_i(0) + g_i(1) must equal
    challenges: Vec<Fr>, // r_0..r_{i-1}
}

impl<G: Fn(&[Fr]) -> Fr> Verifier<G> {
    pub fn new(g: G, v: usize, d: usize, claim: Fr) -> Self {
        Self {
            g,
            v,
            d,
            expected: claim,
            challenges: Vec::new(),
        }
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
        let (point, expected) = self.reduced_claim();
        point.len() == self.v && expected == (self.g)(point)
    }

    // what the rounds reduced the claim to: g(r_0, ..., r_{v-1}) should equal this value.
    // For callers (like GKR) that check it some other way than querying g.
    pub fn reduced_claim(&self) -> (&[Fr], Fr) {
        (&self.challenges, self.expected)
    }
}

// the v rounds between the two parties, without the final query
pub fn run_rounds<V: Fn(&[Fr]) -> Fr>(
    p: &mut impl SumcheckProver,
    ver: &mut Verifier<V>,
    rng: &mut impl Rng,
) -> bool {
    for _ in 0..ver.v {
        match ver.receive(&p.round_poly(), rng) {
            Some(r) => p.bind(r),
            None => return false,
        }
    }
    true
}

pub fn run_protocol<V: Fn(&[Fr]) -> Fr>(
    p: &mut impl SumcheckProver,
    ver: &mut Verifier<V>,
    rng: &mut impl Rng,
) -> bool {
    run_rounds(p, ver, rng) && ver.finish()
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
        assert!(!run_protocol(
            &mut p,
            &mut Verifier::new(g, v, d, c + Fr::one()),
            rng
        ));
    }

    #[test]
    fn mle_of_stream() {
        let stream: Vec<Fr> = (0..1u64 << 6).map(Fr::from).collect();
        run(|r: &[Fr]| eval_mle_on_value(&stream, r), 6, 1);
    }

    #[test]
    fn mle_prover_fast_path() {
        let stream: Vec<Fr> = (0..1u64 << 10).map(|x| Fr::from(x * x + 1)).collect();
        let g = |r: &[Fr]| eval_mle_on_value(&stream, r);
        let rng = &mut ark_std::test_rng();

        let mut p = BinaryHypercubeProver::new(&stream);
        let c = p.claim();
        assert!(run_protocol(&mut p, &mut Verifier::new(g, 10, 1, c), rng));

        let mut p = BinaryHypercubeProver::new(&stream);
        assert!(!run_protocol(
            &mut p,
            &mut Verifier::new(g, 10, 1, c + Fr::one()),
            rng
        ));
    }

    #[test]
    fn mle_prover_matches_general_prover() {
        // same challenges in, same round messages out
        let stream: Vec<Fr> = (0..1u64 << 5).map(|x| Fr::from(3 * x + 2)).collect();
        let mut fast = BinaryHypercubeProver::new(&stream);
        let mut slow = Prover::new(|r: &[Fr]| eval_mle_on_value(&stream, r), 5, 1);
        assert_eq!(fast.claim(), slow.claim());
        for i in 0..5u64 {
            assert_eq!(fast.round_poly(), slow.round_poly());
            let r = Fr::from(17 * i + 5);
            fast.bind(r);
            slow.bind(r);
        }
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
