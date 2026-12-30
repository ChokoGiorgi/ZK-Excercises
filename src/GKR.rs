use ark_bls12_381::Fr;
use ark_ff::{UniformRand, Zero};
use ark_std::rand::Rng;

use crate::mle::{chi_table, eval_mle_on_value};
use crate::sumcheck::{self, SumcheckProver, bind_table};
use crate::transcript::Transcript;

// Names for what each usize / Fr / Vec<Fr> means. Aliases only: they document, the compiler treats them as the plain types.
type Layer = usize; // layer index: 0 = outputs, depth() = inputs
type Gate = usize; // gate index within a layer; its k bits are the boolean point of that gate (bit j <-> coordinate j)
type Point = [Fr]; // a point in F^k: an input to a layer's MLE W~_i, k = log2(gates in that layer)
type PointBuf = Vec<Fr>; // owned Point (like Path / PathBuf)
type LayerValues = Vec<Fr>; // W_i: the value of every gate of one layer, indexed by Gate
type Evals = Vec<Fr>; // a univariate polynomial, given by its values at t = 0, 1, ..., degree

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Add,
    Mul,
}

// A gate of layer i: applies op to gates b and c of layer i + 1
#[derive(Clone, Copy)]
struct GateDef {
    op: Op,
    b: Gate,
    c: Gate,
}

// Layered fan-in-2 circuit. Layer 0 is the output layer, layer depth() holds the inputs.
trait ArithmeticCircuit {
    // the gates of `layer` < depth(), in order: entry a defines gate a
    fn gates(&self, layer: Layer) -> Vec<GateDef>;
    fn num_gates_in_layer(&self, layer: Layer) -> usize; // must be a power of two
    fn depth(&self) -> usize;

    // (add~_layer(z, x, y), mul~_layer(z, x, y)): z is a gate of `layer`, x and y are gates of `layer + 1`.
    // Each is the sum of chi_a(z) * chi_b(x) * chi_c(y) over the gates (a, b, c) with that op; every other term is 0.
    fn wiring_mles(&self, layer: Layer, z: &Point, x: &Point, y: &Point) -> (Fr, Fr) {
        let (chi_z, chi_x, chi_y) = (chi_table(z), chi_table(x), chi_table(y));
        let (mut add, mut mul) = (Fr::zero(), Fr::zero());
        for (g, chi_a) in self.gates(layer).iter().zip(chi_z) {
            let term = chi_a * chi_x[g.b] * chi_y[g.c];
            match g.op {
                Op::Add => add += term,
                Op::Mul => mul += term,
            }
        }
        (add, mul)
    }

    // gate values of every layer: result[0] = outputs, result[depth] = inputs
    fn evaluate(&self, inputs: &[Fr]) -> Vec<LayerValues> {
        assert_eq!(inputs.len(), self.num_gates_in_layer(self.depth()));
        let mut layers: Vec<LayerValues> = vec![inputs.to_vec()];
        for i in (0..self.depth()).rev() {
            let next: &LayerValues = layers.last().unwrap(); // W_{i+1}, already computed
            let cur: LayerValues = self
                .gates(i)
                .iter()
                .map(|g| match g.op {
                    Op::Add => next[g.b] + next[g.c],
                    Op::Mul => next[g.b] * next[g.c],
                })
                .collect();
            assert_eq!(cur.len(), self.num_gates_in_layer(i));
            layers.push(cur);
        }
        layers.reverse();
        layers
    }
}

fn log2(n: usize) -> usize {
    assert!(n.is_power_of_two(), "layer sizes must be powers of two");
    n.trailing_zeros() as usize
}

// the line l(t) = b + t * (c - b), so l(0) = b and l(1) = c
fn line(b: &Point, c: &Point, t: Fr) -> PointBuf {
    b.iter().zip(c).map(|(b, c)| *b + t * (*c - *b)).collect()
}

// f_r(b, c) = add~_i(r, b, c) * (W~(b) + W~(c)) + mul~_i(r, b, c) * W~(b) * W~(c), given wb = W~(b), wc = W~(c)
fn layer_poly(
    circuit: &impl ArithmeticCircuit,
    i: Layer,
    r: &Point,
    b: &Point,
    c: &Point,
    wb: Fr,
    wc: Fr,
) -> Fr {
    let (add, mul) = circuit.wiring_mles(i, r, b, c);
    add * (wb + wc) + mul * wb * wc
}

// Sum-check prover for f_r(b, c), linear in the number of gates: bind b first, then c.
// A gate contributes weight * (W(b) + W(c)) or weight * W(b) * W(c), so with either half fixed, what's left is
//   sum_x coef(x) * W~(x) + rest(x),   x = b in the first k rounds, x = c in the last k
// with all three factors multilinear in x: fold their tables in half each round.
struct LayerProver<'a> {
    layer_values: &'a [Fr],    // W_{i+1}
    gates: Vec<(Fr, GateDef)>, // each gate of layer i with its weight chi_a(r), a = its index
    challenges: PointBuf,      // bound so far
    coef: Vec<Fr>,
    w: Vec<Fr>,
    rest: Vec<Fr>,
}

impl<'a> LayerProver<'a> {
    fn new(circuit: &impl ArithmeticCircuit, i: Layer, r: &Point, layer_values: &'a [Fr]) -> Self {
        let n = layer_values.len();
        assert!(n >= 2 && n.is_power_of_two());
        let gates = chi_table(r).into_iter().zip(circuit.gates(i)).collect();
        let mut prover = Self {
            layer_values,
            gates,
            challenges: Vec::new(),
            coef: Vec::new(),
            w: Vec::new(),
            rest: Vec::new(),
        };
        // b is free, c is summed over the cube: the other input is W(c)
        prover.fill_tables(|weight, g| (g.b, weight, layer_values[g.c]));
        prover
    }

    // term maps a gate to (x, weight, value of its other input)
    fn fill_tables(&mut self, term: impl Fn(Fr, GateDef) -> (Gate, Fr, Fr)) {
        self.w = self.layer_values.to_vec();
        self.coef = vec![Fr::zero(); self.w.len()];
        self.rest = vec![Fr::zero(); self.w.len()];
        for &(weight, g) in &self.gates {
            let (x, weight, other) = term(weight, g);
            match g.op {
                Op::Add => {
                    self.coef[x] += weight;
                    self.rest[x] += weight * other;
                }
                Op::Mul => self.coef[x] += weight * other,
            }
        }
    }
}

impl SumcheckProver for LayerProver<'_> {
    fn claim(&self) -> Fr {
        let g = self.round_poly();
        g[0] + g[1]
    }

    // g(0), g(1), g(2); a table is linear in the current variable, so its value at 2 is 2 * hi - lo
    fn round_poly(&self) -> Vec<Fr> {
        let mut g = vec![Fr::zero(); 3];
        let pairs = self
            .coef
            .chunks(2)
            .zip(self.w.chunks(2))
            .zip(self.rest.chunks(2));
        for ((coef, w), rest) in pairs {
            let at_2 = |p: &[Fr]| p[1] + p[1] - p[0];
            g[0] += coef[0] * w[0] + rest[0];
            g[1] += coef[1] * w[1] + rest[1];
            g[2] += at_2(coef) * at_2(w) + at_2(rest);
        }
        g
    }

    fn bind(&mut self, r: Fr) {
        self.challenges.push(r);
        for table in [&mut self.coef, &mut self.w, &mut self.rest] {
            *table = bind_table(table, r);
        }
        // all of b is bound to b*: rebuild the tables over c, the other input is W~(b*)
        if 1 << self.challenges.len() == self.layer_values.len() {
            let chi_b = chi_table(&self.challenges);
            let w_b = self.w[0];
            self.fill_tables(|weight, g| (g.c, weight * chi_b[g.b], w_b));
        }
    }
}

struct Prover<'a, C: ArithmeticCircuit> {
    circuit: &'a C,
    layers: Vec<LayerValues>, // W_0 .. W_depth
}

impl<'a, C: ArithmeticCircuit> Prover<'a, C> {
    fn new(circuit: &'a C, inputs: &[Fr]) -> Self {
        Self {
            circuit,
            layers: circuit.evaluate(inputs),
        }
    }

    // sum-check prover for W~_i(r) = sum_{b, c in {0,1}^k} f_r(b, c), k = log2(gates in layer i + 1); degree 2
    fn layer_sumcheck(&self, i: Layer, r: &Point) -> LayerProver<'_> {
        LayerProver::new(self.circuit, i, r, &self.layers[i + 1])
    }

    // restrict W~_{i+1} to the line through b and c, returning q(t) = W~_{i+1}(l(t)) for t = 0, 1, ..., k
    // why does it suffice to return k + 1 points? W~_{i+1} is a multilinear polynomial in k variables, so its restriction to a line is a univariate polynomial of degree at most k, which is uniquely determined by k + 1 points.
    fn restrict_to_line(&self, layer: Layer, b: &Point, c: &Point) -> Evals {
        (0..=b.len())
            .map(|t| eval_mle_on_value(&self.layers[layer], &line(b, c, Fr::from(t as u64))))
            .collect()
    }
}

// V's end of layer i, after sum-check left the claim f_r(point) = expected with point = (b, c):
// check it using P's q, then return the claim (r', m') about the next layer, W~_{i+1}(r') = m'. None rejects.
fn next_claim(
    circuit: &impl ArithmeticCircuit,
    i: Layer,
    r: &Point,
    point: &Point,
    expected: Fr,
    q: &[Fr],
    rng: &mut impl Rng,
) -> Option<(PointBuf, Fr)> {
    let k = point.len() / 2;
    let (b, c): (&Point, &Point) = point.split_at(k);
    // q is claimed to be W~_{i+1} on the line through b and c, so q(0) = W~(b) and q(1) = W~(c)
    if q.len() != k + 1 || layer_poly(circuit, i, r, b, c, q[0], q[1]) != expected {
        return None;
    }
    // q itself is checked at a random point on the line, which becomes the next layer's claim
    let t: Fr = Fr::rand(rng);
    Some((line(b, c, t), sumcheck::eval_at(q, t)))
}

// GKR between an honest prover and the verifier on the claim circuit(inputs) = outputs.
// Each layer turns a claim m = W~_i(r) into a claim about W~_{i+1}; at the bottom V checks the inputs itself.
fn run_protocol<C: ArithmeticCircuit>(
    circuit: &C,
    inputs: &[Fr],
    outputs: &[Fr],
    rng: &mut impl Rng,
) -> bool {
    if outputs.len() != circuit.num_gates_in_layer(0) {
        return false;
    }
    let prover = Prover::new(circuit, inputs);

    // The current claim is "W~_i(r) = m". Each layer replaces it with a claim about layer i + 1.
    // V: reduce the claimed outputs to one value, m = W~_0(r_0) at a random r_0
    let mut r: PointBuf = (0..log2(outputs.len())).map(|_| Fr::rand(rng)).collect();
    let mut m: Fr = eval_mle_on_value(outputs, &r);

    for i in 0..circuit.depth() {
        let k: usize = log2(circuit.num_gates_in_layer(i + 1)); // variables of W~_{i+1}

        // sum-check m = sum_{b, c} f_r(b, c); V checks the final value itself below instead of querying an oracle
        let mut p = prover.layer_sumcheck(i, &r);
        let mut v = sumcheck::Verifier::new(|_: &[Fr]| -> Fr { unreachable!() }, 2 * k, 2, m);
        if !sumcheck::run_rounds(&mut p, &mut v, rng) {
            return false;
        }
        // sum-check left V with the claim f_r(point) = expected, point = (b, c) in F^{2k}
        let (point, expected): (&Point, Fr) = v.reduced_claim();
        let (b, c): (&Point, &Point) = point.split_at(k);

        // P sends q = W~_{i+1} on the line through b and c
        let q: Evals = prover.restrict_to_line(i + 1, b, c);
        match next_claim(circuit, i, &r, point, expected, &q, rng) {
            Some(claim) => (r, m) = claim,
            None => return false,
        }
    }

    // the input layer is known to V
    m == eval_mle_on_value(inputs, &r)
}

// P's messages for one layer
#[derive(Clone)]
struct LayerProof {
    rounds: Vec<Evals>, // the 2k sum-check round polynomials
    q: Evals,           // W~_{i+1} on the line through b and c
}

// Non-interactive proof that circuit(inputs) = outputs: every message P would send, output layer first
#[derive(Clone)]
struct Proof {
    layers: Vec<LayerProof>,
}

// The transcript starts with the whole statement. Leaving any of it out would let a cheating prover
// learn the challenges first and pick that part afterwards.
fn statement_transcript(
    circuit: &impl ArithmeticCircuit,
    inputs: &[Fr],
    outputs: &[Fr],
) -> Transcript {
    let mut transcript = Transcript::new(b"ProofsArgsZK GKR v1");
    transcript.absorb(&(circuit.depth() as u64).to_le_bytes());
    for i in 0..circuit.depth() {
        let gates: Vec<u8> = circuit
            .gates(i)
            .iter()
            .flat_map(|g| [(g.op == Op::Mul) as u64, g.b as u64, g.c as u64])
            .flat_map(u64::to_le_bytes)
            .collect();
        transcript.absorb(&gates);
    }
    transcript.absorb_frs(inputs);
    transcript.absorb_frs(outputs);
    transcript
}

// run_protocol's prover, with challenges from the transcript. Returns (outputs, proof).
fn prove(circuit: &impl ArithmeticCircuit, inputs: &[Fr]) -> (LayerValues, Proof) {
    let prover = Prover::new(circuit, inputs);
    let outputs = prover.layers[0].clone();
    let mut transcript = statement_transcript(circuit, inputs, &outputs);

    let mut r: PointBuf = (0..log2(outputs.len()))
        .map(|_| Fr::rand(&mut transcript))
        .collect();
    let mut layers = Vec::new();
    for i in 0..circuit.depth() {
        let k: usize = log2(circuit.num_gates_in_layer(i + 1));
        let mut p = prover.layer_sumcheck(i, &r);
        let mut point: PointBuf = Vec::new();
        let mut rounds = Vec::new();
        for _ in 0..2 * k {
            let evals = p.round_poly();
            transcript.absorb_frs(&evals);
            let challenge = Fr::rand(&mut transcript);
            p.bind(challenge);
            point.push(challenge);
            rounds.push(evals);
        }
        let (b, c) = point.split_at(k);
        let q = prover.restrict_to_line(i + 1, b, c);
        transcript.absorb_frs(&q);
        r = line(b, c, Fr::rand(&mut transcript));
        layers.push(LayerProof { rounds, q });
    }
    (outputs, Proof { layers })
}

// run_protocol's verifier, with messages from the proof and challenges from the transcript.
// inputs, outputs and proof are untrusted: any wrong shape is rejected, not a panic.
fn verify(circuit: &impl ArithmeticCircuit, inputs: &[Fr], outputs: &[Fr], proof: &Proof) -> bool {
    if inputs.len() != circuit.num_gates_in_layer(circuit.depth())
        || outputs.len() != circuit.num_gates_in_layer(0)
        || proof.layers.len() != circuit.depth()
    {
        return false;
    }
    let mut transcript = statement_transcript(circuit, inputs, outputs);

    let mut r: PointBuf = (0..log2(outputs.len()))
        .map(|_| Fr::rand(&mut transcript))
        .collect();
    let mut m: Fr = eval_mle_on_value(outputs, &r);
    for (i, LayerProof { rounds, q }) in proof.layers.iter().enumerate() {
        let k: usize = log2(circuit.num_gates_in_layer(i + 1));
        if rounds.len() != 2 * k {
            return false;
        }
        let mut v = sumcheck::Verifier::new(|_: &[Fr]| -> Fr { unreachable!() }, 2 * k, 2, m);
        for evals in rounds {
            transcript.absorb_frs(evals);
            if v.receive(evals, &mut transcript).is_none() {
                return false;
            }
        }
        let (point, expected) = v.reduced_claim();
        transcript.absorb_frs(q);
        match next_claim(circuit, i, &r, point, expected, q, &mut transcript) {
            Some(claim) => (r, m) = claim,
            None => return false,
        }
    }
    m == eval_mle_on_value(inputs, &r)
}

// tests
#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::One;

    // outputs = [(x0 + x1) * (x2 + x3), (x0 + x1) + (x2 + x3)]
    // layer 0 (output): gate 0 = mul(layer1[0], layer1[1]), gate 1 = add(layer1[0], layer1[1])
    // layer 1:          gate 0 = add(x0, x1), gate 1 = add(x2, x3)
    // layer 2 (inputs): x0, x1, x2, x3
    struct TestCircuit;
    impl ArithmeticCircuit for TestCircuit {
        fn gates(&self, layer: Layer) -> Vec<GateDef> {
            let gate = |op, b, c| GateDef { op, b, c };
            match layer {
                0 => vec![gate(Op::Mul, 0, 1), gate(Op::Add, 0, 1)],
                1 => vec![gate(Op::Add, 0, 1), gate(Op::Add, 2, 3)],
                _ => unreachable!(),
            }
        }
        fn num_gates_in_layer(&self, layer: Layer) -> usize {
            [2, 2, 4][layer]
        }
        fn depth(&self) -> usize {
            2
        }
    }

    fn inputs() -> Vec<Fr> {
        (1..=4u64).map(Fr::from).collect()
    }

    #[test]
    fn evaluate_from_wiring() {
        let outputs = &TestCircuit.evaluate(&inputs())[0];
        assert_eq!(outputs, &vec![Fr::from(21u64), Fr::from(10u64)]); // (1+2)*(3+4), (1+2)+(3+4)
    }

    #[test]
    fn gkr_accepts_true_outputs_rejects_false() {
        let rng = &mut ark_std::test_rng();
        let outputs = TestCircuit.evaluate(&inputs())[0].clone();
        assert!(run_protocol(&TestCircuit, &inputs(), &outputs, rng));

        for j in 0..outputs.len() {
            let mut bad = outputs.clone();
            bad[j] += Fr::one();
            assert!(!run_protocol(&TestCircuit, &inputs(), &bad, rng));
        }
    }

    #[test]
    fn non_interactive_proof() {
        let circuit = TestCircuit;
        let (outputs, proof) = prove(&circuit, &inputs());
        assert_eq!(outputs, circuit.evaluate(&inputs())[0]);
        assert!(verify(&circuit, &inputs(), &outputs, &proof));

        // the proof is bound to its statement
        for j in 0..outputs.len() {
            let mut bad = outputs.clone();
            bad[j] += Fr::one();
            assert!(!verify(&circuit, &inputs(), &bad, &proof));
        }
        for j in 0..inputs().len() {
            let mut bad = inputs();
            bad[j] += Fr::one();
            assert!(!verify(&circuit, &bad, &outputs, &proof));
        }
        assert!(!verify(&circuit, &inputs()[1..], &outputs, &proof));
        assert!(!verify(&circuit, &inputs(), &outputs[1..], &proof));

        // changing any message, or the number of messages, is rejected
        let rejects = |change: &dyn Fn(&mut Proof)| {
            let mut bad = proof.clone();
            change(&mut bad);
            assert!(!verify(&circuit, &inputs(), &outputs, &bad));
        };
        rejects(&|p| p.layers.truncate(1));
        for (i, layer) in proof.layers.iter().enumerate() {
            rejects(&|p| p.layers[i].rounds.truncate(1));
            rejects(&|p| p.layers[i].q.truncate(1));
            for j in 0..layer.q.len() {
                rejects(&|p| p.layers[i].q[j] += Fr::one());
            }
            for round in 0..layer.rounds.len() {
                rejects(&|p| p.layers[i].rounds[round].clear());
                for j in 0..3 {
                    rejects(&|p| p.layers[i].rounds[round][j] += Fr::one());
                }
            }
        }
    }

    // on boolean points the MLEs must be 1 exactly at the gates of that op
    #[test]
    fn wiring_mles_match_gates_on_cube() {
        let bits = |v: usize, k: usize| -> Vec<Fr> {
            (0..k).map(|i| Fr::from(((v >> i) & 1) as u64)).collect()
        };
        let c = TestCircuit;
        for layer in 0..c.depth() {
            let (kz, kx) = (
                log2(c.num_gates_in_layer(layer)),
                log2(c.num_gates_in_layer(layer + 1)),
            );
            for a in 0..1 << kz {
                for b in 0..1 << kx {
                    for d in 0..1 << kx {
                        let (z, x, y) = (bits(a, kz), bits(b, kx), bits(d, kx));
                        let g = c.gates(layer)[a];
                        let is = |op| Fr::from((g.op == op && (g.b, g.c) == (b, d)) as u64);
                        assert_eq!(c.wiring_mles(layer, &z, &x, &y), (is(Op::Add), is(Op::Mul)));
                    }
                }
            }
        }
    }

    // every layer has 2^k gates; gate a reads gates a and a ^ 1 of the next layer, even gates add, odd gates multiply
    struct BenchCircuit {
        k: usize,
        depth: usize,
    }
    impl ArithmeticCircuit for BenchCircuit {
        fn gates(&self, _: Layer) -> Vec<GateDef> {
            (0..1 << self.k)
                .map(|a| GateDef {
                    op: if a % 2 == 0 { Op::Add } else { Op::Mul },
                    b: a,
                    c: a ^ 1,
                })
                .collect()
        }
        fn num_gates_in_layer(&self, _: Layer) -> usize {
            1 << self.k
        }
        fn depth(&self) -> usize {
            self.depth
        }
    }

    // same challenges in, same round messages out as the general prover on f_r, which is the definition
    #[test]
    fn layer_prover_matches_general_prover() {
        fn check(circuit: &impl ArithmeticCircuit) {
            let rng = &mut ark_std::test_rng();
            let inputs: Vec<Fr> = (0..circuit.num_gates_in_layer(circuit.depth()))
                .map(|_| Fr::rand(rng))
                .collect();
            let prover = Prover::new(circuit, &inputs);
            for i in 0..circuit.depth() {
                let r: PointBuf = (0..log2(circuit.num_gates_in_layer(i)))
                    .map(|_| Fr::rand(rng))
                    .collect();
                let w = &prover.layers[i + 1];
                let k = log2(w.len());
                // degree 2: add~, mul~, W~ are each linear in every variable, and f_r multiplies two of them
                // that share a variable (add~ or mul~ with W~(b) or W~(c))
                let f = |p: &Point| {
                    let (b, c) = p.split_at(k);
                    let (wb, wc) = (eval_mle_on_value(w, b), eval_mle_on_value(w, c));
                    layer_poly(circuit, i, &r, b, c, wb, wc)
                };
                let mut slow = sumcheck::Prover::new(f, 2 * k, 2);
                let mut fast = prover.layer_sumcheck(i, &r);
                assert_eq!(fast.claim(), slow.claim());
                assert_eq!(fast.claim(), eval_mle_on_value(&prover.layers[i], &r));
                for _ in 0..2 * k {
                    assert_eq!(fast.round_poly(), slow.round_poly());
                    let challenge = Fr::rand(rng);
                    fast.bind(challenge);
                    slow.bind(challenge);
                }
            }
        }
        check(&TestCircuit);
        check(&BenchCircuit { k: 2, depth: 2 });
    }

    // cargo test --release bench_gkr -- --ignored --nocapture
    #[test]
    #[ignore = "benchmark"]
    fn bench_gkr() {
        use std::{hint::black_box, time::Instant};

        // median of 5 runs, in milliseconds
        fn median_ms(mut f: impl FnMut()) -> f64 {
            let mut times: Vec<f64> = (0..5)
                .map(|_| {
                    let start = Instant::now();
                    f();
                    start.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            times.sort_by(f64::total_cmp);
            times[2]
        }

        let rng = &mut ark_std::test_rng();
        println!(
            "{:>5} {:>5} {:>13} {:>13} {:>13} {:>13} {:>13}",
            "width", "depth", "evaluate ms", "sumcheck ms", "protocol ms", "prove ms", "verify ms"
        );
        // grow the width at fixed depth, then the depth at fixed width
        for (k, depth) in [
            (1, 2),
            (2, 2),
            (3, 2),
            (4, 2),
            (5, 2),
            (6, 2),
            (10, 2),
            (14, 2),
            (2, 4),
            (2, 8),
            (2, 16),
        ] {
            let circuit = BenchCircuit { k, depth };
            let inputs: Vec<Fr> = (0..1 << k).map(|_| Fr::rand(rng)).collect();
            let outputs = circuit.evaluate(&inputs)[0].clone();
            let evaluate = median_ms(|| {
                black_box(circuit.evaluate(black_box(&inputs)));
            });
            // the sum-check prover alone, over all layers
            let prover = Prover::new(&circuit, &inputs);
            let r: PointBuf = (0..k).map(|_| Fr::rand(rng)).collect();
            let sumcheck = median_ms(|| {
                for i in 0..depth {
                    let mut p = prover.layer_sumcheck(i, &r);
                    for _ in 0..2 * k {
                        black_box(p.round_poly());
                        p.bind(r[0]);
                    }
                }
            });
            // prover and verifier together, including the prover's own evaluate
            let protocol = median_ms(|| assert!(run_protocol(&circuit, &inputs, &outputs, rng)));
            // the non-interactive version, each side alone
            let prove_ms = median_ms(|| {
                black_box(prove(&circuit, &inputs));
            });
            let (_, proof) = prove(&circuit, &inputs);
            let verify_ms = median_ms(|| assert!(verify(&circuit, &inputs, &outputs, &proof)));
            println!(
                "{:>5} {depth:>5} {evaluate:>13.4} {sumcheck:>13.4} {protocol:>13.3} {prove_ms:>13.3} {verify_ms:>13.3}",
                1 << k
            );
        }
    }
}
