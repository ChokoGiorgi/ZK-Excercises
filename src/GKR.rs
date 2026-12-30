use ark_bls12_381::Fr;
use ark_ff::{UniformRand, Zero};
use ark_std::rand::Rng;

use crate::mle::eval_mle_on_value;
use crate::sumcheck;

// Names for what each usize / Fr / Vec<Fr> means. Aliases only: they document, the compiler treats them as the plain types.
type Layer = usize; // layer index: 0 = outputs, depth() = inputs
type Gate = usize; // gate index within a layer; its k bits are the boolean point of that gate (bit j <-> coordinate j)
type Point = [Fr]; // a point in F^k: an input to a layer's MLE W~_i, k = log2(gates in that layer)
type PointBuf = Vec<Fr>; // owned Point (like Path / PathBuf)
type LayerValues = Vec<Fr>; // W_i: the value of every gate of one layer, indexed by Gate
type Evals = Vec<Fr>; // a univariate polynomial, given by its values at t = 0, 1, ..., degree

// Layered fan-in-2 circuit. Layer 0 is the output layer, layer depth() holds the inputs.
// Gate `gate` of `layer` reads gates input1, input2 of `layer + 1`.
trait ArithmeticCircuit {
    fn is_mul_wiring(&self, layer: Layer, gate: Gate, input1: Gate, input2: Gate) -> bool;
    fn is_add_wiring(&self, layer: Layer, gate: Gate, input1: Gate, input2: Gate) -> bool;
    fn num_gates_in_layer(&self, layer: Layer) -> usize; // must be a power of two
    fn depth(&self) -> usize;

    // add~_layer(z, x, y): z is a gate of `layer`, x and y are gates of `layer + 1`
    fn add_mle(&self, layer: Layer, z: &Point, x: &Point, y: &Point) -> Fr {
        wiring_mle(|a, b, c| self.is_add_wiring(layer, a, b, c), z, x, y)
    }
    // mul~_layer(z, x, y)
    fn mul_mle(&self, layer: Layer, z: &Point, x: &Point, y: &Point) -> Fr {
        wiring_mle(|a, b, c| self.is_mul_wiring(layer, a, b, c), z, x, y)
    }

    // gate values of every layer, straight from the wiring: result[0] = outputs, result[depth] = inputs
    // TODO: O(S_i * S_{i+1}^2) per layer; enumerate each gate's actual inputs for O(S).
    fn evaluate(&self, inputs: &[Fr]) -> Vec<LayerValues> {
        assert_eq!(inputs.len(), self.num_gates_in_layer(self.depth()));
        let mut layers: Vec<LayerValues> = vec![inputs.to_vec()];
        for i in (0..self.depth()).rev() {
            let next: &LayerValues = layers.last().unwrap(); // W_{i+1}, already computed
            let cur: LayerValues = (0..self.num_gates_in_layer(i))
                .map(|a: Gate| {
                    let mut v = Fr::zero();
                    for b in 0..next.len() {
                        for c in 0..next.len() {
                            if self.is_add_wiring(i, a, b, c) {
                                v += next[b] + next[c];
                            }
                            if self.is_mul_wiring(i, a, b, c) {
                                v += next[b] * next[c];
                            }
                        }
                    }
                    v
                })
                .collect();
            layers.push(cur);
        }
        layers.reverse();
        layers
    }
}

// MLE of a wiring predicate: sum over boolean (a, b, c) of pred(a, b, c) * chi_a(z) * chi_b(x) * chi_c(y).
// The point lengths set the layer sizes: 2^|z| gates in the layer, 2^|x| = 2^|y| in the next one.
// Bit i of a pairs with z[i] (same convention as eval_mle_on_value).
// TODO: brute force over 2^(|z|+|x|+|y|) points; for big layers sum chi over the actual gates only (O(S) instead).
fn wiring_mle(pred: impl Fn(Gate, Gate, Gate) -> bool, z: &Point, x: &Point, y: &Point) -> Fr {
    assert_eq!(x.len(), y.len());
    let (kz, kx) = (z.len(), x.len());
    let table: Vec<Fr> = (0..1usize << (kz + 2 * kx))
        .map(|w| {
            let a: Gate = w & ((1 << kz) - 1);
            let b: Gate = (w >> kz) & ((1 << kx) - 1);
            let c: Gate = w >> (kz + kx);
            Fr::from(pred(a, b, c) as u64)
        })
        .collect();
    eval_mle_on_value(&table, &[z, x, y].concat())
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
    circuit.add_mle(i, r, b, c) * (wb + wc) + circuit.mul_mle(i, r, b, c) * wb * wc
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
    // TODO: the general prover re-evaluates f from scratch at every point; the linear-time prover binds tables like BinaryHypercubeProver.
    fn layer_sumcheck<'s>(
        &'s self,
        i: Layer,
        r: &'s Point,
    ) -> sumcheck::Prover<impl Fn(&Point) -> Fr + 's> {
        let k: usize = log2(self.circuit.num_gates_in_layer(i + 1)); // variables of W~_{i+1}
        let w: &LayerValues = &self.layers[i + 1];
        // p = (b, c) in F^{2k}
        // here f is the function in the sum-check protocol, which takes a point p and returns f_r(p) = f_r(b, c)
        let f = move |p: &Point| {
            let (b, c) = p.split_at(k);
            layer_poly(
                self.circuit,
                i,
                r,
                b,
                c,
                eval_mle_on_value(w, b),
                eval_mle_on_value(w, c),
            )
        };
        // f is the function in the sum-check protocol, 2k variables
        // degree is 2 cuz, f_r(b,c) is deg 2 cuz add~ and mul~ are deg 2 in b,c; W~(b) and W~(c) are deg 1 in b,c, so f_r(b,c) is deg 2 in b,c
        sumcheck::Prover::new(f, 2 * k, 2)
    }

    // restrict W~_{i+1} to the line through b and c, returning q(t) = W~_{i+1}(l(t)) for t = 0, 1, ..., k
    // why does it suffice to return k + 1 points? W~_{i+1} is a multilinear polynomial in k variables, so its restriction to a line is a univariate polynomial of degree at most k, which is uniquely determined by k + 1 points.
    fn restrict_to_line(&self, layer: Layer, b: &Point, c: &Point) -> Evals {
        (0..=b.len())
            .map(|t| eval_mle_on_value(&self.layers[layer], &line(b, c, Fr::from(t as u64))))
            .collect()
    }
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
        drop(p); // releases its borrow of r, which is replaced below
        // sum-check left V with the claim f_r(point) = expected, point = (b, c) in F^{2k}
        let (point, expected): (&Point, Fr) = v.reduced_claim();
        // here b and c are the two points in sum-check's final claim, which V will use to check f_r(b, c) = expected
        let (b, c): (&Point, &Point) = point.split_at(k);

        // P sends q = W~_{i+1} on the line through b and c; V checks f_r(b, c) using q(0), q(1)
        // how using q(0) and q(1)? f_r(b, c) = add~_i(r, b, c) * (W~(b) + W~(c)) + mul~_i(r, b, c) * W~(b) * W~(c), and q(0) = W~(b), q(1) = W~(c)
        let q: Evals = prover.restrict_to_line(i + 1, b, c);
        if q.len() != k + 1 || layer_poly(circuit, i, &r, b, c, q[0], q[1]) != expected {
            return false;
        }
        // here we need a single polynomial q that agrees with W~_{i+1} on the line through b and c
        // the verifier uses q[0] and q[1] to check the W~_{i} claim, and then the next layer's claim is about W~_{i+1} at a random point on that line
        // V: a random point on the line becomes the next layer's claim
        let t: Fr = Fr::rand(rng);
        r = line(b, c, t);

        //
        m = sumcheck::eval_at(&q, t);
    }

    // the input layer is known to V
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
        fn is_mul_wiring(&self, layer: Layer, gate: Gate, input1: Gate, input2: Gate) -> bool {
            (layer, gate, input1, input2) == (0, 0, 0, 1)
        }
        fn is_add_wiring(&self, layer: Layer, gate: Gate, input1: Gate, input2: Gate) -> bool {
            (layer, gate, input1, input2) == (0, 1, 0, 1)
                || (layer == 1 && gate < 2 && input1 == 2 * gate && input2 == 2 * gate + 1)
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

    // on boolean points the MLEs must agree with the wiring predicates
    #[test]
    fn wiring_mle_matches_predicate_on_cube() {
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
                        assert_eq!(
                            c.add_mle(layer, &z, &x, &y),
                            Fr::from(c.is_add_wiring(layer, a, b, d) as u64)
                        );
                        assert_eq!(
                            c.mul_mle(layer, &z, &x, &y),
                            Fr::from(c.is_mul_wiring(layer, a, b, d) as u64)
                        );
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
        fn is_mul_wiring(&self, _: Layer, gate: Gate, input1: Gate, input2: Gate) -> bool {
            gate % 2 == 1 && input1 == gate && input2 == gate ^ 1
        }
        fn is_add_wiring(&self, _: Layer, gate: Gate, input1: Gate, input2: Gate) -> bool {
            gate % 2 == 0 && input1 == gate && input2 == gate ^ 1
        }
        fn num_gates_in_layer(&self, _: Layer) -> usize {
            1 << self.k
        }
        fn depth(&self) -> usize {
            self.depth
        }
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
            "{:>5} {:>5} {:>13} {:>13}",
            "width", "depth", "evaluate ms", "protocol ms"
        );
        // grow the width at fixed depth, then the depth at fixed width
        for (k, depth) in [(1, 2), (2, 2), (3, 2), (4, 2), (2, 4), (2, 8), (2, 16)] {
            let circuit = BenchCircuit { k, depth };
            let inputs: Vec<Fr> = (0..1 << k).map(|_| Fr::rand(rng)).collect();
            let outputs = circuit.evaluate(&inputs)[0].clone();
            let evaluate = median_ms(|| {
                black_box(circuit.evaluate(black_box(&inputs)));
            });
            // prover and verifier together, including the prover's own evaluate
            let protocol = median_ms(|| assert!(run_protocol(&circuit, &inputs, &outputs, rng)));
            println!("{:>5} {depth:>5} {evaluate:>13.4} {protocol:>13.3}", 1 << k);
        }
    }
}
