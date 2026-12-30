# ProofsArgsZK

Protocols from Thaler's *Proofs, Arguments, and Zero-Knowledge*, over the
BLS12-381 scalar field (`ark-bls12-381`).

## Multilinear extension (`src/mle.rs`)

Evaluates the multilinear extension (MLE) of a function `f: {0,1}^V -> Fr` at an
arbitrary point `r`:

```
f~(r) = sum_w f(w) * chi_w(r),   chi_w(r) = prod_i (r_i if w_i = 1 else 1 - r_i)
```

Bit `i` of the index `w` pairs with `r[i]`. A stream shorter than `2^V` is
treated as zero-padded. The stream is heap-allocated, since `[Fr; 1 << V]`
overflows the stack for large `V`.

## Sum-check (`src/sumcheck.rs`)

General sum-check for

```
C = sum_{w in {0,1}^v} g(w)
```

for any `g: Fr^v -> Fr` given as a closure `Fn(&[Fr]) -> Fr`, with degree at most
`d` in each variable. `d` must be a true bound: if it is understated, `d+1`
evaluations don't determine the round polynomials and soundness is lost.

- `Prover::new(g, v, d)`: `claim()` computes `C`; each round, `round_poly()`
  sends `g_i(0), ..., g_i(d)` where `g_i(X) = sum_w g(r_0, ..., r_{i-1}, X, w)`;
  `bind(r)` records the verifier's challenge.
- `Verifier::new(g, v, d, claim)`: `receive(evals, rng)` checks
  `g_i(0) + g_i(1)` against the running value and replies with a random `r_i`
  (or `None` to reject); it carries `g_i(r_i)` forward by Lagrange
  interpolation. `finish()` makes the single query `g(r_0, ..., r_{v-1})`.
- `run_protocol(&mut prover, &mut verifier, rng)` runs the `v` rounds and the
  final query. `run_rounds` runs only the rounds; `reduced_claim()` then gives
  the point `(r_0, ..., r_{v-1})` and the value `g` must take there, for callers
  (like GKR) that check it without querying `g`.

The verifier fixes `v` and `d` itself and never reads them from the prover.
The general prover makes `(d+1) * 2^(v-i)` calls to `g` in round `i`; with
`g = eval_mle_on_value(&stream, _)` that is `O(4^v)` in total.

For `g = H~`, the MLE of a table on `{0,1}^v`, use
`BinaryHypercubeProver::new(&table)`. It uses multilinearity to fold the table
in half each round, so the whole protocol costs `O(2^v)` and never calls `g`. Both provers implement
`SumcheckProver`, which is what `run_protocol` takes; the verifier is the same.

## GKR (`src/GKR.rs`)

Proves `circuit(inputs) = outputs` for a layered arithmetic circuit of fan-in-2
add and mul gates. Layer `0` is the output layer and layer `depth()` holds the
inputs; gate `a` of layer `i` reads gates `b`, `c` of layer `i + 1`. A circuit
implements `ArithmeticCircuit` by giving its wiring and shape only:

- `gates(i)`: the gates of layer `i` in order, each an `Op` (`Add` or `Mul`) and
  the indices `b`, `c` it reads
- `num_gates_in_layer(i)` (a power of two) and `depth()`

From these it gets `wiring_mles` (the MLEs `add~_i`, `mul~_i`, summed over the
actual gates only) and `evaluate(inputs)`, the gate values `W_0, ..., W_depth` of
every layer. Both are linear in the number of gates.

`run_protocol(&circuit, inputs, outputs, rng)` runs an honest prover against the
verifier. The claim is always of the form `W~_i(r) = m`:

1. V picks a random `r_0` and sets `m = W~_0(r_0)` from the claimed outputs.
2. For each layer, sum-check (degree 2, `2k` variables) proves
   ```
   m = sum_{b, c in {0,1}^k} add~_i(r, b, c) (W~_{i+1}(b) + W~_{i+1}(c)) + mul~_i(r, b, c) W~_{i+1}(b) W~_{i+1}(c)
   ```
   ending at a point `(b*, c*)`.
3. Two claims, about `W~_{i+1}(b*)` and `W~_{i+1}(c*)`, are reduced to one: P
   sends `q(t) = W~_{i+1}(l(t))` on the line `l(t) = b* + t (c* - b*)` (degree
   `<= k`, so `k + 1` values). V checks the sum-check's final value with `q(0)`,
   `q(1)`, picks a random `t*`, and continues with `r = l(t*)`, `m = q(t*)`.
4. At the input layer V checks `m = W~_depth(r)` from the inputs itself.

Type aliases (`Layer`, `Gate`, `Point`, `LayerValues`, `Evals`) name what each
`usize` / `Vec<Fr>` means.

The sum-check prover (`LayerProver`) binds `b` in the first `k` rounds and `c` in
the last `k`. In each half the sum has the form `sum_x coef(x) W~(x) + rest(x)`,
so it folds three tables of size `2^k` in half each round: `O(S_i + S_{i+1})`
field operations per layer, for layers of `S_i` gates.

Limitations: the verifier evaluates `add~_i` / `mul~_i` from the gate list, so it
does `O(S_i + S_{i+1})` work per layer, not `O(log S)`.
Every layer below the output needs at least 2 gates.

### Non-interactive (`src/transcript.rs`)

`prove(&circuit, inputs)` returns the outputs and a `Proof`: every message P
would send. `verify(&circuit, inputs, outputs, &proof)` checks it with no
interaction. This is Fiat-Shamir: each challenge is a SHA-256 hash of the circuit,
inputs, outputs and all messages so far, so P can't choose a message after seeing
the challenge that answers it. `Transcript` implements `RngCore`, so the verifier
code is the same as in the interactive protocol.

The proof is not zero-knowledge, and its soundness is heuristic (it models SHA-256
as a random oracle). GKR with Fiat-Shamir has known attacks when a prover can
choose a circuit that computes the transcript's own hash, so don't accept circuits
from untrusted parties.

## Run

```sh
cargo run --release
cargo test
cargo test --release bench_gkr -- --ignored --nocapture   # GKR benchmark
```

The benchmark prints the median of 5 runs for growing circuit width and depth.
`sumcheck ms` is the sum-check prover alone; `protocol ms` covers prover and
verifier together; `prove ms` and `verify ms` are the two sides of the
non-interactive version.

`main` uses `f(w) = w`, whose MLE is `sum_i 2^i * r_i`, and asserts the
evaluator matches at an off-cube point. Change `V` in `src/main.rs` for a
different number of variables (default 16).

The tests run sum-check on the MLE of a stream (`d = 1`) and on a degree-2
polynomial, checking that an honest claim is accepted and `claim + 1` is
rejected, and check the interpolation against a known quadratic. The GKR tests
use the circuit `[(x0 + x1) * (x2 + x3), (x0 + x1) + (x2 + x3)]`: they check
`evaluate` against the hand-computed outputs, that `add~` / `mul~` match the
gate list on the cube, and that GKR accepts the true outputs and rejects
each output off by one.
