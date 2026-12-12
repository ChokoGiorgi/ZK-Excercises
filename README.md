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
- `run_protocol(&mut prover, &mut verifier, rng)` runs the `v` rounds.

The verifier fixes `v` and `d` itself and never reads them from the prover.
The general prover makes `(d+1) * 2^(v-i)` calls to `g` in round `i`; with
`g = eval_mle_on_value(&stream, _)` that is `O(4^v)` in total.

For `g = H~`, the MLE of a table on `{0,1}^v`, use `BinaryHypercubeProver::new(&table)` we use its multilinearity and known structure to reduce the number of calls to `g`. So the whole
protocol costs `O(2^v)` and never calls `g`. Both provers implement
`SumcheckProver`, which is what `run_protocol` takes; the verifier is the same.

## Run

```sh
cargo run --release
cargo test
```

`main` uses `f(w) = w`, whose MLE is `sum_i 2^i * r_i`, and asserts the
evaluator matches at an off-cube point. Change `V` in `src/main.rs` for a
different number of variables (default 16).

The tests run sum-check on the MLE of a stream (`d = 1`) and on a degree-2
polynomial, checking that an honest claim is accepted and `claim + 1` is
rejected, and check the interpolation against a known quadratic.
