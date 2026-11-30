# MultiLinearExtensionCalculator

Evaluates the multilinear extension (MLE) of a function `f: {0,1}^V -> Fr` at an
arbitrary point `r`, over the BLS12-381 scalar field (`ark-bls12-381`).

```
f~(r) = sum_w f(w) * chi_w(r),   chi_w(r) = prod_i (r_i if w_i = 1 else 1 - r_i)
```

Bit `i` of the index `w` pairs with `r[i]`. The stream is heap-allocated, since
`[Fr; 1 << V]` overflows the stack for large `V`.

## Run

```sh
cargo run --release
```

`main` uses `f(w) = w`, whose MLE is `sum_i 2^i * r_i`, and asserts the
evaluator matches at an off-cube point. Change `V` in `src/main.rs` for a
different number of variables (default 16).
