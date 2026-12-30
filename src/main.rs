mod GKR;
mod mle;
mod sumcheck;
mod transcript;

use ark_bls12_381::Fr;
use mle::eval_mle_on_value;

const V: usize = 16; // bit length of func args

// generate a stream of random and distinct Fr elements of size 2^V
// heap-allocated: a [Fr; 1 << V] array is 32 * 2^V bytes and overflows the stack for big V
fn generate_stream() -> Vec<Fr> {
    (0..1u64 << V).map(Fr::from).collect()
}

fn main() {
    let stream = generate_stream();
    // f(w) = w, so its MLE is sum_i 2^i * r_i: check on an off-cube point
    let r: Vec<Fr> = (0..V).map(|i| Fr::from(7 * i as u64 + 3)).collect();
    let expected: Fr = (0..V).map(|i| Fr::from(1u64 << i) * r[i]).sum();
    assert_eq!(eval_mle_on_value(&stream, &r), expected);
    println!("mle ok");
}
