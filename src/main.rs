use ark_bls12_381::Fr;
use ark_ff::{One, Zero};

const V: usize = 10; // bit length of func args

// generate a stream of random and distinct Fr elements of size 2^V
fn generate_stream() -> [Fr; 1 << V] {
    let mut stream: [Fr; 1 << V] = [Fr::zero(); 1 << V];
    for i in 0..(1 << V) {
        stream[i] = Fr::from(i as u64);
    }
    stream
}

type Stream = [Fr; 1 << V];
fn main() {
    let stream: Stream = generate_stream();
    // f(w) = w, so its MLE is sum_i 2^i * r_i: check on an off-cube point
    let r: [Fr; V] = std::array::from_fn(|i| Fr::from(7 * i as u64 + 3));
    let expected: Fr = (0..V).map(|i| Fr::from(1u64 << i) * r[i]).sum();
    assert_eq!(eval_mle_on_value(&stream, &r), expected);
    println!("mle ok");
}

// f~(r) = sum_w f(w) * chi_w(r),  chi_w(r) = prod_i (r_i if w_i = 1 else 1 - r_i)
// bit i of the index w pairs with r[i]
fn eval_mle_on_value(stream: &Stream, r: &[Fr; V]) -> Fr {
    stream.iter().enumerate().fold(Fr::zero(), |ans, (w, f_w)| {
        let chi: Fr = (0..V)
            .map(|i| {
                if (w >> i) & 1 == 1 {
                    r[i]
                } else {
                    Fr::one() - r[i]
                }
            })
            .product();
        ans + *f_w * chi
    })
}
