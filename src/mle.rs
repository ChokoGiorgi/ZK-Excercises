use ark_bls12_381::Fr;
use ark_ff::{One, Zero};

// f~(r) = sum_w f(w) * chi_w(r),  chi_w(r) = prod_i (r_i if w_i = 1 else 1 - r_i)
// bit i of the index w pairs with r[i]; a stream shorter than 2^r.len() is treated as zero-padded
pub fn eval_mle_on_value(stream: &[Fr], r: &[Fr]) -> Fr {
    assert!(stream.len() <= 1usize << r.len());
    stream.iter().enumerate().fold(Fr::zero(), |ans, (w, f_w)| {
        let chi: Fr = r
            .iter()
            .enumerate()
            .map(|(i, r_i)| {
                if (w >> i) & 1 == 1 {
                    *r_i
                } else {
                    Fr::one() - r_i
                }
            })
            .product();
        ans + *f_w * chi
    })
}

// chi_w(r) for every w in {0,1}^r.len(), indexed by w, in O(2^r.len())
pub fn chi_table(r: &[Fr]) -> Vec<Fr> {
    let mut table = vec![Fr::one()];
    for r_i in r {
        // the new variable is the top bit of w: first half has it 0, second half has it 1
        let hi: Vec<Fr> = table.iter().map(|chi| *chi * r_i).collect();
        table.iter_mut().zip(&hi).for_each(|(lo, hi)| *lo -= hi);
        table.extend(hi);
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    // f(w) = w, so its MLE is sum_i 2^i * r_i: check on an off-cube point
    fn identity_mle() {
        const V: usize = 10;
        let stream: Vec<Fr> = (0..1u64 << V).map(Fr::from).collect();
        let r: Vec<Fr> = (0..V).map(|i| Fr::from(7 * i as u64 + 3)).collect();
        let expected: Fr = (0..V).map(|i| Fr::from(1u64 << i) * r[i]).sum();
        assert_eq!(eval_mle_on_value(&stream, &r), expected);
    }
}
