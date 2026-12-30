use ark_bls12_381::Fr;
use ark_ff::{BigInteger, PrimeField};
use ark_std::rand::{Error, RngCore};
use sha2::{Digest, Sha256};

type Sha256Digest = [u8; 32]; // a SHA-256 output: 256 bits

// Fiat-Shamir: replaces the verifier's coins with a hash of everything sent so far.
// Prover and verifier absorb the same messages in the same order, so they draw the same challenges.
// It's an RngCore, so code written for an interactive verifier (`Fr::rand(rng)`) runs on it unchanged.
// Every message must be absorbed before the challenge that answers it is drawn.
pub struct Transcript {
    state: Sha256Digest, // running hash of everything absorbed so far; challenges are derived from it
}

impl Transcript {
    pub fn new(domain: &[u8]) -> Self {
        Self {
            state: Sha256::digest(domain).into(),
        }
    }

    // the leading tag keeps absorbing, output and state-advance hashes apart
    fn hash(&self, tag: u8, data: &[u8]) -> Sha256Digest {
        Sha256::new()
            .chain_update([tag])
            .chain_update(self.state)
            .chain_update(data)
            .finalize()
            .into()
    }

    pub fn absorb(&mut self, data: &[u8]) {
        self.state = self.hash(0, data);
    }

    pub fn absorb_frs(&mut self, values: &[Fr]) {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|x| x.into_bigint().to_bytes_le())
            .collect();
        self.absorb(&bytes);
    }
}

impl RngCore for Transcript {
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        for chunk in dest.chunks_mut(32) {
            chunk.copy_from_slice(&self.hash(1, &[])[..chunk.len()]);
            self.state = self.hash(2, &[]);
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut buf = [0; 8];
        self.fill_bytes(&mut buf);
        u64::from_le_bytes(buf)
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), Error> {
        self.fill_bytes(dest);
        Ok(())
    }
}
