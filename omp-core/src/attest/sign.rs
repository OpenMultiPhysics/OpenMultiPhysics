//! Ed25519 keys and signatures of the evidence packs and the package registry (`ed25519-dalek`, pure Rust). Hex and
//! SHA-256 helpers are in [`crate::hash`].

use crate::hash::{hex, unhex};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// An Ed25519 key pair as stored in a key file (`omp-attest-key.json`; keep it private).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KeyFile {
    pub algorithm: String,
    /// 32-byte seed, hex.
    pub secret: String,
    /// 32-byte public key, hex.
    pub public: String,
    #[serde(default)]
    pub label: String,
}

/// A new random key pair.
pub fn generate_key(label: &str) -> KeyFile {
    let seed: [u8; 32] = rand::random();
    let sk = SigningKey::from_bytes(&seed);
    KeyFile {
        algorithm: "ed25519".into(),
        secret: hex(&seed),
        public: hex(sk.verifying_key().as_bytes()),
        label: label.into(),
    }
}

fn signing_key(k: &KeyFile) -> Result<SigningKey, String> {
    if k.algorithm != "ed25519" {
        return Err(format!("unsupported key algorithm '{}'", k.algorithm));
    }
    let seed: [u8; 32] = unhex(&k.secret)?.try_into().map_err(|_| "the secret key must be 32 bytes".to_string())?;
    let sk = SigningKey::from_bytes(&seed);
    if hex(sk.verifying_key().as_bytes()) != k.public.to_lowercase() {
        return Err("the public key in the key file does not belong to its secret key".into());
    }
    Ok(sk)
}

/// Writes a key file readable by its owner only.
pub fn save_key(path: &Path, k: &KeyFile) -> Result<(), String> {
    let s = serde_json::to_string_pretty(k).map_err(|e| e.to_string())?;
    crate::platform::write_private(path, &s).map_err(|e| format!("{}: {e}", path.display()))
}

/// Reads a key file.
pub fn load_key(path: &Path) -> Result<KeyFile, String> {
    let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let k: KeyFile = serde_json::from_str(&s).map_err(|e| format!("{}: not a key file ({e})", path.display()))?;
    signing_key(&k)?;
    Ok(k)
}

/// Signs `message`; returns the signature as 128 hex digits.
pub fn sign(k: &KeyFile, message: &[u8]) -> Result<String, String> {
    let sk = signing_key(k)?;
    let sig: Signature = sk.sign(message);
    Ok(hex(&sig.to_bytes()))
}

/// Checks a hex signature of `message` against a hex public key.
pub fn verify(public_hex: &str, message: &[u8], signature_hex: &str) -> Result<(), String> {
    let pk: [u8; 32] = unhex(public_hex)?.try_into().map_err(|_| "the public key must be 32 bytes".to_string())?;
    let vk = VerifyingKey::from_bytes(&pk).map_err(|e| format!("bad public key: {e}"))?;
    let sg: [u8; 64] = unhex(signature_hex)?.try_into().map_err(|_| "the signature must be 64 bytes".to_string())?;
    let sig = Signature::from_bytes(&sg);
    vk.verify_strict(message, &sig).map_err(|_| "the signature does not match".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_and_verify() {
        let k = generate_key("t");
        let sig = sign(&k, b"msg").unwrap();
        assert!(verify(&k.public, b"msg", &sig).is_ok());
        assert!(verify(&k.public, b"msh", &sig).is_err());
    }
}
