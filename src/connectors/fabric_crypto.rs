//! Decryption for Fabric encrypted-chat envelopes (issue #3274).
//!
//! Fabric may store `chat_messages.json` / `chat_blocks.json` as a signed,
//! encrypted envelope `{ fabricEnc, alg, iv, ct, sig }` (see
//! `src/main/services/chat-crypto/envelope.ts` in the Fabric repo). This module
//! verifies the app's Ed25519 signature over `iv || ct` and decrypts the
//! AES-256-GCM content (`ct` = ciphertext || 16-byte tag).
//!
//! The key is handed to us by Fabric at spawn time via environment variables
//! (Option 1), mirroring the crate's `CHATGPT_ENCRYPTION_KEY` pattern:
//!   * `FABRIC_CHAT_CONTENT_KEY`    — base64, 32-byte AES-256 key
//!   * `FABRIC_CHAT_SIGNING_PUBKEY` — base64, SPKI-DER Ed25519 public key
//! Absent env (encryption off, or not spawned by Fabric) → no key → encrypted
//! files are left untouched (they simply won't parse and are skipped upstream).

use std::borrow::Cow;

use aes_gcm::{
    Aes256Gcm, Nonce,
    aead::{Aead, KeyInit},
};
use base64::prelude::*;
use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use serde::Deserialize;

#[derive(Deserialize)]
struct FabricEnvelope {
    #[serde(rename = "fabricEnc")]
    fabric_enc: u32,
    iv: String,
    ct: String,
    sig: String,
}

pub(crate) struct FabricKey {
    content_key: [u8; 32],
    verifying_key: VerifyingKey,
}

/// Cheap guard before a full JSON parse: only Fabric envelopes carry `fabricEnc`.
fn looks_like_envelope(s: &str) -> bool {
    let t = s.trim_start();
    t.starts_with('{') && t.contains("\"fabricEnc\"")
}

/// Build key material from base64 (content key + SPKI-DER Ed25519 public key).
/// The Ed25519 SPKI DER is a fixed structure whose raw 32-byte key is the tail.
pub(crate) fn parse_key(content_key_b64: &str, pubkey_der_b64: &str) -> Option<FabricKey> {
    let ck = BASE64_STANDARD.decode(content_key_b64.trim()).ok()?;
    let content_key: [u8; 32] = ck.as_slice().try_into().ok()?;

    let der = BASE64_STANDARD.decode(pubkey_der_b64.trim()).ok()?;
    if der.len() < 32 {
        return None;
    }
    let raw: [u8; 32] = der[der.len() - 32..].try_into().ok()?;
    let verifying_key = VerifyingKey::from_bytes(&raw).ok()?;

    Some(FabricKey {
        content_key,
        verifying_key,
    })
}

/// Load key material from the env Fabric hands us (Option 1). None if absent.
pub(crate) fn key_from_env() -> Option<FabricKey> {
    let ck = std::env::var("FABRIC_CHAT_CONTENT_KEY").ok()?;
    let pk = std::env::var("FABRIC_CHAT_SIGNING_PUBKEY").ok()?;
    parse_key(&ck, &pk)
}

/// Verify the signature, then decrypt. None on any failure — never returns
/// unauthenticated plaintext.
fn decrypt(env: &FabricEnvelope, key: &FabricKey) -> Option<String> {
    let iv = BASE64_STANDARD.decode(env.iv.trim()).ok()?;
    let ct = BASE64_STANDARD.decode(env.ct.trim()).ok()?;
    let sig = Signature::from_slice(&BASE64_STANDARD.decode(env.sig.trim()).ok()?).ok()?;

    let mut signed = Vec::with_capacity(iv.len() + ct.len());
    signed.extend_from_slice(&iv);
    signed.extend_from_slice(&ct);
    key.verifying_key.verify(&signed, &sig).ok()?;

    let cipher = Aes256Gcm::new_from_slice(&key.content_key).ok()?;
    let plaintext = cipher.decrypt(Nonce::from_slice(&iv), ct.as_ref()).ok()?;
    String::from_utf8(plaintext).ok()
}

/// Core: decrypt a Fabric envelope with the given key, else return `content`
/// unchanged (borrowed). Non-envelopes and legacy plaintext pass straight through.
pub(crate) fn maybe_decrypt_with<'a>(content: &'a str, key: Option<&FabricKey>) -> Cow<'a, str> {
    if !looks_like_envelope(content) {
        return Cow::Borrowed(content);
    }
    let env: FabricEnvelope = match serde_json::from_str(content) {
        Ok(e) => e,
        Err(_) => return Cow::Borrowed(content),
    };
    if env.fabric_enc != 1 {
        return Cow::Borrowed(content);
    }
    match key.and_then(|k| decrypt(&env, k)) {
        Some(plain) => Cow::Owned(plain),
        None => Cow::Borrowed(content),
    }
}

/// Public entry used by the connector: decrypt using the key from env, else pass through.
pub(crate) fn maybe_decrypt(content: &str) -> Cow<'_, str> {
    let key = key_from_env();
    maybe_decrypt_with(content, key.as_ref())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Fixture produced by the Fabric TS side in the exact envelope format
    // (src/main/services/chat-crypto/envelope.ts): AES-256-GCM + Ed25519.
    const ENVELOPE: &str = r#"{"fabricEnc":1,"alg":"A256GCM","iv":"l5fhhxsjnOf4et2I","ct":"sLnAh9F4K28bDt5F8SKYAwUUak9WzwUswCFOIJAu4T5MDPSEi8aeL6f/qYlub486P8u+mdR2WiMht2Cpt5lW+y2fm+Qny5P14hc/3Q7ogK9IizDX4PPupuSD922be5bYkCU7UgosADWmBL51lgzjefpzG/OBmnsEw4kPMLuUZ8NbyUEvKPpftZvaqD+dihzjtwOE","sig":"OE/zPqfTxz9WW56VrkXPMDx92y/sjBSx1TB1ntUIW3Ua7IhTyOjSDiZALLiKYCcUSfmjFcLv3aPAFNHxMbICCQ=="}"#;
    const CONTENT_KEY_B64: &str = "z3RHNaePX6HOcSNrK3W5aYXHbksXxb1+44pI7NToGSA=";
    const PUBKEY_B64: &str = "MCowBQYDK2VwAyEAD5XbvUds1vj7Wg/91VzkDzvJrMajHVqIy80vkf5yWqg=";
    const NEEDLE: &str = "FIXTURE_NEEDLE_8ea00ad9";

    #[test]
    fn decrypts_ts_generated_fixture() {
        let key = parse_key(CONTENT_KEY_B64, PUBKEY_B64).expect("key parses");
        let out = maybe_decrypt_with(ENVELOPE, Some(&key));
        assert!(
            out.contains(NEEDLE),
            "decrypted output must contain the needle, got: {out}"
        );
    }

    #[test]
    fn tampered_ciphertext_is_rejected() {
        let key = parse_key(CONTENT_KEY_B64, PUBKEY_B64).unwrap();
        // Corrupt ct → signature over iv||ct no longer matches → passthrough.
        let tampered = ENVELOPE.replacen("\"ct\":\"", "\"ct\":\"AAAA", 1);
        let out = maybe_decrypt_with(&tampered, Some(&key));
        assert!(!out.contains(NEEDLE));
    }

    #[test]
    fn wrong_content_key_does_not_decrypt() {
        // Correct signing key (sig verifies) but wrong content key → GCM auth fails.
        let wrong_ck = BASE64_STANDARD.encode([7u8; 32]);
        let key = parse_key(&wrong_ck, PUBKEY_B64).unwrap();
        let out = maybe_decrypt_with(ENVELOPE, Some(&key));
        assert!(!out.contains(NEEDLE));
    }

    #[test]
    fn plaintext_passes_through_untouched() {
        let plain = r#"[{"isUser":true,"messageData":{}}]"#;
        assert_eq!(maybe_decrypt_with(plain, None), plain);
    }

    #[test]
    fn envelope_without_key_is_unchanged() {
        // No key → can't render, but never crashes and never leaks plaintext.
        assert_eq!(maybe_decrypt_with(ENVELOPE, None), ENVELOPE);
    }
}
