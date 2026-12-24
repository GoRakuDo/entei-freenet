//! Join gate (`docs/FREENET_SOCIAL_TIMELINE.md` §11, `entei-freenet` fork).
//!
//! A gateway that has a join gate configured only lets in peers that prove
//! possession of a shared 32-byte passphrase, per generation. A joiner holds
//! the passphrase for its own generation (shipped in the Entei binary) and
//! answers a challenge computed over the session's handshake transcript:
//!
//! ```text
//! GateProof { generation: u16, tag: [u8; 32] }
//! tag = HMAC-SHA256(G_i, "entei-join-gate-v1" ‖ transcript_hash ‖ gateway_static_pubkey)
//! ```
//!
//! The proof never carries the passphrase itself, and because it is bound to
//! the session transcript (which includes the session's ephemeral keys) a
//! proof captured from one session cannot be replayed on another.
//!
//! Where the proof travels:
//!
//! - **QUIC** (the primary path): in the native `Hello`'s TLV tail (type
//!   [`GATE_TLV_TYPE`], value [`GateProof::encode`]), verified by the gateway
//!   after the Hello exchange and before the connection is handed to the node.
//!   The transcript is the connection's TLS exporter
//!   (`export_keying_material`), which differs per connection.
//! - **UDP** (the legacy join path): as the handshake-completion packet's
//!   payload ([`crate::transport::symmetric_message::SymmetricMessagePayload::JoinGateProof`]),
//!   verified by the gateway before it completes the handshake. The transcript
//!   hashes both sides' session keys and the advertised version.
//!
//! When the gateway has no gate configured (`JoinGate::Disabled`) every
//! joiner is admitted as before, so a node with no `join-gate` setting is
//! unchanged. See §11.4 of the design doc.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use ring_crypto::hmac;
use sha2::{Digest, Sha256};

/// The domain-separation prefix of every gate proof (both transports).
pub(crate) const GATE_DOMAIN: &[u8] = b"entei-join-gate-v1";

/// The QUIC exporter label the transcript hash is derived with.
pub(crate) const QUIC_TRANSCRIPT_LABEL: &[u8] = b"entei-join-gate-v1";

/// The UDP transcript hash domain prefix.
pub(crate) const UDP_TRANSCRIPT_DOMAIN: &[u8] = b"entei-join-gate-udp-v1";

/// The native `Hello` TLV type carrying a [`GateProof`].
pub(crate) const GATE_TLV_TYPE: u8 = 0x01;

/// A passphrase key: 32 bytes.
pub(crate) const KEY_LEN: usize = 32;

/// The encoded proof: `generation` (2 bytes BE) followed by the 32-byte tag.
pub(crate) const PROOF_LEN: usize = 2 + 32;

/// The single byte a gateway sends on a native connection to say the gate
/// accepted the joiner (see `transport/quic/native/setup.rs`).
pub(crate) const GATE_ACCEPTED: u8 = 0x01;

/// What a joiner proves about the passphrase it holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GateProof {
    pub(crate) generation: u16,
    pub(crate) tag: [u8; 32],
}

impl GateProof {
    /// `generation` (2 bytes BE) followed by `tag`.
    pub(crate) fn encode(&self) -> [u8; PROOF_LEN] {
        let mut out = [0u8; PROOF_LEN];
        out[..2].copy_from_slice(&self.generation.to_be_bytes());
        out[2..].copy_from_slice(&self.tag);
        out
    }

    /// Decode exactly [`PROOF_LEN`] bytes; anything else is `None`.
    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        let bytes: [u8; PROOF_LEN] = bytes.try_into().ok()?;
        let mut generation = [0u8; 2];
        generation.copy_from_slice(&bytes[..2]);
        let mut tag = [0u8; 32];
        tag.copy_from_slice(&bytes[2..]);
        Some(Self {
            generation: u16::from_be_bytes(generation),
            tag,
        })
    }
}

/// The gate proof carried in a native `Hello`'s TLV tail, if one is there.
pub(crate) fn proof_from_tlvs(tlvs: &[(u8, Vec<u8>)]) -> Option<GateProof> {
    tlvs.iter()
        .find(|(kind, _)| *kind == GATE_TLV_TYPE)
        .and_then(|(_, value)| GateProof::decode(value))
}

/// `HMAC-SHA256(key, "entei-join-gate-v1" ‖ transcript ‖ gateway_key)`.
fn proof_tag(key: &[u8; KEY_LEN], transcript: &[u8; 32], gateway_key: &[u8]) -> [u8; 32] {
    let mut message = Vec::with_capacity(GATE_DOMAIN.len() + transcript.len() + gateway_key.len());
    message.extend_from_slice(GATE_DOMAIN);
    message.extend_from_slice(transcript);
    message.extend_from_slice(gateway_key);
    let signing = hmac::Key::new(hmac::HMAC_SHA256, key);
    let tag = hmac::sign(&signing, &message);
    let mut out = [0u8; 32];
    out.copy_from_slice(tag.as_ref());
    out
}

/// The passphrase a joiner holds, for the gateway it is joining.
#[derive(Clone)]
pub(crate) struct JoinGateCredential {
    pub(crate) generation: u16,
    pub(crate) key: [u8; KEY_LEN],
}

/// Redacted: the key bytes must never reach a log line through `{:?}`.
impl std::fmt::Debug for JoinGateCredential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JoinGateCredential")
            .field("generation", &self.generation)
            .field("key", &"<redacted>")
            .finish()
    }
}

impl JoinGateCredential {
    /// Parse one `"vN:<base64 32-byte key>"` entry.
    pub(crate) fn parse(entry: &str) -> Result<Self, String> {
        let entry = entry.trim();
        let (generation, encoded) = parse_entry(entry)?;
        Ok(Self {
            generation,
            key: encoded,
        })
    }

    /// The proof for `transcript` and the gateway's static transport key.
    pub(crate) fn proof(&self, transcript: &[u8; 32], gateway_key: &[u8]) -> GateProof {
        GateProof {
            generation: self.generation,
            tag: proof_tag(&self.key, transcript, gateway_key),
        }
    }
}

/// Why a gateway refused a joiner's gate proof.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GateRefusal {
    /// A gate is enabled and the joiner sent no proof at all (a vanilla node,
    /// or one that does not carry a passphrase).
    MissingProof,
    /// The proof named a generation the gateway does not allow.
    UnknownGeneration(u16),
    /// The generation is allowed but the tag does not match any of its keys.
    BadTag(u16),
}

impl GateRefusal {
    /// The generation the refused proof named, when it named one.
    pub(crate) fn generation(&self) -> Option<u16> {
        match self {
            GateRefusal::MissingProof => None,
            GateRefusal::UnknownGeneration(g) | GateRefusal::BadTag(g) => Some(*g),
        }
    }

    pub(crate) fn label(&self) -> &'static str {
        match self {
            GateRefusal::MissingProof => "missing_proof",
            GateRefusal::UnknownGeneration(_) => "unknown_generation",
            GateRefusal::BadTag(_) => "bad_tag",
        }
    }
}

/// A gateway's join gate: the generations and passphrases it admits.
#[derive(Clone)]
pub(crate) enum JoinGate {
    /// No gate configured: every joiner is admitted, as before the gate.
    Disabled,
    /// A gate is configured. `entries` is empty only when every configured
    /// entry failed to parse, which refuses everyone (fail closed).
    Enabled { entries: Vec<(u16, [u8; KEY_LEN])> },
}

/// Redacted: `entries` holds passphrase keys that must never be logged.
impl std::fmt::Debug for JoinGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Disabled => f.write_str("JoinGate::Disabled"),
            Self::Enabled { entries } => f
                .debug_struct("JoinGate::Enabled")
                .field(
                    "generations",
                    &entries
                        .iter()
                        .map(|(generation, _)| *generation)
                        .collect::<Vec<u16>>(),
                )
                .field("keys", &"<redacted>")
                .finish(),
        }
    }
}

impl JoinGate {
    /// Parse the `join-gate` array. `["v3:<b64>", "v2:<b64>"]`, first entry
    /// current. An empty list is [`JoinGate::Disabled`]. A malformed entry or
    /// a repeated generation is an error naming the entry's position (never
    /// its key bytes); the caller logs it and calls [`Self::fail_closed`], so
    /// one bad entry closes the gate to everyone.
    pub(crate) fn from_entries(entries: &[String]) -> Result<Self, String> {
        if entries.is_empty() {
            return Ok(Self::Disabled);
        }
        let mut parsed: Vec<(u16, [u8; KEY_LEN])> = Vec::with_capacity(entries.len());
        for (index, entry) in entries.iter().enumerate() {
            let credential = JoinGateCredential::parse(entry)
                .map_err(|error| format!("join-gate entry #{index}: {error}"))?;
            if parsed.iter().any(|(generation, _)| *generation == credential.generation) {
                return Err(format!(
                    "join-gate entry #{index} repeats generation v{}",
                    credential.generation
                ));
            }
            parsed.push((credential.generation, credential.key));
        }
        Ok(Self::Enabled { entries: parsed })
    }

    /// A gate that refuses every joiner: what a malformed `join-gate`
    /// configuration degrades to, so a typo cannot open a gateway.
    pub(crate) fn fail_closed() -> Self {
        Self::Enabled {
            entries: Vec::new(),
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        matches!(self, Self::Enabled { .. })
    }

    /// Whether `generation` is one this gate allows.
    #[cfg(test)]
    pub(crate) fn allows_generation(&self, generation: u16) -> bool {
        match self {
            Self::Disabled => true,
            Self::Enabled { entries } => entries.iter().any(|(g, _)| *g == generation),
        }
    }

    /// Verify a joiner's proof against the transcript and the gateway's own
    /// static transport key. `Ok(generation)` when it matches an allowed
    /// generation; a [`GateRefusal`] otherwise.
    pub(crate) fn verify(
        &self,
        proof: Option<GateProof>,
        transcript: &[u8; 32],
        gateway_key: &[u8],
    ) -> Result<u16, GateRefusal> {
        let Self::Enabled { entries } = self else {
            return Ok(proof.map_or(0, |p| p.generation));
        };
        let proof = proof.ok_or(GateRefusal::MissingProof)?;
        let mut generation_allowed = false;
        for (generation, key) in entries {
            if *generation != proof.generation {
                continue;
            }
            generation_allowed = true;
            let expected = proof_tag(key, transcript, gateway_key);
            if constant_time_eq(&expected, &proof.tag) {
                return Ok(proof.generation);
            }
        }
        if generation_allowed {
            Err(GateRefusal::BadTag(proof.generation))
        } else {
            Err(GateRefusal::UnknownGeneration(proof.generation))
        }
    }
}

/// Compare two 32-byte tags without a data-dependent early exit.
fn constant_time_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// The transcript hash of a UDP join handshake: both sides' session keys and
/// the joiner's advertised protocol version, hashed. Both sides know all
/// three after the gateway's ack, and every new session (or attempt) picks a
/// fresh key, so a proof from one session does not verify on another.
pub(crate) fn udp_transcript(
    protoc_version: &[u8; 8],
    joiner_inbound_key: &[u8; 16],
    gateway_inbound_key: &[u8; 16],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(UDP_TRANSCRIPT_DOMAIN);
    hasher.update(protoc_version);
    hasher.update(joiner_inbound_key);
    hasher.update(gateway_inbound_key);
    hasher.finalize().into()
}

/// The transcript hash of a QUIC native connection: the TLS exporter value of
/// the session (`export_keying_material`), which is derived from the
/// handshake's ephemeral secrets and therefore differs per connection.
pub(crate) fn quic_transcript(connection: &quinn::Connection) -> Option<[u8; 32]> {
    let mut out = [0u8; 32];
    connection
        .export_keying_material(&mut out, QUIC_TRANSCRIPT_LABEL, b"")
        .ok()?;
    Some(out)
}

/// The gate settings a node's transport carries: a gateway's allow list and
/// a joiner's passphrase.
#[derive(Clone, Default)]
pub(crate) struct GateSettings {
    /// The gateway-side gate (`None` or [`JoinGate::Disabled`]: open).
    pub(crate) gateway: Option<Arc<JoinGate>>,
    /// The passphrase this node presents when joining its gateway.
    pub(crate) credential: Option<Arc<JoinGateCredential>>,
}

/// Redacted through its fields: the key-bearing types carry no key in their
/// own `Debug`.
impl std::fmt::Debug for GateSettings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GateSettings")
            .field("gateway", &self.gateway)
            .field("credential", &self.credential)
            .finish()
    }
}

/// How many refused joiners are logged at `info` per [`REFUSAL_INFO_WINDOW`];
/// the rest drop to `debug`. A reachable gateway can be scanned continuously,
/// so an unbounded `info` line per refused packet would be noise.
pub(crate) const REFUSAL_INFO_LIMIT: u64 = 10;

/// How long the refusal `info` budget lasts before it refills: a scan days
/// after the process started shows up in the logs again.
pub(crate) const REFUSAL_INFO_WINDOW: Duration = Duration::from_secs(60);

/// Rate-limits the refusal log: up to [`REFUSAL_INFO_LIMIT`] refusals per
/// [`REFUSAL_INFO_WINDOW`] go out at `info`, and the rest only at `debug`.
#[derive(Default)]
struct RefusalLog {
    /// `None` until the first refusal.
    window_start: Option<Instant>,
    /// Refusals logged at `info` in the current window.
    logged: u64,
    /// Refusals in the current window logged at `debug` only.
    suppressed: u64,
}

/// What [`RefusalLog::record`] tells the caller to log.
#[derive(Debug, PartialEq, Eq)]
struct RefusalLogAction {
    /// This refusal is logged at `info` (otherwise `debug`).
    at_info: bool,
    /// Refusals in the window that just elapsed which were not logged at
    /// `info`, for one summary line (0: none, or no window elapsed).
    suppressed_previous: u64,
}

impl RefusalLog {
    fn record(&mut self, now: Instant) -> RefusalLogAction {
        let mut suppressed_previous = 0;
        match self.window_start {
            Some(start) if now.saturating_duration_since(start) >= REFUSAL_INFO_WINDOW => {
                suppressed_previous = self.suppressed;
                self.window_start = Some(now);
                self.logged = 0;
                self.suppressed = 0;
            }
            Some(_) => {}
            None => self.window_start = Some(now),
        }
        let at_info = self.logged < REFUSAL_INFO_LIMIT;
        if at_info {
            self.logged += 1;
        } else {
            self.suppressed += 1;
        }
        RefusalLogAction {
            at_info,
            suppressed_previous,
        }
    }
}

/// Process-wide refusal log rate limiter.
static GATE_REFUSAL_LOG: Mutex<RefusalLog> = Mutex::new(RefusalLog {
    window_start: None,
    logged: 0,
    suppressed: 0,
});

/// Log an accepted joiner. `generation` is logged with the accept, which is
/// how an operator sees which generation's clients remain. `debug`: every
/// accepted join would otherwise be one `info` line each.
pub(crate) fn record_accepted(generation: u16, transport: &str) {
    tracing::debug!(
        generation,
        transport,
        "Join gate accepted a joiner's proof"
    );
}

/// Count (and log, naming the generation when the proof named one) a refused
/// joiner. Only the first [`REFUSAL_INFO_LIMIT`] refusals of each
/// [`REFUSAL_INFO_WINDOW`] go out at `info`; later ones are logged at `debug`,
/// and the first refusal of the next window adds one `info` summary of how
/// many were held back.
pub(crate) fn record_refused(refusal: &GateRefusal, transport: &str) {
    let action = GATE_REFUSAL_LOG
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .record(Instant::now());
    if action.suppressed_previous > 0 {
        tracing::info!(
            suppressed = action.suppressed_previous,
            "Join gate refused more joiners in the previous minute (logged at debug)"
        );
    }
    if action.at_info {
        tracing::info!(
            generation = refusal.generation(),
            reason = refusal.label(),
            transport,
            "Join gate refused a joiner"
        );
    } else {
        tracing::debug!(
            generation = refusal.generation(),
            reason = refusal.label(),
            transport,
            "Join gate refused a joiner"
        );
    }
}

/// Parse `"vN:<base64 32-byte key>"`.
fn parse_entry(entry: &str) -> Result<(u16, [u8; KEY_LEN]), String> {
    let (generation, encoded) = entry
        .split_once(':')
        .ok_or_else(|| "expected \"vN:<base64 key>\"".to_string())?;
    let digits = generation
        .strip_prefix('v')
        .ok_or_else(|| "generation must be written as vN".to_string())?;
    let generation: u16 = digits
        .parse()
        .map_err(|_| format!("generation {digits:?} is not a number in 0..=65535"))?;
    let key = decode_base64(encoded)?;
    let key: [u8; KEY_LEN] = key
        .try_into()
        .map_err(|bytes: Vec<u8>| format!("key is {} bytes, expected {KEY_LEN}", bytes.len()))?;
    Ok((generation, key))
}

/// Standard-alphabet base64 (RFC 4648), `=` padding optional; whitespace is
/// refused so a stray byte in a config entry is an error, not silently
/// ignored.
fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    fn value(byte: u8) -> Option<u8> {
        match byte {
            b'A'..=b'Z' => Some(byte - b'A'),
            b'a'..=b'z' => Some(byte - b'a' + 26),
            b'0'..=b'9' => Some(byte - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let bytes = input.as_bytes();
    let trimmed = match bytes.iter().position(|b| *b == b'=') {
        Some(at) => {
            if bytes[at..].iter().any(|b| *b != b'=') {
                return Err("base64 padding must be at the end".to_string());
            }
            &bytes[..at]
        }
        None => bytes,
    };
    if trimmed.len() % 4 == 1 {
        return Err("base64 length is impossible".to_string());
    }
    let mut out = Vec::with_capacity(trimmed.len() * 3 / 4);
    let mut carry: u32 = 0;
    let mut bits: u32 = 0;
    for byte in trimmed {
        let six = value(*byte).ok_or_else(|| "invalid base64 character".to_string())?;
        carry = (carry << 6) | u32::from(six);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((carry >> bits) & 0xFF) as u8);
        }
    }
    if bits > 0 && (carry & ((1 << bits) - 1)) != 0 {
        return Err("non-zero trailing bits in base64".to_string());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: [u8; 32] = [0xAB; 32];
    const OTHER_KEY: [u8; 32] = [0xCD; 32];
    const GATEWAY_KEY: [u8; 32] = [0x11; 32];
    const TRANSCRIPT: [u8; 32] = [0x22; 32];

    fn credential(generation: u16, key: [u8; 32]) -> JoinGateCredential {
        JoinGateCredential { generation, key }
    }

    fn gate(entries: &[(u16, [u8; 32])]) -> JoinGate {
        JoinGate::Enabled {
            entries: entries.to_vec(),
        }
    }

    #[test]
    fn proof_round_trips_its_encoding() {
        let proof = credential(7, KEY).proof(&TRANSCRIPT, &GATEWAY_KEY);
        assert_eq!(proof.generation, 7);
        assert_eq!(GateProof::decode(&proof.encode()), Some(proof));
        // Length is exact: one byte short or long is refused.
        let encoded = proof.encode();
        assert_eq!(GateProof::decode(&encoded[..PROOF_LEN - 1]), None);
        let mut long = encoded.to_vec();
        long.push(0);
        assert_eq!(GateProof::decode(&long), None);
    }

    #[test]
    fn the_same_proof_verifies_on_the_peers_key_order_and_not_otherwise() {
        let gate = gate(&[(3, KEY)]);
        let proof = credential(3, KEY).proof(&TRANSCRIPT, &GATEWAY_KEY);
        assert_eq!(gate.verify(Some(proof), &TRANSCRIPT, &GATEWAY_KEY), Ok(3));
        // Wrong generation: refused as unknown (not configured).
        let proof = credential(4, KEY).proof(&TRANSCRIPT, &GATEWAY_KEY);
        assert_eq!(
            gate.verify(Some(proof), &TRANSCRIPT, &GATEWAY_KEY),
            Err(GateRefusal::UnknownGeneration(4))
        );
        // Right generation, wrong key.
        let proof = credential(3, OTHER_KEY).proof(&TRANSCRIPT, &GATEWAY_KEY);
        assert_eq!(
            gate.verify(Some(proof), &TRANSCRIPT, &GATEWAY_KEY),
            Err(GateRefusal::BadTag(3))
        );
        // Right key, proof for another gateway key.
        let proof = credential(3, KEY).proof(&TRANSCRIPT, &[0x99; 32]);
        assert_eq!(
            gate.verify(Some(proof), &TRANSCRIPT, &GATEWAY_KEY),
            Err(GateRefusal::BadTag(3))
        );
        // Right key, proof for another transcript (a replay from another
        // session).
        let proof = credential(3, KEY).proof(&[0x33; 32], &GATEWAY_KEY);
        assert_eq!(
            gate.verify(Some(proof), &TRANSCRIPT, &GATEWAY_KEY),
            Err(GateRefusal::BadTag(3))
        );
    }

    #[test]
    fn an_older_generation_in_the_allow_list_still_verifies() {
        let gate = gate(&[(3, KEY), (2, OTHER_KEY)]);
        let proof = credential(2, OTHER_KEY).proof(&TRANSCRIPT, &GATEWAY_KEY);
        assert_eq!(gate.verify(Some(proof), &TRANSCRIPT, &GATEWAY_KEY), Ok(2));
    }

    #[test]
    fn a_missing_proof_is_refused_when_a_gate_is_enabled() {
        let gate = gate(&[(3, KEY)]);
        assert_eq!(
            gate.verify(None, &TRANSCRIPT, &GATEWAY_KEY),
            Err(GateRefusal::MissingProof)
        );
        // A fail-closed gate refuses even a well-formed proof.
        let closed = JoinGate::fail_closed();
        assert!(closed.is_enabled());
        let proof = credential(3, KEY).proof(&TRANSCRIPT, &GATEWAY_KEY);
        assert_eq!(
            closed.verify(Some(proof), &TRANSCRIPT, &GATEWAY_KEY),
            Err(GateRefusal::UnknownGeneration(3))
        );
    }

    #[test]
    fn a_disabled_gate_admits_everyone() {
        let gate = JoinGate::Disabled;
        assert!(!gate.is_enabled());
        assert_eq!(gate.verify(None, &TRANSCRIPT, &GATEWAY_KEY), Ok(0));
        let proof = credential(9, KEY).proof(&TRANSCRIPT, &GATEWAY_KEY);
        assert_eq!(gate.verify(Some(proof), &TRANSCRIPT, &GATEWAY_KEY), Ok(9));
    }

    #[test]
    fn entries_parse_from_the_config_form() {
        let key = decode_base64("q6urq6urq6urq6urq6urq6urq6urq6urq6urq6urq6s=").unwrap();
        assert_eq!(key, KEY);
        let entry = format!("v3:{}", "q6urq6urq6urq6urq6urq6urq6urq6urq6urq6urq6s=");
        let credential = JoinGateCredential::parse(&entry).unwrap();
        assert_eq!(credential.generation, 3);
        assert_eq!(credential.key, KEY);
        let gate = JoinGate::from_entries(&[entry]).unwrap();
        assert!(gate.is_enabled());
        assert!(gate.allows_generation(3));
        assert!(!gate.allows_generation(2));
        // Empty list: no gate.
        assert!(matches!(
            JoinGate::from_entries(&[]).unwrap(),
            JoinGate::Disabled
        ));
        // Malformed entries are errors (the caller fails closed).
        for bad in [
            "3:q6urq6urq6urq6urq6urq6urq6urq6urq6urq6urq6s=",
            "vx:q6urq6urq6urq6urq6urq6urq6urq6urq6urq6urq6s=",
            "v3:not-base64!",
            "v3:q6s=", // wrong key length (2 bytes)
            "v3:q6ur q6ur",
        ] {
            assert!(
                JoinGate::from_entries(&[bad.to_string()]).is_err(),
                "{bad:?} must not parse"
            );
        }
    }

    #[test]
    fn base64_padding_is_optional_and_refuses_bad_input() {
        assert_eq!(decode_base64("").unwrap(), Vec::<u8>::new());
        assert_eq!(decode_base64("q6s=").unwrap(), vec![0xAB, 0xAB]);
        assert_eq!(decode_base64("q6s").unwrap(), vec![0xAB, 0xAB]);
        assert_eq!(decode_base64("q6ur").unwrap(), vec![0xAB, 0xAB, 0xAB]);
        assert!(decode_base64("q").is_err());
        assert!(decode_base64("q6s=q6s=").is_err());
        assert!(decode_base64("q6ur!").is_err());
    }

    #[test]
    fn the_udp_transcript_binds_both_keys_and_the_version() {
        let version = [1u8; 8];
        let joiner = [2u8; 16];
        let gateway = [3u8; 16];
        let transcript = udp_transcript(&version, &joiner, &gateway);
        assert_eq!(transcript, udp_transcript(&version, &joiner, &gateway));
        assert_ne!(
            transcript,
            udp_transcript(&version, &[9u8; 16], &gateway),
            "another joiner key must give another transcript"
        );
        assert_ne!(
            transcript,
            udp_transcript(&[4u8; 8], &joiner, &gateway),
            "another version must give another transcript"
        );
        // A proof made for one session's transcript does not verify on
        // another session's.
        let gate = gate(&[(1, KEY)]);
        let proof = credential(1, KEY).proof(&transcript, &GATEWAY_KEY);
        let other = udp_transcript(&version, &[5u8; 16], &gateway);
        assert_eq!(
            gate.verify(Some(proof), &other, &GATEWAY_KEY),
            Err(GateRefusal::BadTag(1))
        );
    }

    #[test]
    fn a_malformed_entry_names_its_position_and_never_the_entry_key() {
        let key = "q6urq6urq6urq6urq6urq6urq6urq6urq6urq6urq6s=";
        for bad in [
            format!("vx:{key}"),
            format!("v3:{key}!"),
            "v3:q6s=".to_string(),
            format!("v999999:{key}"),
        ] {
            let error = JoinGate::from_entries(&[bad]).unwrap_err();
            assert!(error.contains("join-gate entry #0"), "{error:?}");
            assert!(!error.contains(key), "the error leaks the key: {error:?}");
            assert!(
                !error.contains(&key[..8]),
                "the error leaks key bytes: {error:?}"
            );
        }
    }

    #[test]
    fn a_repeated_generation_is_refused() {
        const KEY_B64: &str = "q6urq6urq6urq6urq6urq6urq6urq6urq6urq6urq6s=";
        const OTHER_KEY_B64: &str = "zc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc3Nzc0=";
        let entry = format!("v3:{KEY_B64}");
        let older = format!("v2:{OTHER_KEY_B64}");
        let same_generation_other_key = format!("v3:{OTHER_KEY_B64}");
        let error = JoinGate::from_entries(&[entry.clone(), same_generation_other_key])
            .expect_err("a generation may only appear once");
        assert!(error.contains("join-gate entry #1"), "{error:?}");
        assert!(error.contains("repeats generation v3"), "{error:?}");
        assert!(!error.contains(KEY_B64), "the error leaks a key: {error:?}");
        assert!(!error.contains(OTHER_KEY_B64), "the error leaks a key: {error:?}");
        // Distinct generations with distinct keys still parse.
        assert!(JoinGate::from_entries(&[entry, older]).is_ok());
    }

    #[test]
    fn debug_output_redacts_the_passphrase_keys() {
        let credential = credential(3, KEY);
        let gate = gate(&[(3, KEY)]);
        let settings = GateSettings {
            gateway: Some(Arc::new(gate.clone())),
            credential: Some(Arc::new(credential.clone())),
        };
        for rendered in [
            format!("{credential:?}"),
            format!("{gate:?}"),
            format!("{settings:?}"),
        ] {
            assert!(rendered.contains("<redacted>"), "{rendered}");
            assert!(
                !rendered.contains("171"),
                "key bytes leaked into Debug: {rendered}"
            );
        }
    }

    #[test]
    fn only_the_first_refusals_of_each_window_are_logged_at_info() {
        let start = Instant::now();
        let mut log = RefusalLog::default();
        for i in 0..REFUSAL_INFO_LIMIT {
            let action = log.record(start + Duration::from_millis(i));
            assert_eq!(
                action,
                RefusalLogAction {
                    at_info: true,
                    suppressed_previous: 0
                },
                "refusal {i}"
            );
        }
        // The rest of the window is held back at `debug`.
        let before_rollover = start + Duration::from_secs(30);
        for i in 0..5 {
            let action = log.record(before_rollover + Duration::from_millis(i));
            assert_eq!(
                action,
                RefusalLogAction {
                    at_info: false,
                    suppressed_previous: 0
                },
                "suppressed refusal {i}"
            );
        }
        // A new window refills the budget and reports the held-back count
        // once, on its first refusal.
        let next_window = start + REFUSAL_INFO_WINDOW + Duration::from_millis(1);
        assert_eq!(
            log.record(next_window),
            RefusalLogAction {
                at_info: true,
                suppressed_previous: 5
            }
        );
        assert_eq!(
            log.record(next_window + Duration::from_millis(1)),
            RefusalLogAction {
                at_info: true,
                suppressed_previous: 0
            }
        );
        // A later window with nothing held back reports no summary.
        let quiet = next_window + REFUSAL_INFO_WINDOW;
        assert_eq!(
            log.record(quiet),
            RefusalLogAction {
                at_info: true,
                suppressed_previous: 0
            }
        );
    }
}
