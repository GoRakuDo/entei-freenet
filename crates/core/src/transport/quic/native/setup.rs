//! Setting up a native connection (#5940, design 2.4): punching, the QUIC
//! handshake with the native ALPN, and the Hello exchange, all inside one
//! setup window.
//!
//! Roles follow key order and are the caller's decision: the server calls
//! [`accept_native`], the client [`connect_native`]. Both punch toward the
//! other every [`PUNCH_INTERVAL`](super::punch::PUNCH_INTERVAL) until the
//! connection is up or the window ends. The client dials once and, if that
//! attempt (dial and Hello) has not finished [`OVERLAP_BEFORE_END`] before
//! the window's end, dials again beside it (overlapping attempts, design
//! 6.2). The server takes up to two attempts at a time ([`NativeWaiters`])
//! and the first handshake to complete wins.
//!
//! The window is [`NATIVE_WINDOW`], cut to the caller's deadline; a setup with
//! less than [`MIN_WINDOW_LEFT`] left is not started. What a setup may send
//! toward one destination IP is bounded across setups by a [`PunchBudget`],
//! charged before anything is sent.

use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures::future::FusedFuture;
use tokio::sync::mpsc;

use super::exchange::{HelloFailure, PeerHello, exchange_with_tlvs};
use super::hello::Hello;
use super::punch::{CLIENT_BYTES_PER_DIAL, PUNCH_BYTES_PER_DIAL, PunchBudget, PunchRefusal, punch};
use super::waiters::{MAX_IN_FLIGHT, NativeAttempt, NativeWaiter, NativeWaiters, Slot};
use crate::simulation::TimeSource;
#[cfg(test)]
use crate::transport::connection_handler::native_version;
use crate::transport::crypto::TransportPublicKey;
use crate::transport::normalize_mapped_addr;
use crate::transport::quic::identity::PeerKey;
use crate::transport::quic::{QuicAllowError, QuicConnectError, QuicConnection, QuicEndpoint};

/// The setup window: punching, the handshake and the Hello exchange.
pub(crate) const NATIVE_WINDOW: Duration = Duration::from_secs(8);

/// A setup with less than this left of its window is not started.
pub(crate) const MIN_WINDOW_LEFT: Duration = Duration::from_secs(4);

/// A client whose first attempt has not finished (handshake and Hello)
/// starts a second, overlapping one (design 6.2's variant) when this much of
/// its window is left, and no sooner than [`OVERLAP_MIN_DELAY`] after the
/// first. The first is never cancelled for it: both run until one finishes
/// or the window ends. A first attempt that ERRORS before that point (a hard
/// refusal, not a loss, which shows as a timeout) ends the setup with its
/// error and starts no second, so no second charge is taken. The offset is
/// fixed, not jittered: it is a single hedge, not a retry loop. A lost
/// Handshake packet late in the first attempt
/// leaves its next probe (backed off from a round trip inflated by the
/// setup's own losses) past the window; the second attempt's fresh handshake
/// does not wait on it. Timed from the window's END rather than its start so
/// that a server starting late (up to `MIN_WINDOW_LEFT` into the client's
/// window) is more likely listening when the second attempt begins, and a
/// client starting late, with a short window, still gets its second attempt
/// early. Chosen by the gate-15 rows (800 ms, 10% loss on punches, Initials
/// and Handshakes; 400 seeds per cell): every cell 96% or more, against
/// 72-91% for one attempt and 83% at the edges for a second attempt at a
/// fixed 2.5 s. Those figures are for the classical ClientHello; with the
/// hybrid X25519MLKEM768 group each first flight is two datagrams and the
/// edge cells measure 90-91% (#6566).
pub(crate) const OVERLAP_BEFORE_END: Duration = Duration::from_secs(5);

/// The least time between a client's first attempt and its overlapping
/// second ([`OVERLAP_BEFORE_END`]).
pub(crate) const OVERLAP_MIN_DELAY: Duration = Duration::from_millis(500);

/// What the server's window adds to [`NATIVE_WINDOW`]. The acceptor, the
/// server when its key is higher, starts its window when it accepts, before
/// its response has travelled back to the joiner through the relays; the
/// response carries no deadline, so the server waits this much longer for the
/// client's attempt. Provisional: A5c measures the skew.
pub(crate) const SERVER_WINDOW_ALLOWANCE: Duration = Duration::from_secs(4);

/// When each side of a CONNECT whose native setup failed starts its UDP
/// fallback: this long after its own reference point (the acceptor's
/// decision, the joiner's receipt of the response), never earlier. Both
/// native setups have ended by then, whichever role each side had, and the
/// two references are the response's travel time apart, so the two UDP hole
/// punches (each `NAT_TRAVERSAL_DEADLINE`, 3 s) overlap. A side that fell
/// back as soon as its own setup failed would punch alone: the client's
/// window ends 4 s before the server's.
pub(crate) const NATIVE_FALLBACK_AFTER: Duration =
    Duration::from_secs(NATIVE_WINDOW.as_secs() + SERVER_WINDOW_ALLOWANCE.as_secs());

/// The window `local` runs in a native setup with `peer`: [`NATIVE_WINDOW`]
/// as the client (the lower key), plus [`SERVER_WINDOW_ALLOWANCE`] as the
/// server (the higher). `None` for equal keys, which have no role and no
/// setup.
pub(crate) fn window_of(local: &TransportPublicKey, peer: &TransportPublicKey) -> Option<Duration> {
    use crate::transport::quic::upgrade::machine::Role;
    Some(match Role::of(local, peer)? {
        Role::Client => NATIVE_WINDOW,
        Role::Server => NATIVE_WINDOW + SERVER_WINDOW_ALLOWANCE,
    })
}

/// The most native setups a node runs at once, before the node's connection
/// limit lowers it (`QuicPolicy::native_setups_max`). Each holds an allow-set
/// slot for up to its window. Provisional.
pub(crate) const NATIVE_SETUPS_MAX: usize = 64;

/// The other side of a native setup, from the node's own record.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NativePeer<'a> {
    pub addr: SocketAddr,
    /// The key the peer must prove in the handshake.
    pub key: &'a TransportPublicKey,
    /// Whether the peer is a gateway: only a gateway's refusal of this
    /// node's version sets the version-mismatch signal, as on UDP.
    pub is_gateway: bool,
}

/// A native connection that has finished its Hello exchange.
pub(crate) struct NativeConnection {
    pub connection: QuicConnection,
    pub peer: PeerHello,
}

impl std::fmt::Debug for NativeConnection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeConnection")
            .field("peer", &self.peer)
            .finish_non_exhaustive()
    }
}

/// Why a native setup gave no connection.
#[derive(Debug, thiserror::Error)]
pub(crate) enum NativeSetupError {
    #[error("less than {MIN_WINDOW_LEFT:?} of the setup window left")]
    TooLate,
    #[error("the punch budget is spent ({0:?})")]
    OverBudget(PunchRefusal),
    #[error("a native setup to this address is already waiting")]
    AlreadyWaiting,
    #[error(transparent)]
    Allow(#[from] QuicAllowError),
    #[error(transparent)]
    Connect(#[from] QuicConnectError),
    #[error("no connection within the setup window")]
    TimedOut,
    #[error(transparent)]
    Hello(#[from] HelloFailure),
}

/// The end of the window on `clock`: `window` from now, or the caller's
/// `deadline` if sooner, refused with less than [`MIN_WINDOW_LEFT`].
fn window_end<T: TimeSource>(
    clock: &T,
    deadline: Duration,
    window: Duration,
) -> Result<Duration, NativeSetupError> {
    let now = clock.now();
    let end = deadline.min(now + window);
    if end.saturating_sub(now) < MIN_WINDOW_LEFT {
        return Err(NativeSetupError::TooLate);
    }
    Ok(end)
}

/// This node's Hello to `peer`, advertising `version` (the endpoint's
/// [`hello_version`](crate::transport::quic::EndpointCore::hello_version):
/// `native_version::OWN` except in a simulation emulating an older node). The
/// observed address is normalized, so an IPv4 peer reached through an
/// IPv4-mapped IPv6 address is encoded as IPv4 (family 4), as the reader's
/// counters compare it.
pub(in crate::transport) fn own_hello(peer: SocketAddr, caps: u32, version: [u8; 8]) -> Hello {
    Hello {
        protoc_version: version,
        caps,
        observed: normalize_mapped_addr(peer),
    }
}

impl<A: NativeAttempt> NativeWaiters<A> {
    /// Wait for native attempts from `addr`. `None` when a waiter for it
    /// already exists: one native connection is set up per address at a
    /// time. Private to this module, so `accept_native` is the only way an
    /// address gets a waiter, and so the only way a native attempt reaches
    /// anything.
    fn register(self: &Arc<Self>, addr: SocketAddr) -> Option<NativeWaiter<A>> {
        let addr = normalize_mapped_addr(addr);
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::channel(MAX_IN_FLIGHT);
        let busy = Arc::new(AtomicUsize::new(0));
        match self.by_addr.entry(addr) {
            dashmap::mapref::entry::Entry::Occupied(_) => None,
            dashmap::mapref::entry::Entry::Vacant(vacant) => {
                vacant.insert(Slot {
                    id,
                    attempts: tx,
                    busy: busy.clone(),
                });
                Some(NativeWaiter {
                    waiters: self.clone(),
                    addr,
                    id,
                    attempts: rx,
                    busy,
                })
            }
        }
    }

    /// [`Self::register`] for a test elsewhere.
    #[cfg(test)]
    pub(in crate::transport::quic) fn register_for_test(
        self: &Arc<Self>,
        addr: SocketAddr,
    ) -> Option<NativeWaiter<A>> {
        self.register(addr)
    }
}

/// Punch `to` until `end`, then wait for ever; raced with the setup, which
/// drops it.
async fn punch_until<T: TimeSource>(
    endpoint: &QuicEndpoint,
    to: SocketAddr,
    clock: &T,
    end: Duration,
) -> Infallible {
    punch(
        |to, datagram| endpoint.send_punch(datagram, to),
        to,
        clock,
        end,
    )
    .await;
    std::future::pending().await
}

/// Set up a native connection to `peer` as the client: punch, dial once with
/// the native ALPN, and exchange Hellos, all before the window ends
/// (`deadline`, on `clock`, cut to [`NATIVE_WINDOW`] from now).
///
/// The budget is charged before anything is sent, after the checks that can
/// fail without sending (the window, the peer's key). A dial that then fails
/// still spends its charge, since its punches may already have gone.
pub(in crate::transport) async fn connect_native<T: TimeSource>(
    endpoint: &QuicEndpoint,
    budget: &PunchBudget,
    peer: NativePeer<'_>,
    caps: u32,
    clock: &T,
    deadline: Duration,
) -> Result<NativeConnection, NativeSetupError> {
    let end = window_end(clock, deadline, NATIVE_WINDOW)?;
    PeerKey::of(peer.key).map_err(QuicConnectError::from)?;
    budget
        .charge_dial(
            peer.addr,
            peer.key,
            CLIENT_BYTES_PER_DIAL,
            clock.now(),
            true,
        )
        .map_err(NativeSetupError::OverBudget)?;
    // Track per-peer transport stats across the whole dial + punch window
    // (symmetric with `accept_native`) so overlapping attempts never briefly
    // drop active count to 0 and timed-out dials clean up and fence `peer.addr`.
    let _peer_stats = crate::transport::TRANSPORT_METRICS.track_peer(peer.addr);
    // One attempt: a dial with the native ALPN, then the Hello exchange on
    // its connection. Each dial is a new connection (a new DCID).
    let attempt = || async {
        let connection = endpoint.dial_native(peer.addr, peer.key).await?;
        finish(
            connection,
            peer,
            caps,
            endpoint.hello_version(),
            clock,
            end,
            end + MIN_GATE_ACCEPT_WINDOW,
            endpoint.join_gate(),
            endpoint.local_public(),
            false,
        )
        .await
    };
    // `biased`: the race first, as the punch arm never completes.
    let (connection, presented_proof) = tokio::select! {
        biased;
        done = race_attempts(attempt, budget, peer, clock, end) => done?,
        never = punch_until(endpoint, peer.addr, clock, end) => match never {},
    };
    // The gate-accept byte is read after the race, so a Hello exchange that
    // finished inside the window still gets `MIN_GATE_ACCEPT_WINDOW` to read
    // it, while the race's window timer keeps cutting a silent peer at the
    // window's end.
    //
    // Note: a client with no credential (`presented_proof == false`) returns
    // `Ok` here without awaiting anything, so a gated server's refusal is
    // only observed afterwards as a `JOIN_REFUSED` close on the connection
    // (UDP has the same known limitation, see
    // `docs/FREENET_SOCIAL_TIMELINE.md` §11.4). Entei always sets a
    // credential, so this affects only a misconfigured client.
    if presented_proof {
        let left = (end + MIN_GATE_ACCEPT_WINDOW)
            .saturating_sub(clock.now())
            .max(MIN_GATE_ACCEPT_WINDOW);
        await_gate_accept(&connection.connection, peer.is_gateway, clock, left).await?;
    }
    Ok(connection)
}

/// Join the gateway `peer` with a native connection (#5940, phase B): the
/// client's setup ([`connect_native`]) whatever the key order, since a
/// gateway admits a joiner it was never told about only as the server
/// (`quic::admission`), and without punching, since a gateway is reachable at
/// its address and drops a punch from an unknown source. The overlapping
/// second attempt is kept; a gateway admits one attempt per source address
/// per second, and the second starts later than that. The Hello exchange
/// treats `peer` as a gateway whatever `peer.is_gateway` says, so a refusal
/// of this node's version sets the version-mismatch signal as on UDP.
pub(in crate::transport) async fn join_native<T: TimeSource>(
    endpoint: &QuicEndpoint,
    budget: &PunchBudget,
    peer: NativePeer<'_>,
    caps: u32,
    clock: &T,
    deadline: Duration,
) -> Result<NativeConnection, NativeSetupError> {
    let peer = NativePeer {
        is_gateway: true,
        ..peer
    };
    let end = window_end(clock, deadline, NATIVE_WINDOW)?;
    PeerKey::of(peer.key).map_err(QuicConnectError::from)?;
    // The dial's Initials still go to the destination, so they are charged
    // as a client's are.
    budget
        .charge_dial(
            peer.addr,
            peer.key,
            CLIENT_BYTES_PER_DIAL,
            clock.now(),
            true,
        )
        .map_err(NativeSetupError::OverBudget)?;
    // Track per-peer transport stats across the whole dial window (symmetric
    // with `connect_native` and `accept_native`) so overlapping attempts never
    // briefly drop active count to 0 and timed-out joins clean up and fence `peer.addr`.
    let _peer_stats = crate::transport::TRANSPORT_METRICS.track_peer(peer.addr);
    let attempt = || async {
        let connection = endpoint.dial_native(peer.addr, peer.key).await?;
        finish(
            connection,
            peer,
            caps,
            endpoint.hello_version(),
            clock,
            end,
            end + MIN_GATE_ACCEPT_WINDOW,
            endpoint.join_gate(),
            endpoint.local_public(),
            false,
        )
        .await
    };
    let (connection, _) = race_attempts(attempt, budget, peer, clock, end).await?;
    // A join always waits for the gateway's gate-accept byte after the Hello
    // exchange. That wait can run past the setup window when the exchange
    // finished near its end, so it gets `MIN_GATE_ACCEPT_WINDOW` past the
    // window's end.
    let left = (end + MIN_GATE_ACCEPT_WINDOW)
        .saturating_sub(clock.now())
        .max(MIN_GATE_ACCEPT_WINDOW);
    await_gate_accept(&connection.connection, peer.is_gateway, clock, left).await?;
    Ok(connection)
}

/// The client's attempts: `attempt` runs at once, and a second `attempt`
/// starts at [`overlap_at`] if the first has not finished, charged to
/// `budget` for `addr`. The first to succeed is returned and the other is
/// dropped (closing its connection). A first attempt that ERRORS before the
/// overlap timer ends the setup with that error and starts no second: a hard
/// error is a refusal, a second dial would be refused the same way and
/// charged; loss shows as a timeout, which the overlap covers. After the
/// second has started, the first's error waits for the second's outcome.
async fn race_attempts<T, C, F, Fut>(
    attempt: F,
    budget: &PunchBudget,
    peer: NativePeer<'_>,
    clock: &T,
    end: Duration,
) -> Result<C, NativeSetupError>
where
    T: TimeSource,
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = Result<C, NativeSetupError>>,
{
    use futures::FutureExt;
    let addr = peer.addr;
    let first = attempt().fuse();
    tokio::pin!(first);
    let mut second = std::pin::pin!(futures::future::OptionFuture::from(None));
    let mut second_due = Some(overlap_at(clock.now(), end));
    let mut first_failed: Option<NativeSetupError> = None;
    loop {
        let now = clock.now();
        let left = end.saturating_sub(now);
        let until_second = second_due.map(|at| at.saturating_sub(now));
        // `biased` (attempts, overlap timer, window): a fixed order so a
        // simulation's seed decides the run, and an attempt that completes
        // as the window ends still counts.
        tokio::select! {
            biased;
            done = &mut first, if first_failed.is_none() => match done {
                Ok(connection) => return Ok(connection),
                // Without a second attempt running, the setup has failed.
                Err(error) if second_due.is_some() || second.is_terminated() => return Err(error),
                Err(error) => first_failed = Some(error),
            },
            Some(done) = &mut second, if !second.is_terminated() => match done {
                Ok(connection) => return Ok(connection),
                Err(error) => match first_failed.take() {
                    Some(first) => return Err(first),
                    None => tracing::debug!(%addr, %error, "the overlapping native attempt failed; the first continues"),
                },
            },
            () = clock.sleep_cancelable(until_second.unwrap_or_default()), if until_second.is_some() => {
                second_due = None;
                match budget.charge_dial(addr, peer.key, CLIENT_BYTES_PER_DIAL, clock.now(), false) {
                    Ok(()) => second.set(Some(attempt().fuse()).into()),
                    Err(refusal) => tracing::debug!(%addr, ?refusal, "no overlapping native attempt: the punch budget is spent"),
                }
            },
            () = clock.sleep_cancelable(left) => return Err(NativeSetupError::TimedOut),
        }
    }
}

/// Set up a native connection from `peer` as the server: allow the peer as
/// native, punch, and run up to [`MAX_IN_FLIGHT`] (2) attempts' handshakes at
/// once (a client's first and its overlapping second); the first to complete
/// its handshake is the connection and the other is dropped. Then exchange
/// Hellos, all before the window ends
/// (`deadline`, cut to [`NATIVE_WINDOW`] + [`SERVER_WINDOW_ALLOWANCE`] from
/// now). The
/// budget is charged after the waiter and the allow, which can fail without
/// sending, and before the first punch.
pub(in crate::transport) async fn accept_native<T: TimeSource>(
    endpoint: &QuicEndpoint,
    waiters: &Arc<NativeWaiters>,
    budget: &PunchBudget,
    peer: NativePeer<'_>,
    caps: u32,
    clock: &T,
    deadline: Duration,
) -> Result<NativeConnection, NativeSetupError> {
    let end = window_end(clock, deadline, NATIVE_WINDOW + SERVER_WINDOW_ALLOWANCE)?;
    let mut waiter = waiters
        .register(peer.addr)
        .ok_or(NativeSetupError::AlreadyWaiting)?;
    // Held until the handshake ends; the connection then keeps its own
    // `QuicSourcePermit` and `KeyHold`.
    let permit = endpoint.allow_native_peer(peer.addr, peer.key)?;
    budget
        .charge_dial(peer.addr, peer.key, PUNCH_BYTES_PER_DIAL, clock.now(), true)
        .map_err(NativeSetupError::OverBudget)?;
    // Track per-peer transport stats before `punch_until` emits hole-punch
    // datagrams so a timed-out `accept_native` cleans up and fences the peer.
    let _peer_stats = crate::transport::TRANSPORT_METRICS.track_peer(peer.addr);
    // Up to MAX_IN_FLIGHT attempts' handshakes run at once (a client whose
    // first attempt stalls starts a second, design 6.2); the first to
    // complete is the connection, and the others are dropped with their
    // guards.
    let accept = async {
        let mut handshakes = futures::stream::FuturesUnordered::new();
        let mut open = true;
        loop {
            // `biased`: finished handshakes first, then new attempts, so a
            // completed connection is taken before more work is queued. The
            // new-attempt arm cannot starve: `handshakes` never holds more
            // than MAX_IN_FLIGHT (2) entries (the router hands over no more
            // until a guard drops), so the first arm runs at most twice
            // before it has nothing ready, and an attempt that completes
            // while another waits still wins.
            tokio::select! {
                biased;
                Some((done, _in_flight)) = futures::StreamExt::next(&mut handshakes), if !handshakes.is_empty() => {
                    match done {
                        Ok(connection) => return Ok(connection),
                        Err(error) => {
                            tracing::debug!(addr = %peer.addr, %error, "A native QUIC handshake failed; waiting for the next attempt");
                        }
                    }
                }
                next = waiter.next(), if open => match next {
                    Some((attempt, in_flight)) => {
                        handshakes.push(async move { (attempt.establish().await, in_flight) });
                    }
                    // The router holds the sender while the waiter lives.
                    None => open = false,
                },
                else => return Err(NativeSetupError::TimedOut),
            }
        }
    };
    let left = end.saturating_sub(clock.now());
    // `biased`, as in `connect_native`.
    let connection = tokio::select! {
        biased;
        accepted = accept => accepted?,
        () = clock.sleep_cancelable(left) => return Err(NativeSetupError::TimedOut),
        never = punch_until(endpoint, peer.addr, clock, end) => match never {},
    };
    drop(waiter);
    drop(permit);
    let (connection, _) = finish(
        connection,
        peer,
        caps,
        endpoint.hello_version(),
        clock,
        end,
        end + MIN_GATE_ACCEPT_WINDOW,
        endpoint.join_gate(),
        endpoint.local_public(),
        true,
    )
    .await?;
    Ok(connection)
}

/// Verify a peer's join-gate proof carried in its native `Hello` TLVs, when
/// this node's gate is enabled (`crate::transport::join_gate`). A refusal is
/// logged through the rate-limited gate log and closes the connection with
/// `JOIN_REFUSED`. Shared by the two accepting paths: a gateway's admitted
/// join (`establish_gateway_join`) and a peer setup's server side
/// (`accept_native`).
pub(in crate::transport::quic) fn verify_join_gate(
    gate_settings: &crate::transport::join_gate::GateSettings,
    connection: &QuicConnection,
    peer_tlvs: &[(u8, Vec<u8>)],
    local_public: &TransportPublicKey,
) -> Result<(), crate::transport::join_gate::GateRefusal> {
    use crate::transport::join_gate as gate_mod;
    let Some(gate) = gate_settings
        .gateway
        .as_deref()
        .filter(|gate| gate.is_enabled())
    else {
        return Ok(());
    };
    let proof = gate_mod::proof_from_tlvs(peer_tlvs);
    let verdict = match gate_mod::quic_transcript(connection.inner()) {
        Some(transcript) => gate.verify(proof, &transcript, local_public.as_bytes()),
        // No exporter value: cannot verify, so fail closed.
        None => Err(gate_mod::GateRefusal::MissingProof),
    };
    match verdict {
        Ok(generation) => {
            gate_mod::record_accepted(generation, "quic");
            Ok(())
        }
        Err(refusal) => {
            gate_mod::record_refused(&refusal, "quic");
            connection.closer().close_with_reason(
                crate::transport::metrics::QuicCloseCode::JoinRefused,
                b"join refused",
            );
            Err(refusal)
        }
    }
}

/// Send the join gate's accept byte (`join_gate::GATE_ACCEPTED`) on a
/// unidirectional stream `connection` opens, within `limit` on `clock`.
pub(in crate::transport::quic) async fn send_gate_accepted<T: TimeSource>(
    connection: &QuicConnection,
    clock: &T,
    limit: Duration,
) -> bool {
    let sender = connection.inner().clone();
    let write = async move {
        let mut stream = sender.open_uni().await.map_err(|e| e.to_string())?;
        stream
            .write_all(&[crate::transport::join_gate::GATE_ACCEPTED])
            .await
            .map_err(|e| e.to_string())?;
        stream.finish().map_err(|e| e.to_string())?;
        // Wait until the joiner has acknowledged the byte before returning:
        // the caller may close the connection at once (as the test-only
        // `join_gateway` does), and a close stops retransmission, so without
        // the acknowledgement the byte could be lost on the wire.
        match stream.stopped().await.map_err(|e| e.to_string())? {
            None => Ok(()),
            Some(code) => Err(format!("the peer stopped the join-gate stream with {code}")),
        }
    };
    matches!(clock.timeout(limit, write).await, Some(Ok(())))
}

/// When a client that started at `start` with its window ending at `end`
/// starts its overlapping second attempt.
fn overlap_at(start: Duration, end: Duration) -> Duration {
    end.saturating_sub(OVERLAP_BEFORE_END)
        .max(start + OVERLAP_MIN_DELAY)
}

/// The least time the join-gate accept byte is given, even when the setup
/// window is already spent: the gateway sends it right after its own Hello
/// exchange, so a joiner whose exchange finished at the window's very end
/// still needs one round trip to read it.
const MIN_GATE_ACCEPT_WINDOW: Duration = Duration::from_millis(500);

/// The Hello exchange on a new connection, within what is left of the window
/// (`window_end`), then (on the accepting side) the join gate.
///
/// The client side sends its join-gate proof in the Hello's TLV tail when it
/// holds a passphrase (`transport::join_gate`) and reports whether it did
/// (`bool` in the result); the callers then await the peer's gate-accept byte
/// outside the race's window timer (`connect_native` when a proof was
/// presented, `join_native` always).
///
/// The server side (`accepting`: `accept_native`) verifies the peer's proof
/// with [`verify_join_gate`] — a refusal closes with `JOIN_REFUSED`, which
/// [`await_gate_accept`] surfaces as [`HelloFailure::JoinRefused`] — and
/// sends the accept byte (within `gate_end`, the window plus
/// `MIN_GATE_ACCEPT_WINDOW`) when it has a gate or the peer presented a proof,
/// so a joiner that waits for it always finishes. A plain pair with neither a
/// gate nor a passphrase keeps the pre-gate flow (no byte either way).
#[allow(clippy::too_many_arguments)]
async fn finish<T: TimeSource>(
    connection: QuicConnection,
    peer: NativePeer<'_>,
    caps: u32,
    version: [u8; 8],
    clock: &T,
    window_end: Duration,
    gate_end: Duration,
    join_gate: &crate::transport::join_gate::GateSettings,
    local_public: &TransportPublicKey,
    accepting: bool,
) -> Result<(NativeConnection, bool), NativeSetupError> {
    let own = own_hello(peer.addr, caps, version);
    let credential = join_gate.credential.as_deref();
    let mut tlvs: Vec<(u8, Vec<u8>)> = Vec::new();
    if let Some(credential) = credential {
        if let Some(transcript) = crate::transport::join_gate::quic_transcript(connection.inner()) {
            let proof = credential.proof(&transcript, peer.key.as_bytes());
            tlvs.push((
                crate::transport::join_gate::GATE_TLV_TYPE,
                proof.encode().to_vec(),
            ));
        }
    }
    let tlvs: Vec<(u8, &[u8])> = tlvs
        .iter()
        .map(|(kind, value)| (*kind, value.as_slice()))
        .collect();
    let presented_proof = !tlvs.is_empty();
    let left = window_end.saturating_sub(clock.now());
    let (hello, peer_tlvs) = exchange_with_tlvs(
        &connection,
        &own,
        &tlvs,
        peer.is_gateway,
        clock,
        left,
        false,
    )
    .await?;
    // Both sides wait for / send the gate-accept byte: the grace past the
    // window's end that `gate_end` carries.
    let left = gate_end.saturating_sub(clock.now());
    if accepting {
        if verify_join_gate(join_gate, &connection, &peer_tlvs, local_public).is_err() {
            return Err(NativeSetupError::Hello(HelloFailure::JoinRefused));
        }
        let gate_enabled = join_gate
            .gateway
            .as_deref()
            .is_some_and(|gate| gate.is_enabled());
        let peer_proved = crate::transport::join_gate::proof_from_tlvs(&peer_tlvs).is_some();
        if gate_enabled || peer_proved {
            if !send_gate_accepted(&connection, clock, left).await {
                return Err(HelloFailure::ConnectionLost(
                    "the peer did not take the join-gate reply".into(),
                )
                .into());
            }
        }
    }
    Ok((
        NativeConnection {
            connection,
            peer: hello,
        },
        presented_proof,
    ))
}

/// Wait, within `limit`, for the peer's gate-accept byte on a stream it opens
/// after verifying this node's proof. A peer that refused the proof closed
/// the connection with `JOIN_REFUSED`, which this reports as
/// [`HelloFailure::JoinRefused`].
async fn await_gate_accept<T: TimeSource>(
    connection: &QuicConnection,
    peer_is_gateway: bool,
    clock: &T,
    limit: Duration,
) -> Result<(), HelloFailure> {
    use crate::transport::join_gate::GATE_ACCEPTED;
    let reader = connection.inner().clone();
    let read = async move {
        let mut stream = match reader.accept_uni().await {
            Ok(stream) => stream,
            Err(e) => return Err(HelloFailure::ConnectionLost(e.to_string())),
        };
        let mut byte = [0u8; 1];
        match stream.read_exact(&mut byte).await {
            Ok(()) => {}
            Err(quinn::ReadExactError::FinishedEarly(_)) => {
                return Err(HelloFailure::ConnectionLost(
                    "a short join-gate reply".to_string(),
                ));
            }
            Err(quinn::ReadExactError::ReadError(e)) => {
                return Err(HelloFailure::ConnectionLost(e.to_string()));
            }
        }
        if byte[0] == GATE_ACCEPTED {
            Ok(())
        } else {
            Err(HelloFailure::ConnectionLost(format!(
                "unexpected join-gate reply {:#x}",
                byte[0]
            )))
        }
    };
    match clock.timeout(limit, read).await {
        Some(Ok(())) => Ok(()),
        Some(Err(failure)) => {
            Err(super::exchange::peer_close(connection, peer_is_gateway).unwrap_or(failure))
        }
        None => Err(HelloFailure::TimedOut),
    }
}

#[cfg(test)]
mod matrix_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::GlobalRng;
    use crate::transport::demux::{PUNCH_FIRST_BYTE, PUNCH_LEN};
    use crate::transport::metrics::QuicCloseCode;
    use crate::transport::quic::native::punch::{INITIALS_PER_DIAL, PUNCH_BUDGET_BYTES};
    use crate::transport::quic::tests::{
        Pair, bounded, drive, other_hello_version, pair, pair_with, pair_with_each,
        settings_with_hello,
    };

    const SEED: u64 = 0x0059_40A4_B002;
    const LIMIT: Duration = Duration::from_secs(120);

    /// Hands every attempt `endpoint` accepts to `waiters`, as the attempt
    /// router does for native attempts.
    fn route(endpoint: &QuicEndpoint, waiters: &Arc<NativeWaiters>) -> tokio::task::JoinHandle<()> {
        let (endpoint, waiters) = (endpoint.clone(), waiters.clone());
        tokio::spawn(async move {
            while let Some(attempt) = endpoint.accept().await {
                waiters.route(attempt);
            }
        })
    }

    /// Punches `from` sent to `to`.
    fn punches(pair: &Pair, from: SocketAddr, to: SocketAddr) -> usize {
        pair.sent()
            .iter()
            .filter(|sent| sent.from == from && sent.to == to)
            .filter(|sent| sent.bytes.len() == PUNCH_LEN && sent.bytes[0] == PUNCH_FIRST_BYTE)
            .count()
    }

    /// Both sides come up: each punched the other, each got the other's Hello
    /// with this build's version and its own address as the other sees it,
    /// and the server's waiter is gone.
    #[test]
    fn a_native_connection_comes_up_on_both_sides() {
        bounded(|| async {
            let _seed = GlobalRng::seed_guard(SEED);
            let net = crate::transport::test_net::subnet();
            let pair = pair("native-setup-up", net.addr(1), net.addr(2), None).await;
            let waiters = Arc::new(NativeWaiters::default());
            let (a, b, clock) = (pair.a.clone(), pair.b.clone(), pair.time.clone());
            let (a_addr, b_addr) = (pair.a_addr, pair.b_addr);
            let (a_key, b_key) = (pair.a_keys.public().clone(), pair.b_keys.public().clone());
            let w = waiters.clone();
            let (client, server) = drive(&pair.time, LIMIT, async move {
                let router = route(&b, &w);
                let started = clock.now();
                let deadline = started + Duration::from_secs(60);
                let budgets = (PunchBudget::default(), PunchBudget::default());
                let to_b = NativePeer {
                    addr: b_addr,
                    key: &b_key,
                    is_gateway: false,
                };
                let to_a = NativePeer {
                    addr: a_addr,
                    key: &a_key,
                    is_gateway: false,
                };
                let both = tokio::join!(
                    connect_native(&a, &budgets.0, to_b, 0, &clock, deadline),
                    accept_native(&b, &w, &budgets.1, to_a, 0, &clock, deadline),
                );
                router.abort();
                // A setup that finished before OVERLAP_BEFORE_END's point
                // started no second attempt, so the client was charged once.
                let charged_once_left = left_after(1, 2, clock.now() - started);
                let mut more = 0;
                while budgets
                    .0
                    .charge(b_addr, CLIENT_BYTES_PER_DIAL, clock.now())
                    .is_ok()
                {
                    more += 1;
                }
                assert_eq!(more, charged_once_left, "charged for one attempt");
                both
            })
            .await;
            let (client, server) = (client.expect("client"), server.expect("server"));
            let own = native_version::check(&native_version::OWN).expect("own version");
            assert_eq!(client.peer.version, own);
            assert_eq!(server.peer.version, own);
            assert_eq!(
                client.peer.hello.observed, a_addr,
                "b sees a at a's address"
            );
            assert_eq!(
                server.peer.hello.observed, b_addr,
                "a sees b at b's address"
            );
            assert_eq!(waiters.len(), 0);
            assert!(client.connection.closer().is_open());
            assert!(server.connection.closer().is_open());
            assert!(punches(&pair, a_addr, b_addr) >= 1);
            assert!(punches(&pair, b_addr, a_addr) >= 1);
        });
    }

    /// A peer-to-peer native setup sends each endpoint's `hello_version`,
    /// not `native_version::OWN`: the server decodes the client's
    /// (`connect_native`) and the client decodes the server's
    /// (`accept_native`).
    #[test]
    fn a_native_connection_carries_each_endpoints_hello_version() {
        bounded(|| async {
            let _seed = GlobalRng::seed_guard(SEED);
            let (bytes, version) = other_hello_version();
            let net = crate::transport::test_net::subnet();
            let pair = pair_with(
                "native-setup-version",
                net.addr(1),
                net.addr(2),
                None,
                settings_with_hello(bytes),
            )
            .await;
            let waiters = Arc::new(NativeWaiters::default());
            let (a, b, clock) = (pair.a.clone(), pair.b.clone(), pair.time.clone());
            let (a_addr, b_addr) = (pair.a_addr, pair.b_addr);
            let (a_key, b_key) = (pair.a_keys.public().clone(), pair.b_keys.public().clone());
            let w = waiters.clone();
            let (client, server) = drive(&pair.time, LIMIT, async move {
                let router = route(&b, &w);
                let deadline = clock.now() + Duration::from_secs(60);
                let budgets = (PunchBudget::default(), PunchBudget::default());
                let both = tokio::join!(
                    connect_native(
                        &a,
                        &budgets.0,
                        test_peer(b_addr, &b_key),
                        0,
                        &clock,
                        deadline
                    ),
                    accept_native(
                        &b,
                        &w,
                        &budgets.1,
                        test_peer(a_addr, &a_key),
                        0,
                        &clock,
                        deadline
                    ),
                );
                router.abort();
                both
            })
            .await;
            let (client, server) = (client.expect("client"), server.expect("server"));
            assert_eq!(
                client.peer.hello.protoc_version, bytes,
                "accept_native's Hello carries the server's hello_version"
            );
            assert_eq!(client.peer.version, version);
            assert_eq!(
                server.peer.hello.protoc_version, bytes,
                "connect_native's Hello carries the client's hello_version"
            );
            assert_eq!(server.peer.version, version);
        });
    }

    fn test_key() -> crate::transport::TransportPublicKey {
        crate::transport::TransportKeypair::new().public().clone()
    }

    fn test_peer(addr: SocketAddr, key: &crate::transport::TransportPublicKey) -> NativePeer<'_> {
        NativePeer {
            addr,
            key,
            is_gateway: false,
        }
    }

    /// A budget with one client charge taken, as `connect_native` has taken
    /// before its first attempt, and how many more fit.
    fn charged_once(addr: SocketAddr, now: Duration) -> PunchBudget {
        let budget = PunchBudget::default();
        assert_eq!(budget.charge(addr, CLIENT_BYTES_PER_DIAL, now), Ok(()));
        budget
    }

    fn charges_left(budget: &PunchBudget, addr: SocketAddr, now: Duration) -> usize {
        let mut more = 0;
        while budget.charge(addr, CLIENT_BYTES_PER_DIAL, now).is_ok() {
            more += 1;
        }
        more
    }

    /// The client charges a fresh destination budget still has room for
    /// `after` its first of `taken` charges. The budget's refill makes the
    /// count depend on the time and on CLIENT_BYTES_PER_DIAL, so the tests
    /// compare against this rather than a literal. Panics if `unlike`
    /// charges, the count the test means to rule out, would leave the same
    /// room, since the check could then not tell the two apart.
    fn left_after(taken: usize, unlike: usize, after: Duration) -> usize {
        let count = |taken: usize| {
            let addr = SocketAddr::from(([198, 51, 100, 1], 1));
            let start = Duration::from_secs(100);
            let budget = PunchBudget::default();
            for _ in 0..taken {
                assert_eq!(budget.charge(addr, CLIENT_BYTES_PER_DIAL, start), Ok(()));
            }
            charges_left(&budget, addr, start + after)
        };
        let left = count(taken);
        assert_ne!(
            left,
            count(unlike),
            "{taken} and {unlike} charges look alike"
        );
        left
    }

    /// A first attempt that fails with an error before the overlap timer is
    /// the setup's error: no second attempt starts and none is charged.
    #[test]
    fn a_first_attempt_that_errors_early_ends_the_setup_uncharged() {
        bounded(|| async {
            let net = crate::transport::test_net::subnet();
            let pair = pair("native-race-error", net.addr(1), net.addr(2), None).await;
            let clock = pair.time.clone();
            let addr = pair.b_addr;
            let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let c = calls.clone();
            let start = clock.now();
            let budget = charged_once(addr, start);
            let end = start + NATIVE_WINDOW;
            let (clock2, c2) = (clock.clone(), clock.clone());
            let result = drive(&pair.time, LIMIT, async move {
                let attempt = || {
                    c.fetch_add(1, Ordering::SeqCst);
                    let clock = clock2.clone();
                    async move {
                        // Fails well before the overlap point (3 s).
                        clock.sleep(Duration::from_millis(200)).await;
                        Err::<(), _>(NativeSetupError::AlreadyWaiting)
                    }
                };
                let result =
                    race_attempts(attempt, &budget, test_peer(addr, &test_key()), &c2, end).await;
                let charged_once_left = left_after(1, 2, c2.now() - start);
                (
                    result,
                    charges_left(&budget, addr, c2.now()),
                    charged_once_left,
                )
            })
            .await;
            assert!(matches!(result.0, Err(NativeSetupError::AlreadyWaiting)));
            assert_eq!(calls.load(Ordering::SeqCst), 1, "no second attempt");
            assert_eq!(result.1, result.2, "no second charge");
        });
    }

    /// Runs `race_attempts` against a script: attempt `i` (0 first, 1
    /// second) finishes after `plan[i].0` ms from its own start, with its
    /// index if `plan[i].1` and an error otherwise (AlreadyWaiting for the
    /// first, TooLate for the second). `spent` further bytes are charged
    /// first. Returns the result, attempts started, time taken and charges
    /// still available.
    async fn run_race(
        name: &'static str,
        plan: [(u64, bool); 2],
        spent: u64,
    ) -> (Result<usize, NativeSetupError>, usize, Duration, usize) {
        let net = crate::transport::test_net::subnet();
        let pair = pair(name, net.addr(1), net.addr(2), None).await;
        let clock = pair.time.clone();
        let addr = pair.b_addr;
        let start = clock.now();
        let budget = charged_once(addr, start);
        if spent > 0 {
            assert_eq!(budget.charge(addr, spent, start), Ok(()));
        }
        let end = start + NATIVE_WINDOW;
        let calls = Arc::new(AtomicUsize::new(0));
        let (c, clk) = (calls.clone(), clock.clone());
        let (result, took, left) = drive(&pair.time, LIMIT, async move {
            let attempt = || {
                let index = c.fetch_add(1, Ordering::SeqCst);
                let (ms, ok) = plan[index];
                let clock = clk.clone();
                async move {
                    clock.sleep(Duration::from_millis(ms)).await;
                    match (ok, index) {
                        (true, i) => Ok(i),
                        (false, 0) => Err(NativeSetupError::AlreadyWaiting),
                        (false, _) => Err(NativeSetupError::TooLate),
                    }
                }
            };
            let result =
                race_attempts(attempt, &budget, test_peer(addr, &test_key()), &clk, end).await;
            let took = clk.now() - start;
            (result, took, charges_left(&budget, addr, clk.now()))
        })
        .await;
        (result, calls.load(Ordering::SeqCst), took, left)
    }

    /// The overlap point is 3 s into the 8 s window (5 s before its end).
    /// A second attempt the punch budget refuses is not started and not
    /// charged; the first continues alone and can still succeed.
    #[test]
    fn a_refused_second_attempt_leaves_the_first_running() {
        bounded(|| async {
            // The whole budget spent: the refill by 3 s (about 3.4 KB) does
            // not cover a second charge.
            let rest = PUNCH_BUDGET_BYTES - CLIENT_BYTES_PER_DIAL;
            let (result, calls, _, _) =
                run_race("native-race-refused", [(5_000, true), (0, true)], rest).await;
            assert_eq!(result.expect("the first succeeds"), 0);
            assert_eq!(calls, 1, "no second attempt");
        });
    }

    /// The first fails after the second started: its error waits for the
    /// second's outcome. If the second succeeds it wins.
    #[test]
    fn a_first_failure_after_the_second_started_waits_for_the_second() {
        bounded(|| async {
            let (result, calls, took, _) = run_race(
                "native-race-first-fails-second-wins",
                [(4_000, false), (3_000, true)],
                0,
            )
            .await;
            assert_eq!(result.expect("the second succeeds"), 1);
            assert_eq!(calls, 2);
            assert_eq!(took, Duration::from_secs(6), "waited for the second");
        });
    }

    /// The first fails after the second started and the second fails too:
    /// the first's error is the setup's, at the second's end.
    #[test]
    fn both_attempts_failing_returns_the_first_error() {
        bounded(|| async {
            let (result, calls, took, _) =
                run_race("native-race-both-fail", [(4_000, false), (2_000, false)], 0).await;
            assert!(
                matches!(result, Err(NativeSetupError::AlreadyWaiting)),
                "{result:?}"
            );
            assert_eq!(calls, 2);
            assert_eq!(took, Duration::from_secs(5));
        });
    }

    /// The second fails while the first runs: the first continues and wins.
    #[test]
    fn a_failed_second_attempt_leaves_the_first_running() {
        bounded(|| async {
            let (result, calls, took, _) = run_race(
                "native-race-second-fails",
                [(6_000, true), (1_000, false)],
                0,
            )
            .await;
            assert_eq!(result.expect("the first succeeds"), 0);
            assert_eq!(calls, 2);
            assert_eq!(took, Duration::from_secs(6));
        });
    }

    /// Both attempts still pending when the window ends: TimedOut, at the
    /// window's end, both charged.
    #[test]
    fn both_attempts_pending_at_the_window_end_time_out() {
        bounded(|| async {
            let (result, calls, took, left) =
                run_race("native-race-timeout", [(60_000, true), (60_000, true)], 0).await;
            assert!(
                matches!(result, Err(NativeSetupError::TimedOut)),
                "{result:?}"
            );
            assert_eq!(calls, 2);
            assert_eq!(took, NATIVE_WINDOW);
            // Two charges' room left, as in the silent-peer test; `calls` is
            // what shows the second was started.
            assert_eq!(left, left_after(2, 1, took));
        });
    }

    /// A first attempt that succeeds exactly at the overlap point wins
    /// before the second starts: no second attempt, no second charge.
    #[test]
    fn a_first_success_at_the_overlap_point_starts_no_second() {
        bounded(|| async {
            let (result, calls, took, left) =
                run_race("native-race-at-overlap", [(3_000, true), (0, true)], 0).await;
            assert_eq!(result.expect("the first succeeds"), 0);
            assert_eq!(calls, 1);
            assert_eq!(took, Duration::from_secs(3));
            assert_eq!(left, left_after(1, 2, took), "charged once");
        });
    }

    /// Counts the probes alive: one per attempt started and not dropped.
    struct Probe(Arc<std::sync::atomic::AtomicUsize>);
    impl Probe {
        fn new(live: &Arc<std::sync::atomic::AtomicUsize>) -> Self {
            live.fetch_add(1, Ordering::SeqCst);
            Probe(live.clone())
        }
    }
    impl Drop for Probe {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Both attempts complete at the same instant: one connection comes
    /// back and the other is dropped (not left alive), and both were charged.
    #[test]
    fn when_both_attempts_complete_one_is_returned_and_the_other_dropped() {
        bounded(|| async {
            let net = crate::transport::test_net::subnet();
            let pair = pair("native-race-both", net.addr(1), net.addr(2), None).await;
            let clock = pair.time.clone();
            let addr = pair.b_addr;
            let live = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let budget = charged_once(addr, clock.now());
            let start = clock.now();
            let end = start + NATIVE_WINDOW;
            // The second starts at end - 5 s = start + 3 s; both finish at
            // start + 4 s.
            let finish_at = start + Duration::from_secs(4);
            let (l, c, clk) = (live.clone(), calls.clone(), clock.clone());
            let (returned, alive_after_return, left) = drive(&pair.time, LIMIT, async move {
                let attempt = || {
                    c.fetch_add(1, Ordering::SeqCst);
                    let (clock, live) = (clk.clone(), l.clone());
                    // Alive from the attempt's start, as its connection is.
                    let probe = Probe::new(&live);
                    async move {
                        let wait = finish_at.saturating_sub(clock.now());
                        clock.sleep(wait).await;
                        Ok::<_, NativeSetupError>(probe)
                    }
                };
                let won =
                    race_attempts(attempt, &budget, test_peer(addr, &test_key()), &clk, end).await;
                let left = charges_left(&budget, addr, clk.now());
                (won.is_ok(), l.load(Ordering::SeqCst), left)
            })
            .await;
            assert!(returned);
            assert_eq!(calls.load(Ordering::SeqCst), 2, "both attempts ran");
            assert_eq!(alive_after_return, 1, "exactly one result survives");
            assert_eq!(live.load(Ordering::SeqCst), 0, "the winner dropped too");
            assert_eq!(
                left,
                left_after(2, 1, finish_at - start),
                "both attempts charged"
            );
        });
    }

    /// Two real attempts from the same client reach one server waiter and
    /// both handshakes run; the first to complete is the connection. When
    /// `accept_native` returns, the in-flight count is back at 0 and the
    /// waiter is gone.
    #[test]
    fn two_attempts_at_the_server_leave_no_count() {
        bounded(|| async {
            let _seed = GlobalRng::seed_guard(SEED);
            let net = crate::transport::test_net::subnet();
            let pair = pair("native-two-attempts", net.addr(1), net.addr(2), None).await;
            let waiters = Arc::new(NativeWaiters::default());
            let (a, b, clock) = (pair.a.clone(), pair.b.clone(), pair.time.clone());
            let (a_addr, b_addr) = (pair.a_addr, pair.b_addr);
            let (a_key, b_key) = (pair.a_keys.public().clone(), pair.b_keys.public().clone());
            let w = waiters.clone();
            let (accepted, busy, queued) = drive(&pair.time, LIMIT, async move {
                let router = route(&b, &w);
                let deadline = clock.now() + Duration::from_secs(60);
                let server = tokio::spawn({
                    let (b, w, clock) = (b.clone(), w.clone(), clock.clone());
                    let a_key = a_key.clone();
                    async move {
                        let to_a = NativePeer {
                            addr: a_addr,
                            key: &a_key,
                            is_gateway: false,
                        };
                        accept_native(&b, &w, &PunchBudget::default(), to_a, 0, &clock, deadline)
                            .await
                            .map(|c| c.connection.closer().is_open())
                    }
                });
                // Wait for the waiter, then dial twice at once.
                while w.len() == 0 {
                    clock.sleep(Duration::from_millis(10)).await;
                }
                let busy = w.by_addr.get(&a_addr).map(|slot| slot.busy.clone());
                let dials: Vec<_> = (0..2)
                    .map(|_| {
                        let (a, b_key, clock) = (a.clone(), b_key.clone(), clock.clone());
                        tokio::spawn(async move {
                            let to_b = NativePeer {
                                addr: b_addr,
                                key: &b_key,
                                is_gateway: false,
                            };
                            let connection = a.dial_native(b_addr, &b_key).await?;
                            let end = clock.now() + NATIVE_WINDOW;
                            finish(
                                connection,
                                to_b,
                                0,
                                native_version::OWN,
                                &clock,
                                end,
                                end + MIN_GATE_ACCEPT_WINDOW,
                                a.join_gate(),
                                a.local_public(),
                                false,
                            )
                            .await
                            .map(|(connection, _)| connection)
                        })
                    })
                    .collect();
                let accepted = server.await.expect("server task");
                for dial in dials {
                    dial.abort();
                }
                router.abort();
                let busy = busy.expect("the waiter's count").load(Ordering::Acquire);
                (accepted, busy, w.len())
            })
            .await;
            assert!(accepted.expect("one connection"));
            assert_eq!(busy, 0, "no attempt left counted in flight");
            assert_eq!(queued, 0, "the waiter is gone");
        });
    }

    /// An IPv4-mapped peer address is encoded as IPv4 in this node's Hello;
    /// an IPv6 one stays IPv6.
    #[test]
    fn the_hello_encodes_a_mapped_peer_address_as_ipv4() {
        let mapped: SocketAddr = "[::ffff:198.51.100.1]:31337".parse().unwrap();
        let bytes = own_hello(mapped, 0, native_version::OWN).encode();
        assert_eq!(bytes[18], 4, "family");
        assert_eq!(&bytes[19..23], &[198, 51, 100, 1]);
        let decoded = Hello::decode(&bytes).unwrap();
        assert_eq!(
            decoded.observed,
            "198.51.100.1:31337".parse::<SocketAddr>().unwrap()
        );
        let v6: SocketAddr = "[2001:db8::1]:31337".parse().unwrap();
        assert_eq!(own_hello(v6, 0, native_version::OWN).encode()[18], 6);
    }

    /// With less than MIN_WINDOW_LEFT before the deadline, neither side
    /// starts, and nothing is sent.
    #[test]
    fn a_setup_with_too_little_window_left_is_not_started() {
        bounded(|| async {
            let net = crate::transport::test_net::subnet();
            let pair = pair("native-setup-late", net.addr(1), net.addr(2), None).await;
            let waiters = Arc::new(NativeWaiters::default());
            let budget = PunchBudget::default();
            let deadline = pair.time.now() + Duration::from_millis(3999);
            let to_b = NativePeer {
                addr: pair.b_addr,
                key: pair.b_keys.public(),
                is_gateway: false,
            };
            let to_a = NativePeer {
                addr: pair.a_addr,
                key: pair.a_keys.public(),
                is_gateway: false,
            };
            let client = connect_native(&pair.a, &budget, to_b, 0, &pair.time, deadline).await;
            let server =
                accept_native(&pair.b, &waiters, &budget, to_a, 0, &pair.time, deadline).await;
            assert!(matches!(client, Err(NativeSetupError::TooLate)));
            assert!(matches!(server, Err(NativeSetupError::TooLate)));
            assert!(pair.sent().is_empty());
            assert_eq!(waiters.len(), 0);
        });
    }

    /// A spent punch budget stops both sides before anything is sent, and
    /// leaves no waiter and no allowed address behind.
    #[test]
    fn a_spent_budget_stops_the_setup_before_anything_is_sent() {
        bounded(|| async {
            let net = crate::transport::test_net::subnet();
            let pair = pair("native-setup-budget", net.addr(1), net.addr(2), None).await;
            let waiters = Arc::new(NativeWaiters::default());
            let budget = PunchBudget::default();
            let now = pair.time.now();
            assert_eq!(budget.charge(pair.b_addr, PUNCH_BUDGET_BYTES, now), Ok(()));
            assert_eq!(budget.charge(pair.a_addr, PUNCH_BUDGET_BYTES, now), Ok(()));
            let deadline = now + NATIVE_WINDOW;
            let to_b = NativePeer {
                addr: pair.b_addr,
                key: pair.b_keys.public(),
                is_gateway: false,
            };
            let to_a = NativePeer {
                addr: pair.a_addr,
                key: pair.a_keys.public(),
                is_gateway: false,
            };
            let client = connect_native(&pair.a, &budget, to_b, 0, &pair.time, deadline).await;
            let server =
                accept_native(&pair.b, &waiters, &budget, to_a, 0, &pair.time, deadline).await;
            assert!(
                matches!(
                    client,
                    Err(NativeSetupError::OverBudget(PunchRefusal::Destination))
                ),
                "{client:?}"
            );
            assert!(
                matches!(
                    server,
                    Err(NativeSetupError::OverBudget(PunchRefusal::Destination))
                ),
                "{server:?}"
            );
            assert!(pair.sent().is_empty());
            assert_eq!(waiters.len(), 0);
            // b did not allow a: a key of another kind is not refused.
            drop(
                pair.b
                    .allow_peer(pair.a_addr, pair.a_keys.public())
                    .expect("not held"),
            );
        });
    }

    /// A side whose peer never answers gives up at the end of its window,
    /// having punched exactly 32 times and sent no more than it was charged,
    /// and the server leaves
    /// no waiter and no allowed address behind.
    #[test]
    fn a_silent_peer_times_out_at_the_window_end() {
        bounded(|| async {
            for client_side in [true, false] {
                let _seed = GlobalRng::seed_guard(SEED);
                let net = crate::transport::test_net::subnet();
                let pair = pair("native-setup-silent", net.addr(1), net.addr(2), None).await;
                let waiters = Arc::new(NativeWaiters::default());
                let (a, b, clock) = (pair.a.clone(), pair.b.clone(), pair.time.clone());
                let (a_addr, b_addr) = (pair.a_addr, pair.b_addr);
                let (a_key, b_key) = (pair.a_keys.public().clone(), pair.b_keys.public().clone());
                let w = waiters.clone();
                let started = clock.now();
                let (result, ended) = drive(&pair.time, LIMIT, async move {
                    let router = route(&b, &w);
                    let budget = PunchBudget::default();
                    let deadline = clock.now() + Duration::from_secs(60);
                    let result = if client_side {
                        let to_b = NativePeer {
                            addr: b_addr,
                            key: &b_key,
                            is_gateway: false,
                        };
                        connect_native(&a, &budget, to_b, 0, &clock, deadline).await
                    } else {
                        let to_a = NativePeer {
                            addr: a_addr,
                            key: &a_key,
                            is_gateway: false,
                        };
                        accept_native(&b, &w, &budget, to_a, 0, &clock, deadline).await
                    };
                    let ended = clock.now();
                    // The client's overlapping second attempt was charged too.
                    if client_side {
                        let mut more = 0;
                        while budget
                            .charge(b_addr, CLIENT_BYTES_PER_DIAL, clock.now())
                            .is_ok()
                        {
                            more += 1;
                        }
                        assert_eq!(
                            more,
                            left_after(2, 1, ended - started),
                            "charged for two attempts"
                        );
                    }
                    // Let the dropped dial's close go out before counting.
                    clock.sleep(Duration::from_secs(2)).await;
                    router.abort();
                    (result, ended)
                })
                .await;
                assert!(
                    matches!(result, Err(NativeSetupError::TimedOut)),
                    "client {client_side}: {result:?}"
                );
                // The server waits the client's window plus its allowance.
                let window = if client_side {
                    NATIVE_WINDOW
                } else {
                    NATIVE_WINDOW + SERVER_WINDOW_ALLOWANCE
                };
                assert_eq!(ended - started, window, "client {client_side}");
                let (from, to) = if client_side {
                    (a_addr, b_addr)
                } else {
                    (b_addr, a_addr)
                };
                assert_eq!(punches(&pair, from, to), 32, "client {client_side}");
                if client_side {
                    // Each dial sent what INITIALS_PER_DIAL's derivation
                    // counts for an unanswered dial: a two-Initial
                    // ClientHello, two probes at each of four timeouts, and
                    // the close.
                    let dials: Vec<usize> = padded_per_dial(&pair, from, to)
                        .iter()
                        .map(Vec::len)
                        .collect();
                    assert_eq!(dials, [11, 11], "padded datagrams per dial");
                    assert!(dials.iter().all(|n| *n as u64 <= INITIALS_PER_DIAL));
                }
                // Everything this side sent toward the peer, punches, Initials
                // and the close included, is within what it was charged.
                let bytes: u64 = pair
                    .sent()
                    .iter()
                    .filter(|sent| sent.from == from && sent.to == to)
                    .map(|sent| sent.bytes.len() as u64)
                    .sum();
                // A silent server makes the client start its overlapping
                // second attempt, charged again.
                let charged = if client_side {
                    2 * CLIENT_BYTES_PER_DIAL
                } else {
                    PUNCH_BYTES_PER_DIAL
                };
                assert!(
                    bytes <= charged,
                    "client {client_side}: sent {bytes} B, charged {charged} B"
                );
                if client_side {
                    // The Initials are really there, so the bound is not met
                    // by a dial that sent nothing.
                    assert!(bytes > PUNCH_BYTES_PER_DIAL + 8 * 1200, "{bytes} B");
                }
                assert_eq!(waiters.len(), 0);
                drop(
                    pair.b
                        .allow_peer(pair.a_addr, pair.a_keys.public())
                        .expect("not held"),
                );
            }
        });
    }

    /// The padded (at least 1200-byte) long-header datagrams `from` sent to
    /// `to`, per dial: grouped by the client's source connection ID, which
    /// stays the same across a Retry, in the order the dials started. Each
    /// entry holds the send times in milliseconds.
    fn padded_per_dial(pair: &Pair, from: SocketAddr, to: SocketAddr) -> Vec<Vec<u64>> {
        let mut dials: Vec<(Vec<u8>, Vec<u64>)> = Vec::new();
        for sent in pair.sent() {
            let bytes = &sent.bytes;
            if sent.from != from || sent.to != to || bytes.len() < 1200 || bytes[0] & 0x80 == 0 {
                continue;
            }
            let dcid_len = bytes[5] as usize;
            let scid_len = bytes[6 + dcid_len] as usize;
            let scid = bytes[7 + dcid_len..7 + dcid_len + scid_len].to_vec();
            let at_ms = sent.at_ns / 1_000_000;
            match dials.iter_mut().find(|(id, _)| *id == scid) {
                Some((_, times)) => times.push(at_ms),
                None => dials.push((scid, vec![at_ms])),
            }
        }
        dials.into_iter().map(|(_, times)| times).collect()
    }

    /// A client answered with one Retry and then nothing sends no more than
    /// it was charged: its punches, the Initials after the Retry (quinn does
    /// not reset its probe count for one) and the close.
    #[test]
    fn a_client_retried_then_ignored_sends_no_more_than_its_charge() {
        bounded(|| async {
            let _seed = GlobalRng::seed_guard(SEED);
            let net = crate::transport::test_net::subnet();
            let pair = pair("native-setup-retried", net.addr(1), net.addr(2), None).await;
            let (a, b, clock) = (pair.a.clone(), pair.b.clone(), pair.time.clone());
            let (a_addr, b_addr) = (pair.a_addr, pair.b_addr);
            let b_key = pair.b_keys.public().clone();
            let _permit = b.allow_native_peer(a_addr, pair.a_keys.public()).unwrap();
            let (result, retries) = drive(&pair.time, LIMIT, async move {
                let retries = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let counted = retries.clone();
                let router = tokio::spawn(async move {
                    while let Some(attempt) = b.accept().await {
                        if !attempt.address_validated() && counted.load(Ordering::SeqCst) == 0 {
                            counted.fetch_add(1, Ordering::SeqCst);
                            attempt.retry();
                        } else {
                            attempt.ignore();
                        }
                    }
                });
                let budget = PunchBudget::default();
                let to_b = NativePeer {
                    addr: b_addr,
                    key: &b_key,
                    is_gateway: false,
                };
                let deadline = clock.now() + Duration::from_secs(60);
                let result = connect_native(&a, &budget, to_b, 0, &clock, deadline).await;
                clock.sleep(Duration::from_secs(2)).await;
                router.abort();
                (result, retries.load(Ordering::SeqCst))
            })
            .await;
            assert!(
                matches!(result, Err(NativeSetupError::TimedOut)),
                "{result:?}"
            );
            assert_eq!(retries, 1, "the client was answered with a Retry");
            let sent: Vec<usize> = pair
                .sent()
                .iter()
                .filter(|sent| sent.from == a_addr && sent.to == b_addr)
                .map(|sent| sent.bytes.len())
                .collect();
            let padded = sent.iter().filter(|len| **len >= 1200).count();
            let bytes: u64 = sent.iter().map(|len| *len as u64).sum();
            // Two attempts: the first, retried, and the overlapping second
            // from 3 s on (OVERLAP_BEFORE_END before the 8 s window's end),
            // each charged CLIENT_BYTES_PER_DIAL.
            assert!(
                bytes <= 2 * CLIENT_BYTES_PER_DIAL,
                "{bytes} B > 2 x {CLIENT_BYTES_PER_DIAL} B"
            );
            // Per dial, against INITIALS_PER_DIAL's derivation: the
            // retried first sends its two-Initial ClientHello twice (before
            // and after the Retry), two probes at each of four timeouts and
            // the close; the second, from 3 s, its ClientHello, the four
            // timeouts' probes and the close.
            let dials: Vec<usize> = padded_per_dial(&pair, a_addr, b_addr)
                .iter()
                .map(Vec::len)
                .collect();
            assert_eq!(dials, [13, 11], "padded datagrams per dial");
            assert!(dials.iter().all(|n| *n as u64 <= INITIALS_PER_DIAL));
            assert_eq!(padded, 24, "every padded datagram belongs to a dial");
        });
    }

    /// The overlapping second attempt starts 5 s before the window's end (3 s
    /// into a full 8 s window), and at least 0.5 s after the first (a 4 s
    /// window, the shortest started), as literals.
    #[test]
    fn the_second_attempt_starts_five_seconds_before_the_end() {
        let s = Duration::from_secs;
        assert_eq!(overlap_at(s(10), s(18)), s(13));
        assert_eq!(overlap_at(s(10), s(14)), s(10) + Duration::from_millis(500));
        assert_eq!(overlap_at(s(10), s(15)), s(10) + Duration::from_millis(500));
        assert_eq!(overlap_at(s(10), s(16)), s(11));
    }

    /// The window is 8 s for the client and 12 s for the server, cut to the
    /// deadline, and at least 4 s, as literals.
    #[test]
    fn the_window_is_eight_seconds_and_at_least_four() {
        let clock = crate::simulation::VirtualTime::new();
        let now = clock.now();
        let far = now + Duration::from_secs(60);
        assert_eq!(
            window_end(&clock, far, NATIVE_WINDOW).unwrap() - now,
            Duration::from_secs(8)
        );
        assert_eq!(
            window_end(&clock, far, NATIVE_WINDOW + SERVER_WINDOW_ALLOWANCE).unwrap() - now,
            Duration::from_secs(12),
            "the server waits 4 s longer"
        );
        let four = now + Duration::from_secs(4);
        assert_eq!(window_end(&clock, four, NATIVE_WINDOW).unwrap(), four);
        assert!(matches!(
            window_end(&clock, four - Duration::from_millis(1), NATIVE_WINDOW),
            Err(NativeSetupError::TooLate)
        ));
    }

    /// A server setup whose allow fails takes nothing from the budget.
    #[test]
    fn a_failed_allow_takes_nothing_from_the_budget() {
        bounded(|| async {
            let net = crate::transport::test_net::subnet();
            let pair = pair("native-setup-allow", net.addr(1), net.addr(2), None).await;
            let waiters = Arc::new(NativeWaiters::default());
            let budget = PunchBudget::default();
            // The address is held for an upgrade, so a native allow conflicts.
            let _upgrade = pair
                .b
                .allow_peer(pair.a_addr, pair.a_keys.public())
                .unwrap();
            let to_a = NativePeer {
                addr: pair.a_addr,
                key: pair.a_keys.public(),
                is_gateway: false,
            };
            let deadline = pair.time.now() + NATIVE_WINDOW;
            let result =
                accept_native(&pair.b, &waiters, &budget, to_a, 0, &pair.time, deadline).await;
            assert!(
                matches!(
                    result,
                    Err(NativeSetupError::Allow(QuicAllowError::KeyConflict))
                ),
                "{result:?}"
            );
            assert_eq!(waiters.len(), 0);
            assert!(pair.sent().is_empty());
            let now = pair.time.now();
            assert_eq!(budget.charge(pair.a_addr, PUNCH_BUDGET_BYTES, now), Ok(()));
        });
    }

    /// A second setup for an address already waiting is refused at once.
    #[test]
    fn one_server_setup_per_address() {
        bounded(|| async {
            let net = crate::transport::test_net::subnet();
            let pair = pair("native-setup-twice", net.addr(1), net.addr(2), None).await;
            let waiters = Arc::new(NativeWaiters::default());
            let _first = waiters.register(pair.a_addr).expect("first");
            let budget = PunchBudget::default();
            let to_a = NativePeer {
                addr: pair.a_addr,
                key: pair.a_keys.public(),
                is_gateway: false,
            };
            let deadline = pair.time.now() + NATIVE_WINDOW;
            let second =
                accept_native(&pair.b, &waiters, &budget, to_a, 0, &pair.time, deadline).await;
            assert!(
                matches!(second, Err(NativeSetupError::AlreadyWaiting)),
                "{second:?}"
            );
            assert!(pair.sent().is_empty());
        });
    }

    /// One peer-to-peer native setup (`connect_native` at a, `accept_native`
    /// at b) with `settings` on both endpoints: what each side made of it.
    fn native_peer_setup_with_gate(
        network: &'static str,
        settings: crate::transport::quic::QuicSettings,
    ) -> (
        Result<NativeConnection, NativeSetupError>,
        Result<NativeConnection, NativeSetupError>,
        Option<quinn::ConnectionError>,
    ) {
        let (client, server, client_close, _) =
            native_peer_setup_with_gate_each(network, settings.clone(), settings);
        (client, server, client_close)
    }

    /// [`native_peer_setup_with_gate`] with separate `QuicSettings` for the
    /// client (`a`) and the server (`b`), also returning the virtual time the
    /// setup took.
    fn native_peer_setup_with_gate_each(
        network: &'static str,
        a_settings: crate::transport::quic::QuicSettings,
        b_settings: crate::transport::quic::QuicSettings,
    ) -> (
        Result<NativeConnection, NativeSetupError>,
        Result<NativeConnection, NativeSetupError>,
        Option<quinn::ConnectionError>,
        Duration,
    ) {
        let out = Arc::new(std::sync::Mutex::new(None));
        let slot = out.clone();
        bounded(move || async move {
            let _seed = GlobalRng::seed_guard(SEED);
            let net = crate::transport::test_net::subnet();
            let pair = pair_with_each(
                network,
                net.addr(1),
                net.addr(2),
                None,
                a_settings,
                b_settings,
            )
            .await;
            let waiters = Arc::new(NativeWaiters::default());
            let (a, b, clock) = (pair.a.clone(), pair.b.clone(), pair.time.clone());
            let (a_addr, b_addr) = (pair.a_addr, pair.b_addr);
            let (a_key, b_key) = (pair.a_keys.public().clone(), pair.b_keys.public().clone());
            let w = waiters.clone();
            let ((client, server), elapsed) = drive(&pair.time, LIMIT, async move {
                let router = route(&b, &w);
                let started = clock.now();
                let deadline = started + Duration::from_secs(60);
                let budgets = (PunchBudget::default(), PunchBudget::default());
                let both = tokio::join!(
                    connect_native(
                        &a,
                        &budgets.0,
                        test_peer(b_addr, &b_key),
                        0,
                        &clock,
                        deadline
                    ),
                    accept_native(
                        &b,
                        &w,
                        &budgets.1,
                        test_peer(a_addr, &a_key),
                        0,
                        &clock,
                        deadline
                    ),
                );
                let elapsed = clock.now() - started;
                router.abort();
                (both, elapsed)
            })
            .await;
            let (client, server) = (client, server);
            // A client that finished its Hello exchange before a refusal
            // reached it: observe the close the server sent, if one comes
            // within a second of virtual time (inside `drive`, so the
            // simulation clock keeps advancing).
            let client_close = match &client {
                Ok(conn) => {
                    let inner = conn.connection.inner().clone();
                    let clock = pair.time.clone();
                    drive(&pair.time, Duration::from_secs(5), async move {
                        clock
                            .timeout(Duration::from_secs(1), async move { inner.closed().await })
                            .await
                    })
                    .await
                }
                Err(_) => None,
            };
            *slot.lock().unwrap() = Some((client, server, client_close, elapsed));
        });
        out.lock().unwrap().take().expect("the setup ran")
    }

    const NATIVE_GATE_KEY: [u8; 32] = [0x5A; 32];

    /// The close code a connection ended with, when it was a `QuicCloseCode`.
    fn close_code_of(error: &Option<quinn::ConnectionError>) -> Option<QuicCloseCode> {
        let Some(quinn::ConnectionError::ApplicationClosed(close)) = error else {
            return None;
        };
        QuicCloseCode::from_code(close.error_code.into_inner())
    }

    /// Node-to-node (not a gateway) native setup: a server with a gate
    /// refuses a client that presents no proof. The server never accepts and
    /// closes the connection with `JOIN_REFUSED`, which the client sees.
    #[test]
    fn a_native_peer_setup_refuses_a_peer_without_a_proof() {
        use crate::transport::quic::tests::{join_gate_enabled, settings_with_join_gate};
        let settings =
            settings_with_join_gate(Some(join_gate_enabled(&[(1, NATIVE_GATE_KEY)])), None);
        let (client, server, client_close) =
            native_peer_setup_with_gate("native-peer-gate-missing", settings);
        assert!(
            matches!(
                server,
                Err(NativeSetupError::Hello(HelloFailure::JoinRefused))
            ),
            "the accepting side refuses without a proof: {server:?}"
        );
        // The client holds no passphrase, so it did not wait for a gate
        // reply: either its exchange already read the refusal, or its
        // connection is closed by the server with `JOIN_REFUSED`.
        match client {
            Err(NativeSetupError::Hello(HelloFailure::JoinRefused)) => {}
            Ok(_) => assert_eq!(
                close_code_of(&client_close),
                Some(QuicCloseCode::JoinRefused),
                "the joiner's connection must be closed with JOIN_REFUSED: {client_close:?}"
            ),
            Err(error) => panic!("unexpected joiner outcome: {error:?}"),
        }
    }

    /// Node-to-node native setup with the wrong passphrase is refused too.
    #[test]
    fn a_native_peer_setup_refuses_a_wrong_passphrase() {
        use crate::transport::quic::tests::{
            join_gate_credential, join_gate_enabled, settings_with_join_gate,
        };
        let settings = settings_with_join_gate(
            Some(join_gate_enabled(&[(1, NATIVE_GATE_KEY)])),
            Some(join_gate_credential(1, [0x99; 32])),
        );
        let (client, server, _) = native_peer_setup_with_gate("native-peer-gate-wrong", settings);
        assert!(
            matches!(
                server,
                Err(NativeSetupError::Hello(HelloFailure::JoinRefused))
            ),
            "{server:?}"
        );
        assert!(
            matches!(
                client,
                Err(NativeSetupError::Hello(HelloFailure::JoinRefused))
            ),
            "{client:?}"
        );
    }

    /// Node-to-node native setup with a valid proof connects on both sides
    /// when both endpoints carry the gate settings.
    #[test]
    fn a_native_peer_setup_admits_a_peer_with_the_passphrase() {
        use crate::transport::quic::tests::{
            join_gate_credential, join_gate_enabled, settings_with_join_gate,
        };
        let settings = settings_with_join_gate(
            Some(join_gate_enabled(&[(1, NATIVE_GATE_KEY)])),
            Some(join_gate_credential(1, NATIVE_GATE_KEY)),
        );
        let (client, server, client_close) =
            native_peer_setup_with_gate("native-peer-gate-ok", settings);
        let client = client.expect("the client's setup");
        let server = server.expect("the server's setup");
        assert!(client.connection.closer().is_open());
        assert!(server.connection.closer().is_open());
        assert!(client_close.is_none(), "an admitted connection stays open");
    }

    /// A node with no `join-gate` configured admits any peer, as before the
    /// gate existed.
    #[test]
    fn a_native_peer_setup_without_a_gate_admits_any_peer() {
        use crate::transport::quic::tests::settings_with_join_gate;
        let settings = settings_with_join_gate(None, None);
        let (client, server, _) = native_peer_setup_with_gate("native-peer-gate-unset", settings);
        client.expect("the client's setup");
        server.expect("the server's setup");
    }

    /// Asymmetric setup: the client holds a credential but the server has no
    /// gate. The server still sends the gate-accept byte because the peer
    /// presented a proof (`peer_proved` in `finish`), so both sides complete
    /// and the client does not wait out `MIN_GATE_ACCEPT_WINDOW`.
    #[test]
    fn a_native_peer_setup_with_a_credentialed_client_and_no_server_gate_completes() {
        use crate::transport::quic::tests::{join_gate_credential, settings_with_join_gate};
        let client_settings =
            settings_with_join_gate(None, Some(join_gate_credential(1, [0x5A; 32])));
        let server_settings = settings_with_join_gate(None, None);
        let (client, server, client_close, elapsed) = native_peer_setup_with_gate_each(
            "native-peer-gate-client-only",
            client_settings,
            server_settings,
        );
        let client = client.expect("the client's setup");
        let server = server.expect("the server's setup");
        assert!(client.connection.closer().is_open());
        assert!(server.connection.closer().is_open());
        assert!(client_close.is_none(), "an admitted connection stays open");
        assert!(
            elapsed < MIN_GATE_ACCEPT_WINDOW,
            "the client must not wait out the gate-accept window: {elapsed:?}"
        );
    }
}
