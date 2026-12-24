//! The UDP join gate (`entei-freenet` fork, `docs/FREENET_SOCIAL_TIMELINE.md`
//! §11): a gateway with a gate admits the joiners that prove a passphrase of
//! an allowed generation and refuses the rest before the connection is
//! established. A gateway without a gate admits everyone, as before.

use std::sync::Arc;
use std::time::Duration;

use super::super::mock_transport::{Channels, create_mock_node_with_join_gate};
use crate::transport::join_gate::{GateSettings, JoinGate, JoinGateCredential};
use dashmap::DashMap;

const KEY: [u8; 32] = [0x42; 32];
const OTHER_KEY: [u8; 32] = [0x24; 32];

fn gateway_gate(entries: &[(u16, [u8; 32])]) -> GateSettings {
    GateSettings {
        gateway: Some(Arc::new(JoinGate::Enabled {
            entries: entries.to_vec(),
        })),
        credential: None,
    }
}

fn joiner_with(credential: Option<(u16, [u8; 32])>) -> GateSettings {
    GateSettings {
        gateway: None,
        credential: credential.map(|(generation, key)| {
            Arc::new(JoinGateCredential { generation, key })
        }),
    }
}

/// One UDP join attempt: `(the joiner connected, the gateway handed the
/// connection up)`.
#[tokio::test(start_paused = true)]
async fn a_join_gate_admits_an_allowed_generation_and_refuses_the_rest() {
    async fn attempt(gateway: GateSettings, joiner: GateSettings) -> (bool, bool) {
        let channels: Channels = Arc::new(DashMap::new());
        let (gw_pub, (_gw_out, mut gw_inbound), gw_addr) =
            create_mock_node_with_join_gate(true, channels.clone(), gateway)
                .await
                .expect("a mock gateway");
        let (_peer_pub, (mut peer, _inbound), _) =
            create_mock_node_with_join_gate(false, channels, joiner)
                .await
                .expect("a mock joiner");
        // Dial as the node dials its gateway: the join gate's proof rides on
        // that origin only.
        let connecting = peer
            .connect_with_origin(
                gw_pub,
                gw_addr,
                crate::transport::NatAttemptOrigin::Gateway,
            )
            .await;
        let joined = tokio::time::timeout(Duration::from_secs(30), connecting).await;
        let handed = tokio::time::timeout(Duration::from_secs(5), gw_inbound.recv()).await;
        (matches!(joined, Ok(Ok(_))), matches!(handed, Ok(Some(_))))
    }

    let gated = || gateway_gate(&[(3, KEY), (2, OTHER_KEY)]);

    // Same generation as the current one: admitted on both sides.
    assert_eq!(attempt(gated(), joiner_with(Some((3, KEY)))).await, (true, true));

    // An older generation still in the allow list: admitted.
    assert_eq!(
        attempt(gated(), joiner_with(Some((2, OTHER_KEY)))).await,
        (true, true)
    );

    // An unknown generation, the right generation with the wrong key, and a
    // joiner holding no passphrase at all: the gateway refuses all three and
    // nothing reaches its node. The UDP joiner's own handshake returns Ok
    // before any refusal can reach it (there is no reply in this protocol
    // after the completion packet), so the cut is only learned when its
    // first data packet goes unanswered; the pair below pins that known
    // limitation (`docs/FREENET_SOCIAL_TIMELINE.md` §11.4).
    for joiner in [
        joiner_with(Some((4, KEY))),
        joiner_with(Some((3, OTHER_KEY))),
        joiner_with(None),
    ] {
        let (joined, handed) = attempt(gated(), joiner).await;
        assert!(!handed, "a refused joiner is not handed to the gateway's node");
        assert!(
            joined,
            "known limitation: the UDP joiner still reports a completed handshake"
        );
    }

    // A gateway with no gate configured: everyone is admitted as before,
    // whether or not the joiner sends a proof.
    assert_eq!(attempt(GateSettings::default(), joiner_with(None)).await, (true, true));
    assert_eq!(
        attempt(GateSettings::default(), joiner_with(Some((3, KEY)))).await,
        (true, true)
    );
}
