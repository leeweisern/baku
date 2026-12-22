//! Home side of baku/render/1. Offers name one sealed bundle; even an
//! authenticated peer cannot enumerate or fetch the store by content hash.
use crate::{
    CancellationToken, Hash, Id, Unit,
    broker::{Bundle, Cohort, Home, Peer, PeerLink, State},
    endpoint::{ALPN, Network},
    leases::{Lease, Owner},
    link::{BEAT, HEARTBEAT_MS, HELLO, Hello, LEASE_MS, Link},
    manifest::Manifest,
    random,
    transfer::{Expected, Scope, Traffic},
    wire::{Kind, Message, Reason},
};
use anyhow::{Context, Result, bail, ensure};
use iroh::{
    EndpointAddr, EndpointId,
    endpoint::Connection,
    protocol::{AcceptError, ProtocolHandler, Router},
};
use iroh_tickets::{Ticket, endpoint::EndpointTicket};
use std::{collections::BTreeSet, sync::Arc, time::Duration};
use tokio::time::timeout;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod testing;

pub struct Server {
    router: Router,
    network: Network,
}

impl Server {
    pub fn endpoint(&self) -> iroh::Endpoint {
        self.router.endpoint().clone()
    }
    /// Persist the original ephemeral port so previously issued direct hints
    /// continue to work after a login restart without publishing to DNS.
    pub fn port(&self) -> Result<u16> {
        self.router
            .endpoint()
            .bound_sockets()
            .into_iter()
            .find(|s| s.is_ipv4())
            .map(|s| s.port())
            .context("no IPv4 transport")
    }
    pub fn address(&self) -> Result<EndpointAddr> {
        self.network.address(self.router.endpoint())
    }
    pub async fn shutdown(self) -> Result<()> {
        self.router.shutdown().await?;
        Ok(())
    }
}

#[derive(Clone)]
struct Handler {
    home: Home,
    network: Network,
    endpoint: iroh::Endpoint,
}

impl std::fmt::Debug for Handler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Render")
    }
}

impl ProtocolHandler for Handler {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let peer = conn.remote_id();
        #[cfg(feature = "test-hooks")]
        if crate::endpoint::is_direct_blocked(self.endpoint.id(), peer) {
            conn.close(1u32.into(), b"partitioned");
            return Ok(());
        }
        let Ok(permit) = self.home.0.handshakes.try_acquire() else {
            return Ok(());
        };
        {
            let mut s = self.home.lock();
            if !self.home.accepts_render(&s, peer, conn.alpn()) {
                conn.close(2u32.into(), b"denied");
                return Ok(());
            }
            if !s.handshakes.insert(peer) {
                return Ok(());
            }
        }
        let hints = self
            .network
            .address(&self.endpoint)
            .ok()
            .map(|addr| EndpointTicket::new(addr).encode_bytes())
            .filter(|bytes| bytes.len() <= crate::wire::MAX_ROUTE_HINTS)
            .unwrap_or_default();
        let result = timeout(HELLO, self.home.handshake(conn.clone(), hints)).await;
        self.home.lock().handshakes.remove(&peer);
        drop(permit);
        let Ok(Ok((mut link, owner, cohort))) = result else {
            conn.close(1u32.into(), b"handshake");
            return Ok(());
        };
        // Failure in one untrusted conversation fences that peer's attempts.
        // No peer-supplied error string reaches an operator or the task log.
        let _ = self.home.conversation(&mut link, owner, cohort).await;
        let proto_err = link.protocol_error();
        // Only an actual transport/unexpected link drop earns the >= 60 s grace
        // window. Home-initiated protocol/corruption rejections, clean shutdowns
        // (code 0 "end"), and revocations (code 2 "revoked") evict immediately.
        let transport_drop = !proto_err
            && match conn.close_reason() {
                None => false,
                Some(iroh::endpoint::ConnectionError::ApplicationClosed(c))
                    if (c.error_code == 0u32.into() && &c.reason[..] == b"end")
                        || (c.error_code == 2u32.into() && &c.reason[..] == b"revoked") =>
                {
                    false
                }
                Some(_) => true,
            };
        if !transport_drop {
            self.home.disconnect(peer, owner);
        } else if self.home.disconnect_unclean(peer, owner) {
            self.home.spawn_grace_monitor(peer, owner);
        }
        Ok(())
    }
}

/// Dedicated Home ALPN handler (`baku/mesh-upstream/1`) for 1-hop mesh relay
/// tunnels opened by live sibling workers. Completely isolated from control and
/// `BKU1` watch/edit multiplexing on the direct render connection.
#[derive(Clone)]
struct MeshUpstreamHandler {
    home: Home,
}

impl std::fmt::Debug for MeshUpstreamHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MeshUpstream")
    }
}

impl ProtocolHandler for MeshUpstreamHandler {
    async fn accept(&self, conn: Connection) -> Result<(), AcceptError> {
        let relay_peer = conn.remote_id();
        // Pre-auth check: only an active, admitted live peer may open a mesh upstream.
        let relay_live = {
            let s = self.home.lock();
            s.peers
                .get(&relay_peer)
                .is_some_and(|p| p.conn.open() && p.conn.relay_peer().is_none())
        };
        if !relay_live {
            conn.close(2u32.into(), b"denied");
            return Ok(());
        }
        let Ok(hs_permit) = self.home.0.mesh_handshakes.try_acquire() else {
            conn.close(1u32.into(), b"busy");
            return Ok(());
        };
        let Ok(Ok((tx, rx, header))) = timeout(crate::mesh::MESH_HANDSHAKE_TIMEOUT, async {
            let (tx, mut rx) = conn.accept_bi().await?;
            let mut raw = [0u8; crate::mesh::MESH_UPSTREAM_LEN];
            rx.read_exact(&mut raw).await?;
            let header = crate::mesh::MeshUpstreamHeader::decode(&raw)?;
            Ok::<_, anyhow::Error>((tx, rx, header))
        })
        .await
        else {
            drop(hs_permit);
            conn.close(2u32.into(), b"invalid");
            return Ok(());
        };
        let Ok(slot_permit) = self.home.0.mesh_slots.try_acquire() else {
            drop(hs_permit);
            conn.close(1u32.into(), b"busy");
            return Ok(());
        };
        drop(hs_permit);
        let _ = self
            .home
            .handle_mesh_stream(conn.clone(), rx, tx, relay_peer, header)
            .await;
        drop(slot_permit);
        conn.close(0u32.into(), b"end");
        Ok(())
    }
}

struct DirectFlush {
    run: Id,
    offer: Id,
    attempt: Id,
    ordinal: u32,
    frame: i32,
    profile: Hash,
    w: u32,
    h: u32,
    format: u8,
    len: u64,
    sha256: Hash,
    chunk_table_root: Hash,
    timing_ms: u64,
    outbox_remaining: u32,
}

struct Offer {
    reserved: Option<Lease>,
    slices: Option<Arc<crate::slices::Index>>,
    calibrate: bool,
    source: Hash,
    relay: Arc<std::sync::atomic::AtomicU64>,
    scope: Scope,
    bundle: Arc<Bundle>,
    cancel: CancellationToken,
    owner: Owner,
    peer: EndpointId,
    profile: Hash,
}

impl Home {
    pub async fn listen(&self, network: Network) -> Result<Server> {
        self.listen_on(network, 0).await
    }

    pub async fn listen_on(&self, network: Network, port: u16) -> Result<Server> {
        self.listen_with(network, port, |router| router).await
    }

    pub async fn listen_with(
        &self,
        network: Network,
        port: u16,
        register: impl FnOnce(iroh::protocol::RouterBuilder) -> iroh::protocol::RouterBuilder,
    ) -> Result<Server> {
        let key = self.lock().trust.key();
        let ep = network.bind_on(key, port).await?;
        let handler = Handler {
            home: self.clone(),
            network,
            endpoint: ep.clone(),
        };
        let mesh_handler = MeshUpstreamHandler { home: self.clone() };
        let router = register(
            Router::builder(ep)
                .accept(crate::wire::BSG1_ALPN, handler.clone())
                .accept(crate::wire::METERED_ALPN, handler.clone())
                .accept(crate::wire::METERED_V2_ALPN, handler.clone())
                .accept(crate::wire::SWARM_ALPN, handler.clone())
                .accept(ALPN, handler)
                .accept(crate::mesh::MESH_UPSTREAM_ALPN, mesh_handler),
        )
        .spawn();
        Ok(Server { router, network })
    }

    fn accepts_render(&self, s: &State, peer: EndpointId, alpn: &[u8]) -> bool {
        if alpn == crate::wire::BSG1_ALPN {
            s.trust.admitted(peer) || s.trust.pending(peer)
        } else {
            self.can_handshake(s, peer)
        }
    }

    async fn handshake(
        &self,
        conn: Connection,
        route_hints: Vec<u8>,
    ) -> Result<(Link, Owner, Cohort)> {
        let peer = conn.remote_id();
        let control = {
            let s = self.lock();
            ensure!(self.accepts_render(&s, peer, conn.alpn()), "denied");
            s.trust.channels.peer(peer).render(&conn)?
        };
        let mut hello = Hello::new(conn.clone(), false, control).await?;
        let (_, message) = hello.reader.recv(&mut hello.recv).await?;
        let epoch = u64::from_be_bytes(random()).max(1);
        let owner = Owner {
            peer: *peer.as_bytes(),
            epoch,
        };
        let native_lane = conn.alpn() == crate::wire::BSG1_ALPN;
        let (reply, cloud) = self.authenticate(peer, message, route_hints, native_lane)?;
        hello.writer.set_epoch(epoch);
        hello.writer.send(&mut hello.send, &reply).await?;
        let mut link = hello.finish(epoch);
        let Message::Caps {
            names,
            abi,
            profile,
            device,
            caps_rev: 1,
            credit: 0..=1,
        } = link.recv().await?.1
        else {
            bail!("expected capabilities")
        };
        let native = if native_lane {
            let Message::Bsg1Caps(caps) = link.recv().await?.1 else {
                bail!("missing native capabilities");
            };
            caps.validate()?;
            ensure!(caps.gpu == device.backend(), "backend mismatch");
            Some(caps)
        } else {
            None
        };
        let route = if matches!(
            conn.alpn(),
            crate::wire::SWARM_ALPN | crate::wire::METERED_ALPN | crate::wire::METERED_V2_ALPN
        ) {
            let Message::Routes { route_hints } = link.recv().await?.1 else {
                bail!("expected routes")
            };
            EndpointTicket::decode_bytes(&route_hints)
                .ok()
                .map(|t| t.endpoint_addr().clone())
                .filter(|addr| addr.id == peer && !addr.is_empty() && addr.addrs.len() <= 16)
        } else {
            None
        };
        let cohort = Cohort {
            abi,
            profile,
            device,
        };
        if self.register(
            peer,
            owner,
            cohort,
            PeerLink::Quic(conn),
            // Disposable endpoints never contribute free-form strings to
            // status, aliases or render receipts. Their public key is enough.
            if cloud.is_some() {
                Default::default()
            } else {
                names.unwrap_or_default()
            },
            cloud,
            route,
            native,
        )? {
            if cloud.is_none() {
                link.multiplex(&self.lock().trust, true);
            }
            return Ok((link, owner, cohort));
        }
        link.send(Message::Error {
            reason: Reason::AbiMismatch,
        })
        .await?;
        bail!("abi_mismatch")
    }

    fn authenticate(
        &self,
        peer: EndpointId,
        message: Message,
        route_hints: Vec<u8>,
        native: bool,
    ) -> Result<(Message, Option<Id>)> {
        let mut s = self.lock();
        let (pairing, cloud) = match message {
            // Never consult or consume a cloud grant on the LAN-only ALPN.
            Message::Pair { invite_id, token } if native => {
                s.trust.redeem(peer, invite_id, token)?;
                (true, None)
            }
            Message::Resume { .. } if native => {
                ensure!(s.trust.admitted(peer), "no LAN grant");
                (false, None)
            }
            Message::Pair { invite_id, token } => {
                (true, self.pair(&mut s, peer, invite_id, token)?)
            }
            Message::Resume { .. } => (false, self.resume(&s, peer)?),
            _ => bail!("no grant"),
        };
        let route_hints = if cloud.is_some() { vec![] } else { route_hints };
        let reply = if pairing {
            Message::Paired {
                heartbeat_ms: HEARTBEAT_MS,
                lease_ms: LEASE_MS,
                route_hints,
            }
        } else {
            Message::Welcome {
                heartbeat_ms: HEARTBEAT_MS,
                lease_ms: LEASE_MS,
                route_hints,
            }
        };
        Ok((reply, cloud))
    }

    #[allow(clippy::too_many_arguments)]
    fn register(
        &self,
        peer: EndpointId,
        owner: Owner,
        cohort: Cohort,
        conn: PeerLink,
        (hostname, label): (String, String),
        cloud: Option<Id>,
        route: Option<EndpointAddr>,
        native: Option<crate::bsg::Capabilities>,
    ) -> Result<bool> {
        let mut s = self.lock();
        self.register_locked(
            &mut s,
            peer,
            owner,
            cohort,
            conn,
            (hostname, label),
            cloud,
            route,
            native,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn register_locked(
        &self,
        s: &mut State,
        peer: EndpointId,
        owner: Owner,
        cohort: Cohort,
        conn: PeerLink,
        (hostname, label): (String, String),
        cloud: Option<Id>,
        route: Option<EndpointAddr>,
        native: Option<crate::bsg::Capabilities>,
    ) -> Result<bool> {
        ensure!(self.resume(s, peer)? == cloud, "revoked");
        if !self.can_register_cohort(cohort, cloud.is_some()) {
            s.reason = Some("abi_mismatch");
            if let Some(id) = cloud {
                s.reject_cloud_grant(id, "abi_mismatch");
            }
            self.0.changed.notify_waiters();
            return Ok(false);
        }
        // Never allow a 1-hop mesh tunnel to downgrade/clobber an open direct QUIC link.
        if conn.relay_peer().is_some()
            && s.peers
                .get(&peer)
                .is_some_and(|old| old.conn.open() && old.conn.relay_peer().is_none())
        {
            return Ok(false);
        }
        let now = self.now();
        let mut preserved_hits = 0u64;
        let mut preserved_input = 0u64;
        let mut preserved_last_scene = None;
        let mut preserved_peer_bytes = 0u64;
        let mut preserved_route = route.clone();
        let mut preserved_health = crate::health::HealthStatus::Unknown;
        let mut preserved_hostname = hostname;
        let mut preserved_label = label;
        if let Some(old) = s.peers.remove(&peer) {
            let old_owner = if old.state == "reconnecting" {
                old.reconnecting_owner.unwrap_or(old.owner)
            } else {
                old.owner
            };
            let has_live_work = s.runs.values().any(|r| {
                !r.cancel.is_cancelled()
                    && !r.scheduler.complete()
                    && (!r.scheduler.held_by(old_owner).is_empty()
                        || r.swarm.participants.contains_key(&old_owner))
            });
            let upgrading_or_healing = old.cohort == cohort
                && old.native == native
                && old.cloud == cloud
                && (old.state == "reconnecting"
                    || old.conn.relay_peer().is_some()
                    || conn.relay_peer().is_some()
                    || has_live_work);
            if upgrading_or_healing {
                preserved_hits = old.hits;
                preserved_input = old.input;
                preserved_last_scene = old.last_scene;
                preserved_peer_bytes = old.peer_bytes;
                if preserved_route.is_none() {
                    preserved_route = old.route;
                }
                preserved_health = old.health_status;
                if preserved_hostname.is_empty() {
                    preserved_hostname = old.hostname;
                }
                if preserved_label.is_empty() {
                    preserved_label = old.label;
                }
                for r in s.runs.values_mut() {
                    r.drop_probe(old_owner);
                    if old.owner != old_owner {
                        r.drop_probe(old.owner);
                    }
                    let _ = r.scheduler.rebind_owner(old_owner, owner, now);
                    // A valid grace lease was rebound above. Anything still
                    // bound to the dead epoch is expired and must be reclaimed
                    // now, never left as a ghost visible to the new epoch.
                    r.release(old_owner);
                    if old.owner != old_owner {
                        r.release(old.owner);
                    }
                    r.swarm
                        .rebind_participant(old_owner, owner, preserved_route.clone());
                    if r.direct == Some(old_owner) || r.direct == Some(old.owner) {
                        r.direct = Some(owner);
                    }
                }
                old.conn.close(0, b"upgraded");
            } else {
                old.conn.close(1, b"replaced");
                for r in s.runs.values_mut() {
                    r.swarm.leave(old.owner);
                    r.release(old.owner);
                    if old.owner != old_owner {
                        r.swarm.leave(old_owner);
                        r.release(old_owner);
                    }
                }
            }
        }
        let relay_peer = conn.relay_peer().map(|id| *id.as_bytes());
        s.peers.insert(
            peer,
            Peer {
                native,
                meter: Default::default(),
                cloud,
                hostname: preserved_hostname,
                label: preserved_label,
                owner,
                conn,
                cohort,
                state: "warming",
                reason: None,
                refusal: None,
                hits: preserved_hits,
                input: preserved_input,
                last_scene: preserved_last_scene,
                route: preserved_route,
                peer_bytes: preserved_peer_bytes,
                relay_peer,
                outbox_frames: 0,
                health_status: preserved_health,
                grace_deadline: None,
                reconnecting_owner: None,
            },
        );
        self.0.changed.notify_waiters();
        Ok(true)
    }

    fn select(&self, peer: EndpointId, owner: Owner, cohort: Cohort) -> Result<Option<Offer>> {
        let mut s = self.lock();
        let lane = s.peers.get(&peer).context("fenced connection")?;
        ensure!(
            lane.owner == owner && lane.cohort == cohort,
            "fenced connection"
        );
        if lane.state != "idle" {
            return Ok(None);
        }
        // Only indexed tracks reserve their physical slice during staging.
        // Ordinary cold workers don't hold back the local lane.
        for _ in 0..s.order.len() {
            let id = s.order.pop_front().context("missing run")?;
            s.order.push_back(id);
            let r = &s.runs[&id];
            if !r.scheduler.can_delegate()
                || r.declined.contains(&owner.peer)
                || !self.allowed(&s, peer, owner, r)
            {
                continue;
            }
            // Conservative cold estimate. No global inventory exchange:
            // only a peer that proved the previous bundle prepared gets
            // a warm allowance. Keep relay overhead out of direct rates.
            let lane = &s.peers[&peer];
            let (path, rtt) = lane.conn.path();
            let relay = path != "direct";
            let warm = lane.last_scene == Some(r.bundle.digest);
            let missing = if let Some(index) = &r.slices {
                let units = r.scheduler.next_slice(owner, r.lanes(&s));
                index.estimate(warm, units, r.bundle.manifest.len)
            } else if warm {
                0
            } else {
                r.bundle.manifest.len
            };
            let rate = if relay { 4 << 20 } else { 64 << 20 };
            let first = r.scheduler.lane_estimate_s(owner, 1, missing, rate)
                + 3.0 * rtt.unwrap_or_default().as_secs_f64();
            let local = (r.scheduler.pending() + r.scheduler.in_flight()) as f64
                * r.scheduler.frame_seconds(Some(Owner::HOME));
            if !r.skips_home() && r.direct.is_none() && first > local {
                let run = s.runs.get_mut(&id).expect("active run");
                run.refusal.get_or_insert_with(|| serde_json::json!({
                    "reason":"transfer_slower_than_local", "worker":peer.to_string(),
                    "missing_bytes":missing, "estimated_worker_s":first, "remaining_local_s":local
                }));
                continue;
            }
            let calibrate = if r.skips_home() {
                r.spec.calibration != ba_protocol::farm::Calibration::Off
                    && r.remote_peer_count(&s) >= 2
            } else {
                r.direct.is_none()
                    && !self.exact(cohort, r.spec.recipe.device)
                    && r.spec.calibration != ba_protocol::farm::Calibration::Off
            };
            let mut offer = Offer {
                reserved: None,
                slices: r.slices.clone(),
                calibrate,
                source: r.bundle.digest,
                relay: r.relay.clone(),
                scope: Scope {
                    run: r.id,
                    offer: random(),
                    attempt: None,
                    ordinal: None,
                },
                bundle: r.bundle.for_device(cohort.device)?,
                cancel: r.cancel.clone(),
                owner,
                peer,
                profile: cohort.profile,
            };
            let mut route = lane.route.clone();
            // Routes is sent immediately after Pair, before hole punching
            // necessarily settles. Include the authenticated socket Home
            // observes now, even for ephemeral workers with private NICs.
            if let (Some(addr), PeerLink::Quic(conn)) = (&mut route, &lane.conn) {
                let observed = conn
                    .paths()
                    .iter()
                    .find(|p| p.is_selected() && p.is_ip())
                    .map(|p| p.remote_addr().clone());
                crate::endpoint::seed_routes(addr, observed);
            }
            if offer.slices.is_some() {
                let lanes = r.lanes(&s);
                let run = s.runs.get_mut(&id).context("missing run")?;
                if run.skips_home() && offer.calibrate {
                    if run.calibration_leader.is_none() {
                        run.calibration_leader = Some(owner.peer);
                        offer.calibrate = false;
                    } else if run.calibration_leader == Some(owner.peer) {
                        offer.calibrate = false;
                    }
                }
                let Some(lease) =
                    run.pull(owner, cohort.device, offer.calibrate, lanes, self.now())?
                else {
                    continue;
                };
                offer.reserved = Some(lease);
            }
            if let Some(route) = route {
                s.runs.get_mut(&id).unwrap().swarm.join(owner, route);
            }
            s.remember_lane(id, peer);
            {
                let p = s.peers.get_mut(&peer).context("fenced")?;
                // The offer owns this connection until Release. It isn't a
                // free warming lane while staging or waiting for a reference.
                p.state = "staging";
                p.meter.run = Some(id);
                p.reason = None;
                p.refusal = None;
            }
            self.0.changed.notify_waiters();
            return Ok(Some(offer));
        }
        Ok(None)
    }

    async fn conversation(&self, link: &mut Link, owner: Owner, cohort: Cohort) -> Result<()> {
        let peer = link.conn.remote_id();
        let mut ready = None;
        loop {
            let changed = self.0.changed.notified();
            if ready == Some(true)
                && let Some(mut offer) = self.select(peer, owner, cohort)?
            {
                let cancelled = offer.cancel.clone();
                let stopped = tokio::select! {
                    biased;
                    _=cancelled.cancelled()=>true,
                    res=self.offer(link,&mut offer)=>{
                        if cancelled.is_cancelled() {
                            true
                        } else if let Err(err) = res {
                            if err.is::<crate::transfer::RelayBudget>() {
                                // Fence the partially consumed credit exchange and
                                // keep this lane from retrying the same run.
                                self.release(&offer, Reason::RelayBudget, None);
                            }
                            return Err(err);
                        } else {
                            false
                        }
                    }
                };
                if stopped {
                    // Fence first. Don't reuse a stream possibly in the middle of
                    // a credit exchange. A new Resume has a fresh epoch.
                    let _ = link
                        .send(Message::Cancel {
                            run: offer.scope.run,
                            attempt: None,
                        })
                        .await;
                    let _ = timeout(Duration::from_secs(5), async {
                        while let Ok((_, m)) = link.recv().await {
                            if matches!(m, Message::Stopped { .. }) {
                                break;
                            }
                        }
                    })
                    .await;
                    return Ok(());
                }
                link.send(Message::Release {
                    offer: offer.scope.offer,
                })
                .await?;
                {
                    let mut s = self.lock();
                    if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                        p.state = "warming";
                    }
                    self.0.changed.notify_waiters();
                }
                ready = None;
                continue;
            }
            let message = tokio::select! {
                _=changed=>continue,
                msg=link.recv()=>msg?.1,
            };
            match message {
                Message::Error {
                    reason: reason @ (Reason::NoSandbox | Reason::CacheFull),
                } => {
                    {
                        let mut s = self.lock();
                        let p = s
                            .peers
                            .get_mut(&peer)
                            .filter(|p| p.owner == owner)
                            .context("fenced")?;
                        p.state = "unavailable";
                        p.reason = Some(if reason == Reason::CacheFull {
                            "cache_full"
                        } else {
                            "no_sandbox"
                        });
                        self.0.changed.notify_waiters();
                    }
                    return Ok(());
                }
                Message::FlushResult {
                    run,
                    offer,
                    attempt,
                    ordinal,
                    frame,
                    profile,
                    w,
                    h,
                    format,
                    len,
                    sha256,
                    chunk_table_root,
                    timing_ms,
                    outbox_remaining,
                } => {
                    self.handle_direct_flush(
                        link,
                        peer,
                        owner,
                        DirectFlush {
                            run,
                            offer,
                            attempt,
                            ordinal,
                            frame,
                            profile,
                            w,
                            h,
                            format,
                            len,
                            sha256,
                            chunk_table_root,
                            timing_ms,
                            outbox_remaining,
                        },
                    )
                    .await?;
                    continue;
                }
                Message::ResumeLease {
                    run,
                    attempt,
                    outbox_frames,
                    ..
                } => {
                    let renewed = {
                        let mut s = self.lock();
                        let now = self.now();
                        if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                            p.outbox_frames =
                                outbox_frames.min(crate::outbox::MAX_OUTBOX_ENTRIES as u32);
                        }
                        let renewed = s.runs.get_mut(&run).is_some_and(|r| {
                            if r.cancel.is_cancelled() {
                                return false;
                            }
                            let sched = r.authority_mut(owner);
                            if sched.renew(owner, attempt, now) {
                                true
                            } else {
                                sched.expire(now);
                                false
                            }
                        });
                        self.0.changed.notify_waiters();
                        renewed
                    };
                    if renewed {
                        link.send(Message::Renew {
                            attempt,
                            ttl_ms: LEASE_MS,
                        })
                        .await?;
                    } else {
                        link.send(Message::Cancel {
                            run,
                            attempt: Some(attempt),
                        })
                        .await?;
                    }
                    continue;
                }
                Message::Ready {
                    lane: 0,
                    caps_rev: 1,
                    credit: credit @ 0..=1,
                } => {
                    ready = Some(credit == 1);
                    self.credit(peer, owner, Some(credit == 1))?;
                }
                Message::Warming => {
                    ready = None;
                    self.credit(peer, owner, None)?;
                }
                _ => bail!("expected ready"),
            }
        }
    }

    async fn handle_direct_flush(
        &self,
        link: &mut Link,
        peer: EndpointId,
        owner: Owner,
        f: DirectFlush,
    ) -> Result<()> {
        let clamped_outbox = f
            .outbox_remaining
            .min(crate::outbox::MAX_OUTBOX_ENTRIES as u32);
        {
            let mut s = self.lock();
            if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                p.outbox_frames = clamped_outbox;
            }
            self.0.changed.notify_waiters();
        }
        match self.classify_flush(peer, owner, f.run, f.attempt, f.ordinal, f.profile) {
            crate::broker::FlushCheck::Discard(reason) => {
                link.send(Message::FlushDiscard {
                    attempt: f.attempt,
                    ordinal: f.ordinal,
                    reason,
                })
                .await?;
                return Ok(());
            }
            crate::broker::FlushCheck::AlreadyCommitted(done_hash) => {
                link.send(Message::Committed {
                    attempt: f.attempt,
                    ordinal: f.ordinal,
                    sha256: done_hash,
                })
                .await?;
                return Ok(());
            }
            crate::broker::FlushCheck::NeedBytes { unit, recipe } => {
                ensure!(
                    f.format == 1
                        && unit.frame == f.frame
                        && recipe.dimensions() == Some([f.w, f.h])
                        && (1..=crate::wire::MAX_RESULT_BYTES).contains(&f.len)
                        && f.timing_ms <= 600_000,
                    "invalid flush receipt"
                );
                let (relay_counter, run_cancel) = {
                    let s = self.lock();
                    let r = s.runs.get(&f.run).context("run closed")?;
                    (r.relay.clone(), r.cancel.clone())
                };
                let mut traffic = Traffic {
                    relay_bytes: relay_counter,
                    #[cfg(feature = "test-hooks")]
                    uplink: self.0.uplink.lock().unwrap().clone(),
                    ..Default::default()
                };
                let scope = Scope {
                    run: f.run,
                    offer: f.offer,
                    attempt: Some(f.attempt),
                    ordinal: Some(f.ordinal),
                };
                let before = traffic.output;
                let transfer = async {
                    let table = traffic
                        .receive_result(
                            link,
                            scope,
                            0,
                            Expected::Descriptor(f.chunk_table_root, None),
                        )
                        .await?;
                    let manifest = Manifest::decode(&table)?;
                    ensure!(
                        manifest.bsg1_ocio().is_none()
                            && manifest.sha256 == f.sha256
                            && manifest.len == f.len
                            && manifest.recipe == recipe,
                        "wrong flush table"
                    );
                    let mut download = self.track(owner, "frame_download", f.len);
                    let mut image = Vec::with_capacity(f.len.min(1 << 20) as usize);
                    for (i, chunk) in manifest.chunks.iter().enumerate() {
                        let data = traffic
                            .receive_result(link, scope, i as u32, Expected::Chunk(*chunk))
                            .await?;
                        download.advance(data.len() as u64);
                        image.extend_from_slice(&data);
                    }
                    tokio::task::spawn_blocking(move || {
                        manifest.verify(&image)?;
                        Ok::<_, anyhow::Error>(image)
                    })
                    .await?
                };
                let image = tokio::select! {
                    biased;
                    _ = run_cancel.cancelled() => {
                        link.send(Message::FlushDiscard {
                            attempt: f.attempt,
                            ordinal: f.ordinal,
                            reason: Reason::Cancelled,
                        })
                        .await?;
                        return Ok(());
                    }
                    res = transfer_with_renewal(
                        transfer,
                        || {
                            let mut s = self.lock();
                            if let Some(r) = s.runs.get_mut(&f.run) {
                                r.scheduler.renew_owner(owner, self.now());
                            }
                            Ok(())
                        },
                        Duration::from_secs(600),
                    ) => res?,
                };
                let outcome = self
                    .commit_flush(f.run, owner, f.attempt, unit, f.sha256, image, f.timing_ms)
                    .await?;
                let digest = match outcome {
                    crate::broker::FlushCommit::Committed(h)
                    | crate::broker::FlushCommit::Duplicate(h) => h,
                    crate::broker::FlushCommit::StaleRejected => {
                        link.send(Message::FlushDiscard {
                            attempt: f.attempt,
                            ordinal: f.ordinal,
                            reason: Reason::StaleLease,
                        })
                        .await?;
                        return Ok(());
                    }
                };
                if let Some(r) = self.lock().runs.get_mut(&f.run) {
                    r.output += traffic.output - before;
                }
                {
                    let mut s = self.lock();
                    if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                        p.outbox_frames = clamped_outbox.saturating_sub(1);
                    }
                    self.0.changed.notify_waiters();
                }
                link.send(Message::Committed {
                    attempt: f.attempt,
                    ordinal: f.ordinal,
                    sha256: digest,
                })
                .await?;
            }
        }
        Ok(())
    }

    async fn handle_mesh_stream(
        &self,
        relay_conn: Connection,
        rx: iroh::endpoint::RecvStream,
        tx: iroh::endpoint::SendStream,
        relay_peer: EndpointId,
        header: crate::mesh::MeshUpstreamHeader,
    ) -> Result<()> {
        let source = header.source;
        ensure!(source != relay_peer, "self relay refused");

        {
            let mut active = self.0.active_mesh_sources.lock().unwrap();
            ensure!(active.insert(source), "duplicate mesh source tunnel");
        }
        struct SourceGuard(Home, EndpointId);
        impl Drop for SourceGuard {
            fn drop(&mut self) {
                self.0.0.active_mesh_sources.lock().unwrap().remove(&self.1);
            }
        }
        let _source_guard = SourceGuard(self.clone(), source);

        {
            let mut s = self.lock();
            ensure!(s.handshakes.insert(source), "concurrent handshake");
        }
        struct HandshakeGuard(Home, EndpointId);
        impl Drop for HandshakeGuard {
            fn drop(&mut self) {
                self.0.lock().handshakes.remove(&self.1);
            }
        }
        let hs_guard = HandshakeGuard(self.clone(), source);

        let (home_key, cohort, cloud) = {
            let s = self.lock();
            self.verify_mesh_auth_locked(&s, relay_peer, source, header.run, &header.grant_sig)?
        };

        let epoch = u64::from_be_bytes(random()).max(1);
        let owner = Owner::new(*source.as_bytes(), epoch);
        let mut channel = crate::mesh::MeshChannel::accept_home(
            rx, tx, home_key, header.run, source, relay_peer, epoch,
        )
        .await?;
        drop(hs_guard);
        ensure!(
            channel.remote_profile == cohort.profile,
            "mesh profile mismatch"
        );

        let close = CancellationToken::new();
        let (cancel, grant_cancel, relay_budget) = {
            let mut s = self.lock();
            let (_, verified_cohort, verified_cloud) = self.verify_mesh_auth_locked(
                &s,
                relay_peer,
                source,
                header.run,
                &header.grant_sig,
            )?;
            ensure!(
                verified_cohort == cohort && verified_cloud == cloud,
                "mesh identity changed during handshake"
            );
            ensure!(
                !s.peers
                    .get(&source)
                    .is_some_and(|old| old.conn.open() && old.conn.relay_peer().is_none()),
                "direct connection already active"
            );
            let (cancel, grant_cancel, relay_budget) = {
                let r = s.runs.get(&header.run).context("mesh run closed")?;
                (r.cancel.clone(), r.swarm.cancel_token(), r.relay.clone())
            };
            ensure!(
                self.register_locked(
                    &mut s,
                    source,
                    owner,
                    cohort,
                    PeerLink::Mesh {
                        close: close.clone(),
                        relay: relay_peer,
                    },
                    Default::default(),
                    cloud,
                    None,
                    None,
                )?,
                "mesh register refused"
            );
            (cancel, grant_cancel, relay_budget)
        };

        let result = self
            .mesh_conversation(
                &mut channel,
                relay_conn,
                source,
                owner,
                relay_peer,
                header.run,
                close,
                cancel,
                grant_cancel,
                relay_budget,
            )
            .await;
        if result.is_ok() {
            self.disconnect(source, owner);
        } else if self.disconnect_unclean(source, owner) {
            self.spawn_grace_monitor(source, owner);
        }
        result
    }

    fn verify_mesh_auth_locked(
        &self,
        s: &State,
        relay_peer: EndpointId,
        source: EndpointId,
        run_id: Id,
        grant_sig: &[u8; 64],
    ) -> Result<(iroh::SecretKey, Cohort, Option<Id>)> {
        let r = s.runs.get(&run_id).context("mesh run closed")?;
        ensure!(
            !r.cancel.is_cancelled()
                && !r.scheduler.complete()
                && r.swarm.verify_mesh(relay_peer, source, grant_sig),
            "unauthorized mesh grant"
        );
        let relay = s.peers.get(&relay_peer).context("relay peer offline")?;
        ensure!(
            relay.conn.open()
                && relay.conn.relay_peer().is_none()
                && self.allowed(s, relay_peer, relay.owner, r),
            "relay peer unauthorized"
        );
        let cloud = self.resume(s, source)?;
        ensure!(r.includes_peer(source, cloud), "mesh peer not in run");
        ensure!(
            r.access_current(self)
                && match cloud {
                    Some(grant) => self.cloud_bound(s, source, grant),
                    None => r.lan_grant().is_some_and(|g| s.trust.allowed(source, g)),
                },
            "mesh peer grant expired or revoked"
        );
        let peer = s.peers.get(&source).context("mesh peer unknown")?;
        Ok((s.trust.key(), peer.cohort, cloud))
    }

    #[allow(clippy::too_many_arguments)]
    async fn mesh_conversation<R, W>(
        &self,
        ch: &mut crate::mesh::MeshChannel<R, W>,
        relay_conn: Connection,
        peer: EndpointId,
        owner: Owner,
        relay_peer: EndpointId,
        run_id: Id,
        close: CancellationToken,
        cancel: CancellationToken,
        grant_cancel: CancellationToken,
        relay_budget: Arc<std::sync::atomic::AtomicU64>,
    ) -> Result<()>
    where
        R: tokio::io::AsyncRead + Unpin,
        W: tokio::io::AsyncWrite + Unpin,
    {
        let mut active_attempts: BTreeSet<Id> = BTreeSet::new();
        let mut render_deadline: Option<tokio::time::Instant> = {
            let s = self.lock();
            s.runs
                .get(&run_id)
                .is_some_and(|r| !r.scheduler.held_by(owner).is_empty())
                .then(|| tokio::time::Instant::now() + Duration::from_secs(600))
        };
        let mut beat = tokio::time::interval(BEAT);
        beat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            let msg = tokio::select! {
                biased;
                _ = close.cancelled() => return Ok(()),
                _ = grant_cancel.cancelled() => {
                    let _ = ch.send_msg(&crate::mesh::MeshMsg::Cancel { run: run_id, attempt: None }).await;
                    return Ok(());
                }
                _ = cancel.cancelled() => {
                    let _ = ch.send_msg(&crate::mesh::MeshMsg::Cancel { run: run_id, attempt: None }).await;
                    return Ok(());
                }
                _ = async {
                    match render_deadline {
                        Some(d) => tokio::time::sleep_until(d).await,
                        None => std::future::pending().await,
                    }
                } => {
                    bail!("mesh render deadline exceeded");
                }
                _ = beat.tick() => {
                    let (still_live, renewed) = {
                        let mut s = self.lock();
                        let Some(r) = s.runs.get_mut(&run_id) else {
                            return Ok(());
                        };
                        if r.cancel.is_cancelled() || r.scheduler.complete() {
                            (false, Vec::new())
                        } else if render_deadline.is_some() {
                            let renewed = r.scheduler.renew_owner(owner, self.now());
                            (true, renewed)
                        } else {
                            (true, Vec::new())
                        }
                    };
                    if !still_live {
                        return Ok(());
                    }
                    for attempt in renewed {
                        ch.send_msg(&crate::mesh::MeshMsg::Renew {
                            attempt,
                            ttl_ms: LEASE_MS,
                        })
                        .await?;
                    }
                    continue;
                }
                msg = ch.recv_msg() => msg?,
            };
            match msg {
                crate::mesh::MeshMsg::Ping { nonce } => {
                    ch.send_msg(&crate::mesh::MeshMsg::Pong { nonce }).await?;
                }
                crate::mesh::MeshMsg::Pong { .. } => {}
                crate::mesh::MeshMsg::UpgradeDirect => {
                    return Ok(());
                }
                crate::mesh::MeshMsg::FlushFrame {
                    run,
                    attempt,
                    ordinal,
                    frame,
                    profile,
                    w,
                    h,
                    len,
                    sha256,
                    timing_ms,
                    outbox_remaining,
                    ..
                } => {
                    ensure!(run == run_id, "wrong mesh run");
                    let clamped_outbox =
                        outbox_remaining.min(crate::outbox::MAX_OUTBOX_ENTRIES as u32);
                    {
                        let mut s = self.lock();
                        if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                            p.outbox_frames = clamped_outbox;
                        }
                        self.0.changed.notify_waiters();
                    }
                    match self.classify_flush(peer, owner, run, attempt, ordinal, profile) {
                        crate::broker::FlushCheck::Discard(reason) => {
                            ch.send_msg(&crate::mesh::MeshMsg::FlushDiscard {
                                attempt,
                                ordinal,
                                reason_code: reason.code(),
                            })
                            .await?;
                        }
                        crate::broker::FlushCheck::AlreadyCommitted(done_hash) => {
                            ch.send_msg(&crate::mesh::MeshMsg::Committed {
                                attempt,
                                ordinal,
                                sha256: done_hash,
                            })
                            .await?;
                        }
                        crate::broker::FlushCheck::NeedBytes { unit, recipe } => {
                            ensure!(
                                unit.frame == frame
                                    && recipe.dimensions() == Some([w, h])
                                    && (1..=crate::wire::MAX_RESULT_BYTES).contains(&len),
                                "invalid mesh flush metadata"
                            );
                            if crate::endpoint::path(&relay_conn).0 != "direct" {
                                let traffic = Traffic {
                                    relay_bytes: relay_budget.clone(),
                                    ..Default::default()
                                };
                                traffic.charge_mesh_relay(len)?;
                            }
                            ch.send_msg(&crate::mesh::MeshMsg::NeedChunks { attempt, ordinal })
                                .await?;
                            let mut image = Vec::with_capacity(len.min(1 << 20) as usize);
                            let max_chunks = len.div_ceil(crate::mesh::MESH_CHUNK_BYTES as u64) + 1;
                            let mut chunks_seen = 0u64;
                            let transfer_deadline =
                                tokio::time::Instant::now() + Duration::from_secs(600);
                            while (image.len() as u64) < len {
                                let chunk_msg = tokio::select! {
                                    biased;
                                    _ = close.cancelled() => return Ok(()),
                                    _ = grant_cancel.cancelled() => {
                                        let _ = ch.send_msg(&crate::mesh::MeshMsg::Cancel { run: run_id, attempt: None }).await;
                                        return Ok(());
                                    }
                                    _ = cancel.cancelled() => {
                                        let _ = ch.send_msg(&crate::mesh::MeshMsg::Cancel { run: run_id, attempt: None }).await;
                                        return Ok(());
                                    }
                                    _ = tokio::time::sleep_until(transfer_deadline) => {
                                        bail!("mesh flush transfer timeout");
                                    }
                                    _ = beat.tick() => {
                                        let mut s = self.lock();
                                        if let Some(r) = s.runs.get_mut(&run_id) {
                                            r.scheduler.renew_owner(owner, self.now());
                                        }
                                        continue;
                                    }
                                    msg = ch.recv_msg() => msg?,
                                };
                                match chunk_msg {
                                    crate::mesh::MeshMsg::Ping { nonce } => {
                                        ch.send_msg(&crate::mesh::MeshMsg::Pong { nonce }).await?;
                                        continue;
                                    }
                                    crate::mesh::MeshMsg::Pong { .. } => continue,
                                    crate::mesh::MeshMsg::Chunk {
                                        attempt: a,
                                        ordinal: o,
                                        offset,
                                        data,
                                    } => {
                                        chunks_seen += 1;
                                        ensure!(
                                            chunks_seen <= max_chunks,
                                            "excessive mesh chunk count"
                                        );
                                        ensure!(
                                            a == attempt
                                                && o == ordinal
                                                && offset == image.len() as u64
                                                && (image.len() as u64)
                                                    .checked_add(data.len() as u64)
                                                    .is_some_and(|n| n <= len),
                                            "invalid mesh chunk offset/length"
                                        );
                                        image.extend_from_slice(&data);
                                    }
                                    other => bail!("expected mesh chunk, got {other:?}"),
                                }
                            }
                            let outcome = tokio::select! {
                                biased;
                                _ = grant_cancel.cancelled() => return Ok(()),
                                _ = close.cancelled() => return Ok(()),
                                res = self.commit_flush(run, owner, attempt, unit, sha256, image, timing_ms) => res?,
                            };
                            let digest = match outcome {
                                crate::broker::FlushCommit::Committed(h)
                                | crate::broker::FlushCommit::Duplicate(h) => h,
                                crate::broker::FlushCommit::StaleRejected => {
                                    active_attempts.remove(&attempt);
                                    render_deadline = if active_attempts.is_empty() {
                                        None
                                    } else {
                                        Some(tokio::time::Instant::now() + Duration::from_secs(600))
                                    };
                                    ch.send_msg(&crate::mesh::MeshMsg::FlushDiscard {
                                        attempt,
                                        ordinal,
                                        reason_code: Reason::StaleLease.code(),
                                    })
                                    .await?;
                                    continue;
                                }
                            };
                            let still_holding = {
                                let mut s = self.lock();
                                s.live.mesh_hop(owner.peer, *relay_peer.as_bytes(), len);
                                let holding = if let Some(r) = s.runs.get_mut(&run) {
                                    r.output += len;
                                    !r.scheduler.held_by(owner).is_empty()
                                } else {
                                    false
                                };
                                if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner)
                                {
                                    p.outbox_frames = clamped_outbox.saturating_sub(1);
                                }
                                self.0.changed.notify_waiters();
                                holding
                            };
                            render_deadline = if still_holding {
                                Some(tokio::time::Instant::now() + Duration::from_secs(600))
                            } else {
                                active_attempts.remove(&attempt);
                                None
                            };
                            ch.send_msg(&crate::mesh::MeshMsg::Committed {
                                attempt,
                                ordinal,
                                sha256: digest,
                            })
                            .await?;
                        }
                    }
                }
                crate::mesh::MeshMsg::RequestWork {
                    offer,
                    outbox_frames,
                } => {
                    let clamped_outbox =
                        outbox_frames.min(crate::outbox::MAX_OUTBOX_ENTRIES as u32);
                    let lease = {
                        let mut s = self.lock();
                        let now = self.now();
                        if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                            p.outbox_frames = clamped_outbox;
                        }
                        let lease = if grant_cancel.is_cancelled()
                            || s.runs.get(&run_id).is_none_or(|r| {
                                r.cancel.is_cancelled()
                                    || r.scheduler.complete()
                                    || r.slices.is_some()
                                    || !r.scheduler.held_by(owner).is_empty()
                                    || !self.allowed(&s, peer, owner, r)
                            }) {
                            None
                        } else {
                            let r = &s.runs[&run_id];
                            let lanes = r.lanes(&s);
                            let cohort = s.peers[&peer].cohort;
                            let needs_calibration = r.direct.is_none()
                                && !self.exact(cohort, r.spec.recipe.device)
                                && r.spec.calibration != ba_protocol::farm::Calibration::Off;
                            if needs_calibration {
                                None
                            } else {
                                let lease = {
                                    let r = s.runs.get_mut(&run_id).context("run closed")?;
                                    r.pull(owner, cohort.device, false, lanes, now)?
                                };
                                if lease.is_some()
                                    && let Some(p) =
                                        s.peers.get_mut(&peer).filter(|p| p.owner == owner)
                                {
                                    p.state = "reserved";
                                }
                                lease
                            }
                        };
                        self.0.changed.notify_waiters();
                        lease
                    };
                    if let Some(lease) = lease {
                        let units: Vec<crate::mesh::MeshUnit> =
                            lease.units.iter().copied().map(Into::into).collect();
                        active_attempts.insert(lease.attempt);
                        render_deadline =
                            Some(tokio::time::Instant::now() + Duration::from_secs(600));
                        ch.send_msg(&crate::mesh::MeshMsg::Lease {
                            run: run_id,
                            offer,
                            attempt: lease.attempt,
                            units,
                            ttl_ms: LEASE_MS,
                        })
                        .await?;
                    } else {
                        ch.send_msg(&crate::mesh::MeshMsg::Release { offer })
                            .await?;
                        return Ok(());
                    }
                }
                crate::mesh::MeshMsg::Started { attempt, profile } => {
                    let valid = self
                        .lock()
                        .peers
                        .get(&peer)
                        .is_some_and(|p| p.owner == owner && p.cohort.profile == profile);
                    ensure!(
                        valid && active_attempts.contains(&attempt),
                        "unexpected mesh started"
                    );
                }
                crate::mesh::MeshMsg::Yield { attempt, .. }
                | crate::mesh::MeshMsg::Failed { attempt, .. } => {
                    active_attempts.remove(&attempt);
                    let mut s = self.lock();
                    if let Some(r) = s.runs.get_mut(&run_id) {
                        r.release(owner);
                    }
                    if let Some(p) = s.peers.get_mut(&peer).filter(|p| p.owner == owner) {
                        p.state = "yielded";
                    }
                    self.0.changed.notify_waiters();
                    return Ok(());
                }
                other => bail!("unexpected mesh message: {other:?}"),
            }
        }
    }

    // Warming and Ready both follow outbox reconciliation. Reclaim any
    // unflushed lease in the same critical section that updates availability.
    fn credit(&self, peer: EndpointId, owner: Owner, ready: Option<bool>) -> Result<()> {
        let mut s = self.lock();
        if s.peers.get(&peer).is_none_or(|p| p.owner != owner) {
            bail!("fenced");
        }
        for run in s.runs.values_mut() {
            if !run.authority(owner).held_by(owner).is_empty() {
                run.release(owner);
            }
        }
        let p = s
            .peers
            .get_mut(&peer)
            .filter(|p| p.owner == owner)
            .context("fenced")?;
        p.outbox_frames = 0;
        p.meter.run = None;
        p.state = match ready {
            None => "warming",
            Some(true) => "idle",
            Some(false) => "yielded",
        };
        p.reason = (ready == Some(false)).then_some("local_priority");
        self.0.changed.notify_waiters();
        Ok(())
    }

    fn authorize(&self, s: &State, o: &Offer) -> Result<()> {
        let r = s.runs.get(&o.scope.run).context("run closed")?;
        ensure!(
            self.allowed(s, o.peer, o.owner, r)
                && r.bundle.digest == o.source
                && Arc::ptr_eq(&r.bundle.scene, &o.bundle.scene)
                && s.peers[&o.peer].cohort.device == o.bundle.manifest.recipe.device,
            "unauthorized"
        );
        Ok(())
    }

    async fn offer(&self, link: &mut Link, o: &mut Offer) -> Result<()> {
        // Only indexed tracks require an up-front reservation. Reissue a
        // fresh immutable projection for every physical slice (also probes).
        let Some(index) = o.slices.clone() else {
            return self.stage_and_lease(link, o, None).await;
        };
        let lease = o.reserved.take().context("unreserved slice")?;
        let attempt = lease.attempt;
        let units = lease.units.clone();
        let source = o.bundle.clone();
        let budget = Duration::from_millis(crate::transfer::staging_ms(source.manifest.len).into());
        let projection = tokio::task::spawn_blocking(move || index.project(&source, &units));
        o.bundle = transfer_with_renewal(
            async {
                tokio::select! {
                    result=projection=>result?,
                    _=link.conn.closed()=>bail!("disconnected"),
                }
            },
            || self.renew(o, attempt),
            budget,
        )
        .await?;
        self.stage_and_lease(link, o, Some(lease)).await
    }

    async fn grant(&self, link: &Link, o: &Offer) -> Result<bool> {
        if !matches!(
            link.conn.alpn(),
            crate::wire::SWARM_ALPN | crate::wire::METERED_ALPN | crate::wire::METERED_V2_ALPN
        ) {
            return Ok(false);
        }
        // Sign the first wave once every runnable sibling has had an
        // opportunity to join. Register before inspecting the roster to
        // avoid missing the final select() notification. A declined or
        // suspended lane cannot hold staging indefinitely.
        let until = tokio::time::Instant::now() + Duration::from_millis(500);
        loop {
            let changed = self.0.changed.notified();
            let waiting = {
                let s = self.lock();
                let run = s.runs.get(&o.scope.run).context("run closed")?;
                s.peers.iter().any(|(id, p)| {
                    p.route.is_some()
                        && matches!(p.state, "idle" | "warming")
                        && !run.declined.contains(&p.owner.peer)
                        && self.allowed(&s, *id, p.owner, run)
                })
            };
            if !waiting || tokio::time::timeout_at(until, changed).await.is_err() {
                break;
            }
        }
        let mut s = self.lock();
        self.authorize(&s, o)?;
        let run = &s.runs[&o.scope.run];
        let skip = if s.peers[&o.peer].route.is_none() {
            Some("no_route")
        } else if run.swarm.participants.len() < 2 {
            Some("no_sibling")
        } else if !run
            .swarm
            .participants
            .iter()
            .all(|(owner, addr)| self.allowed(&s, addr.id, *owner, run))
        {
            Some("ineligible_sibling")
        } else {
            None
        };
        if let Some(reason) = skip {
            let plan = &mut s.runs.get_mut(&o.scope.run).unwrap().swarm;
            if reason == "no_sibling" {
                plan.note_solo_stager(o.owner);
            }
            plan.skipped(reason);
            return Ok(false);
        }
        let producer = run
            .swarm
            .participants
            .values()
            .find(|a| {
                s.peers
                    .get(&a.id)
                    .is_some_and(|p| p.last_scene == Some(o.source))
            })
            .map(|a| a.id)
            .or_else(|| {
                run.swarm
                    .solo_stagers
                    .iter()
                    .find(|stager| {
                        **stager != o.owner && run.swarm.participants.contains_key(*stager)
                    })
                    .and_then(|stager| run.swarm.participants.get(stager).map(|a| a.id))
            });
        let manifest = crate::swarm::SeedManifest {
            chunks: &o.bundle.manifest.chunks,
            shared: o.bundle.view.as_ref().map(|v| v.shared),
            producer,
        };
        let key = s.trust.key();
        let run = s.runs.get_mut(&o.scope.run).unwrap();
        let granted = run
            .swarm
            .send(link, run.id, o.owner, manifest, &key, o.relay.clone())?;
        if !granted {
            run.swarm.skipped("grant_unavailable");
        }
        Ok(granted)
    }

    async fn stage_and_lease(
        &self,
        link: &mut Link,
        o: &mut Offer,
        mut reserved: Option<Lease>,
    ) -> Result<()> {
        let Scope { run, offer, .. } = o.scope;
        let (digest, descriptor_len, recipe_sha256, logical_bytes) = (
            o.bundle.digest,
            o.bundle.descriptor.len() as u64,
            o.bundle.manifest.recipe_hash(),
            o.bundle.manifest.len,
        );
        self.authorize(&self.lock(), o)?;
        let swarm = self.grant(link, o).await?;
        link.send(Message::Offer {
            run,
            offer,
            manifest_sha256: digest,
            manifest_len: descriptor_len,
            recipe_sha256,
            logical_bytes,
            expires_ms: crate::transfer::staging_ms(logical_bytes),
        })
        .await?;
        {
            let mut s = self.lock();
            if let Some(r) = s.runs.get_mut(&run) {
                r.swarm
                    .register_sender(run, o.owner, link.grant_sender(), o.relay.clone());
            }
        }
        let mut traffic = Traffic {
            relay_bytes: o.relay.clone(),
            #[cfg(feature = "test-hooks")]
            uplink: self.0.uplink.lock().unwrap().clone(),
            ..Default::default()
        };
        let budget = Duration::from_millis(crate::transfer::staging_ms(logical_bytes).into());
        let prepare = self.prepare(link, o, &mut traffic, swarm);
        let prepared = if let Some(lease) = &reserved {
            transfer_with_renewal(prepare, || self.renew(o, lease.attempt), budget).await?
        } else {
            timeout(budget, prepare).await??
        };
        if !prepared {
            return Ok(());
        }
        if o.calibrate {
            // In normal mode Home renders ordinal zero. In cloud-only mode with >= 2
            // cloud workers, the first cloud worker to finish staging becomes the
            // reference leader and renders ordinal zero while siblings cross-check it.
            let mut beat = tokio::time::interval(BEAT);
            loop {
                let changed = self.0.changed.notified();
                {
                    let mut state = self.lock();
                    if !state.runs.contains_key(&run) {
                        return Ok(());
                    }
                    self.authorize(&state, o)?;
                    let skips_home = state.runs[&run].skips_home();
                    if skips_home {
                        let leader_alive =
                            state.runs[&run].calibration_leader.is_some_and(|leader| {
                                !state.runs[&run].declined.contains(&leader)
                                    && state.peers.values().any(|p| {
                                        let peer_key = p.reconnecting_owner.unwrap_or(p.owner).peer;
                                        peer_key == leader
                                            && (p.conn.open()
                                                || (p.state == "reconnecting"
                                                    && !p.health_status.is_dead()))
                                    })
                            });
                        let r = state.runs.get_mut(&run).unwrap();
                        if r.scheduler.is_done(0) {
                            break;
                        }
                        if r.calibration_leader.is_none() || !leader_alive {
                            r.calibration_leader = Some(o.owner.peer);
                            o.calibrate = false;
                            break;
                        }
                        if r.calibration_leader == Some(o.owner.peer) {
                            o.calibrate = false;
                            break;
                        }
                    } else if state.runs[&run].local_count > 0 {
                        break;
                    }
                }
                tokio::select! {
                    _ = changed => (),
                    _ = beat.tick(), if reserved.is_some()=> {
                        if let Some(lease)=&reserved { self.renew(o,lease.attempt)?; }
                    }
                    _ = link.conn.closed() => bail!("peer disconnected before calibration"),
                }
            }
        }
        let can_pipeline = crate::wire::metered(link.conn.alpn()) && o.slices.is_none();
        let mut prefetched: Option<Lease> = None;
        loop {
            let (lease, already_sent) = match reserved.take() {
                Some(lease) => (lease, false),
                None => match prefetched.take() {
                    Some(lease) => (lease, true),
                    None => match self.take(o)? {
                        Some(lease) => (lease, false),
                        None => return Ok(()),
                    },
                },
            };
            if !already_sent {
                link.send(Message::Lease {
                    run,
                    offer,
                    lane: 0,
                    attempt: lease.attempt,
                    units: lease.units.clone(),
                    ttl_ms: LEASE_MS,
                })
                .await?;
            }
            let started = timeout(Duration::from_secs(15), link.recv()).await??.1;
            match started {
                Message::Started { attempt, profile }
                    if attempt == lease.attempt && profile == o.profile => {}
                Message::Yield { attempt, reason } if attempt == lease.attempt => {
                    self.release(o, reason, None);
                    return Ok(());
                }
                Message::Failed { attempt, reason } if attempt == lease.attempt => {
                    self.release(o, reason, None);
                    return Ok(());
                }
                Message::FailedDiagnostic {
                    attempt,
                    reason,
                    diagnostic,
                } if attempt == lease.attempt => {
                    self.release(o, reason, Some(&diagnostic));
                    return Ok(());
                }
                _ => bail!("expected start"),
            }
            for (idx, unit) in lease.units.iter().enumerate() {
                // Bounded 1-deep lease lookahead: when the worker is on the
                // final unit of its active lease, issue the next lease while
                // the GPU is still rendering so chunk transitions have < 1 ms bubble.
                if can_pipeline
                    && prefetched.is_none()
                    && idx + 1 == lease.units.len()
                    && let Some(next_lease) = self.take_prefetch(o)?
                {
                    link.send(Message::Lease {
                        run,
                        offer,
                        lane: 0,
                        attempt: next_lease.attempt,
                        units: next_lease.units.clone(),
                        ttl_ms: LEASE_MS,
                    })
                    .await?;
                    prefetched = Some(next_lease);
                }
                let ok = self
                    .receive_frame(
                        link,
                        o,
                        lease.attempt,
                        *unit,
                        &mut traffic,
                        prefetched.as_ref().map(|l| l.attempt),
                    )
                    .await?;
                if !ok {
                    return Ok(());
                }
            }
            if prefetched.is_none() {
                let s = self.lock();
                // A new offer gives another waiting run an opportunity.
                if s.order.len() > 1 || o.slices.is_some() {
                    return Ok(());
                }
            }
        }
    }

    fn take(&self, o: &Offer) -> Result<Option<Lease>> {
        let mut s = self.lock();
        if !s.runs.contains_key(&o.scope.run) {
            return Ok(None);
        }
        self.authorize(&s, o)?;
        let lanes = s.runs[&o.scope.run].lanes(&s);
        let r = s.runs.get_mut(&o.scope.run).context("run closed")?;
        let lease = r.pull(
            o.owner,
            o.bundle.manifest.recipe.device,
            o.calibrate,
            lanes,
            self.now(),
        )?;
        if lease.is_some() {
            let p = s.peers.get_mut(&o.peer).context("peer gone")?;
            p.state = "reserved";
        }
        self.0.changed.notify_waiters();
        Ok(lease)
    }

    fn take_prefetch(&self, o: &Offer) -> Result<Option<Lease>> {
        if self.is_upgrading() || o.slices.is_some() {
            return Ok(None);
        }
        let mut s = self.lock();
        if s.order.len() > 1 || !s.runs.contains_key(&o.scope.run) {
            return Ok(None);
        }
        self.authorize(&s, o)?;
        let run_ref = &s.runs[&o.scope.run];
        if run_ref.probing(o.owner) {
            return Ok(None);
        }
        let other_idle = s
            .peers
            .iter()
            .filter(|(id, p)| {
                **id != o.peer && p.state == "idle" && self.allowed(&s, **id, p.owner, run_ref)
            })
            .count();
        if !run_ref.scheduler.can_prefetch(o.owner, other_idle) {
            return Ok(None);
        }
        let lanes = run_ref.lanes(&s);
        let r = s.runs.get_mut(&o.scope.run).context("run closed")?;
        let lease = r.pull(
            o.owner,
            o.bundle.manifest.recipe.device,
            o.calibrate,
            lanes,
            self.now(),
        )?;
        if lease.is_some() {
            let p = s.peers.get_mut(&o.peer).context("peer gone")?;
            p.state = "reserved";
        }
        self.0.changed.notify_waiters();
        Ok(lease)
    }

    fn release(
        &self,
        o: &Offer,
        reason: Reason,
        diagnostic: Option<&crate::wire::RenderChildDiagnostic>,
    ) {
        let mut s = self.lock();
        if s.peers.get(&o.peer).is_none_or(|p| p.owner != o.owner) {
            return;
        }
        let code = match reason {
            Reason::LocalPriority => "local_priority",
            Reason::NoSandbox => "no_sandbox",
            Reason::CacheFull => "cache_full",
            Reason::RelayBudget => "relay_budget",
            Reason::Timeout => "worker_timeout",
            Reason::Invalid => "invalid_result",
            Reason::Cancelled => "cancelled",
            Reason::Revoked => "revoked",
            Reason::AbiMismatch => "abi_mismatch",
            Reason::Warming => "warming",
            Reason::AssetOutsideRoot => "asset_outside_root",
            Reason::LocalOnly => "local_only",
            Reason::StaleLease => "stale_lease_rejected",
            _ => "worker_render_failed",
        };
        let failure = crate::worker::render_refusal(reason, diagnostic);
        if let Some(r) = s.runs.get_mut(&o.scope.run) {
            if let Some(mut refusal) = failure.clone() {
                refusal["worker"] = o.peer.to_string().into();
                r.refusal = Some(refusal);
            } else {
                r.refusal.get_or_insert_with(
                    || serde_json::json!({"reason":code,"worker":o.peer.to_string()}),
                );
            }
            r.release(o.owner);
            // A single external child kill need not quarantine the broker.
            // Require normal warmup/admission again; a second crash, a pinned
            // render or a failed calibration still fails closed.
            let restart = reason == Reason::RenderCrash
                && diagnostic.is_some_and(|d| d.signal() == Some(9))
                && r.direct.is_none()
                && !r.probing(o.owner)
                && r.restarted.insert(o.owner.peer);
            if !restart && !matches!(reason, Reason::LocalPriority) {
                r.declined.insert(o.owner.peer);
            }
        }
        if let Some(p) = s.peers.get_mut(&o.peer) {
            p.state = "yielded";
            p.reason = Some(code);
            p.refusal = failure;
        }
        self.0.changed.notify_waiters();
    }

    /// Recheck authorization at each handoff, including a fetch queued
    /// before a revoke or epoch change.
    fn input<'a>(&self, o: &'a Offer, kind: Kind, index: u32) -> Result<&'a [u8]> {
        let mut state = self.lock();
        self.authorize(&state, o)?;
        let data = match kind {
            Kind::Manifest if index == 0 => Ok(o.bundle.descriptor.as_slice()),
            Kind::Input if o.bundle.view.is_some() => o
                .bundle
                .view
                .as_ref()
                .unwrap()
                .leaf(o.bundle.scene.as_ref().as_ref(), index as usize),
            Kind::Input => o
                .bundle
                .manifest
                .validated_chunk(index, o.bundle.scene.as_ref().as_ref()),
            _ => bail!("invalid offer input"),
        }?;
        // Charge at the authorized handoff even if the worker disappears
        // before Prepared. All transports use this same accounting boundary.
        state.runs.get_mut(&o.scope.run).context("closed")?.input += data.len() as u64;
        Ok(data)
    }

    fn prepared(&self, o: &Offer, input: u64, misses: u64, peers: u64) -> Result<()> {
        let mut s = self.lock();
        self.authorize(&s, o)?;
        let hits = o
            .bundle
            .manifest
            .len
            .checked_sub(misses)
            .and_then(|n| n.checked_sub(peers))
            .context("invalid inventory")?;
        let r = s.runs.get_mut(&o.scope.run).context("run closed")?;
        r.peer_bytes += peers;
        if let Some(view) = &o.bundle.view {
            r.sample_bytes += view.sample_bytes;
            r.max_sample_bytes = r.max_sample_bytes.max(view.sample_bytes);
        }
        r.hits += hits;
        let p = s.peers.get_mut(&o.peer).context("peer gone")?;
        p.input += input;
        p.peer_bytes += peers;
        p.hits += hits;
        // All projections of one source share the blend, indexes and
        // linked masters. Private samples are still priced per lease.
        p.last_scene = Some(o.source);
        Ok(())
    }

    async fn prepare(
        &self,
        link: &mut Link,
        o: &Offer,
        traffic: &mut Traffic,
        swarm: bool,
    ) -> Result<bool> {
        let mut peer_bytes = None;
        let metered = crate::wire::metered(link.conn.alpn());
        let mut cache = false;
        let mut seeded = 0u64;
        let mut fallbacks = BTreeSet::new();
        let mut descriptor = false;
        let mut sent = BTreeSet::new();
        let mut misses = 0;
        loop {
            let (seq, msg) = link.recv().await?;
            match msg {
                Message::Need {
                    offer,
                    kind,
                    indices,
                } if offer == o.scope.offer => {
                    // Validate the entire window before disclosing its first
                    // leaf. A single index remains a valid v1 request.
                    match kind {
                        Kind::Manifest if !descriptor && indices == [0] => descriptor = true,
                        Kind::Input if descriptor => {
                            ensure!(
                                indices.len() <= crate::transfer::INPUT_WINDOW
                                    && indices.iter().all(|&i| {
                                        (i as usize) < o.bundle.manifest.chunks.len()
                                            && sent.insert(i)
                                    }),
                                "invalid input window"
                            );
                        }
                        _ => bail!("unrequested input"),
                    }
                    traffic
                        .send_window(link, o.scope, kind, seq, &indices, |index| {
                            let data = self.input(o, kind, index)?;
                            if kind == Kind::Input {
                                misses += data.len() as u64;
                            }
                            let meter = (kind == Kind::Input).then(|| {
                                let slice = o
                                    .bundle
                                    .view
                                    .as_ref()
                                    .is_some_and(|v| index >= v.shared.0 && index < v.shared.1);
                                self.track(
                                    o.owner,
                                    if slice { "fluid_slice" } else { "scene_upload" },
                                    data.len() as u64,
                                )
                            });
                            Ok((data, meter))
                        })
                        .await?;
                }
                Message::Cache {
                    offer,
                    used,
                    budget,
                } if metered
                    && descriptor
                    && !cache
                    && offer == o.scope.offer
                    && used <= budget =>
                {
                    let mut s = self.lock();
                    self.authorize(&s, o)?;
                    let meter = &mut s.peers.get_mut(&o.peer).context("peer gone")?.meter;
                    meter.used = used;
                    meter.budget = budget;
                    cache = true;
                }
                Message::SeedFallback {
                    offer,
                    index,
                    reason,
                } if link.conn.alpn() == crate::wire::METERED_ALPN
                    && swarm
                    && descriptor
                    && offer == o.scope.offer
                    && peer_bytes.is_none() =>
                {
                    ensure!(
                        (index as usize) < o.bundle.manifest.chunks.len()
                            && !sent.contains(&index)
                            && fallbacks.insert(index),
                        "invalid fallback"
                    );
                    let mut s = self.lock();
                    self.authorize(&s, o)?;
                    let plan = &mut s.runs.get_mut(&o.scope.run).unwrap().swarm;
                    plan.skipped(reason.name());
                    if reason != crate::wire::SeedFailure::Grant {
                        plan.failed += 1;
                    }
                }
                Message::Seeded {
                    offer,
                    source,
                    index,
                    rtt_us,
                } if metered
                    && swarm
                    && descriptor
                    && offer == o.scope.offer
                    && peer_bytes.is_none() =>
                {
                    let chunk = o
                        .bundle
                        .manifest
                        .chunks
                        .get(index as usize)
                        .context("invalid leaf")?;
                    ensure!(
                        sent.insert(index) && !fallbacks.contains(&index) && source != o.owner.peer,
                        "duplicate or self seed"
                    );
                    let len = u64::from(chunk.len);
                    seeded += len;
                    let mut s = self.lock();
                    self.authorize(&s, o)?;
                    let plan = &mut s.runs.get_mut(&o.scope.run).unwrap().swarm;
                    let relayed = plan
                        .scope
                        .receipt(source, o.owner.peer, chunk.blake3)
                        .context("ungranted seed")?;
                    plan.succeeded += 1;
                    // A seeder may already have left. Never add a new identity
                    // on the strength of a worker-supplied observation.
                    if s.runs[&o.scope.run]
                        .swarm
                        .participants
                        .keys()
                        .any(|p| p.peer == source)
                    {
                        s.live.seed(source, o.owner.peer, len, rtt_us, relayed);
                    }
                }
                Message::PeerBytes { offer, bytes }
                    if swarm && descriptor && offer == o.scope.offer && peer_bytes.is_none() =>
                {
                    ensure!(!metered || bytes == seeded, "invalid seed count");
                    peer_bytes = Some(bytes);
                }
                Message::Prepared {
                    offer,
                    manifest_sha256,
                    observed_profile,
                } if descriptor
                    && offer == o.scope.offer
                    && manifest_sha256 == o.bundle.digest
                    && observed_profile == o.profile =>
                {
                    ensure!(
                        !metered || seeded == peer_bytes.unwrap_or_default(),
                        "missing seed count"
                    );
                    self.prepared(o, traffic.input, misses, peer_bytes.unwrap_or_default())?;
                    return Ok(true);
                }
                Message::Capacity {
                    offer,
                    quota,
                    required,
                    available,
                } if offer == o.scope.offer => {
                    let mut refusal = crate::worker::capacity_detail(quota, required, available);
                    refusal["worker"] = o.peer.to_string().into();
                    if let Some(r) = self.lock().runs.get_mut(&o.scope.run) {
                        r.refusal = Some(refusal);
                    }
                    self.release(o, Reason::CacheFull, None);
                    return Ok(false);
                }
                Message::Decline { offer, reason } if offer == o.scope.offer => {
                    self.release(o, reason, None);
                    return Ok(false);
                }
                _ => bail!("expected preparation"),
            }
        }
    }

    fn renew(&self, o: &Offer, attempt: Id) -> Result<()> {
        let mut s = self.lock();
        self.authorize(&s, o)?;
        let now = self.now();
        let r = s.runs.get_mut(&o.scope.run).context("closed")?;
        if r.authority_mut(o.owner).renew(o.owner, attempt, now) {
            return Ok(());
        }
        // Carbon [P1-RENEW]: if this sibling's 1-unit/final-unit lease was
        // emptied because a racing outbox flush superseded it via done_by_other,
        // keep the renewal alive until the sibling finishes & receives Committed.
        let mut has_units = false;
        let mut any_other = false;
        let mut all_done = !r.probing(o.owner);
        if all_done {
            for (&(_, ord), &(peer, _)) in
                r.issued_attempts.range((attempt, 0)..=(attempt, u32::MAX))
            {
                has_units = true;
                if peer != o.owner.peer || !r.scheduler.is_done(ord) {
                    all_done = false;
                    break;
                }
                if r.scheduler.done_by_other(ord, peer).is_some() {
                    any_other = true;
                }
            }
        }
        ensure!(has_units && all_done && any_other, "stale lease");
        Ok(())
    }

    async fn receive_frame(
        &self,
        link: &mut Link,
        o: &Offer,
        attempt: Id,
        unit: Unit,
        traffic: &mut Traffic,
        prefetched_attempt: Option<Id>,
    ) -> Result<bool> {
        let until = tokio::time::Instant::now() + Duration::from_secs(600);
        let mut beat = tokio::time::interval(BEAT);
        let message = loop {
            tokio::select! {
                _=tokio::time::sleep_until(until)=>bail!("render timeout"),
                _=beat.tick()=>{
                    self.renew(o, attempt)?;
                    link.send(Message::Renew{attempt,ttl_ms:LEASE_MS}).await?;
                    if let Some(pa) = prefetched_attempt {
                        self.renew(o, pa)?;
                        link.send(Message::Renew{attempt: pa, ttl_ms: LEASE_MS}).await?;
                    }
                }
                msg=link.recv()=>match msg?.1 {
                    Message::Yield{attempt:a,reason} if a==attempt=>{
                        self.release(o,reason,None);
                        return Ok(false);
                    }
                    Message::Failed{attempt:a,reason} if a==attempt=>{
                        self.release(o,reason,None);
                        return Ok(false);
                    }
                    Message::FailedDiagnostic{attempt:a,reason,diagnostic} if a==attempt=>{
                        self.release(o,reason,Some(&diagnostic));
                        return Ok(false);
                    }
                    Message::Progress{attempt:a,ordinal,..} if a==attempt && ordinal==unit.ordinal=>continue,
                    other=>break other,
                },
            }
        };
        let Message::Result {
            run,
            attempt: a,
            ordinal,
            profile,
            w,
            h,
            format: 1,
            len,
            sha256,
            chunk_table_root,
            timing_ms,
            warning_codes,
        } = message
        else {
            bail!("expected result")
        };
        let recipe = o.bundle.manifest.recipe;
        ensure!(
            run == o.scope.run
                && a == attempt
                && ordinal == unit.ordinal
                && profile == o.profile
                && recipe.dimensions() == Some([w, h])
                && (1..=crate::wire::MAX_RESULT_BYTES).contains(&len)
                && timing_ms <= 600_000
                && warning_codes.is_empty(),
            "invalid frame receipt"
        );
        let (early_ack, stale_result) = {
            let s = self.lock();
            self.authorize(&s, o)?;
            let r = &s.runs[&run];
            let raced_other = o.owner.is_home()
                && !r.probing(o.owner)
                && r.issued_attempts
                    .get(&(attempt, ordinal))
                    .is_some_and(|&(p, u)| p == o.owner.peer && u == unit)
                && r.scheduler.done_by_other(ordinal, o.owner.peer).is_some();
            if raced_other {
                (
                    matches!(
                        link.conn.alpn(),
                        crate::wire::SWARM_ALPN
                            | crate::wire::METERED_ALPN
                            | crate::wire::METERED_V2_ALPN
                    ),
                    false,
                )
            } else if r
                .authority(o.owner)
                .current(o.owner, attempt, ordinal, self.now())
            {
                (false, false)
            } else {
                let genuine = r
                    .issued_attempts
                    .get(&(attempt, ordinal))
                    .is_some_and(|&(p, u)| p == o.owner.peer && u == unit)
                    && r.scheduler
                        .stale_upload(o.owner, attempt, ordinal, self.now());
                ensure!(genuine, "stale result");
                (false, true)
            }
        };
        if stale_result {
            self.note_stale_upload(
                run,
                o.owner,
                attempt,
                ordinal,
                Some(unit.frame),
                "result_precheck",
            );
            bail!("stale_lease_rejected");
        }
        if early_ack {
            link.send(Message::Committed {
                attempt,
                ordinal,
                sha256,
            })
            .await?;
            return Ok(true);
        }
        let scope = o.scope.result(attempt, ordinal);
        let before = traffic.output;
        // One wall-clock budget for the descriptor and all output chunks,
        // independent of each stream's own timeout. Renew during reads too:
        // a single valid stream may outlast the entire lease.
        let transfer = async {
            let table = traffic
                .receive_result(link, scope, 0, Expected::Descriptor(chunk_table_root, None))
                .await?;
            let manifest = Manifest::decode(&table)?;
            ensure!(
                manifest.bsg1_ocio().is_none()
                    && manifest.sha256 == sha256
                    && manifest.len == len
                    && manifest.recipe == recipe,
                "wrong result table"
            );
            let mut download = self.track(o.owner, "frame_download", len);
            let mut image = Vec::new();
            let out_window = if crate::wire::metered(link.conn.alpn()) {
                crate::transfer::INPUT_WINDOW
            } else {
                1
            };
            let mut start = 0usize;
            while start < manifest.chunks.len() {
                self.renew(o, attempt)?;
                if let Some(pa) = prefetched_attempt {
                    let _ = self.renew(o, pa);
                }
                let end = (start + out_window).min(manifest.chunks.len());
                if end - start == 1 {
                    let data = traffic
                        .receive_result(
                            link,
                            scope,
                            start as u32,
                            Expected::Chunk(manifest.chunks[start]),
                        )
                        .await?;
                    download.advance(data.len() as u64);
                    image.extend_from_slice(&data);
                } else {
                    let parts = traffic
                        .receive_result_chunks(
                            link,
                            scope,
                            start as u32,
                            &manifest.chunks[start..end],
                        )
                        .await?;
                    for data in parts {
                        download.advance(data.len() as u64);
                        image.extend_from_slice(&data);
                    }
                }
                start = end;
            }
            tokio::task::spawn_blocking(move || {
                manifest.verify(&image)?;
                Ok::<_, anyhow::Error>(image)
            })
            .await?
        };
        let send_wire_renew = crate::wire::metered(link.conn.alpn());
        let image = transfer_with_renewal(
            transfer,
            || {
                self.renew(o, attempt)?;
                if send_wire_renew {
                    link.try_renew(attempt);
                }
                if let Some(pa) = prefetched_attempt {
                    let _ = self.renew(o, pa);
                    if send_wire_renew {
                        link.try_renew(pa);
                    }
                }
                Ok(())
            },
            Duration::from_secs(600),
        )
        .await?;
        let digest = transfer_with_renewal(
            self.commit(run, o.owner, attempt, unit, image, timing_ms),
            || {
                let _ = self.renew(o, attempt);
                if send_wire_renew {
                    link.try_renew(attempt);
                }
                if let Some(pa) = prefetched_attempt {
                    let _ = self.renew(o, pa);
                    if send_wire_renew {
                        link.try_renew(pa);
                    }
                }
                Ok(())
            },
            Duration::from_secs(600),
        )
        .await?;
        if let Some(r) = self.lock().runs.get_mut(&run) {
            r.output += traffic.output - before;
        }
        link.send(Message::Committed {
            attempt,
            ordinal,
            sha256: digest,
        })
        .await?;
        Ok(true)
    }
}

/// Only home extends the lease; traffic cannot reset the overall deadline.
async fn transfer_with_renewal<T>(
    work: impl Future<Output = Result<T>>,
    mut renew: impl FnMut() -> Result<()>,
    budget: Duration,
) -> Result<T> {
    let mut beat = tokio::time::interval(BEAT);
    let deadline = tokio::time::Instant::now() + budget;
    tokio::pin!(work);
    loop {
        tokio::select! {
            biased;
            _=tokio::time::sleep_until(deadline)=>bail!("transfer timeout"),
            _=beat.tick()=>renew()?,
            result=&mut work=>return result,
        }
    }
}

#[tokio::test]
async fn slow_chunks_renew_without_extending_the_transfer_budget() {
    let mut beats = 0;
    let stalled = std::future::pending::<Result<()>>();
    let err = transfer_with_renewal(
        stalled,
        || {
            beats += 1;
            Ok(())
        },
        BEAT * 2 + Duration::from_millis(200),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("transfer timeout"));
    assert!(beats >= 3);
}

#[test]
fn native_handshake_never_redeems_an_ephemeral_invite() -> Result<()> {
    use crate::trust::{Role, Trust};
    let root = tempfile::tempdir()?;
    let home = Home::new(
        Trust::open(&root.path().join("home"), Role::Home)?,
        root.path().join("jobs"),
        vec![Cohort {
            abi: [1; 32],
            profile: [2; 32],
            device: crate::Device::Cpu,
        }],
    )?
    .with_document_check(|_, _| true);
    let peer = iroh::SecretKey::generate().public();
    let addr = EndpointAddr::new(home.id()).with_ip_addr("127.0.0.1:3750".parse()?);
    let (_, ticket) = home.invite("film", [3; 16], addr, 600)?;
    let pair = crate::invite::pairing(&ticket, peer)?.message;
    assert!(!home.accepts_render(&home.lock(), peer, crate::wire::BSG1_ALPN));
    assert!(home.authenticate(peer, pair.clone(), vec![], true).is_err());
    assert!(home.authenticate(peer, pair, vec![], false)?.1.is_some());
    Ok(())
}
