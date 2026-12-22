//! In-memory render membership. A ticket buys a connection and a probe,
//! never a scene. Only a local, one-shot permit can put members on a run.
use super::{Access, Home, MAX_PEERS, MAX_RUNS, RunHandle, State};
use crate::{Hash, Id, Product, invite, random};
use anyhow::{Context, Result, ensure};
use ba_protocol::farm::RunSpec;
use iroh::{EndpointAddr, EndpointId};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};
use subtle::ConstantTimeEq;

const PERMIT_SECONDS: u64 = 120;

fn identifier(value: &str) -> Option<Id> {
    let mut id = [0; 16];
    if value.len() != 32 || value.bytes().any(|b| b.is_ascii_uppercase()) {
        return None;
    }
    hex::decode_to_slice(value, &mut id).ok()?;
    Some(id)
}

struct Window {
    issued: u64,
    start: Instant,
    lifetime: u64,
}

impl Window {
    fn live(&self, now: Instant, limit: u64) -> bool {
        let seconds = limit.min(self.lifetime);
        invite::now_unix()
            .checked_sub(self.issued)
            .is_some_and(|age| age < seconds)
            && now
                .checked_duration_since(self.start)
                .is_some_and(|age| age < Duration::from_secs(seconds))
    }
}

enum Binding {
    Pending(Hash),
    Paired(EndpointId),
    Rejected(&'static str),
}

struct Grant {
    name: String,
    document: Id,
    window: Window,
    binding: Binding,
}

impl Grant {
    fn peer(&self) -> Option<EndpointId> {
        match self.binding {
            Binding::Pending(_) | Binding::Rejected(_) => None,
            Binding::Paired(peer) => Some(peer),
        }
    }

    fn rejected(&self) -> Option<&'static str> {
        match self.binding {
            Binding::Rejected(reason) => Some(reason),
            Binding::Pending(_) | Binding::Paired(_) => None,
        }
    }

    fn live(&self, home: &Home) -> bool {
        let limit = match self.binding {
            Binding::Rejected(_) => return false,
            Binding::Pending(_) => invite::TTL_SECS,
            Binding::Paired(_) => self.window.lifetime,
        };
        self.window.live(home.now(), limit) && (home.0.document)(&self.name, self.document)
    }
}

/// Pin the *grant* as well as the key. A new invite redeemed by a former
/// participant cannot inherit that key's old permits, offers or attempts.
pub(super) struct Members {
    pub document: Id,
    peers: BTreeMap<EndpointId, Id>,
}

impl Members {
    pub(super) fn contains(&self, peer: EndpointId, invite: Id) -> bool {
        self.peers.get(&peer) == Some(&invite)
    }

    pub(super) fn peer_count(&self) -> usize {
        self.peers.len()
    }

    pub(super) fn effective_device(
        &self,
        s: &State,
        requested: crate::Device,
        skip_home: bool,
    ) -> crate::Device {
        if skip_home
            && requested == crate::Device::Cpu
            && let Some((&peer, _)) = self.peers.iter().next()
            && let Some(p) = s.peers.get(&peer)
            && p.cohort.device != crate::Device::Cpu
        {
            p.cohort.device
        } else {
            requested
        }
    }

    pub(super) fn ready(&self, home: &Home, s: &State, spec: &RunSpec, skip_home: bool) -> bool {
        let target_device = self.effective_device(s, spec.recipe.device, skip_home);
        self.peers.iter().all(|(&peer, &id)| {
            s.cloud.bound(home, peer, id)
                && s.peers.get(&peer).is_some_and(|p| {
                    p.cloud == Some(id)
                        && p.conn.open()
                        && p.state == "idle"
                        && home.matches_for_run(p.cohort, target_device, skip_home)
                })
        })
    }
}

struct Permit {
    window: Window,
    name: String,
    members: Members,
    skip_home: bool,
}

impl Permit {
    fn valid(&self, home: &Home, s: &State, spec: &RunSpec) -> bool {
        !(home.0.upgrading)()
            && self.name == spec.session
            && spec.recipe.product == Product::Sequence
            && (self.skip_home || spec.calibration != ba_protocol::farm::Calibration::Off)
            && !(self.skip_home
                && spec.calibration == ba_protocol::farm::Calibration::Strict
                && self.members.peers.len() < 2)
            && spec.worker.is_none()
            && self.window.live(home.now(), PERMIT_SECONDS)
            && self.members.ready(home, s, spec, self.skip_home)
    }
}

#[derive(Default)]
pub(super) struct Pool {
    grants: BTreeMap<Id, Grant>,
    permits: BTreeMap<Id, Permit>,
}

impl Pool {
    pub(super) fn reserved(&self, peer: EndpointId) -> bool {
        self.grants.values().any(|g| g.peer() == Some(peer))
    }

    pub(super) fn active(&self, home: &Home) -> bool {
        self.grants.values().any(|g| g.live(home))
    }

    pub(super) fn bound(&self, home: &Home, peer: EndpointId, id: Id) -> bool {
        self.grants
            .get(&id)
            .is_some_and(|g| g.peer() == Some(peer) && g.live(home))
    }

    pub(super) fn peer_for_invite(&self, value: &str) -> Option<EndpointId> {
        let id = identifier(value)?;
        self.grants.get(&id)?.peer()
    }

    /// The live lane count and its configured hourly ceiling. A stale ledger
    /// observation must not resurrect a revoked grant, and a lost lane must
    /// stop contributing to both figures before its liability is settled.
    /// Accounting and headroom still use the full ledger in Costs.
    pub(super) fn reject(&mut self, id: Id, reason: &'static str) {
        if let Some(grant) = self.grants.get_mut(&id) {
            if let Some(peer) = grant.peer() {
                self.permits.retain(|_, p| !p.members.contains(peer, id));
            }
            grant.binding = Binding::Rejected(reason);
        }
    }

    pub(super) fn active_rates(&self, s: &State, costs: &super::telemetry::Costs) -> (u32, u64) {
        let mut pods = 0u32;
        let mut hourly = 0u64;
        for (id, grant) in &self.grants {
            if grant.rejected().is_some() {
                continue;
            }
            let Some(pod) = costs.pods.get(&hex::encode(id)) else {
                continue;
            };
            if pod.retiring {
                continue;
            }
            if let Some(peer) = grant.peer() {
                let Some(p) = s.peers.get(&peer) else {
                    continue;
                };
                if p.cloud != Some(*id)
                    || p.health_status.is_dead()
                    || !(p.conn.open() || p.state == "reconnecting")
                {
                    continue;
                }
            }
            pods = pods.saturating_add(1);
            hourly = hourly.saturating_add(pod.hourly);
        }
        (pods, hourly)
    }
}

impl State {
    pub(crate) fn reject_cloud_grant(&mut self, id: Id, reason: &'static str) {
        self.cloud.reject(id, reason);
    }

    pub(super) fn revoke_cloud(&mut self, value: &str) -> bool {
        let Some(id) = identifier(value) else {
            return false;
        };
        self.remove_grant(id)
    }

    pub(super) fn remove_grant(&mut self, id: Id) -> bool {
        let Some(grant) = self.cloud.grants.remove(&id) else {
            return false;
        };
        if let Some(peer) = grant.peer() {
            self.cloud
                .permits
                .retain(|_, p| !p.members.contains(peer, id));
            // Also fence a Pair that was consumed before Caps arrived.
            self.trust.channels.revoke(peer);
            self.fence(peer, 2, b"revoked");
        }
        true
    }
}

impl Home {
    /// A document incarnation is independent of the LAN named grant index.
    /// Without an authoritative supervisor callback cloud access stays shut.
    pub fn with_document_check(
        mut self,
        check: impl Fn(&str, Id) -> bool + Send + Sync + 'static,
    ) -> Self {
        std::sync::Arc::get_mut(&mut self.0)
            .expect("configure before sharing")
            .document = Box::new(check);
        self
    }

    pub fn invite(
        &self,
        name: &str,
        document: Id,
        addr: EndpointAddr,
        lifetime_s: u64,
    ) -> Result<(String, String)> {
        let mut s = self.lock();
        ensure!(
            !(self.0.upgrading)()
                && s.trust.is_home()
                && (1..=64).contains(&name.len())
                && name.as_bytes()[0].is_ascii_alphanumeric()
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
                && (self.0.document)(name, document),
            "cloud invitation unavailable"
        );
        if s.cloud.grants.len() >= MAX_PEERS
            && let Some(evict) = s
                .cloud
                .grants
                .iter()
                .find_map(|(&id, g)| g.rejected().map(|_| id))
        {
            s.cloud.grants.remove(&evict);
        }
        ensure!(s.cloud.grants.len() < MAX_PEERS, "cloud pool full");
        let start = self.now();
        let ticket = invite::cloud::issue(&s.trust.key(), addr, name, document, lifetime_s)?;
        ensure!(
            !s.cloud.grants.contains_key(&ticket.id),
            "duplicate invitation"
        );
        s.cloud.grants.insert(
            ticket.id,
            Grant {
                name: name.to_owned(),
                document,
                window: Window {
                    issued: ticket.issued,
                    start,
                    lifetime: lifetime_s,
                },
                binding: Binding::Pending(ticket.digest),
            },
        );
        Ok((hex::encode(ticket.id), ticket.encoded))
    }

    pub fn invite_state(&self, id: &str) -> &'static str {
        let s = self.lock();
        let Some(grant) = identifier(id)
            .and_then(|id| s.cloud.grants.get(&id))
            .filter(|grant| grant.live(self))
        else {
            return "gone";
        };
        match grant.peer().and_then(|peer| s.peers.get(&peer)) {
            Some(p) if p.state == "reconnecting" => "reconnecting",
            // A new transport epoch may still be flushing the old epoch's
            // receipts or rendering rebound work before advertising Ready.
            Some(p) if p.conn.open() => {
                if matches!(p.state, "staging" | "reserved")
                    || p.outbox_frames != 0
                    || s.assignments().contains_key(&p.owner)
                {
                    "busy"
                } else if p.state == "idle" {
                    "idle"
                } else {
                    "pending"
                }
            }
            _ => "pending",
        }
    }

    /// Terminal rejection reason recorded for a disposable cloud invitation
    /// (for example `"abi_mismatch"` when an incompatible worker image paired).
    pub fn invite_rejection(&self, id: &str) -> Option<&'static str> {
        let s = self.lock();
        identifier(id)
            .and_then(|id| s.cloud.grants.get(&id))
            .and_then(Grant::rejected)
    }

    /// Called by the broker timer. Per-handoff checks do not rely on the
    /// timer firing promptly: the windows and document are checked there too.
    pub fn expire_invites(&self) {
        let mut s = self.lock();
        s.cloud
            .permits
            .retain(|_, p| p.window.live(self.now(), PERMIT_SECONDS));
        let expired: Vec<_> = s
            .cloud
            .grants
            .iter()
            .filter_map(|(&id, g)| {
                let keep_rejection = g.rejected().is_some()
                    && g.window.live(self.now(), invite::TTL_SECS)
                    && (self.0.document)(&g.name, g.document);
                (!g.live(self) && !keep_rejection).then_some(id)
            })
            .collect();
        if !expired.is_empty() {
            for id in expired {
                s.remove_grant(id);
            }
            self.0.changed.notify_waiters();
        }
    }

    pub(crate) fn can_handshake(&self, s: &State, peer: EndpointId) -> bool {
        s.trust.admitted(peer)
            || s.trust.pending(peer)
            || s.cloud.grants.values().any(|g| {
                (matches!(g.binding, Binding::Pending(_)) || g.peer() == Some(peer)) && g.live(self)
            })
    }

    /// Dispatch by invitation ID, never by retrying another form of auth
    /// after a failed proof. Pair and Resume share the broker's lease lock.
    pub(crate) fn pair(
        &self,
        s: &mut State,
        peer: EndpointId,
        id: Id,
        nonce: Hash,
    ) -> Result<Option<Id>> {
        ensure!(!s.cloud.reserved(peer), "already paired");
        let Some(grant) = s.cloud.grants.get_mut(&id) else {
            s.trust.redeem(peer, id, nonce)?;
            return Ok(None);
        };
        ensure!(
            s.trust.may_bind_cloud(peer) && grant.live(self),
            "pairing refused"
        );
        let Binding::Pending(expected) = &grant.binding else {
            anyhow::bail!("invitation consumed");
        };
        ensure!(
            bool::from(expected.ct_eq(&invite::cloud::digest(id, nonce))),
            "pairing refused"
        );
        grant.binding = Binding::Paired(peer);
        Ok(Some(id))
    }

    pub(crate) fn resume(&self, s: &State, peer: EndpointId) -> Result<Option<Id>> {
        if s.trust.admitted(peer) {
            return Ok(None);
        }
        let id = s
            .cloud
            .grants
            .iter()
            .find_map(|(&id, g)| (g.peer() == Some(peer) && g.live(self)).then_some(id))
            .context("no grant")?;
        Ok(Some(id))
    }

    pub fn permit(&self, name: &str, document: Id, invites: &[String]) -> Result<String> {
        self.permit_with_options(name, document, invites, false)
    }

    pub fn permit_with_options(
        &self,
        name: &str,
        document: Id,
        invites: &[String],
        skip_home: bool,
    ) -> Result<String> {
        let mut s = self.lock();
        ensure!(
            !(self.0.upgrading)()
                && (1..=MAX_PEERS).contains(&invites.len())
                && s.cloud.permits.len() < MAX_RUNS,
            "cloud permit unavailable"
        );
        let mut peers = BTreeMap::new();
        for value in invites {
            let id = identifier(value).context("invalid invite id")?;
            let grant = s.cloud.grants.get(&id).context("no grant")?;
            let peer = grant.peer().context("worker not paired")?;
            ensure!(
                grant.name == name
                    && grant.document == document
                    && grant.live(self)
                    && s.peers.get(&peer).is_some_and(|p| {
                        p.cloud == Some(id) && p.conn.open() && p.state == "idle"
                    }),
                "worker not available for this document"
            );
            ensure!(peers.insert(peer, id).is_none(), "duplicate worker");
        }
        let id = random();
        ensure!(!s.cloud.permits.contains_key(&id), "duplicate permit");
        s.cloud.permits.insert(
            id,
            Permit {
                name: name.to_owned(),
                members: Members { document, peers },
                skip_home,
                window: Window {
                    issued: invite::now_unix(),
                    start: self.now(),
                    lifetime: PERMIT_SECONDS,
                },
            },
        );
        Ok(hex::encode(id))
    }

    pub fn permit_skips_home(&self, permit: &str) -> bool {
        let s = self.lock();
        identifier(permit)
            .and_then(|id| s.cloud.permits.get(&id))
            .is_some_and(|p| p.skip_home)
    }

    pub fn can_start_cloud(&self, name: &str, permit: &str, spec: &RunSpec) -> bool {
        let s = self.lock();
        name == spec.session
            && identifier(permit)
                .and_then(|id| s.cloud.permits.get(&id))
                .is_some_and(|p| p.valid(self, &s, spec))
    }

    pub fn start_cloud_bytes(
        &self,
        mut spec: RunSpec,
        generation: Option<Id>,
        permit: &str,
        scene: impl AsRef<[u8]> + Send + Sync + 'static,
    ) -> Result<Option<RunHandle>> {
        let (members, skip_home) = {
            let mut s = self.lock();
            let Some(p) = identifier(permit).and_then(|id| s.cloud.permits.remove(&id)) else {
                return Ok(None);
            };
            if !p.valid(self, &s, &spec) {
                return Ok(None);
            }
            spec.recipe.device = p
                .members
                .effective_device(&s, spec.recipe.device, p.skip_home);
            (p.members, p.skip_home)
        };
        let access = Access {
            lan: generation,
            cloud: Some(members),
            skip_home,
        };
        self.start_scoped(spec, access, scene)
    }

    pub fn start_cloud_stream(
        &self,
        mut spec: RunSpec,
        generation: Option<Id>,
        permit: &str,
        size: u64,
        source: impl std::io::Read,
    ) -> Result<Option<RunHandle>> {
        // Consume before reading any bytes, including on an interrupted upload.
        // An operation ID cannot be used to stage two competing scenes.
        let (members, skip_home) = {
            let mut s = self.lock();
            let Some(p) = identifier(permit).and_then(|id| s.cloud.permits.remove(&id)) else {
                return Ok(None);
            };
            if !p.valid(self, &s, &spec) {
                return Ok(None);
            }
            spec.recipe.device = p
                .members
                .effective_device(&s, spec.recipe.device, p.skip_home);
            (p.members, p.skip_home)
        };
        let access = Access {
            lan: generation,
            cloud: Some(members),
            skip_home,
        };
        self.start_scoped(spec, access, self.read_scene(size, source)?)
    }
}

#[cfg(test)]
mod tests;
