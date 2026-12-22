//! The home broker is the only authority over a run. The trust record, peer
//! epochs, scheduling transitions and the final durable receipt share a fence.
//! No application-visible task or destination crosses this boundary.
use crate::{
    CancellationToken, Device, Hash, Id, Unit,
    health::{
        self, DEFAULT_DISCONNECT_GRACE_SECS, HEALTH_PROBE_INTERVAL, HEALTH_PROBE_TIMEOUT,
        HealthProbe, HealthQuery, HealthStatus,
    },
    invite::Invite,
    journal::{Journal, Receipt},
    leases::{Lease, Owner, attempt_prefix, attempt_sequence},
    manifest::Manifest,
    png, random,
    scheduler::Scheduler,
    sha256,
    transfer::MAX_SCENE,
    trust::Trust,
};
use anyhow::{Context, Result, bail, ensure};
use ba_protocol::farm::RunSpec;
use iroh::{EndpointAddr, EndpointId, endpoint::Connection};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard},
    time::{Duration, Instant},
};
use tokio::sync::{Notify, Semaphore};

mod cloud;
pub mod telemetry;

/// A release/build fence and a separately certified render cohort.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cohort {
    pub abi: Hash,
    pub profile: Hash,
    pub device: Device,
}

impl Cohort {
    /// This reserved profile can participate only as a mixed GPU lane.
    pub const UNKNOWN_GPU: Hash = [0xff; 32];

    fn exact(self, other: Self) -> bool {
        self == other && self.profile != Self::UNKNOWN_GPU
    }

    pub fn valid(&self) -> bool {
        self.abi != [0; 32] && self.profile != [0; 32]
    }
}

#[test]
fn unknown_adapters_cannot_match_even_each_other() {
    let unknown = Cohort {
        abi: [1; 32],
        profile: Cohort::UNKNOWN_GPU,
        device: Device::Optix,
    };
    let root = tempfile::tempdir().unwrap();
    let trust = Trust::open(&root.path().join("home"), crate::trust::Role::Home).unwrap();
    let home = Home::new(trust, root.path().join("runs"), vec![unknown]).unwrap();
    assert!(!home.exact(unknown, Device::Optix));
    assert!(!home.matches(unknown, Device::Optix));
    let mixed = home.with_mixed_gpu_profiles(true);
    assert!(mixed.matches(unknown, Device::Optix));
    assert!(!mixed.exact(unknown, Device::Optix));
}

const LOCAL: Owner = Owner::HOME;
const MAX_RUNS: usize = 16;
use ba_protocol::farm::MAX_PEERS;
const HISTORY: usize = 8;
const RETIRED_RUNS: usize = 32;

pub(crate) struct Bundle {
    pub view: Option<Arc<crate::slices::View>>,
    pub scene: Arc<dyn AsRef<[u8]> + Send + Sync>,
    pub manifest: Manifest,
    pub descriptor: Vec<u8>,
    pub digest: Hash,
}

impl Bundle {
    pub fn for_device(self: &Arc<Self>, device: Device) -> Result<Arc<Self>> {
        if device == self.manifest.recipe.device {
            return Ok(self.clone());
        }
        let mut manifest = self.manifest.clone();
        manifest.recipe.device = device;
        let descriptor = manifest.encode()?;
        Ok(Arc::new(Self {
            scene: self.scene.clone(),
            view: self.view.clone(),
            manifest,
            digest: sha256(&descriptor),
            descriptor,
        }))
    }
}

struct Probe {
    slot: u32,
    device: Device,
    scheduler: Scheduler,
    metrics: Option<png::Metrics>,
}

/// Never wait on this per-run disk lock while holding the broker lock.
/// An in-progress blocking read/write keeps the files alive after cancellation.
struct RunJournal(Mutex<Option<Journal>>);

impl RunJournal {
    fn access<T>(&self, f: impl FnOnce(&mut Journal) -> Result<T>) -> Result<T> {
        let mut journal = self.0.lock().expect("run journal poisoned");
        f(journal.as_mut().expect("live journal"))
    }
}

impl Drop for RunJournal {
    fn drop(&mut self) {
        if let Some(journal) = self.0.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = journal.cleanup();
        }
    }
}

/// A run whose frames are durably committed but whose public invocation has not yet published
/// them to its destination cannot report completion. Absent for direct broker runs that never
/// opted into publication tracking. Dropping or failing a pending run fails closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Publication {
    Pending,
    Published,
    Failed,
}

/// The optional durable name and the ephemeral document are independent
/// authorities. At least one must be present, including on a cloud-only run.
struct Access {
    lan: Option<Id>,
    cloud: Option<cloud::Members>,
    skip_home: bool,
}

impl Access {
    fn current(&self, home: &Home, session: &str) -> bool {
        self.lan.is_none_or(|id| (home.0.check)(session, id))
            && self
                .cloud
                .as_ref()
                .is_none_or(|m| (home.0.document)(session, m.document))
    }

    fn includes(&self, peer: EndpointId, grant: Option<Id>) -> bool {
        match grant {
            Some(id) => self.cloud.as_ref().is_some_and(|m| m.contains(peer, id)),
            None => self.lan.is_some(),
        }
    }

    fn lanes(&self, s: &State) -> usize {
        let remote = s
            .peers
            .iter()
            .filter(|(id, p)| self.includes(**id, p.cloud))
            .count();
        if self.skip_home {
            remote.max(1)
        } else {
            1 + remote
        }
    }
}

pub(crate) struct Run {
    pub id: Id,
    access: Access,
    identities: BTreeMap<Hash, telemetry::Identity>,
    pub spec: RunSpec,
    scene_label: String,
    /// Pin both the authenticated endpoint and this connection epoch.
    pub direct: Option<Owner>,
    pub bundle: Arc<Bundle>,
    pub slices: Option<Arc<crate::slices::Index>>,
    pub swarm: crate::swarm::Plan,
    pub peer_bytes: u64,
    pub sample_bytes: u64,
    pub max_sample_bytes: u64,
    pub scheduler: Scheduler,
    pub cancel: CancellationToken,
    pub declined: BTreeSet<Hash>,
    pub restarted: BTreeSet<Hash>,
    pub refusal: Option<Value>,
    last_committed: Option<i32>,
    pub input: u64,
    pub hits: u64,
    pub output: u64,
    pub relay: Arc<std::sync::atomic::AtomicU64>,
    publication: Option<Publication>,
    journal: Arc<RunJournal>,
    receipts: VecDeque<(u32, u64)>,
    pub local_count: u32,
    pub calibration_leader: Option<Hash>,
    probes: BTreeMap<Owner, Probe>,
    next_probe_slot: u32,
    mixed: Option<Device>,
    trace: VecDeque<Value>,
    /// Exact count of genuine older/superseded lease uploads rejected here.
    pub stale_rejections: u64,
    pub started: Instant,
    contributors: BTreeMap<Hash, u32>,
    /// Every `(attempt, ordinal)` issued by Home in this run, mapped to its
    /// authorized peer key and unit so reconnect outbox flushes stay verifiable.
    pub issued_attempts: BTreeMap<(Id, u32), (Hash, Unit)>,
}

impl Run {
    pub(crate) fn lanes(&self, s: &State) -> usize {
        self.access.lanes(s)
    }

    pub(crate) fn skips_home(&self) -> bool {
        self.access.skip_home
    }

    pub(crate) fn remote_peer_count(&self, s: &State) -> usize {
        if let Some(cloud) = &self.access.cloud {
            cloud.peer_count()
        } else {
            s.peers
                .iter()
                .filter(|(id, p)| {
                    !self.declined.contains(&p.owner.peer) && self.access.includes(**id, p.cloud)
                })
                .count()
        }
    }

    pub(crate) fn includes_peer(&self, peer: EndpointId, grant: Option<Id>) -> bool {
        self.access.includes(peer, grant)
    }

    pub(crate) fn access_current(&self, home: &Home) -> bool {
        self.access.current(home, &self.spec.session)
    }

    /// Terminal success requires both every frame commit and, when tracked, publication.
    fn completed(&self) -> bool {
        self.scheduler.complete() && matches!(self.publication, None | Some(Publication::Published))
    }

    pub(crate) fn stage(&self) -> &'static str {
        match self.publication {
            Some(Publication::Failed) => "failed",
            Some(Publication::Pending) if self.scheduler.complete() => {
                if self.cancel.is_cancelled() {
                    "cancelled"
                } else {
                    "publishing"
                }
            }
            _ if self.scheduler.complete() => "complete",
            _ if self.cancel.is_cancelled() => "cancelled",
            _ => "render",
        }
    }

    pub(crate) fn lan_grant(&self) -> Option<Id> {
        self.access.lan
    }

    pub(crate) fn drop_probe(&mut self, owner: Owner) {
        if self.probing(owner) {
            self.probes.remove(&owner);
        }
    }

    /// Each new negotiated profile first computes the *same* reference
    /// ordinal as home. Its receipt is durable but in a disjoint journal
    /// namespace. It never advances public progress or replaces home pixels.
    pub(crate) fn pull(
        &mut self,
        owner: Owner,
        device: Device,
        calibrate: bool,
        lanes: usize,
        now: Instant,
    ) -> Result<Option<Lease>> {
        if self.declined.contains(&owner.peer) || !self.scheduler.can_delegate() {
            return Ok(None);
        }
        if calibrate {
            if !self.probes.contains_key(&owner) {
                ensure!(
                    self.probes.len() < MAX_PEERS,
                    "too many calibration attempts"
                );
                let slot = u32::MAX - self.next_probe_slot;
                self.next_probe_slot = self.next_probe_slot.saturating_add(1);
                self.probes.insert(
                    owner,
                    Probe {
                        slot,
                        device,
                        scheduler: Scheduler::new(&self.spec.frames[..1], 1)?,
                        metrics: None,
                    },
                );
            }
            let probe = self.probes.get_mut(&owner).context("missing calibration")?;
            match probe.metrics {
                None => return Ok(probe.scheduler.pull(owner, 1, now)),
                Some(m) if !m.passes(self.spec.calibration) => return Ok(None),
                Some(_) => {}
            }
        }
        let lease = self.scheduler.pull_remote(owner, lanes, now);
        if let Some(ref l) = lease {
            self.record_issued(owner, l);
        }
        Ok(lease)
    }

    pub(crate) fn record_issued(&mut self, owner: Owner, lease: &Lease) {
        if self.issued_attempts.len() + lease.units.len() > 100_000 {
            let sched = &self.scheduler;
            self.issued_attempts
                .retain(|&(_, ord), _| !sched.is_done(ord));
        }
        for unit in &lease.units {
            self.issued_attempts
                .insert((lease.attempt, unit.ordinal), (owner.peer, *unit));
        }
    }

    pub(crate) fn probing(&self, owner: Owner) -> bool {
        self.probes.get(&owner).is_some_and(|p| p.metrics.is_none())
    }

    /// A yielded probe can retry until its own budget is spent. Fence
    /// the peer for this run before it advertises credit again, even on
    /// a new connection. The main frame queue still belongs to all lanes.
    pub(crate) fn release(&mut self, owner: Owner) {
        let probing = self.probing(owner);
        let scheduler = self.authority_mut(owner);
        scheduler.release(owner);
        if probing && scheduler.failed() {
            self.declined.insert(owner.peer);
        }
    }

    pub(crate) fn authority(&self, owner: Owner) -> &Scheduler {
        match self.probes.get(&owner) {
            Some(p) if p.metrics.is_none() => &p.scheduler,
            _ => &self.scheduler,
        }
    }
    pub(crate) fn authority_mut(&mut self, owner: Owner) -> &mut Scheduler {
        match self.probes.get_mut(&owner) {
            Some(p) if p.metrics.is_none() => &mut p.scheduler,
            _ => &mut self.scheduler,
        }
    }

    fn unit(&self, ordinal: u32) -> Unit {
        Unit {
            ordinal,
            frame: self.spec.frames[ordinal as usize],
            recipe_index: 0,
        }
    }

    fn summary(&self) -> Value {
        let probes:Vec<_>=self.probes.iter().filter_map(|(owner,p)| p.metrics.map(|m|json!({
            "worker":hex::encode(owner.peer),"reference_device":self.spec.recipe.device.backend(),
            "device":p.device.backend(),"frame":self.spec.frames[0],"mae_milli":m.mae_milli,"max":m.max,
            "p99_99":m.p99_99,"outliers_gt32":m.outliers_gt32,"accepted":m.passes(self.spec.calibration)
        }))).collect();
        let lanes: Vec<_> = self
            .contributors
            .iter()
            .map(|(peer, count)| {
                json!({
                    "id":hex::encode(peer),"verified":count
                })
            })
            .collect();
        json!({
            "session":self.spec.session, "job":self.spec.job,
            "stage":self.stage(),
            "verified":self.scheduler.verified(), "total":self.spec.frames.len(),
            "in_flight":self.scheduler.in_flight(), "retries":self.scheduler.retries(),
            "stale_rejections":self.stale_rejections,
            "p2p_attempted":self.swarm.succeeded+self.swarm.failed,
            "p2p_succeeded":self.swarm.succeeded,
            "p2p_fallback_reasons":self.swarm.reasons,
            "p2p_saved_bytes":self.peer_bytes,"home_bytes_sent":self.input,"peer_bytes_transferred":self.peer_bytes,"fluid_sample_bytes":self.sample_bytes,"max_fluid_slice_bytes":self.max_sample_bytes,
            "input_bytes_sent":self.input, "cache_hit_bytes":self.hits,
            "output_bytes":self.output, "eta_s":self.scheduler.eta_s(),
            "relay_bytes":self.relay.load(std::sync::atomic::Ordering::Relaxed),
            "ineligibility":self.refusal, "last_committed_frame":self.last_committed,
            "home_frames":self.local_count,"skip_home":self.access.skip_home,"lanes":lanes,
            "cycles":self.mixed.filter(|_|self.direct.is_some()||self.access.skip_home).unwrap_or(self.spec.recipe.device).backend(),
            "calibration":probes,
            "calibration_mode":if self.direct.is_some() {
                Some("single_worker")
            } else if self.access.skip_home {
                Some(if self.spec.calibration == ba_protocol::farm::Calibration::Off {
                    "off"
                } else if !self.probes.is_empty() || self.calibration_leader.is_some() {
                    "cloud_crosscheck"
                } else {
                    "cloud_single"
                })
            } else {
                None
            },
            "farm_calibration":self.spec.calibration,
            "provenance":self.trace,
        })
    }
}

/// A live connection provides path observations and an EOF/revocation
/// fence. Only Tear can drive those events in a deterministic order.
pub(crate) enum PeerLink {
    Quic(Connection),
    Mesh {
        close: CancellationToken,
        relay: EndpointId,
    },
    Disconnected,
    #[cfg(feature = "test-hooks")]
    Controlled,
}

impl PeerLink {
    pub fn path(&self) -> (&'static str, Option<Duration>) {
        match self {
            Self::Quic(conn) => crate::endpoint::path(conn),
            Self::Mesh { .. } => ("mesh_hop", None),
            Self::Disconnected => ("disconnected", None),
            #[cfg(feature = "test-hooks")]
            Self::Controlled => ("direct", Some(Duration::ZERO)),
        }
    }

    pub(crate) fn open(&self) -> bool {
        match self {
            Self::Quic(conn) => conn.close_reason().is_none(),
            Self::Mesh { close, .. } => !close.is_cancelled(),
            Self::Disconnected => false,
            #[cfg(feature = "test-hooks")]
            Self::Controlled => true,
        }
    }

    pub fn close(&self, code: u32, reason: &[u8]) {
        match self {
            Self::Quic(conn) => conn.close(code.into(), reason),
            Self::Mesh { close, .. } => close.cancel(),
            Self::Disconnected => (),
            #[cfg(feature = "test-hooks")]
            Self::Controlled => (),
        }
    }

    pub fn relay_peer(&self) -> Option<EndpointId> {
        match self {
            Self::Mesh { relay, .. } => Some(*relay),
            _ => None,
        }
    }
}

pub(crate) struct Peer {
    pub native: Option<crate::bsg::Capabilities>,
    pub cloud: Option<Id>,
    pub meter: telemetry::Meter,
    pub hostname: String,
    pub label: String,
    pub owner: Owner,
    pub conn: PeerLink,
    pub cohort: Cohort,
    pub state: &'static str,
    pub reason: Option<&'static str>,
    pub refusal: Option<Value>,
    pub hits: u64,
    pub input: u64,
    pub last_scene: Option<Hash>,
    pub route: Option<EndpointAddr>,
    pub peer_bytes: u64,
    pub relay_peer: Option<Hash>,
    pub outbox_frames: u32,
    pub health_status: HealthStatus,
    pub grace_deadline: Option<Instant>,
    pub reconnecting_owner: Option<Owner>,
}

/// Bounded identity of a retired run so a late reconnect upload can still be
/// classified explicitly as a stale lease instead of a generic discard.
#[derive(Clone, Debug)]
pub(crate) struct RetiredRun {
    pub id: Id,
    pub prefixes: Vec<[u8; crate::leases::ATTEMPT_PREFIX_BYTES]>,
    pub last_attempt_sequence: u64,
}

pub(crate) struct State {
    pub trust: Trust,
    cloud: cloud::Pool,
    pub peers: BTreeMap<EndpointId, Peer>,
    pub handshakes: BTreeSet<EndpointId>,
    uploads: usize,
    pub runs: BTreeMap<Id, Run>,
    pub order: VecDeque<Id>,
    pub history: VecDeque<Value>,
    pub live: telemetry::Live,
    pub reason: Option<&'static str>,
    /// Exact total of genuine stale lease uploads rejected by this broker.
    pub stale_rejections: u64,
    pub retired: VecDeque<RetiredRun>,
}

impl State {
    /// Count and describe one genuine stale lease rejection. Bounded fields
    /// only; the caller emits the structured log after releasing the lock.
    pub(crate) fn record_stale(
        &mut self,
        run: Id,
        owner: Owner,
        attempt: Id,
        ordinal: u32,
        frame: Option<i32>,
        source: &'static str,
    ) -> Value {
        self.stale_rejections = self.stale_rejections.saturating_add(1);
        if let Some(r) = self.runs.get_mut(&run) {
            r.stale_rejections = r.stale_rejections.saturating_add(1);
        }
        telemetry::stale_event("home", source, run, &owner.peer, attempt, ordinal, frame)
    }

    fn retire_run(&mut self, run: &Run) {
        let mut prefixes = vec![run.scheduler.attempt_prefix()];
        for probe in run.probes.values() {
            let prefix = probe.scheduler.attempt_prefix();
            if !prefixes.contains(&prefix) {
                prefixes.push(prefix);
            }
        }
        self.retired.push_back(RetiredRun {
            id: run.id,
            prefixes,
            last_attempt_sequence: run.scheduler.last_attempt_sequence(),
        });
        while self.retired.len() > RETIRED_RUNS {
            self.retired.pop_front();
        }
    }

    fn fail_worker(&mut self, peer: EndpointId) -> bool {
        // A confirmed dead cloud instance must not resume with the old
        // grant. LAN pairing, by contrast, outlives a failed connection.
        match self.peers.get(&peer).and_then(|p| p.cloud) {
            Some(id) => self.remove_grant(id),
            None => self.evict_reconnecting(peer, "worker_unhealthy"),
        }
    }

    fn fence(&mut self, peer: EndpointId, code: u32, reason: &[u8]) {
        if let Some(p) = self.peers.remove(&peer) {
            for run in self.runs.values_mut() {
                run.swarm.leave(p.owner);
                run.release(p.owner);
                if let Some(old) = p.reconnecting_owner
                    && old != p.owner
                {
                    run.swarm.leave(old);
                    run.release(old);
                }
            }
            p.conn.close(code, reason);
        }
    }

    pub(crate) fn evict_reconnecting(&mut self, peer: EndpointId, reason: &'static str) -> bool {
        let Some(p) = self.peers.get(&peer).filter(|p| p.state == "reconnecting") else {
            return false;
        };
        let cloud = p.cloud;
        let owner = p.reconnecting_owner.unwrap_or(p.owner);
        self.peers.remove(&peer);
        for run in self.runs.values_mut() {
            if run.access.includes(peer, cloud)
                && run.direct.is_none_or(|target| target.peer == owner.peer)
                && !run.scheduler.complete()
                && !run.declined.contains(&owner.peer)
            {
                run.refusal
                    .get_or_insert_with(|| json!({"reason":reason,"worker":peer.to_string()}));
            }
            run.swarm.leave(owner);
            run.release(owner);
        }
        true
    }

    /// One projection under the broker lock for status and BKU1. Use the
    /// full connection epoch; prefetched batches and calibration attempts
    /// share the same owner but not necessarily the same scheduler.
    fn assignments(&self) -> BTreeMap<Owner, Assignment> {
        let mut by_owner = BTreeMap::<Owner, Assignment>::new();
        for r in self.runs.values().filter(|r| !r.cancel.is_cancelled()) {
            let mut append = |scheduler: &Scheduler, calibrating| {
                for (owner, frame) in scheduler.assignments() {
                    let entry = by_owner.entry(owner).or_default();
                    entry.frames.push(frame);
                    entry.calibrating = calibrating;
                    entry.run = Some(r.id);
                }
            };
            append(&r.scheduler, false);
            for probe in r.probes.values().filter(|p| p.metrics.is_none()) {
                append(&probe.scheduler, true);
            }
        }
        for entry in by_owner.values_mut() {
            entry.frames.sort_unstable();
        }
        by_owner
    }
}

#[derive(Default)]
struct Assignment {
    frames: Vec<i32>,
    calibrating: bool,
    run: Option<Id>,
}

impl Assignment {
    /// Availability belongs to the transport: a reserved offer with no
    /// pending frames is idle on screen, but only Ready grants new credit.
    fn state(&self, availability: &'static str) -> &'static str {
        match availability {
            "staging" | "reconnecting" | "unavailable" | "yielded" => availability,
            _ if self.calibrating => "calibrating",
            _ if !self.frames.is_empty() => "rendering",
            "reserved" => "idle",
            other => other,
        }
    }
}

type CheckGrant = dyn Fn(&str, Id) -> bool + Send + Sync;
type Decode = dyn Fn(&[u8], [u32; 2]) -> Result<Vec<u8>> + Send + Sync;

pub(crate) struct Shared {
    state: Mutex<State>,
    dir: PathBuf,
    pub cohorts: Vec<Cohort>,
    aliases: BTreeMap<String, String>,
    mixed_cpu: bool,
    mixed_gpu: bool,
    mixed_gpu_abi: Option<Hash>,
    pub changed: Notify,
    pub handshakes: Semaphore,
    pub mesh_slots: Semaphore,
    pub mesh_handshakes: Semaphore,
    pub active_mesh_sources: Mutex<BTreeSet<EndpointId>>,
    pub check: Box<CheckGrant>,
    document: Box<CheckGrant>,
    decode: Box<Decode>,
    upgrading: Box<dyn Fn() -> bool + Send + Sync>,
    disconnect_grace: Duration,
    health_probe: HealthProbe,
    #[cfg(feature = "test-hooks")]
    pub clock: Option<Mutex<Instant>>,
    #[cfg(feature = "test-hooks")]
    pub uplink: Mutex<Option<crate::home::testing::Uplink>>,
}

#[derive(Clone)]
pub struct Home(pub(crate) Arc<Shared>);

/// Hold the drain fence through registration or the fallback reply.
pub struct Upload<'a>(&'a Home);

impl Drop for Upload<'_> {
    fn drop(&mut self) {
        self.0.lock().uploads -= 1;
        self.0.0.changed.notify_waiters();
    }
}

impl Home {
    pub fn new(trust: Trust, dir: PathBuf, cohorts: Vec<Cohort>) -> Result<Self> {
        ensure!(
            !cohorts.is_empty() && cohorts.iter().all(Cohort::valid),
            "unknown build"
        );
        Ok(Self(Arc::new(Shared {
            state: Mutex::new(State {
                trust,
                cloud: cloud::Pool::default(),
                peers: BTreeMap::new(),
                handshakes: BTreeSet::new(),
                uploads: 0,
                runs: BTreeMap::new(),
                order: VecDeque::new(),
                history: VecDeque::new(),
                live: Default::default(),
                reason: None,
                stale_rejections: 0,
                retired: VecDeque::new(),
            }),
            dir,
            cohorts,
            aliases: BTreeMap::new(),
            mixed_cpu: false,
            mixed_gpu: false,
            mixed_gpu_abi: None,
            changed: Notify::new(),
            handshakes: Semaphore::new(MAX_PEERS),
            mesh_slots: Semaphore::new(MAX_PEERS),
            mesh_handshakes: Semaphore::new(MAX_PEERS * 2),
            active_mesh_sources: Mutex::new(BTreeSet::new()),
            check: Box::new(|_, _| true),
            document: Box::new(|_, _| false),
            decode: Box::new(png::canonical),
            upgrading: Box::new(|| false),
            disconnect_grace: Duration::from_secs(DEFAULT_DISCONNECT_GRACE_SECS),
            health_probe: health::default_probe(),
            #[cfg(feature = "test-hooks")]
            clock: None,
            #[cfg(feature = "test-hooks")]
            uplink: Mutex::default(),
        })))
    }

    /// Configure the disconnect grace window (production minimum is 60 seconds).
    pub fn with_disconnect_grace(mut self, grace: Duration) -> Self {
        Arc::get_mut(&mut self.0)
            .expect("configure before sharing")
            .disconnect_grace = health::clamp_grace(grace);
        self
    }

    /// Test-only grace override for fast integration chaos tests.
    #[cfg(feature = "test-hooks")]
    pub fn with_test_disconnect_grace(mut self, grace: Duration) -> Self {
        Arc::get_mut(&mut self.0)
            .expect("configure before sharing")
            .disconnect_grace = grace;
        self
    }

    /// Configured disconnect grace window.
    pub fn disconnect_grace(&self) -> Duration {
        self.0.disconnect_grace
    }

    pub(crate) fn cloud_bound(&self, s: &State, peer: EndpointId, grant: Id) -> bool {
        s.cloud.bound(self, peer, grant)
    }

    /// Install a provider-agnostic async machine health probe callback.
    pub fn with_health_probe<F, Fut>(mut self, probe: F) -> Self
    where
        F: Fn(HealthQuery) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = HealthStatus> + Send + 'static,
    {
        Arc::get_mut(&mut self.0)
            .expect("configure before sharing")
            .health_probe = Arc::new(move |query| Box::pin(probe(query)));
        self
    }

    pub fn with_peer_names(mut self, names: BTreeMap<String, String>) -> Self {
        Arc::get_mut(&mut self.0).expect("before listening").aliases = names;
        self
    }

    /// Unlike status, a selector must only see live grants for this document.
    pub fn roster(&self, generation: Id) -> ba_protocol::farm::Roster {
        let s = self.lock();
        let workers = s
            .peers
            .iter()
            .filter(|(id, p)| {
                p.cloud.is_none() && p.conn.open() && s.trust.allowed(**id, generation)
            })
            .map(|(id, p)| ba_protocol::farm::Worker {
                id: id.to_string(),
                hostname: p.hostname.clone(),
                label: p.label.clone(),
                state: p.state.into(),
                device: p.cohort.device,
            })
            .collect();
        ba_protocol::farm::Roster {
            workers,
            aliases: self.0.aliases.clone(),
        }
    }

    pub(crate) fn now(&self) -> Instant {
        #[cfg(feature = "test-hooks")]
        if let Some(clock) = &self.0.clock {
            return *clock.lock().unwrap();
        }
        Instant::now()
    }

    /// Heterogeneous preview rendering is an explicit local policy. It
    /// never admits a CPU/GPU conversion or a different release ABI.
    pub fn with_mixed_profiles(mut self, enabled: bool) -> Self {
        Arc::get_mut(&mut self.0)
            .expect("configure before sharing")
            .mixed_cpu = enabled;
        self.with_mixed_gpu_profiles(enabled)
    }

    /// GPU sequence calibration can be enabled independently of CPU profiles.
    pub fn with_mixed_gpu_profiles(mut self, enabled: bool) -> Self {
        Arc::get_mut(&mut self.0)
            .expect("configure before sharing")
            .mixed_gpu = enabled;
        self
    }

    /// Record the release's deterministic `mixed-gpu/1` common ABI digest so
    /// a CPU-only Home (with no local GPU cohort) can still admit and schedule
    /// cloud GPU workers (`OptiX`, `CUDA`, `Metal`) when `mixed_gpu` is enabled.
    pub fn with_mixed_gpu_abi(mut self, abi: Option<Hash>) -> Self {
        Arc::get_mut(&mut self.0)
            .expect("configure before sharing")
            .mixed_gpu_abi = abi.filter(|&a| a != [0; 32]);
        self
    }

    fn matches_mixed_gpu_abi(&self, peer: Cohort) -> bool {
        self.0.mixed_gpu
            && peer.valid()
            && peer.device != Device::Cpu
            && match self.0.mixed_gpu_abi {
                Some(abi) => peer.abi == abi,
                None => self.0.cohorts.iter().any(|ours| ours.abi == peer.abi),
            }
    }

    pub fn exact(&self, peer: Cohort, requested: Device) -> bool {
        peer.device == requested && self.0.cohorts.iter().any(|ours| ours.exact(peer))
    }

    pub(crate) fn matches(&self, peer: Cohort, requested: Device) -> bool {
        let mixed = if requested == Device::Cpu {
            self.0.mixed_cpu
        } else {
            self.0.mixed_gpu
        };
        self.0.cohorts.iter().any(|home| {
            home.device == requested
                && (home.exact(peer)
                    || (mixed
                        && peer.valid()
                        && home.abi == peer.abi
                        && (home.device == Device::Cpu) == (peer.device == Device::Cpu)))
        })
    }

    pub(crate) fn can_register_cohort(&self, peer: Cohort, is_cloud: bool) -> bool {
        peer.valid()
            && (self
                .0
                .cohorts
                .iter()
                .any(|ours| self.matches(peer, ours.device))
                || (is_cloud && self.matches_mixed_gpu_abi(peer)))
    }

    pub(crate) fn matches_for_run(&self, peer: Cohort, requested: Device, skip_home: bool) -> bool {
        self.matches(peer, requested)
            || (skip_home && requested != Device::Cpu && self.matches_mixed_gpu_abi(peer))
            || (skip_home
                && self.0.mixed_cpu
                && peer.valid()
                && peer.device == Device::Cpu
                && requested == Device::Cpu
                && self.0.cohorts.iter().any(|home| home.abi == peer.abi))
    }

    /// Install the supervisor's generation lookup before registering the endpoint.
    pub fn with_generation_check(
        mut self,
        check: impl Fn(&str, Id) -> bool + Send + Sync + 'static,
    ) -> Self {
        Arc::get_mut(&mut self.0)
            .expect("configure before sharing")
            .check = Box::new(check);
        self
    }

    /// The installed daemon uses a disposable decoder, separate from Blender.
    pub fn with_decoder(
        mut self,
        decode: impl Fn(&[u8], [u32; 2]) -> Result<Vec<u8>> + Send + Sync + 'static,
    ) -> Self {
        Arc::get_mut(&mut self.0)
            .expect("configure before sharing")
            .decode = Box::new(decode);
        self
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, State> {
        self.0.state.lock().expect("farm authority poisoned")
    }

    /// The check must stay true once triggered. Serialize it with the run
    /// insertion below, so a draining broker cannot race a new render.
    pub fn with_upgrade_check(mut self, check: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        Arc::get_mut(&mut self.0)
            .expect("configure before sharing")
            .upgrading = Box::new(check);
        self
    }

    pub fn reserve_upload(&self) -> Option<Upload<'_>> {
        let mut state = self.lock();
        if (self.0.upgrading)() {
            return None;
        }
        state.uploads += 1;
        Some(Upload(self))
    }

    pub(crate) fn is_upgrading(&self) -> bool {
        (self.0.upgrading)()
    }

    pub fn upgrade_ready(&self) -> bool {
        let state = self.lock();
        (self.0.upgrading)() && state.uploads == 0 && state.runs.is_empty()
    }

    pub fn active(&self) -> bool {
        let s = self.lock();
        s.trust.active() || s.cloud.active(self)
    }

    /// Removing the last grant closes the endpoint immediately, but the
    /// owning actor can still finish reissued frames on its local lane.
    pub async fn drain(&self) {
        loop {
            let changed = self.0.changed.notified();
            let drained = {
                let s = self.lock();
                s.uploads == 0 && s.runs.is_empty()
            };
            if drained {
                break;
            }
            changed.await;
        }
    }
    pub fn id(&self) -> EndpointId {
        self.lock().trust.id()
    }

    pub fn host(
        &self,
        worker: EndpointId,
        generation: Id,
        addr: EndpointAddr,
    ) -> Result<Option<Invite>> {
        let mut s = self.lock();
        ensure!(
            addr.id == s.trust.id() && worker != addr.id,
            "invalid endpoint"
        );
        ensure!(!s.cloud.reserved(worker), "disposable worker");
        let invite = s.trust.host(worker, generation, addr)?;
        self.0.changed.notify_waiters();
        Ok(invite)
    }

    pub fn host_named(
        &self,
        worker: EndpointId,
        name: &str,
        document: Id,
        addr: EndpointAddr,
    ) -> Result<Option<Invite>> {
        let mut s = self.lock();
        ensure!(!s.cloud.reserved(worker), "disposable worker");
        let invite = s.trust.host_named(worker, name, document, addr)?;
        self.0.changed.notify_waiters();
        Ok(invite)
    }

    pub fn unhost(&self, worker: EndpointId, name: &str) -> Result<bool> {
        let mut s = self.lock();
        if !s.trust.unhost(worker, name)? {
            return Ok(false);
        }
        // Fence outstanding leases and any transfer in progress. A peer
        // with other grants can resume, but never under the previous epoch.
        s.fence(worker, 0, b"permissions changed");
        self.0.changed.notify_waiters();
        Ok(true)
    }

    pub fn revoke(&self, id: &str) -> Result<bool> {
        let mut s = self.lock();
        if s.revoke_cloud(id) {
            self.0.changed.notify_waiters();
            return Ok(true);
        }
        if !s.trust.revoke(id)? {
            return Ok(false);
        }
        let removed: Vec<_> = s
            .peers
            .iter()
            .filter_map(|(&id, p)| (p.cloud.is_none() && !s.trust.admitted(id)).then_some(id))
            .collect();
        for id in removed {
            s.fence(id, 2, b"revoked");
        }
        self.0.changed.notify_waiters();
        Ok(true)
    }

    pub fn local_only(&self, reason: &str) {
        // Never copy arbitrary caller text (e.g. a local asset path) into status.
        const REASONS: &[&str] = &[
            "asset_outside_root",
            "abi_mismatch",
            "local_priority",
            "no_sandbox",
            "cache_full",
            "relay_budget",
            "unsupported_driver",
            "external_osl",
            "compositor_output",
            "simulation",
            "cache",
            "edit_buffers",
            "library_override",
            "missing_data",
            "dirty_image",
            "live_result",
            "media",
            "vse",
            "engine",
            "process_state",
            "render_running",
            "too_large",
            "png_settings",
            "fluid_staging_limit",
            "empty_export",
            "scene_changed",
            "exact_save_failed",
            "export_open_failed",
            "export_map_failed",
            "scene_action",
            "unverified_digest",
            "single_frame",
            "not_cycles",
            "unknown_device",
            "settings",
            "small",
            "preview",
            "warmup",
            "cameras",
            "border",
            "multiview",
            "session_not_granted",
            "worker_offline",
            "worker_busy",
            "no_compatible_worker",
            "broker_offline",
            "stale_broker",
            "broker_unavailable",
            "worker_unavailable",
        ];
        self.lock().reason = Some(
            REASONS
                .iter()
                .copied()
                .find(|r| *r == reason)
                .unwrap_or("local_only"),
        );
    }

    pub fn snapshot(&self) -> Value {
        let mut s = self.lock();
        let rates = s.live.rates();
        let home_rate = rates.get(&[0; 32]).copied().unwrap_or_default();
        let mut assignments = s.assignments();
        let frames = assignments.remove(&LOCAL).unwrap_or_default().frames;
        let backend = s
            .runs
            .values()
            .next()
            .map(|r| r.spec.recipe.device)
            .or_else(|| self.0.cohorts.last().map(|c| c.device));
        let mut workers = vec![
            json!({"id":"home","state":if frames.is_empty(){"idle"}else{"rendering"},
            "leased":frames,"cycles":backend.map(Device::backend),"role":"home","tx_bps":home_rate[0],"rx_bps":home_rate[1]}),
        ];
        for (id, p) in &mut s.peers {
            let (path, rtt) = p.conn.path();
            let congestion = p
                .meter
                .observe(path, rtt.unwrap_or_default().as_micros() as u64);
            let [tx, rx, peer_tx, peer_rx] = rates.get(id.as_bytes()).copied().unwrap_or_default();
            let now_clock = self.now();
            let grace_remaining_s = if p.state == "reconnecting" {
                p.grace_deadline
                    .map_or(0, |d| d.saturating_duration_since(now_clock).as_secs())
            } else {
                0
            };
            let assignment = assignments
                .remove(&p.reconnecting_owner.unwrap_or(p.owner))
                .unwrap_or_default();
            let mut worker = json!({
                "id":id.to_string(), "hostname":p.hostname, "label":p.label, "state":assignment.state(p.state), "cycles":p.cohort.device.backend(),
                "path":path,"rtt_ms":rtt.map(|d|d.as_millis()),"rtt_us":rtt.map(|d|d.as_micros()),
                "reason":p.reason, "leased":assignment.frames,
                "role":if p.cloud.is_some(){"cloud"}else{"lan"},
                "rtt_baseline_us":p.meter.baseline,"congestion":congestion,
                "tx_bps":tx,"rx_bps":rx,"peer_tx_bps":peer_tx,"peer_rx_bps":peer_rx,
                "cache_used_bytes":p.meter.used,"cache_budget_bytes":p.meter.budget,
                "home_bytes_sent":p.input,"peer_bytes_transferred":p.peer_bytes,
                "cache_hit_bytes":p.hits, "input_bytes_sent":p.input,
                "relay_peer_id":p.relay_peer.map(hex::encode),
                "outbox_frames":p.outbox_frames,
                "health_status":p.health_status.as_str(),
                "grace_remaining_s":grace_remaining_s
            });
            if let Some(caps) = &p.native {
                worker["bsg1"] = json!(caps);
            }
            if let Some(refusal) = &p.refusal {
                worker["ineligibility"] = refusal.clone();
            }
            workers.push(worker);
        }
        for id in s.trust.peers() {
            if !s.peers.contains_key(&id) {
                workers.push(json!({
                    "id":id.to_string(),"state":"offline","reason":"worker_offline","leased":[]
                }));
            }
        }
        let jobs: Vec<_> = s
            .runs
            .values()
            .map(Run::summary)
            .chain(s.history.iter().cloned())
            .take(MAX_RUNS)
            .enumerate()
            .map(|(index, mut job)| {
                if index != 0
                    && let Some(row) = job.as_object_mut()
                {
                    row.remove("provenance");
                }
                job
            })
            .collect();
        let costs = s.live.cost_summary(&s);
        json!({"role":"home","epoch":s.trust.epoch(),"workers":workers,"jobs":jobs,"reason":s.reason,"cloud_summary":costs,"stale_rejections":s.stale_rejections})
    }

    /// Exact broker-wide count of genuine stale lease uploads rejected.
    pub fn stale_rejections(&self) -> u64 {
        self.lock().stale_rejections
    }

    /// Record an explicit stale rejection for a live run upload when the
    /// scheduler confirms this is a genuine issued older attempt. Returns
    /// false for forged, cancelled or duplicate uploads.
    pub(crate) fn note_stale_upload(
        &self,
        run: Id,
        owner: Owner,
        attempt: Id,
        ordinal: u32,
        frame: Option<i32>,
        source: &'static str,
    ) -> bool {
        let now = self.now();
        let event = {
            let mut s = self.lock();
            if !s
                .runs
                .get(&run)
                .is_some_and(|r| r.scheduler.stale_upload(owner, attempt, ordinal, now))
            {
                return false;
            }
            s.record_stale(run, owner, attempt, ordinal, frame, source)
        };
        telemetry::emit_stale_event(&event);
        true
    }

    /// Recheck the exact session binding and live peer grant even on an
    /// existing connection, including after decoding a remote result.
    pub(crate) fn allowed(&self, s: &State, id: EndpointId, owner: Owner, run: &Run) -> bool {
        !run.cancel.is_cancelled()
            && run.direct.is_none_or(|target| target == owner)
            && s.peers.get(&id).is_some_and(|p| {
                p.owner == owner
                    && p.native.as_ref().map(|caps| caps.ocio_hash)
                        == run.bundle.manifest.bsg1_ocio()
                    && self.matches_for_run(p.cohort, run.spec.recipe.device, run.access.skip_home)
                    && (self.exact(p.cohort, run.spec.recipe.device)
                        || run.spec.recipe.product == crate::Product::Sequence)
                    && p.conn.open()
                    && match p.cloud {
                        Some(grant) => {
                            run.access.includes(id, Some(grant)) && s.cloud.bound(self, id, grant)
                        }
                        None => run.access.lan.is_some_and(|g| s.trust.allowed(id, g)),
                    }
            })
            && run.access.current(self, &run.spec.session)
    }

    pub fn exact_worker(&self, id: &str, device: Device) -> bool {
        id.parse::<EndpointId>().ok().is_some_and(|id| {
            self.lock().peers.get(&id).is_some_and(|p| {
                p.cloud.is_none() && p.native.is_none() && self.exact(p.cohort, device)
            })
        })
    }

    pub fn ready(&self, generation: Id, device: Device) -> bool {
        self.can_offer(generation, device, true, false)
    }

    /// A warming connection can become a candidate for an automatic
    /// sequence. Only Ready(credit=1) enables select() and calibration.
    pub fn can_start(&self, generation: Id, spec: &RunSpec) -> bool {
        let sequence = spec.recipe.product == crate::Product::Sequence;
        self.can_offer(
            generation,
            spec.recipe.device,
            sequence,
            sequence && spec.worker.is_none(),
        )
    }

    fn can_offer(&self, generation: Id, device: Device, sequence: bool, warming: bool) -> bool {
        let s = self.lock();
        !(self.0.upgrading)()
            && s.peers.iter().any(|(id, p)| {
                p.cloud.is_none()
                    && p.native.is_none()
                    && (p.state == "idle"
                        || (warming && p.state == "warming" && p.reason.is_none()))
                    && (sequence || self.exact(p.cohort, device))
                    && self.matches(p.cohort, device)
                    && s.trust.allowed(*id, generation)
                    && p.conn.open()
            })
    }

    /// Space on the filesystem where the broker stages actor uploads.
    pub fn available_bytes(&self) -> std::io::Result<u64> {
        fs2::available_space(&self.0.dir)
    }

    /// None is the sole pre-dispatch fallback. Once a run exists, a failure
    /// cannot be hidden by retrying an entire public invocation locally.
    pub fn start_stream(
        &self,
        spec: RunSpec,
        generation: Id,
        size: u64,
        source: impl std::io::Read,
    ) -> Result<Option<RunHandle>> {
        self.start(spec, generation, self.read_scene(size, source)?)
    }

    fn read_scene(&self, size: u64, source: impl std::io::Read) -> Result<memmap2::Mmap> {
        anyhow::ensure!(
            (1..=crate::manifest::MAX_DATA).contains(&size),
            "invalid scene size: {size}"
        );
        std::fs::create_dir_all(&self.0.dir)?;
        let mut file = tempfile::tempfile_in(&self.0.dir)?;
        let copied = std::io::copy(&mut std::io::Read::take(source, size), &mut file)?;
        anyhow::ensure!(
            copied == size,
            "incomplete scene: expected {size} bytes, received {copied}"
        );
        // SAFETY: anonymous private file, never shared or modified after upload.
        Ok(unsafe { memmap2::Mmap::map(&file)? })
    }

    pub fn start(
        &self,
        spec: RunSpec,
        generation: Id,
        scene: impl AsRef<[u8]> + Send + Sync + 'static,
    ) -> Result<Option<RunHandle>> {
        self.start_scoped(
            spec,
            Access {
                lan: Some(generation),
                cloud: None,
                skip_home: false,
            },
            scene,
        )
    }

    /// Pick the representation before sending an offer. Only a legacy lane
    /// invokes the save callback. In particular, a mismatched native worker
    /// never receives a .blend, and failures after dispatch never trigger a retry.
    pub fn start_negotiated<T: AsRef<[u8]> + Send + Sync + 'static>(
        &self,
        spec: RunSpec,
        generation: Id,
        descriptor: &[u8],
        arena: &[u8],
        ocio_hash: Hash,
        legacy: impl FnOnce() -> Result<T>,
    ) -> Result<Option<RunHandle>> {
        match self.frame_lane(&spec, generation)? {
            Some(Some(_)) => self.start_bsg1(spec, generation, descriptor, arena, ocio_hash),
            Some(None) => self.start(spec, generation, legacy()?),
            None => Ok(None),
        }
    }

    // Outer None: no authorized lane. Inner None: legacy scene kind.
    fn frame_lane(&self, spec: &RunSpec, generation: Id) -> Result<Option<Option<Hash>>> {
        ensure!(
            spec.frames.len() == 1 && spec.recipe.product == crate::Product::Sequence,
            "expected one evaluated sequence frame"
        );
        let id: EndpointId = spec.worker.as_deref().context("missing worker")?.parse()?;
        if (self.0.upgrading)() || !(self.0.check)(&spec.session, generation) {
            return Ok(None);
        }
        let state = self.lock();
        Ok(state
            .peers
            .get(&id)
            .filter(|p| {
                p.cloud.is_none()
                    && p.state == "idle"
                    && p.conn.open()
                    && self.matches(p.cohort, spec.recipe.device)
                    && (spec.calibration != ba_protocol::farm::Calibration::Strict
                        || self.exact(p.cohort, spec.recipe.device))
                    && state.trust.allowed(id, generation)
            })
            .map(|p| p.native.as_ref().map(|caps| caps.ocio_hash)))
    }

    /// Submit one evaluated frame to a paired standalone lane. Reuse the
    /// worker ID for successive revisions to retain its CAS and live session.
    /// A snapshot cannot stand in for a range of differently evaluated frames.
    pub fn start_bsg1(
        &self,
        spec: RunSpec,
        generation: Id,
        descriptor: &[u8],
        arena: &[u8],
        ocio_hash: Hash,
    ) -> Result<Option<RunHandle>> {
        ensure!(ocio_hash != [0; 32], "missing OCIO identity");
        if self.frame_lane(&spec, generation)? != Some(Some(ocio_hash)) {
            return Ok(None);
        }
        spec.recipe.dimensions().context("invalid recipe")?;
        self.start_payload(
            spec,
            Access {
                lan: Some(generation),
                cloud: None,
                skip_home: false,
            },
            crate::bsg::pack(descriptor, arena)?,
            Some(ocio_hash),
        )
    }

    fn start_scoped(
        &self,
        spec: RunSpec,
        access: Access,
        scene: impl AsRef<[u8]> + Send + Sync + 'static,
    ) -> Result<Option<RunHandle>> {
        self.start_payload(spec, access, scene, None)
    }

    fn start_payload(
        &self,
        spec: RunSpec,
        access: Access,
        scene: impl AsRef<[u8]> + Send + Sync + 'static,
        ocio: Option<Hash>,
    ) -> Result<Option<RunHandle>> {
        ensure!(
            spec.recipe.dimensions().is_some()
                && (1..=100_000).contains(&spec.frames.len())
                && spec
                    .frames
                    .iter()
                    .all(|frame| frame.unsigned_abs() <= 1_048_574)
                && (1..=MAX_SCENE).contains(&scene.as_ref().len()),
            "invalid run"
        );
        let generation = access
            .cloud
            .as_ref()
            .map(|m| m.document)
            .or(access.lan)
            .context("missing run authority")?;
        if !access.current(self, &spec.session)
            || (ocio.is_none() && access.cloud.is_none() && !self.can_start(generation, &spec))
        {
            return Ok(None);
        }
        let (slices, manifest) = if let Some(hash) = ocio {
            (
                None,
                Manifest::from_bsg1(scene.as_ref(), spec.recipe, hash)?,
            )
        } else {
            (
                crate::slices::Index::parse(scene.as_ref())?,
                Manifest::from_bytes(scene.as_ref(), spec.recipe)?,
            )
        };
        let descriptor = manifest.encode()?;
        let digest = sha256(&descriptor);
        let id = random();
        let mut scheduler = Scheduler::new(&spec.frames, spec.chunk_size)?;
        let journal = Journal::create(&self.0.dir, id, generation, digest, manifest.recipe_hash())?;
        let journal = Arc::new(RunJournal(Mutex::new(Some(journal))));
        let mut s = self.lock();
        if (self.0.upgrading)()
            || !access.current(self, &spec.session)
            || access
                .cloud
                .as_ref()
                .is_some_and(|m| !m.ready(self, &s, &spec, access.skip_home))
        {
            return Ok(None);
        }
        ensure!(
            s.runs.len() < MAX_RUNS && !s.runs.contains_key(&id),
            "farm saturated"
        );
        let (direct, local) = if let Some(target) = &spec.worker {
            let id: EndpointId = target.parse().context("invalid worker ID")?;
            let Some(peer) = s.peers.get(&id) else {
                return Ok(None);
            };
            if spec.recipe.product != crate::Product::Sequence
                || peer.cloud.is_some()
                || peer.native.as_ref().map(|caps| caps.ocio_hash) != ocio
                || !access.lan.is_some_and(|g| s.trust.allowed(id, g))
                || !peer.conn.open()
                || peer.state != "idle"
                || !self.matches(peer.cohort, spec.recipe.device)
                || (spec.calibration == ba_protocol::farm::Calibration::Strict
                    && !self.exact(peer.cohort, spec.recipe.device))
            {
                return Ok(None);
            }
            (Some(peer.owner), VecDeque::new())
        } else if access.skip_home {
            (None, VecDeque::new())
        } else {
            let first = scheduler
                .pull(LOCAL, access.lanes(&s), self.now())
                .context("empty run")?;
            (None, queue(first))
        };
        s.runs.insert(
            id,
            Run {
                id,
                access,
                identities: BTreeMap::new(),
                spec,
                scene_label: String::new(),
                direct,
                scheduler,
                journal,
                receipts: VecDeque::new(),
                slices,
                swarm: Default::default(),
                peer_bytes: 0,
                sample_bytes: 0,
                max_sample_bytes: 0,
                bundle: Arc::new(Bundle {
                    view: None,
                    scene: Arc::new(scene),
                    manifest,
                    descriptor,
                    digest,
                }),
                cancel: CancellationToken::new(),
                declined: BTreeSet::new(),
                restarted: BTreeSet::new(),
                refusal: None,
                last_committed: None,
                input: 0,
                hits: 0,
                output: 0,
                contributors: BTreeMap::new(),
                relay: Default::default(),
                publication: None,
                local_count: 0,
                calibration_leader: None,
                probes: Default::default(),
                next_probe_slot: 0,
                mixed: None,
                trace: Default::default(),
                stale_rejections: 0,
                started: self.now(),
                issued_attempts: local
                    .iter()
                    .map(|&(attempt, unit)| ((attempt, unit.ordinal), (LOCAL.peer, unit)))
                    .collect(),
            },
        );
        s.order.push_back(id);
        s.reason = None;
        self.0.changed.notify_waiters();
        Ok(Some(RunHandle {
            home: self.clone(),
            id,
            local,
            delivered: 0,
        }))
    }

    pub(crate) fn disconnect(&self, id: EndpointId, owner: Owner) {
        self.disconnect_inner(id, owner, true);
    }

    /// Handle an unexpected/unclean link drop. If the worker holds unverified
    /// leased frames and has not been revoked, transition it to `reconnecting`
    /// and hold its lease(s) for the full `>= 60 s` disconnect grace window
    /// while keeping the run's `SwarmGrant` alive so 1-hop mesh healing can run.
    pub(crate) fn disconnect_unclean(&self, id: EndpointId, owner: Owner) -> bool {
        self.disconnect_inner(id, owner, false)
    }

    fn disconnect_inner(&self, id: EndpointId, owner: Owner, graceful: bool) -> bool {
        let entered_grace = {
            let mut s = self.lock();
            if let Some(p) = s.peers.get(&id).filter(|p| p.owner == owner) {
                let cloud = p.cloud;
                let still_admitted = self.resume(&s, id).ok() == Some(cloud);
                // Calibration probes are never suspended across disconnects:
                // drop any unverified probe cleanly so the reconnected worker recalibrates.
                for run in s.runs.values_mut() {
                    if run.probing(owner) {
                        run.probes.remove(&owner);
                    }
                }
                let now = self.now();
                let candidate_deadline = now + self.0.disconnect_grace;
                let mut effective_deadline: Option<Instant> = None;
                if !graceful && still_admitted {
                    for run in s.runs.values_mut() {
                        if !run.cancel.is_cancelled()
                            && !run.scheduler.complete()
                            && let Some(d) =
                                run.scheduler.suspend_owner(owner, candidate_deadline, now)
                        {
                            effective_deadline = Some(match effective_deadline {
                                Some(prev) => prev.max(d),
                                None => d,
                            });
                        }
                    }
                }
                if let Some(deadline) = effective_deadline {
                    if let Some(p) = s.peers.get_mut(&id) {
                        p.state = "reconnecting";
                        p.reason = Some("reconnecting");
                        p.conn = PeerLink::Disconnected;
                        p.relay_peer = None;
                        p.health_status = HealthStatus::Unknown;
                        p.grace_deadline = Some(deadline);
                        p.reconnecting_owner = Some(owner);
                    }
                    true
                } else {
                    s.peers.remove(&id);
                    for run in s.runs.values_mut() {
                        if run.access.includes(id, cloud)
                            && run.direct.is_none_or(|target| target == owner)
                            && !run.scheduler.complete()
                            && !run.declined.contains(&owner.peer)
                        {
                            run.refusal.get_or_insert_with(
                                || json!({"reason":"worker_offline","worker":id.to_string()}),
                            );
                        }
                        run.swarm.leave(owner);
                        run.release(owner);
                    }
                    false
                }
            } else {
                false
            }
        };
        self.0.changed.notify_waiters();
        entered_grace
    }

    /// Spawn an async monitor that probes `HealthProbe` during the grace window.
    /// Rate-limited strictly to `HEALTH_PROBE_INTERVAL` (never spins on `Notify`
    /// wakeups!), panic-isolated, fails fast on `Unhealthy`/`Terminated`, and
    /// holds the lease through the full `>= 60 s` grace window on `Healthy`/`Unknown`.
    pub(crate) fn spawn_grace_monitor(&self, id: EndpointId, owner: Owner) {
        let home = self.clone();
        tokio::spawn(async move {
            let mut next_probe = tokio::time::Instant::now();
            loop {
                let (cloud_invite, deadline) = {
                    let s = home.lock();
                    let Some(p) = s.peers.get(&id).filter(|p| {
                        p.state == "reconnecting" && p.reconnecting_owner == Some(owner)
                    }) else {
                        return;
                    };
                    let Some(deadline) = p.grace_deadline else {
                        return;
                    };
                    (p.cloud.map(hex::encode), deadline)
                };
                if home.now() >= deadline {
                    home.tick_grace();
                    return;
                }
                let now_tokio = tokio::time::Instant::now();
                if now_tokio >= next_probe {
                    let query = HealthQuery {
                        peer: id,
                        cloud_invite,
                    };
                    let probe = home.0.health_probe.clone();
                    let handle = tokio::spawn(async move { (probe)(query).await });
                    let status = match tokio::time::timeout(HEALTH_PROBE_TIMEOUT, handle).await {
                        Ok(Ok(status)) => status,
                        _ => HealthStatus::Unknown,
                    };
                    if home.apply_health_for_owner(id, owner, status) {
                        return;
                    }
                    next_probe = tokio::time::Instant::now() + HEALTH_PROBE_INTERVAL;
                }
                let remaining = {
                    let s = home.lock();
                    let Some(p) = s.peers.get(&id).filter(|p| {
                        p.state == "reconnecting" && p.reconnecting_owner == Some(owner)
                    }) else {
                        return;
                    };
                    let Some(deadline) = p.grace_deadline else {
                        return;
                    };
                    deadline.saturating_duration_since(home.now())
                };
                if remaining.is_zero() {
                    home.tick_grace();
                    return;
                }
                let until_probe = next_probe.saturating_duration_since(tokio::time::Instant::now());
                let sleep_for = until_probe.min(remaining).max(Duration::from_millis(25));
                let wake = home.0.changed.notified();
                let _ = tokio::time::timeout(sleep_for, wake).await;
            }
        });
    }

    fn apply_health_for_owner(&self, peer: EndpointId, owner: Owner, status: HealthStatus) -> bool {
        let (evicted, notify) = {
            let mut s = self.lock();
            let Some(p) = s
                .peers
                .get_mut(&peer)
                .filter(|p| p.state == "reconnecting" && p.reconnecting_owner == Some(owner))
            else {
                return true;
            };
            let changed = p.health_status != status;
            p.health_status = status;
            let evicted = status.is_dead() && s.fail_worker(peer);
            (evicted, changed || evicted)
        };
        if notify {
            self.0.changed.notify_waiters();
        }
        evicted
    }

    /// Push a provider-agnostic health observation for a peer (by EndpointId).
    /// Immediately fails fast and reassigns frames if `status` is `Unhealthy`
    /// or `Terminated` for a cloud grant or a reconnecting LAN peer.
    pub fn report_health(&self, peer: EndpointId, status: HealthStatus) -> bool {
        let changed = {
            let mut s = self.lock();
            let Some(p) = s.peers.get_mut(&peer) else {
                return false;
            };
            p.health_status = status;
            if status.is_dead() {
                s.fail_worker(peer);
            }
            true
        };
        if changed {
            self.0.changed.notify_waiters();
        }
        changed
    }

    /// Push a provider-agnostic health observation for a cloud worker by its
    /// public 32-char lowercase hex invite ID.
    pub fn report_cloud_health(&self, invite_id: &str, status: HealthStatus) -> bool {
        // Apply the verdict to this exact grant while holding the same lock
        // as revoke/resume. A provider DELETE may beat transport EOF, or
        // arrive after the last lease was returned and the peer disappeared.
        let mut s = self.lock();
        let changed = if status.is_dead() {
            s.revoke_cloud(invite_id)
        } else if let Some(id) = s.cloud.peer_for_invite(invite_id)
            && let Some(peer) = s.peers.get_mut(&id)
        {
            peer.health_status = status;
            true
        } else {
            false
        };
        if changed {
            self.0.changed.notify_waiters();
        }
        changed
    }

    /// Evict any reconnecting peer whose disconnect grace deadline has expired.
    pub fn tick_grace(&self) -> Vec<EndpointId> {
        let now = self.now();
        let evicted = {
            let mut s = self.lock();
            let expired: Vec<EndpointId> = s
                .peers
                .iter()
                .filter(|(_, p)| {
                    p.state == "reconnecting"
                        && p.grace_deadline.is_some_and(|deadline| now >= deadline)
                })
                .map(|(&id, _)| id)
                .collect();
            let mut removed = Vec::new();
            for id in expired {
                if s.evict_reconnecting(id, "worker_offline") {
                    removed.push(id);
                }
            }
            removed
        };
        if !evicted.is_empty() {
            self.0.changed.notify_waiters();
        }
        evicted
    }

    /// Check whether a flushed frame `(run, attempt, ordinal)` is authorized,
    /// already committed (idempotent duplicate), or needs its PNG bytes pulled.
    pub(crate) fn classify_flush(
        &self,
        id: EndpointId,
        owner: Owner,
        run: Id,
        attempt: Id,
        ordinal: u32,
        profile: Hash,
    ) -> FlushCheck {
        let now = self.now();
        let mut s = self.lock();
        let mut stale: Option<(Option<i32>, &'static str)> = None;
        let outcome = if !s.runs.contains_key(&run) {
            let retired = s
                .retired
                .iter()
                .rev()
                .find(|retired| retired.id == run)
                .is_some_and(|retired| {
                    let sequence = attempt_sequence(attempt);
                    sequence >= 1
                        && sequence <= retired.last_attempt_sequence
                        && retired.prefixes.contains(&attempt_prefix(attempt))
                });
            if retired {
                stale = Some((None, "flush_retired_run"));
                FlushCheck::Discard(crate::wire::Reason::StaleLease)
            } else {
                FlushCheck::Discard(crate::wire::Reason::Cancelled)
            }
        } else {
            let r = &s.runs[&run];
            if r.cancel.is_cancelled()
                || r.declined.contains(&owner.peer)
                || !self.allowed(&s, id, owner, r)
            {
                FlushCheck::Discard(crate::wire::Reason::Cancelled)
            } else if s
                .peers
                .get(&id)
                .is_none_or(|p| p.owner != owner || p.cohort.profile != profile)
            {
                FlushCheck::Discard(crate::wire::Reason::Invalid)
            } else if let Some(&(issued_peer, unit)) = r.issued_attempts.get(&(attempt, ordinal)) {
                if issued_peer != owner.peer {
                    FlushCheck::Discard(crate::wire::Reason::Invalid)
                } else if let Some(existing_hash) = r.scheduler.done_hash(ordinal) {
                    if r.scheduler.done_attempt(ordinal) == Some(attempt) {
                        FlushCheck::AlreadyCommitted(existing_hash)
                    } else {
                        stale = Some((Some(unit.frame), "flush_completed_other"));
                        FlushCheck::Discard(crate::wire::Reason::StaleLease)
                    }
                } else if !r.scheduler.current(owner, attempt, ordinal, now) {
                    stale = Some((
                        Some(unit.frame),
                        if r.scheduler.dropped(ordinal) {
                            "flush_dropped"
                        } else {
                            "flush_not_current"
                        },
                    ));
                    FlushCheck::Discard(crate::wire::Reason::StaleLease)
                } else if let Ok(recipe) = r
                    .bundle
                    .for_device(s.peers[&id].cohort.device)
                    .map(|b| b.manifest.recipe)
                {
                    FlushCheck::NeedBytes { unit, recipe }
                } else {
                    FlushCheck::Discard(crate::wire::Reason::Invalid)
                }
            } else {
                FlushCheck::Discard(crate::wire::Reason::Invalid)
            }
        };
        let event = stale
            .map(|(frame, source)| s.record_stale(run, owner, attempt, ordinal, frame, source));
        drop(s);
        if let Some(event) = event {
            telemetry::emit_stale_event(&event);
        }
        outcome
    }

    /// Verify and idempotently commit a flushed PNG from a reconnected worker
    /// (direct, relay or 1-hop mesh). Rejects tampered bytes via SHA-256 and
    /// canonical PNG decode; silently deduplicates if another lane already
    /// committed `unit.ordinal` in the meantime.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn commit_flush(
        &self,
        run: Id,
        owner: Owner,
        attempt: Id,
        unit: Unit,
        expected_sha256: Hash,
        bytes: Vec<u8>,
        elapsed_ms: u64,
    ) -> Result<FlushCommit> {
        ensure!(!bytes.is_empty(), "invalid image length");
        let digest = sha256(&bytes);
        ensure!(digest == expected_sha256, "flushed PNG SHA-256 mismatch");
        let id = EndpointId::from_bytes(&owner.peer)?;
        let this = self.clone();
        let stopped = CancellationToken::new();
        let _cancel = stopped.clone().drop_guard();
        let mut work = tokio::task::spawn_blocking(move || {
            let received = this.now();
            let mut stale: Option<&'static str> = None;
            let prepared = {
                let s = this.lock();
                let r = s.runs.get(&run).context("run closed")?;
                ensure!(this.allowed(&s, id, owner, r), "grant closed");
                let Some(&(issued_peer, issued_unit)) =
                    r.issued_attempts.get(&(attempt, unit.ordinal))
                else {
                    bail!("unissued flush attempt");
                };
                ensure!(
                    issued_peer == owner.peer && issued_unit == unit,
                    "wrong flush owner"
                );
                if let Some(done) = r.scheduler.done_hash(unit.ordinal) {
                    if r.scheduler.done_attempt(unit.ordinal) == Some(attempt) {
                        return Ok(FlushCommit::Duplicate(done));
                    }
                    stale = Some("flush_commit_other");
                    None
                } else if !r.scheduler.current(owner, attempt, unit.ordinal, received) {
                    stale = Some(if r.scheduler.dropped(unit.ordinal) {
                        "flush_commit_dropped"
                    } else {
                        "flush_commit_not_current"
                    });
                    None
                } else {
                    Some((
                        r.spec
                            .recipe
                            .dimensions()
                            .context("invalid image dimensions")?,
                        r.journal.clone(),
                    ))
                }
            };
            if let Some(source) = stale {
                this.note_stale_upload(run, owner, attempt, unit.ordinal, Some(unit.frame), source);
                return Ok(FlushCommit::StaleRejected);
            }
            let (dimensions, journal) = prepared.context("stale flush")?;
            let image = (this.0.decode)(&bytes, dimensions)?;
            let stored = sha256(&image);
            let receipt = Receipt {
                peer: owner.peer,
                epoch: owner.epoch,
                attempt,
                ordinal: unit.ordinal,
                frame: unit.frame,
                sha256: stored,
            };
            let flushed = journal.access(|j| {
                if j.contains(unit.ordinal) {
                    let s = this.lock();
                    let hash = s
                        .runs
                        .get(&run)
                        .and_then(|r| r.scheduler.done_hash(unit.ordinal))
                        .unwrap_or(digest);
                    return Ok(FlushCommit::Duplicate(hash));
                }
                let accept = || {
                    let mut s = this.lock();
                    let r = s.runs.get(&run).context("run closed")?;
                    ensure!(this.allowed(&s, id, owner, r), "grant closed");
                    let peer_cohort = s.peers[&id].cohort;
                    let (device, mixed) = (
                        peer_cohort.device,
                        !this.exact(peer_cohort, r.spec.recipe.device),
                    );
                    let now = this.now();
                    let r = s.runs.get_mut(&run).context("run closed")?;
                    ensure!(
                        !stopped.is_cancelled()
                            && !r.cancel.is_cancelled()
                            && r.access.current(&this, &r.spec.session),
                        "stale flush receipt"
                    );
                    let committed = r.scheduler.commit_reconnected(
                        owner,
                        attempt,
                        unit.ordinal,
                        digest,
                        elapsed_ms,
                        now,
                    )?;
                    if committed {
                        if r.scheduler.complete() {
                            r.swarm.revoke();
                        }
                        r.last_committed = Some(unit.frame);
                        if mixed && (r.mixed.is_none() || device != r.spec.recipe.device) {
                            r.mixed = Some(device);
                        }
                        let end_ms = received.duration_since(r.started).as_millis() as u64;
                        r.trace.push_back(json!({
                            "frame":unit.frame,"cycles":device.backend(),
                            "sha256":hex::encode(stored),"elapsed_ms":elapsed_ms,
                            "received_ms":end_ms
                        }));
                        if r.trace.len() > 48 {
                            r.trace.pop_front();
                        }
                        r.receipts.push_back((unit.ordinal, elapsed_ms));
                        *r.contributors.entry(owner.peer).or_default() += 1;
                    }
                    this.0.changed.notify_waiters();
                    Ok(if committed {
                        FlushCommit::Committed(digest)
                    } else {
                        FlushCommit::Duplicate(digest)
                    })
                };
                j.commit_checked(receipt, &image, accept)
            });
            match flushed {
                Ok(outcome) => Ok(outcome),
                Err(err)
                    if err.downcast_ref::<crate::scheduler::Reject>()
                        == Some(&crate::scheduler::Reject::Stale) =>
                {
                    this.note_stale_upload(
                        run,
                        owner,
                        attempt,
                        unit.ordinal,
                        Some(unit.frame),
                        "flush_commit_not_current",
                    );
                    Ok(FlushCommit::StaleRejected)
                }
                Err(err) => Err(err),
            }
        });
        let mut beat = tokio::time::interval(crate::link::BEAT);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(600);
        loop {
            tokio::select! {
                biased;
                result = &mut work => return result?,
                _ = tokio::time::sleep_until(deadline) => bail!("verification timeout"),
                _ = beat.tick() => {
                    let mut s = self.lock();
                    if !s.runs.get(&run).is_some_and(|r| self.allowed(&s, id, owner, r)) {
                        continue;
                    }
                    if let Some(r) = s.runs.get_mut(&run) {
                        r.authority_mut(owner).renew(owner, attempt, self.now());
                    }
                }
            }
        }
    }

    /// The CPU decoder and disk sync run outside the QUIC reader. Recheck
    /// authority *after* decoding under the same lock used for revoke/cancel.
    pub(crate) async fn commit(
        &self,
        run: Id,
        owner: Owner,
        attempt: Id,
        unit: Unit,
        bytes: Vec<u8>,
        elapsed_ms: u64,
    ) -> Result<Hash> {
        ensure!(!bytes.is_empty(), "invalid image length");
        let remote = if owner == LOCAL {
            None
        } else {
            Some(EndpointId::from_bytes(&owner.peer)?)
        };
        let this = self.clone();
        let stopped = CancellationToken::new();
        let _cancel = stopped.clone().drop_guard();
        let mut work = tokio::task::spawn_blocking(move || {
            let received = this.now();
            let mut stale_rejected = false;
            let prepared = {
                let s = this.lock();
                let r = s.runs.get(&run).context("run closed")?;
                if let Some(id) = remote {
                    ensure!(this.allowed(&s, id, owner, r), "grant closed");
                }
                let probe = r
                    .probes
                    .get(&owner)
                    .filter(|_| r.probing(owner))
                    .map(|p| p.slot);
                // If a racing late outbox flush already committed this ordinal while
                // this authorized `LOCAL` or sibling attempt was rendering, deduplicate
                // cleanly without failing the run or tearing down the sibling worker.
                if owner == LOCAL
                    && probe.is_none()
                    && !r.cancel.is_cancelled()
                    && r.issued_attempts
                        .get(&(attempt, unit.ordinal))
                        .is_some_and(|&(p, u)| p == owner.peer && u == unit)
                    && r.scheduler
                        .done_by_other(unit.ordinal, owner.peer)
                        .is_some()
                {
                    this.0.changed.notify_waiters();
                    return Ok(sha256(&bytes));
                }
                let current = r
                    .authority(owner)
                    .current(owner, attempt, unit.ordinal, received)
                    && unit == r.unit(unit.ordinal);
                if !current {
                    let genuine = r
                        .issued_attempts
                        .get(&(attempt, unit.ordinal))
                        .is_some_and(|&(p, u)| p == owner.peer && u == unit)
                        && r.scheduler
                            .stale_upload(owner, attempt, unit.ordinal, received);
                    if genuine {
                        stale_rejected = true;
                        None
                    } else {
                        bail!("stale result");
                    }
                } else {
                    Some((
                        r.spec
                            .recipe
                            .dimensions()
                            .context("invalid image dimensions")?,
                        r.journal.clone(),
                        probe,
                    ))
                }
            };
            if stale_rejected {
                this.note_stale_upload(
                    run,
                    owner,
                    attempt,
                    unit.ordinal,
                    Some(unit.frame),
                    "result_rejected",
                );
                bail!("stale_lease_rejected");
            }
            let (dimensions, journal, probe) = prepared.context("stale result")?;
            let reference = probe.map(|_| journal.access(|j| j.read(0))).transpose()?;
            let digest = sha256(&bytes);
            let image = (this.0.decode)(&bytes, dimensions)?;
            let stored = sha256(&image);
            let metrics = reference
                .map(|reference| png::compare(&reference, &image, dimensions))
                .transpose()?;
            let receipt = Receipt {
                peer: owner.peer,
                epoch: owner.epoch,
                attempt,
                ordinal: probe.unwrap_or(unit.ordinal),
                frame: unit.frame,
                sha256: stored,
            };
            journal.access(|j| {
                if owner == LOCAL && probe.is_none() && j.contains(unit.ordinal) {
                    let s = this.lock();
                    if let Some(r) = s.runs.get(&run)
                        && !r.cancel.is_cancelled()
                        && r.issued_attempts
                            .get(&(attempt, unit.ordinal))
                            .is_some_and(|&(p, u)| p == owner.peer && u == unit)
                        && r.scheduler
                            .done_by_other(unit.ordinal, owner.peer)
                            .is_some()
                    {

                        this.0.changed.notify_waiters();
                        return Ok(digest);
                    }
                }
                let accept = || {
                let mut s = this.lock();
                let r = s.runs.get(&run).context("run closed")?;
                let (device, mixed) = if let Some(id) = remote {
                    ensure!(this.allowed(&s, id, owner, r), "grant closed");
                    let peer = s.peers[&id].cohort;
                    (peer.device, !this.exact(peer, r.spec.recipe.device))
                } else {
                    (r.spec.recipe.device, false)
                };
                let now = this.now();
                let r = s.runs.get_mut(&run).context("run closed")?;
                ensure!(
                    !stopped.is_cancelled()
                        && !r.cancel.is_cancelled()
                        && r.access.current(&this, &r.spec.session)
                        && r.authority(owner)
                            .current(owner, attempt, unit.ordinal, now),
                    "stale receipt"
                );
                let committed = r.authority_mut(owner).commit(
                    owner,
                    attempt,
                    unit.ordinal,
                    digest,
                    elapsed_ms,
                    now,
                )?;
                if let Some(metrics) = metrics {
                    let probe = r.probes.get_mut(&owner).context("unknown calibration")?;
                    probe.metrics = Some(metrics);
                    if !metrics.passes(r.spec.calibration) {
                        r.declined.insert(owner.peer);
                        r.refusal = Some(
                            json!({"reason":"calibration_failed","worker":hex::encode(owner.peer),
                        "mae_milli":metrics.mae_milli,"max":metrics.max,
                        "p99_99":metrics.p99_99,"outliers_gt32":metrics.outliers_gt32}),
                        );
                        if r.access.skip_home {
                            // Cross-check failed between untrusted cloud peers with no Home
                            // reference frame: fail closed rather than publishing uncorroborated pixels.
                            r.cancel.cancel();
                            r.swarm.revoke();
                            r.scheduler.cancel();
                            for probe in r.probes.values_mut() {
                                probe.scheduler.cancel();
                            }
                        }
                    }
                } else if committed {
                    if r.scheduler.complete() {
                        r.swarm.revoke();
                    }
                    r.last_committed = Some(unit.frame);
                    // A later same-backend contributor must not mask an earlier
                    // cross-backend contribution in the public device report.
                    if mixed && (r.mixed.is_none() || device != r.spec.recipe.device) {
                        r.mixed = Some(device);
                    }
                    let end_ms = received.duration_since(r.started).as_millis() as u64;
                    r.trace
                        .push_back(json!({"frame":unit.frame,"cycles":device.backend(),
                    "sha256":hex::encode(stored),"elapsed_ms":elapsed_ms,
                    "received_ms":end_ms}));
                    if r.trace.len() > 48 {
                        r.trace.pop_front();
                    }
                    r.receipts.push_back((unit.ordinal, elapsed_ms));
                    if owner == LOCAL {
                        r.local_count += 1;
                    } else {
                        *r.contributors.entry(owner.peer).or_default() += 1;
                    }
                }
                this.0.changed.notify_waiters();
                Ok(digest)
            };
            j.commit_checked(receipt, &image, accept)
            })
        });
        // The verifier and journal run on the blocking pool. Neither a
        // second lane nor a slow disk should consume this attempt's TTL.
        let mut beat = tokio::time::interval(crate::link::BEAT);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(600);
        loop {
            tokio::select! {
                biased;
                result=&mut work=>return result?,
                _=tokio::time::sleep_until(deadline)=>bail!("verification timeout"),
                _=beat.tick()=>{
                    let mut s = self.lock();
                    if let Some(id) = remote
                        && !s.runs.get(&run).is_some_and(|r| self.allowed(&s, id, owner, r))
                    {
                        continue;
                    }
                    if let Some(r)=s.runs.get_mut(&run) {
                        // False includes a successful commit racing its task
                        // notification. Only the fenced writer decides acceptance.
                        r.authority_mut(owner).renew(owner,attempt,self.now());
                    }
                }
            }
        }
    }
}

pub(crate) enum FlushCheck {
    NeedBytes { unit: Unit, recipe: crate::Recipe },
    AlreadyCommitted(Hash),
    Discard(crate::wire::Reason),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FlushCommit {
    Committed(Hash),
    Duplicate(Hash),
    /// A real older/superseded attempt; the caller must send
    /// `FlushDiscard(Reason::StaleLease)` and count the rejection.
    StaleRejected,
}

fn queue(lease: Lease) -> VecDeque<(Id, Unit)> {
    lease
        .units
        .into_iter()
        .map(|u| (lease.attempt, u))
        .collect()
}

pub enum Event {
    Render {
        attempt: Id,
        unit: Unit,
    },
    Verified {
        unit: Unit,
        png: Vec<u8>,
        elapsed_ms: u64,
        done: u32,
    },
    Complete,
}

/// RAII run authority, owned only by the originating process's local channel.
pub struct RunHandle {
    home: Home,
    id: Id,
    local: VecDeque<(Id, Unit)>,
    delivered: u32,
}

impl RunHandle {
    /// Measured by the local actor around its native call. Advisory only:
    /// wall-clock adjustments must never influence a lease or a commit.
    pub fn local_interval(&self, unit: Unit, started: u64, ended: u64) {
        if let Some(r) = self.home.lock().runs.get_mut(&self.id)
            && let Some(row) = r.trace.iter_mut().rev().find(|row| {
                row["frame"] == unit.frame
                    && row["cycles"] == r.spec.recipe.device.backend()
                    && row["started_us"].is_null()
            })
        {
            row["started_us"] = started.into();
            row["ended_us"] = ended.into();
        }
    }

    /// A completed broker run with no remote contributor is still valid.
    /// Explain why it stayed local, without authorizing a second render.
    pub fn home_only(&self) -> Option<Value> {
        let state = self.home.lock();
        let run = state.runs.get(&self.id)?;
        (!run.access.skip_home && run.contributors.is_empty()).then(|| {
            run.refusal
                .clone()
                .unwrap_or_else(|| json!({"reason":"home_finished_before_delegation"}))
        })
    }

    pub fn refusal(&self) -> Option<Value> {
        self.home.lock().runs.get(&self.id)?.refusal.clone()
    }

    pub fn mixed(&self) -> Option<Device> {
        self.home.lock().runs.get(&self.id).and_then(|r| r.mixed)
    }
    pub fn id(&self) -> Id {
        self.id
    }

    /// Hold `Event::Complete` and terminal telemetry until the invocation confirms publication
    /// via [`RunHandle::finish_publication`]. Set before driving the run; a dropped handle fails
    /// closed instead of reporting complete.
    pub fn require_publication(&mut self) -> Result<()> {
        let mut state = self.home.lock();
        let run = state.runs.get_mut(&self.id).context("run closed")?;
        ensure!(run.publication.is_none(), "publication already tracked");
        ensure!(
            !run.cancel.is_cancelled() && run.access.current(&self.home, &run.spec.session),
            "run closed"
        );
        run.publication = Some(Publication::Pending);
        drop(state);
        self.home.0.changed.notify_waiters();
        Ok(())
    }

    /// Record the invocation's publication result. Returns true only when publication succeeded
    /// after every frame was committed and delivered, authority is live and the run was tracked.
    pub fn finish_publication(&self, ok: bool) -> bool {
        self.home.finish_publication(self.id, ok)
    }

    pub fn publication_pending(&self) -> bool {
        self.home
            .lock()
            .runs
            .get(&self.id)
            .is_some_and(|r| r.publication == Some(Publication::Pending) && r.scheduler.complete())
    }

    pub fn cancel(&self) {
        self.home.cancel(self.id);
    }

    pub fn renew(&self, attempt: Id) -> bool {
        self.home.lock().runs.get_mut(&self.id).is_some_and(|r| {
            r.access.current(&self.home, &r.spec.session)
                && r.scheduler.renew(LOCAL, attempt, self.home.now())
        })
    }

    pub async fn rendered(
        &self,
        attempt: Id,
        unit: Unit,
        png: Vec<u8>,
        elapsed_ms: u64,
    ) -> Result<()> {
        self.home
            .commit(self.id, LOCAL, attempt, unit, png, elapsed_ms)
            .await?;
        Ok(())
    }

    pub async fn next(&mut self) -> Result<Event> {
        loop {
            let changed = self.home.0.changed.notified();
            let receipt = {
                self.home.tick_grace();
                let mut s = self.home.lock();
                let now = self.home.now();

                let r = s.runs.get(&self.id).context("run closed")?;
                let ready = r.lanes(&s);
                if let Some(target) = r.direct
                    && !r.scheduler.complete()
                {
                    let id = EndpointId::from_bytes(&target.peer)?;
                    let reconnecting_ok = s.peers.get(&id).is_some_and(|p| {
                        p.state == "reconnecting"
                            && !p.health_status.is_dead()
                            && p.grace_deadline.is_some_and(|d| now < d)
                    });
                    ensure!(
                        r.refusal.is_none()
                            && (reconnecting_ok
                                || (self.home.allowed(&s, id, target, r)
                                    && !matches!(s.peers[&id].state, "yielded" | "unavailable"))),
                        "worker unavailable"
                    );
                }
                if r.access.skip_home && !r.scheduler.complete() {
                    let any_viable = s.peers.iter().any(|(&id, p)| {
                        let reconnecting_ok = p.state == "reconnecting"
                            && !p.health_status.is_dead()
                            && p.grace_deadline.is_some_and(|d| now < d)
                            && r.access.includes(id, p.cloud)
                            && !r.declined.contains(&p.owner.peer);
                        let live_ok = !r.declined.contains(&p.owner.peer)
                            && self.home.allowed(&s, id, p.owner, r)
                            && !matches!(p.state, "yielded" | "unavailable");
                        reconnecting_ok || live_ok
                    });
                    if !any_viable {
                        let r = s.runs.get_mut(&self.id).context("run closed")?;
                        r.refusal
                            .get_or_insert_with(|| json!({"reason": "worker_unavailable"}));
                        bail!("cloud workers unavailable");
                    }
                }
                let r = s.runs.get_mut(&self.id).context("run closed")?;
                ensure!(!r.cancel.is_cancelled(), "cancelled");
                ensure!(
                    r.access.current(&self.home, &r.spec.session),
                    "generation closed"
                );
                ensure!(
                    !matches!(r.publication, Some(Publication::Failed)),
                    "publication failed"
                );
                let expired = r.scheduler.expire(now);
                if !expired.is_empty() {
                    self.home.0.changed.notify_waiters();
                }
                if r.direct.is_some()
                    && (!expired.is_empty()
                        || (r.scheduler.pending() > 0 && !r.scheduler.can_delegate()))
                {
                    r.refusal = Some(json!({"reason":"worker_timeout"}));
                    bail!("worker lease expired");
                }
                if let Some((n, elapsed_ms)) = r.receipts.pop_front() {
                    Some((r.journal.clone(), r.unit(n), elapsed_ms))
                } else if r.scheduler.complete() {
                    match r.publication {
                        Some(Publication::Pending) => None,
                        _ => return Ok(Event::Complete),
                    }
                } else {
                    if r.scheduler.failed() {
                        bail!("attempt limit exceeded");
                    }
                    if !r.access.skip_home
                        && r.direct.is_none()
                        && self.local.is_empty()
                        && let Some(lease) = r.scheduler.pull(LOCAL, ready, now)
                    {
                        r.record_issued(LOCAL, &lease);
                        self.local = queue(lease);
                    }
                    if let Some((attempt, unit)) = self.local.pop_front() {
                        ensure!(
                            r.scheduler.current(LOCAL, attempt, unit.ordinal, now),
                            "expired local attempt"
                        );
                        self.home.0.changed.notify_waiters();
                        return Ok(Event::Render { attempt, unit });
                    }
                    None
                }
            };
            if let Some((journal, unit, elapsed_ms)) = receipt {
                // Delivery is synchronous once the receipt is queued. The
                // daemon drives this on a dedicated session thread; yield
                // the executor slot if called from a pool thread instead.
                let read = || journal.access(|j| j.read(unit.ordinal));
                let png = if matches!(
                    tokio::runtime::Handle::current().runtime_flavor(),
                    tokio::runtime::RuntimeFlavor::MultiThread
                ) {
                    tokio::task::block_in_place(read)?
                } else {
                    read()?
                };
                // A cancellation or generation change may have won while
                // the journal was being read without the broker lock.
                let state = self.home.lock();
                let active = state.runs.get(&self.id).context("run closed")?;
                ensure!(!active.cancel.is_cancelled(), "cancelled");
                ensure!(
                    active.access.current(&self.home, &active.spec.session),
                    "generation closed"
                );
                self.delivered += 1;
                return Ok(Event::Verified {
                    unit,
                    png,
                    elapsed_ms,
                    done: self.delivered,
                });
            }
            let _ = tokio::time::timeout(Duration::from_secs(1), changed).await;
        }
    }
}

impl State {
    pub(crate) fn prune_idle_reconnecting(&mut self) {
        let stale: Vec<EndpointId> = self
            .peers
            .iter()
            .filter(|(_, p)| {
                if p.state != "reconnecting" {
                    return false;
                }
                let owner = p.reconnecting_owner.unwrap_or(p.owner);
                !self.runs.values().any(|r| {
                    !r.cancel.is_cancelled()
                        && !r.scheduler.complete()
                        && !r.scheduler.held_by(owner).is_empty()
                })
            })
            .map(|(&id, _)| id)
            .collect();
        for id in stale {
            self.peers.remove(&id);
        }
    }
}

impl Home {
    /// Mark a publication-tracked run complete only after its public files were durably
    /// published. Invalid, duplicate, cancelled or closed runs fail closed.
    pub fn finish_publication(&self, id: Id, ok: bool) -> bool {
        let mut state = self.lock();
        let accepted = match state.runs.get_mut(&id) {
            Some(run) if run.publication == Some(Publication::Pending) => {
                let accepted = ok
                    && run.scheduler.complete()
                    && run.receipts.is_empty()
                    && !run.cancel.is_cancelled()
                    && run.access.current(self, &run.spec.session);
                run.publication = Some(if accepted {
                    Publication::Published
                } else {
                    Publication::Failed
                });
                accepted
            }
            _ => false,
        };
        drop(state);
        self.0.changed.notify_waiters();
        accepted
    }

    pub fn cancel(&self, id: Id) {
        {
            let mut s = self.lock();
            if let Some(r) = s.runs.get_mut(&id) {
                r.cancel.cancel();
                r.swarm.revoke();
                r.scheduler.cancel();
                for probe in r.probes.values_mut() {
                    probe.scheduler.cancel();
                }
            }
            s.prune_idle_reconnecting();
        }
        self.0.changed.notify_waiters();
    }
}

impl Drop for RunHandle {
    fn drop(&mut self) {
        let mut s = self.home.lock();
        if let Some(mut r) = s.runs.remove(&self.id) {
            s.order.retain(|id| id != &self.id);
            r.swarm.revoke();
            if !r.cancel.is_cancelled() {
                s.retire_run(&r);
            }
            if !r.completed() {
                r.cancel.cancel();
                r.scheduler.cancel();
                for probe in r.probes.values_mut() {
                    probe.scheduler.cancel();
                }
            }
            s.prune_idle_reconnecting();
            s.live.finish(&r);
            s.history.push_front(r.summary());
            s.history.truncate(HISTORY);
            drop(s);
            self.home.0.changed.notify_waiters();
            drop(r);
        }
    }
}

#[cfg(test)]
mod publication_tests {
    use super::*;
    use crate::{Product, Recipe, trust::Role};
    use ba_protocol::farm::RunSpec;

    fn pixels() -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut encoder = ::png::Encoder::new(&mut bytes, 8, 8);
        encoder.set_color(::png::ColorType::Rgba);
        encoder.set_depth(::png::BitDepth::Eight);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&[128; 8 * 8 * 4])
            .unwrap();
        bytes
    }

    fn run() -> (tempfile::TempDir, Home, RunHandle) {
        let dir = tempfile::tempdir().unwrap();
        let cohort = Cohort {
            abi: [1; 32],
            profile: [2; 32],
            device: Device::Cpu,
        };
        let home = Home::new(
            Trust::open(&dir.path().join("home"), Role::Home).unwrap(),
            dir.path().join("runs"),
            vec![cohort],
        )
        .unwrap();
        let spec = RunSpec {
            worker: None,
            calibration: Default::default(),
            session: "film".into(),
            job: None,
            recipe: Recipe {
                product: Product::Sequence,
                device: Device::Cpu,
                width: 8,
                height: 8,
                percentage: 100,
                samples: 1,
            },
            frames: vec![1],
            chunk_size: 1,
        };
        let generation = [9; 16];
        let mut scene = vec![57; 4096];
        scene[..7].copy_from_slice(b"BLENDER");
        let manifest = Manifest::from_bytes(&scene, spec.recipe).unwrap();
        let descriptor = manifest.encode().unwrap();
        let digest = sha256(&descriptor);
        let id = random();
        std::fs::create_dir_all(dir.path().join("runs")).unwrap();
        let journal = Journal::create(
            &dir.path().join("runs"),
            id,
            generation,
            digest,
            manifest.recipe_hash(),
        )
        .unwrap();
        let mut scheduler = Scheduler::new(&spec.frames, spec.chunk_size).unwrap();
        let first = scheduler.pull(LOCAL, 1, home.now()).unwrap();
        let local = queue(first);
        let run = Run {
            id,
            access: Access {
                lan: Some(generation),
                cloud: None,
                skip_home: false,
            },
            identities: BTreeMap::new(),
            spec,
            scene_label: String::new(),
            direct: None,
            bundle: Arc::new(Bundle {
                view: None,
                scene: Arc::new(scene),
                manifest,
                descriptor,
                digest,
            }),
            slices: None,
            swarm: Default::default(),
            peer_bytes: 0,
            sample_bytes: 0,
            max_sample_bytes: 0,
            scheduler,
            cancel: CancellationToken::new(),
            declined: BTreeSet::new(),
            restarted: BTreeSet::new(),
            refusal: None,
            last_committed: None,
            input: 0,
            hits: 0,
            output: 0,
            relay: Default::default(),
            publication: None,
            journal: Arc::new(RunJournal(Mutex::new(Some(journal)))),
            receipts: VecDeque::new(),
            local_count: 0,
            calibration_leader: None,
            probes: BTreeMap::new(),
            next_probe_slot: 0,
            mixed: None,
            trace: VecDeque::new(),
            stale_rejections: 0,
            started: home.now(),
            contributors: BTreeMap::new(),
            issued_attempts: local
                .iter()
                .map(|&(attempt, unit)| ((attempt, unit.ordinal), (LOCAL.peer, unit)))
                .collect(),
        };
        home.lock().runs.insert(id, run);
        home.0.changed.notify_waiters();
        (
            dir,
            home.clone(),
            RunHandle {
                home,
                id,
                local,
                delivered: 0,
            },
        )
    }

    async fn commit(run: &mut RunHandle) {
        let Event::Render { attempt, unit } = run.next().await.unwrap() else {
            panic!("missing local render");
        };
        run.rendered(attempt, unit, pixels(), 1).await.unwrap();
        let Event::Verified { done, .. } = run.next().await.unwrap() else {
            panic!("missing verified receipt");
        };
        assert_eq!(done, 1);
    }

    #[tokio::test]
    async fn complete_waits_for_publication_ack() {
        let (_dir, home, mut run) = run();
        run.require_publication().unwrap();
        commit(&mut run).await;
        assert!(
            tokio::time::timeout(Duration::from_millis(100), run.next())
                .await
                .is_err()
        );
        assert!(run.publication_pending());
        let jobs = home.telemetry().jobs;
        assert_eq!(jobs[0].verified, 1);
        assert_eq!(jobs[0].stage, "publishing");
        assert!(run.finish_publication(true));
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(2), run.next())
                .await
                .unwrap()
                .unwrap(),
            Event::Complete
        ));
        assert_eq!(home.telemetry().jobs[0].stage, "complete");
    }

    #[tokio::test]
    async fn failed_publication_never_reports_complete() {
        let (_dir, home, mut run) = run();
        run.require_publication().unwrap();
        commit(&mut run).await;
        assert!(!run.finish_publication(false));
        assert!(run.next().await.is_err());
        assert_eq!(home.telemetry().jobs[0].stage, "failed");
        drop(run);
        assert_ne!(home.snapshot()["jobs"][0]["stage"], "complete");
    }

    #[tokio::test]
    async fn dropped_pending_publication_fails_closed() {
        let (_dir, home, mut run) = run();
        run.require_publication().unwrap();
        commit(&mut run).await;
        drop(run);
        let snapshot = home.snapshot();
        let job = &snapshot["jobs"][0];
        assert_eq!(job["stage"], "cancelled");
    }
}
