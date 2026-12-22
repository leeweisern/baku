//! Lazy farm entry points. A normal daemon sees only the live host-config
//! activation bit. Only the two broker modes construct an async runtime,
//! touch identity state, or open an iroh endpoint.
mod admin;
mod child;
mod ipc;
mod launcher;
mod linked;
#[cfg(target_os = "linux")]
mod linux_pool;
#[cfg(target_os = "macos")]
mod metal;
#[cfg(all(test, target_os = "linux", feature = "script"))]
mod physical;
mod scratch;
#[cfg(unix)]
mod shader;
#[cfg(all(unix, feature = "test-hooks"))]
#[doc(hidden)]
pub use shader::{restore as restore_probe_cache, save_probe};
mod telemetry;
mod watch;
#[cfg(any(windows, test))]
mod windows_gpu;

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use watch::Service as WatchService;

use admin::{Admin, Reply};
use anyhow::{Context, Result, bail, ensure};
use ba_farm::{
    Device, Hash,
    broker::Home,
    endpoint::Network,
    iroh::EndpointId,
    trust::{Role, Trust},
    worker::Worker,
};
use ba_protocol::{
    BaConfig,
    platform::{self, OwnerOnly},
    transport,
};
use ba_supervisor::farm;
use serde::Deserialize;
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
    time::Duration,
};
use tokio::{
    sync::mpsc,
    task::JoinSet,
    time::{Instant, interval, sleep_until},
};

pub(crate) const WAIT_STAGE: &str = "farm_wait";
pub(crate) const RESUME_STAGE: &str = "farm_resume";

fn timestamp_us() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

pub(crate) fn install(root: &Path, session: &str) {
    ba_commands::render_plan::install(Some(Box::new(ipc::Client {
        root: root.to_path_buf(),
        session: session.to_owned(),
    })));
}

fn check_edit_project(root: &Path) -> Result<()> {
    ensure!(
        root.is_absolute()
            && root.file_name().is_some()
            && !root
                .components()
                .any(|c| c == std::path::Component::ParentDir),
        "edit project must be an absolute project directory without '..'"
    );
    Ok(())
}

#[derive(Default)]
struct BrokerOptions {
    cpu: bool,
    edit_projects: Vec<PathBuf>,
    read_only: bool,
}

impl BrokerOptions {
    fn parse(role: Role, flags: &[String]) -> Result<Self> {
        let mut options = Self::default();
        let mut args = flags.iter();
        while let Some(flag) = args.next() {
            match flag.as_str() {
                "--cpu" if role == Role::Worker && !options.cpu => options.cpu = true,
                "--read-only" if !options.read_only => options.read_only = true,
                "--edit-project" => {
                    let root =
                        PathBuf::from(args.next().context("--edit-project requires a directory")?);
                    check_edit_project(&root)?;
                    options.edit_projects.push(root);
                }
                _ => bail!("invalid broker argument: {flag}"),
            }
        }
        Ok(options)
    }
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Policy {
    control_peers: ba_farm::watch::ControlGrants,
    farm_peers: ba_farm::watch::FarmGrants,
    edit_projects: Vec<PathBuf>,
    read_only: bool,
    peer_names: std::collections::BTreeMap<String, String>,
    relay: bool,
    mdns: bool,
    mixed: Option<bool>,
    loopback: bool,
    device: Option<String>,
    max_scene_bytes: Option<u64>,
    cache_budget_gb: Option<u64>,
}

impl Policy {
    fn cache_config(
        &self,
        override_gb: Option<std::ffi::OsString>,
    ) -> Result<ba_farm::store::Config> {
        let mut config = ba_farm::store::Config::default();
        let gb = override_gb
            .map(|v| {
                v.to_str()
                    .and_then(|s| s.parse::<u64>().ok())
                    .context("invalid BAKU_FARM_CACHE_GB")
            })
            .transpose()?
            .or(self.cache_budget_gb);
        if let Some(gb) = gb {
            ensure!(
                (1..=2048).contains(&gb),
                "farm cache budget must be 1..=2048 GiB"
            );
            config.budget = gb << 30;
        }
        Ok(config)
    }

    fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("farm-policy.json");
        match fs::File::open(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            file => {
                let file = file?;
                ensure!(
                    file.metadata()?.len() <= 8192 && !path.is_symlink(),
                    "invalid farm policy"
                );
                let policy: Self = serde_json::from_reader(file.take(8192))?;
                for root in &policy.edit_projects {
                    check_edit_project(root)?;
                }
                Ok(policy)
            }
        }
    }

    // Cross-OS GPU sequences still require the same clean release ABI and
    // a per-scene comparison. Keep CPU profiles opt-in and allow strict pins.
    fn mixed(&self, device: Device) -> bool {
        self.mixed
            .unwrap_or(device != Device::Cpu && launcher::known_release())
    }

    fn with_options(mut self, options: BrokerOptions) -> Self {
        if options.cpu {
            self.device = Some("CPU".into());
        }
        // A one-off selection replaces the entire list. Neither source can
        // undo a read-only restriction imposed by the other.
        if !options.edit_projects.is_empty() {
            self.edit_projects = options.edit_projects;
        }
        self.read_only |= options.read_only;
        self
    }

    fn watch_service(&self, root: PathBuf, peers: ba_farm::watch::Peers) -> Result<watch::Service> {
        watch::Service::new(root, peers)
            .with_control(self.control_peers.clone())
            .with_farm_grants(self.farm_peers.clone())
            .with_edits(&self.edit_projects, self.read_only)
            .context(Permanent("invalid farm edit project configuration"))
    }

    fn devices(&self, cfg: &BaConfig) -> Result<Vec<Device>> {
        self.candidates(cfg, platform_gpus)
    }

    fn candidates(
        &self,
        cfg: &BaConfig,
        detect: impl FnOnce() -> Vec<Device>,
    ) -> Result<Vec<Device>> {
        let can_gpu = cfg.gpu != ba_protocol::GpuMode::Off && cfg.gpu_slots > 0;
        let requested = self.device.as_deref().unwrap_or(&cfg.cycles_device);
        if !can_gpu {
            ensure!(
                self.device.is_none() || matches!(requested, "AUTO" | "CPU"),
                "GPU admission is disabled"
            );
            return Ok(vec![Device::Cpu]);
        }
        if !matches!(requested, "AUTO" | "GPU") {
            return Ok(vec![
                Device::from_backend(requested).context("unsupported farm device")?,
            ]);
        }

        let mut devices = detect();
        if requested == "AUTO" {
            devices.push(Device::Cpu);
        }
        ensure!(!devices.is_empty(), "no supported farm GPU");
        Ok(devices)
    }

    fn home_cohorts(
        &self,
        cfg: &BaConfig,
        certify: impl Fn(Device, bool) -> Result<ba_farm::broker::Cohort>,
    ) -> Result<Vec<ba_farm::broker::Cohort>> {
        let mut cohorts = vec![certify(Device::Cpu, self.mixed(Device::Cpu))?];
        for device in self
            .devices(cfg)
            .context(Permanent("invalid farm device policy"))?
            .into_iter()
            .rev()
        {
            if device != Device::Cpu {
                match certify(device, self.mixed(device)) {
                    Ok(cohort) => cohorts.push(cohort),
                    Err(e) if self.device.is_none() => eprintln!(
                        "ba-daemon: skipping uncertified Home {}: {e:#}",
                        device.backend()
                    ),
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(cohorts)
    }

    fn network(&self) -> Network {
        Network {
            relay: self.relay,
            mdns: self.mdns,
            loopback: self.loopback,
        }
    }
}

#[cfg(target_os = "linux")]
fn assigned_gpu() -> bool {
    !std::env::var(platform::ENV_GPU_DEVICE_PROBE).is_ok_and(|v| v.trim() == "none")
        && !platform::nvidia_cards(Path::new("/dev")).is_empty()
}

fn platform_gpus() -> Vec<Device> {
    #[cfg(not(target_os = "linux"))]
    if platform::usable_gpu_device().is_none() {
        return vec![];
    }
    // Try only platform candidates. A driver file or OS is never proof
    // of availability: each worker must pass its own exact-device probe.
    #[cfg(target_os = "linux")]
    let gpu = if assigned_gpu() {
        &[Device::Optix, Device::Cuda][..]
    } else {
        &[]
    };
    #[cfg(target_os = "macos")]
    let gpu = &[Device::Metal];
    #[cfg(windows)]
    let gpu: &[Device] = if platform::nvidia_driver_present() {
        &[Device::Optix, Device::Cuda, Device::Hip, Device::Oneapi]
    } else {
        &[Device::Hip, Device::Oneapi]
    };
    gpu.to_vec()
}

#[test]
fn worker_policy_respects_pins_and_gpu_admission() {
    let mut cfg = BaConfig::default();
    let mut policy = Policy::default();
    assert!(!policy.mixed(Device::Cpu));
    assert_eq!(policy.mixed(Device::Metal), launcher::known_release());
    policy.mixed = Some(false);
    assert!(!policy.mixed(Device::Optix));
    assert_eq!(policy.devices(&cfg).unwrap().last(), Some(&Device::Cpu));
    policy.device = Some("CUDA".into());
    assert_eq!(policy.devices(&cfg).unwrap(), [Device::Cuda]);
    cfg.gpu_slots = 0;
    assert!(policy.devices(&cfg).is_err());
    policy.device = Some("GPU".into());
    assert!(policy.devices(&cfg).is_err());
    policy.device = Some("AUTO".into());
    assert_eq!(policy.devices(&cfg).unwrap(), [Device::Cpu]);
}

fn trust_dir() -> Result<PathBuf> {
    let dir = platform::config_dir();
    ensure!(
        dir.is_absolute() && dir != std::env::temp_dir().join("baku") && !dir.is_symlink(),
        "pairing requires a private local configuration directory"
    );
    Ok(dir)
}

fn state_dir() -> Result<PathBuf> {
    let parent = platform::state_dir();
    ensure!(
        parent.is_absolute() && parent != std::env::temp_dir().join("baku") && !parent.is_symlink(),
        "farm needs private local state"
    );
    Ok(farm::private_dir(&parent)?)
}

fn names(root: &Path) -> Result<ba_farm::trust::Names> {
    let parent = platform::state_dir();
    let state = parent.join("farm");
    ensure!(
        parent.is_absolute() && !parent.is_symlink() && !state.is_symlink(),
        "invalid farm state"
    );
    Ok(ba_farm::trust::Names::new(
        &state,
        root,
        &trust_dir()?,
        &std::path::absolute(ba_commands::handlers::config::config_path())?,
    ))
}

fn purge_cache() -> Result<()> {
    let state = state_dir()?;
    #[cfg(unix)]
    shader::purge(&state)?;
    let dir = state.join("cache");
    if dir.try_exists()? {
        ensure!(!dir.is_symlink(), "invalid cache directory");
        fs::remove_dir_all(dir)?;
    }
    Ok(())
}

fn respond_ready(activate: bool) -> Result<()> {
    if activate {
        let mut out = std::io::stdout().lock();
        out.write_all(&[1])?;
        out.flush()?;
    }
    Ok(())
}

fn host(
    home: &Home,
    root: &Path,
    addr: ba_farm::iroh::EndpointAddr,
    session: &str,
    worker: &str,
) -> Result<Reply> {
    let id = worker.parse::<EndpointId>()?;
    let generation = farm::grant(root, session)?;
    let ticket = home.host_named(id, session, generation, addr)?;
    admin::enabled(true)?;
    match ticket {
        Some(invite) => Ok(Reply::Ticket {
            home: home.id().to_string(),
            id: invite.id.iter().map(|b| format!("{b:02x}")).collect(),
            expires: invite.expires_at,
            text: invite.encode(),
        }),
        None => Ok(Reply::Ok),
    }
}

// A LAN-only address book (e.g. while the relay is still connecting)
// is not a usable rendezvous for a rented worker. The network has already
// filtered the routes against the configured relay map.
fn cloud_route(network: Network, addr: &ba_farm::iroh::EndpointAddr) -> bool {
    if network.loopback {
        addr.ip_addrs()
            .any(|a| a.ip().is_loopback() && a.port() != 0)
    } else {
        network.relay && addr.relay_urls().next().is_some()
    }
}

fn invite(
    home: &Home,
    root: &Path,
    network: Network,
    addr: ba_farm::iroh::EndpointAddr,
    session: &str,
    lifetime_s: u64,
) -> Result<Reply> {
    ensure!(cloud_route(network, &addr), "no cloud route available");
    let document = farm::grant(root, session)?;
    let (id, token) = home.invite(session, document, addr, lifetime_s)?;
    if let Err(error) = admin::enabled(true) {
        let _ = home.revoke(&id);
        return Err(error);
    }
    Ok(Reply::Invitation { id, token })
}

fn permit(
    home: &Home,
    root: &Path,
    session: &str,
    invites: &[String],
    skip_home: bool,
) -> Result<Reply> {
    let document = farm::generation(root, session)?.context("missing document generation")?;
    Ok(Reply::Permit(home.permit_with_options(
        session, document, invites, skip_home,
    )?))
}

fn document_check(root: PathBuf) -> impl Fn(&str, ba_farm::Id) -> bool {
    move |name, document| matches!(farm::generation(&root, name), Ok(Some(current)) if current == document)
}

/// Latch a validated sibling version until all existing work has committed.
/// Both the broker clock and the pre-admission checks share this decision.
struct Upgrade {
    running: farm::upgrade::Broker,
    target: OnceLock<PathBuf>,
}

impl Upgrade {
    fn pending(&self) -> bool {
        if self.target.get().is_none()
            && let Some(path) = self.running.replacement()
        {
            let _ = self.target.set(path);
        }
        self.target.get().is_some()
    }
}

/// A login manager retries crashes. Persisted configuration and trust
/// errors need operator action instead of another identical launch.
#[derive(Debug)]
struct Permanent(&'static str);

impl std::fmt::Display for Permanent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

async fn listen(
    home: &Home,
    network: Network,
    port_file: &Path,
    reads: watch::Service,
) -> Result<ba_farm::home::Server> {
    let port = match fs::read_to_string(port_file) {
        Ok(text) => text
            .trim()
            .parse::<u16>()
            .context(Permanent("invalid home.port"))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
        Err(e) => return Err(e.into()),
    };
    let register = |r| reads.clone().register(r);
    let server = match home.listen_with(network, port, register).await {
        Ok(server) => server,
        Err(e)
            if port != 0
                && !home.active()
                && e.chain().any(|cause| {
                    cause
                        .downcast_ref::<std::io::Error>()
                        .is_some_and(|err| err.kind() == std::io::ErrorKind::AddrInUse)
                }) =>
        {
            home.listen_with(network, 0, register).await?
        }
        Err(e) => return Err(e).with_context(|| format!("binding farm home UDP port {port}")),
    };
    let actual = server.port()?;
    if actual != port {
        ba_supervisor::durable::write_atomic(port_file, actual.to_string().as_bytes())?;
    }
    Ok(server)
}

struct Broker {
    upgrade: Arc<Upgrade>,
    root: PathBuf,
    state: PathBuf,
    policy: Policy,
    config: BaConfig,
    activate: bool,
    requests: mpsc::Receiver<admin::Request>,
}

fn worker_launcher(
    root: &Path,
    state: &Path,
    config: BaConfig,
    device: Device,
) -> Result<launcher::Launcher> {
    Ok(launcher::Launcher {
        #[cfg(target_os = "linux")]
        isolation: Default::default(),
        #[cfg(target_os = "linux")]
        linux_pool: Default::default(),
        #[cfg(target_os = "macos")]
        pool: Default::default(),
        exe: std::env::current_exe()?.canonicalize()?,
        ready: Default::default(),
        diagnostic: Default::default(),
        reaping: Default::default(),
        demand: farm::demand_file(root)?,
        config,
        state: state.to_owned(),
        device,
        running: Default::default(),
    })
}

async fn bind_worker(
    trust: Trust,
    policy: &Policy,
    cache: PathBuf,
    launcher: launcher::Launcher,
) -> Result<Worker<launcher::Launcher>> {
    #[cfg(windows)]
    let runtime_bytes = ba_farm::sandbox::windows::runtime_bytes(&launcher::cycles_runtime_dir()?)?;
    #[cfg(not(windows))]
    let runtime_bytes = 0;
    let device = launcher.device;
    Ok(Worker::bind_with_cache(
        trust,
        policy.network(),
        cache,
        launcher::cohort(device, policy.mixed(device))?,
        launcher,
        policy.cache_config(std::env::var_os("BAKU_FARM_CACHE_GB"))?,
    )
    .await?
    .with_runtime_bytes(runtime_bytes)
    .with_scene_quota(policy.max_scene_bytes))
}

// Once the last grant is revoked, stop advertising the retiring broker
// before acknowledging revocation. The runtime lock fences its successor.
fn withdraw_admin(root: &Path, requests: &mut mpsc::Receiver<admin::Request>) {
    requests.close();
    let path = farm::admin_path(root);
    let _ = fs::remove_file(ipc::cap_path(&path));
    let _ = transport::remove_endpoint(&path);
}

impl Broker {
    async fn home(mut self, trust: Trust, cap: Hash) -> Result<bool> {
        let upgrade = self.upgrade.clone();
        let names = names(&self.root)?;
        let trust = trust.with_names(names.clone())?;
        let cohorts = self.policy.home_cohorts(&self.config, launcher::cohort)?;
        let mixed_gpu = self.policy.mixed(Device::Optix);
        let mixed_gpu_abi = mixed_gpu.then(launcher::mixed_gpu_abi).transpose()?;
        let journal = self.state.join("runs");
        fs::create_dir_all(&journal)?;
        ba_farm::journal::Journal::sweep_abandoned(&journal)?;
        let home = Home::new(trust, journal, cohorts)?
            .with_peer_names(self.policy.peer_names.clone())
            .with_mixed_profiles(self.policy.mixed(Device::Cpu))
            .with_mixed_gpu_profiles(mixed_gpu)
            .with_mixed_gpu_abi(mixed_gpu_abi)
            .with_generation_check(
                move |name, generation| matches!(names.lookup(name),Ok(Some(g)) if g==generation),
            )
            .with_document_check(document_check(self.root.clone()))
            .with_upgrade_check(move || upgrade.pending())
            .with_decoder(launcher::decode);
        let reads = self
            .policy
            .watch_service(self.root.clone(), ba_farm::watch::Peers::home(home.clone()))?;
        let network = self.policy.network();
        let server = listen(&home, network, &self.state.join("home.port"), reads.clone()).await?;
        reads.proxy(server.endpoint(), self.policy.peer_names)?;
        let sessions = ipc::Listener::bind(farm::session_path(&self.root), cap)?;
        sessions.sessions(self.root.clone(), home.clone());
        self.upgrade.running.publish(&self.root, false)?;
        respond_ready(self.activate)?;
        let mut draining = false;
        let mut clock = interval(Duration::from_secs(1));
        let mut published = Instant::now();
        let mut grace = Instant::now() + Duration::from_secs(30);
        loop {
            let request = tokio::select! {
                _ = clock.tick() => {
                    home.expire_invites();
                    home.tick_grace();
                    home.update_costs(telemetry::costs());
                    if !home.active() && Instant::now() >= grace { break; }
                    None
                }
                // Roster transitions also drive the local status file. Coalesce
                // bursts without delaying admin requests or ticking grace early.
                _ = async {
                    home.telemetry_changed().await;
                    sleep_until(published + Duration::from_millis(100)).await;
                } => None,
                request = self.requests.recv() => {
                    let Some(request) = request else { break };
                    Some(request)
                }
            };
            if home.active() && home.upgrade_ready() {
                break;
            }
            if self.upgrade.pending() && !draining {
                self.upgrade.running.publish(&self.root, true)?;
                draining = true;
            }
            let mut stopping = false;
            if let Some(mut request) = request {
                let result = match &request.action {
                    Admin::Invite {
                        session,
                        lifetime_s,
                        loopback,
                    } if *loopback == network.loopback => {
                        // Endpoint activation is deliberately quick for LAN installs.
                        // A WAN invitation must wait for a real relay rendezvous.
                        if network.relay && !network.loopback {
                            let _ = tokio::time::timeout(
                                Duration::from_secs(15),
                                server.endpoint().online(),
                            )
                            .await;
                        }
                        server.address().and_then(|addr| {
                            let reply =
                                invite(&home, &self.root, network, addr, session, *lifetime_s)?;
                            grace = Instant::now();
                            Ok(reply)
                        })
                    }
                    Admin::Inspect { id } => Ok(Reply::State(home.invite_state(id).into())),
                    Admin::ReportHealth { id, status } => {
                        if let Some(parsed) = ba_farm::health::HealthStatus::parse(status) {
                            let _ = home.report_cloud_health(id, parsed);
                            Ok(Reply::Ok)
                        } else {
                            Ok(Reply::Rejected)
                        }
                    }
                    Admin::Permit {
                        session,
                        invites,
                        skip_home,
                    } => permit(&home, &self.root, session, invites, *skip_home),
                    Admin::Host { session, worker } => server
                        .address()
                        .and_then(|addr| host(&home, &self.root, addr, session, worker)),
                    Admin::Unhost { session, worker }
                        if worker
                            .parse()
                            .is_ok_and(|id| home.unhost(id, session).unwrap_or(false)) =>
                    {
                        stopping = !home.active();
                        if stopping {
                            admin::enabled(false)?;
                        }
                        Ok(Reply::Ok)
                    }
                    Admin::Revoke { id } if home.revoke(id).unwrap_or(false) => {
                        stopping = !home.active();
                        if stopping {
                            admin::enabled(false)?;
                        }
                        Ok(Reply::Ok)
                    }
                    _ => Ok(Reply::Rejected),
                };
                if stopping {
                    withdraw_admin(&self.root, &mut self.requests);
                }
                request.respond(result.unwrap_or(Reply::Rejected));
            }
            farm::publish(&self.root, &home.snapshot())?;
            published = Instant::now();
            if stopping {
                break;
            }
        }
        withdraw_admin(&self.root, &mut self.requests);
        reads.shutdown().await?;
        server.shutdown().await?;
        let _ = tokio::time::timeout(Duration::from_secs(620), home.drain()).await;
        if !home.active() {
            admin::enabled(false)?;
        }
        Ok(home.active() && self.upgrade.pending())
    }

    async fn worker(mut self, trust: Trust) -> Result<bool> {
        let upgrade = self.upgrade.clone();
        let cfg = self.config;
        let mut devices = self
            .policy
            .devices(&cfg)
            .context(Permanent("invalid farm device policy"))?
            .into_iter();
        let device = devices.next().context("no farm device")?;
        scratch::sweep(&self.state);
        let cache = self.state.join("cache");
        let launcher = worker_launcher(&self.root, &self.state, cfg, device)?;
        #[cfg(target_os = "macos")]
        let intervals = launcher.pool.history.clone();
        let mut worker = Arc::new(
            bind_worker(trust, &self.policy, cache, launcher)
                .await?
                .with_upgrade_check(move || upgrade.pending())
                .with_hostname(
                    hostname::get()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned(),
                )
                .with_probe_retry(devices.len() > 0),
        );
        let reads = self
            .policy
            .watch_service(self.root.clone(), worker.session_peers())?;
        let endpoint = worker.endpoint();
        let router = reads.clone().register(worker.seed_router()).spawn();
        reads.proxy(endpoint, self.policy.peer_names.clone())?;
        self.upgrade.running.publish(&self.root, false)?;
        respond_ready(self.activate)?;
        let mut draining = false;
        let mut attempts = JoinSet::new();
        let mut clock = interval(Duration::from_secs(1));
        let mut backoff = 1;
        let mut next = Instant::now();
        let grace = next + Duration::from_secs(30);
        let mut revoked = false;
        let mut resume = !self.activate;
        let mut started = Instant::now();
        loop {
            let request = tokio::select! {
                _ = clock.tick() => {
                    // A failed or abandoned first pairing has no work authority.
                    if !resume && Instant::now() >= grace { break; }
                    None
                }
                _ = sleep_until(next), if resume && worker.home().is_some() && attempts.is_empty() => {
                    let peer = worker.clone();
                    started = Instant::now();
                    // Return the dial to the broker before serving. A fresh
                    // ticket can supersede a pending dial without racing
                    // the first lease of a newly acknowledged connection.
                    attempts.spawn(async move {peer.connect(None).await.map(Some)});
                    None
                }
                result = attempts.join_next(), if !attempts.is_empty() => {
                    if let Some(Ok(Ok(Some(session))))=result {
                        let peer=worker.clone();
                        attempts.spawn(async move {peer.serve(session).await.map(|()|None)});
                        continue;
                    }
                    if worker.home().is_none() {
                        admin::enabled(false)?;
                        revoked = true;
                        break;
                    }
                    // Only a failed factory probe may change the advertised lane.
                    // The old connection and all of its leases are gone by now.
                    if let Some(peer) = Arc::get_mut(&mut worker)
                        && peer.probe_failed()
                        && let Some(next_device) = devices.next()
                    {
                        let cohort = launcher::cohort(next_device, self.policy.mixed(next_device))?;
                        peer.retry_probe(cohort, devices.len() > 0, |launcher| {
                            launcher.device = next_device;
                            launcher.ready = Default::default();
                        })?;
                        next = Instant::now();
                        continue;
                    }
                    if started.elapsed() > Duration::from_secs(60) { backoff = 1; }
                    let jitter = u16::from_be_bytes(ba_farm::random()) as u64 % 500;
                    next = Instant::now() + Duration::from_millis((1000 * backoff + jitter).min(60_000));
                    backoff = (backoff * 2).min(60);
                    None
                }
                request = self.requests.recv() => {
                    let Some(request) = request else { break };
                    Some(request)
                }
            };
            if let Some(mut request) = request {
                let reply = match &request.action {
                    Admin::Who => Reply::Who {
                        id: worker.id().to_string(),
                        paired: worker.is_paired(),
                    },
                    Admin::Resume if worker.is_paired() => {
                        resume = true;
                        next = Instant::now();
                        Reply::Ok
                    }
                    Admin::Join { ticket }
                        if ticket.trim().starts_with(ba_farm::invite::KIND)
                            && (attempts.is_empty() || !worker.is_paired()) =>
                    {
                        // A pending resume can only be dialing, never rendering.
                        if !attempts.is_empty() {
                            attempts.shutdown().await;
                        }
                        match worker.connect(Some(ticket)).await {
                            Ok(session) => {
                                admin::enabled(true)?;
                                resume = true;
                                started = Instant::now();
                                let peer = worker.clone();
                                attempts
                                    .spawn(async move { peer.serve(session).await.map(|()| None) });
                                Reply::Ok
                            }
                            Err(_) => Reply::Rejected,
                        }
                    }
                    Admin::Revoke { id } if worker.revoke(id).unwrap_or(false) => {
                        revoked = true;
                        admin::enabled(false)?;
                        Reply::Ok
                    }
                    _ => Reply::Rejected,
                };
                request.respond(reply);
                if revoked {
                    break;
                }
            }
            if resume && worker.upgrade_ready() {
                // No leases are running. Cancel only idle dials/probes before
                // closing storage and releasing the lifetime locks.
                attempts.shutdown().await;
                break;
            }
            if self.upgrade.pending() && !draining {
                self.upgrade.running.publish(&self.root, true)?;
                draining = true;
            }
            let snapshot = worker.snapshot();
            #[cfg(target_os = "macos")]
            let snapshot = {
                let mut snapshot = snapshot;
                snapshot["workers"][0]["timings"] = intervals
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|r| {
                        serde_json::json!({"frame":r.unit.frame,"ordinal":r.unit.ordinal,
                        "started_us":r.started_us,"ended_us":r.ended_us})
                    })
                    .collect();
                snapshot
            };
            farm::publish(&self.root, &snapshot)?;
        }
        if revoked {
            // Let the control reader fence and reap any disposable child
            // before removing the store for the revoked trust domain.
            let _ = tokio::time::timeout(Duration::from_secs(5), attempts.join_next()).await;
        }
        attempts.shutdown().await;
        reads.shutdown().await?;
        let stopped = router.shutdown().await;
        worker.shutdown().await?;
        stopped?;
        if revoked {
            purge_cache()?;
        }
        Ok(!revoked && resume && self.upgrade.pending())
    }
}

fn broker_runtime() -> std::io::Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(3)
        .max_blocking_threads(16)
        .enable_all()
        .build()
}

fn broker_lock(private: &Path) -> Result<fs::File> {
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .owner_only()
        .open(private.join("broker.lock"))?;
    lock.try_lock()
        .context(Permanent("broker already running"))?;
    Ok(lock)
}

/// Only the CLI holds the write end after bootstrap. A detached OS thread,
/// rather than a Tokio blocking task, lets a revoked worker exit while its
/// parent is still waiting. EOF, error or unexpected bytes all end the lease.
fn parent_closed(
    mut input: impl Read + Send + 'static,
) -> std::io::Result<tokio::sync::oneshot::Receiver<()>> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::Builder::new().spawn(move || {
        let _ = input.read_exact(&mut [0]);
        let _ = tx.send(());
    })?;
    Ok(rx)
}

fn disposable_trust() -> Result<(tempfile::TempDir, Trust)> {
    let dir = tempfile::tempdir()?;
    let trust = Trust::open(dir.path(), Role::Worker)?;
    // This private temporary store has no restart path. Unlink the key
    // before dialing so even an unclean machine stop cannot resume it.
    fs::remove_file(dir.path().join("identity.key"))?;
    Ok((dir, trust))
}

/// A single foreground cloud connection. No admin listener, watch router,
/// durable worker identity, login service, upgrade handoff or retry loop.
fn ephemeral() -> Result<()> {
    let ticket = admin::read_ticket().context("invalid cloud invitation")?;
    ensure!(ticket.starts_with("bkt1_"), "expected a cloud invitation");
    let mut parent = parent_closed(std::io::stdin()).context("missing parent pipe")?;
    let root = platform::runtime_dir();
    let _lock =
        broker_lock(&farm::private_dir(&root).context("worker runtime directory unavailable")?)
            .context("worker runtime locked")?;
    let mut policy =
        Policy::load(&trust_dir().context("worker configuration directory unavailable")?)
            .context("invalid farm policy")?;
    // The explicit disposable invocation opts in to dialing a relay. Never
    // publish discovery information or expand an isolated loopback domain.
    policy.mdns = false;
    policy.relay = !policy.loopback;
    let config = BaConfig::load().context("invalid Baku configuration")?;
    let device = policy
        .devices(&config)
        .context("worker device unavailable or GPU disabled")?
        .into_iter()
        .next()
        .context("no farm device")?;
    #[cfg(target_os = "linux")]
    let isolation = ba_farm::sandbox::linux::Isolation::ephemeral(device)?;
    #[cfg(not(target_os = "linux"))]
    ensure!(
        ba_farm::sandbox::available(device),
        "no verified worker sandbox"
    );
    let (_identity, trust) =
        disposable_trust().context("cannot create temporary worker identity")?;
    let state = state_dir().context("worker storage unavailable")?;
    let cache = tempfile::Builder::new()
        .prefix("cloud-")
        .tempdir_in(&state)
        .context("cannot create cloud cache")?;
    let launcher =
        worker_launcher(&root, &state, config, device).context("cannot prepare worker launcher")?;
    #[cfg(target_os = "linux")]
    let launcher = launcher::Launcher {
        isolation,
        ..launcher
    };
    let rt = broker_runtime().context("cannot start worker runtime")?;
    let result = rt.block_on(async {
        let worker = tokio::select! {
            _ = &mut parent => return Ok(()),
            bound = bind_worker(trust, &policy, cache.path().to_owned(), launcher) => bound.context("cannot initialize worker network, driver or runtime profile")?,
        };
        let router = worker.seed_router().spawn();
        let result = tokio::select! {
            _ = parent => Ok(()),
            result = async {
                let mut first = Some(ticket);
                let mut backoff_ms = 250u64;
                loop {
                    let connected = match first.take() {
                        Some(t) => worker.connect(Some(&t)).await,
                        None => worker.connect(None).await,
                    };
                    let session = match connected {
                        Ok(s) => {
                            backoff_ms = 250;
                            s
                        }
                        Err(e) => {
                            if worker.pinned_home().is_none() {
                                return Err(e).context("home unreachable or invitation rejected");
                            }
                            tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
                            backoff_ms = (backoff_ms * 2).min(5_000);
                            continue;
                        }
                    };
                    let result = worker.serve(session).await;
                    match worker.snapshot()["workers"][0]["reason"].as_str() {
                        Some("backend_failed") => bail!("Cycles {} GPU probe failed", device.backend()),
                        Some("no_sandbox") => bail!("contained {} reference render failed", device.backend()),
                        Some("cache_full") => bail!("worker cache full"),
                        Some("abi_mismatch") => bail!("worker ABI mismatch"),
                        _ => {}
                    }
                    if worker.pinned_home().is_none() {
                        return result.context("worker grant revoked or closed");
                    }
                    tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
                    backoff_ms = (backoff_ms * 2).min(5_000);
                }
            } => result,
        };
        let stopped=router.shutdown().await;
        worker.shutdown().await.context("worker shutdown failed")?;
        stopped?;
        result
    });
    rt.shutdown_timeout(Duration::from_secs(2));
    result
}

fn run(role: Role, activate: bool, options: BrokerOptions, upgrade: Arc<Upgrade>) -> Result<bool> {
    // An installed login service can outlive its final revocation. In that
    // state even an explicit --resume must not open endpoints or read keys.
    let [admin_cap, session_cap] = admin::capabilities(activate)?;
    let config = BaConfig::load().context(Permanent("invalid Baku configuration"))?;
    if !activate && !config.farm {
        return Ok(false);
    }
    let root = platform::runtime_dir();
    let private = farm::prepare_endpoints(&root)?;
    let _lock = broker_lock(&private)?;
    let dir = trust_dir().context(Permanent("invalid farm configuration directory"))?;
    let policy = Policy::load(&dir)
        .context(Permanent("invalid farm-policy.json"))?
        .with_options(options);
    let trust = Trust::open(&dir, role).context(Permanent("cannot open farm trust"))?;
    if !activate && !trust.active() {
        admin::enabled(false)?;
        return Ok(false);
    }
    // One key cannot acquire a second live broker by copying its files to
    // another runtime root. An abstract address disappears on process death.
    #[cfg(target_os = "linux")]
    let _identity = {
        use std::os::linux::net::SocketAddrExt;
        use std::os::unix::net::{SocketAddr, UnixDatagram};
        let key = format!(
            "baku-farm-{}-{}",
            ba_supervisor::paths::effective_uid(),
            trust.id()
        );
        UnixDatagram::bind_addr(&SocketAddr::from_abstract_name(key.as_bytes())?)
            .context("farm identity already active")?
    };
    let state = state_dir()?;
    let admin = ipc::Listener::bind(farm::admin_path(&root), admin_cap)?;
    let broker = Broker {
        upgrade,
        root: root.clone(),
        state,
        policy,
        config,
        activate,
        requests: admin::accept(admin),
    };
    let rt = broker_runtime()?;
    let result = match role {
        Role::Home => rt.block_on(broker.home(trust, session_cap)),
        Role::Worker => rt.block_on(broker.worker(trust)),
    };
    for path in [
        farm::admin_path(&root),
        farm::session_path(&root),
        farm::watch_path(&root),
        farm::control_path(&root),
    ] {
        let _ = transport::remove_endpoint(&path);
        let _ = fs::remove_file(ipc::cap_path(&path));
    }
    result
}

/// Unlike exec, CreateProcess can start the next broker while the previous
/// listener threads still own the trust store. Wait for kernel cleanup first.
#[cfg(windows)]
fn wait_for_predecessor() -> Result<()> {
    use windows_sys::Win32::{
        Foundation::{CloseHandle, WAIT_OBJECT_0},
        System::Threading::{OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject},
    };
    let Ok(value) = std::env::var("BAKU_FARM_PREDECESSOR") else {
        return Ok(());
    };
    // SAFETY: synchronization access only. A missing PID has already exited.
    let process = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, 0, value.parse()?) };
    if !process.is_null() {
        // SAFETY: the handle is live and closed exactly once after waiting.
        let status = unsafe {
            let status = WaitForSingleObject(process, 5000);
            CloseHandle(process);
            status
        };
        ensure!(status == WAIT_OBJECT_0, "previous broker has not exited");
    }
    Ok(())
}

/// The scheduled process never opens the trust store. Wait for the
/// broker (including detached listeners) to exit before starting a new
/// generation. Only the first child inherits activation arguments.
#[cfg(windows)]
fn supervise(mode: &str, activate: bool, flags: &[String]) -> Result<()> {
    use std::os::windows::process::CommandExt;
    wait_for_predecessor()?;
    let running = farm::upgrade::Broker::running()?;
    let original = std::env::current_exe()?.canonicalize()?;
    let code = farm::service::supervise(|first| {
        let exe = if first {
            original.clone()
        } else {
            running.replacement().unwrap_or_else(|| original.clone())
        };
        let mut command = std::process::Command::new(exe);
        admin::scrub(&mut command);
        command
            .args([mode, "--supervised", "--resume"])
            .creation_flags(0x0800_0000);
        if first && activate {
            command.arg("--activate");
        }
        Ok(command.args(flags).status()?.code())
    })?;
    std::process::exit(code)
}

#[cold]
#[inline(never)]
pub fn entry() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [mode] if mode == "--render-child" => match child::serve() {
            Err(error) if error.is::<child::BackendUnavailable>() => {
                eprintln!("ba-daemon: {error:#}");
                std::process::exit(child::BACKEND_UNAVAILABLE)
            }
            Err(error) if error.is::<child::MetalWatchdog>() => {
                eprintln!("ba-daemon: {error:#}");
                std::process::exit(child::METAL_WATCHDOG)
            }
            Err(error) => {
                if let Some(failure) = error.downcast_ref::<child::Failure>() {
                    eprintln!("ba-daemon: {failure}");
                    std::process::exit(i32::from(failure.0.code()));
                }
                Err(error)
            }
            Ok(()) => Ok(()),
        },
        #[cfg(target_os = "linux")]
        [mode, proxy, rest @ ..] if mode == "--render-child" => {
            ba_farm::sandbox::linux::proxy_cycles_worker(Path::new(proxy), rest)
        }
        [mode] if mode == "--farm-verify" => launcher::verify(),
        [mode, rest @ ..] if mode == "--farm-admin" => admin::run(rest),
        [mode, flag] if mode == "--farm-worker" && flag == "--ephemeral" => {
            // Forward only the public stage, never an underlying transport
            // error, route, ticket, scene detail or rendered child output.
            ephemeral().map_err(|error| anyhow::anyhow!("disposable cloud worker: {error}"))
        }
        [mode, rest @ ..] if mode == "--farm-home" || mode == "--farm-worker" => {
            #[cfg(windows)]
            let (rest, supervised) = match rest {
                [flag, args @ ..] if flag == "--supervised" => (args, true),
                _ => (rest, false),
            };
            // Only the validated option suffix survives broker replacement.
            // The bootstrap pipe belongs exclusively to the first activation.
            let (resume, activate, flags) = match rest {
                [r, a, flags @ ..] if r == "--resume" && a == "--activate" => (true, true, flags),
                [r, flags @ ..] if r == "--resume" => (true, false, flags),
                _ => (false, false, rest),
            };
            let role = if mode == "--farm-home" {
                Role::Home
            } else {
                Role::Worker
            };
            let options = BrokerOptions::parse(role, flags)?;
            #[cfg(windows)]
            if !supervised {
                return supervise(mode, activate, flags);
            }
            let upgrade = Arc::new(Upgrade {
                running: farm::upgrade::Broker::running()?,
                target: OnceLock::new(),
            });
            // Old login definitions may still point at a version directory.
            // Resume only: activation's inherited bootstrap pipes are single use.
            let restart = if !activate && upgrade.pending() {
                true
            } else {
                match run(role, activate, options, upgrade.clone()) {
                    Err(e) if !activate && resume && e.is::<Permanent>() => {
                        eprintln!("ba-daemon: {e:#}");
                        std::process::exit(farm::service::EXIT_STOPPED);
                    }
                    result => result?,
                }
            };
            if restart {
                #[cfg(windows)]
                std::process::exit(farm::service::EXIT_REPLACE);
                #[cfg(unix)]
                {
                    let target = upgrade.target.get().context("missing replacement")?;
                    let mut cmd = std::process::Command::new(target);
                    admin::scrub(&mut cmd);
                    cmd.args([mode, "--resume"]).args(flags);
                    use std::os::unix::process::CommandExt;
                    return Err(cmd.exec().into());
                }
            }
            Ok(())
        }
        _ => bail!("invalid farm mode"),
    }
}

#[test]
fn worker_cache_budget_has_a_bounded_environment_override() -> Result<()> {
    let policy: Policy = serde_json::from_str(r#"{"cache_budget_gb":7}"#)?;
    assert_eq!(policy.cache_config(None)?.budget, 7 << 30);
    assert_eq!(policy.cache_config(Some("15".into()))?.budget, 15 << 30);
    for invalid in ["", "-1", "0", "2049", "1.5"] {
        assert!(policy.cache_config(Some(invalid.into())).is_err());
    }
    Ok(())
}

#[test]
fn a_cloud_route_requires_explicit_policy_and_a_rendezvous() {
    let id = ba_farm::iroh::SecretKey::from_bytes(&[1; 32]).public();
    let lan = ba_farm::iroh::EndpointAddr::new(id).with_ip_addr(([192, 168, 1, 2], 9000).into());
    let local = ba_farm::iroh::EndpointAddr::new(id).with_ip_addr(([127, 0, 0, 1], 9000).into());
    let wan = lan
        .clone()
        .with_relay_url("https://relay.example.org".parse().unwrap());
    let loopback = Network {
        loopback: true,
        ..Default::default()
    };
    let relay = Network {
        relay: true,
        ..Default::default()
    };
    assert!(!cloud_route(Network::default(), &wan));
    assert!(!cloud_route(relay, &lan));
    assert!(!cloud_route(loopback, &lan));
    assert!(cloud_route(loopback, &local));
    assert!(cloud_route(relay, &wan));
}

#[test]
fn pending_cloud_invites_end_on_document_rotation_revoke_or_restart() -> Result<()> {
    let dir = tempfile::tempdir_in(ba_test_support::test_root())?;
    let root = dir.path();
    let open = || -> Result<Home> {
        Ok(Home::new(
            Trust::open(&root.join("home"), Role::Home)?,
            root.join("runs"),
            vec![ba_farm::broker::Cohort {
                abi: [1; 32],
                device: Device::Cpu,
                profile: [2; 32],
            }],
        )?
        .with_document_check(document_check(root.to_owned())))
    };
    let home = open()?;
    let addr =
        ba_farm::iroh::EndpointAddr::new(home.id()).with_ip_addr(([127, 0, 0, 1], 9000).into());
    let issue = || -> Result<String> {
        let generation = farm::grant(root, "shot")?;
        Ok(home.invite("shot", generation, addr.clone(), 60)?.0)
    };
    let first = issue()?;
    assert_eq!(home.invite_state(&first), "pending");
    assert!(permit(&home, root, "shot", std::slice::from_ref(&first), false).is_err());
    farm::rotate(root, "shot")?;
    let second = issue()?;
    home.expire_invites();
    assert_eq!(home.invite_state(&first), "gone");
    assert!(home.revoke(&second)?);
    assert!(!home.active());
    let third = issue()?;
    drop(home);
    let restarted = open()?;
    assert_eq!(restarted.invite_state(&third), "gone");
    assert!(!restarted.active());
    Ok(())
}

#[test]
fn a_disposable_identity_cannot_be_reopened_or_reused() -> Result<()> {
    let (dir, first) = disposable_trust()?;
    let id = first.id();
    drop(first);
    assert!(!dir.path().join("identity.key").exists());
    assert!(Trust::open(dir.path(), Role::Worker).is_err());
    let (_dir, second) = disposable_trust()?;
    assert_ne!(second.id(), id);
    Ok(())
}

#[tokio::test]
async fn a_killed_cli_or_an_extra_control_byte_ends_the_worker() -> Result<()> {
    for extra in [false, true] {
        let (reader, mut writer) = std::io::pipe()?;
        let mut closed = parent_closed(reader)?;
        assert!(matches!(
            closed.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Empty)
        ));
        if extra {
            writer.write_all(b"x")?;
        } else {
            drop(writer);
        }
        tokio::time::timeout(Duration::from_secs(2), closed).await??;
    }
    Ok(())
}

#[test]
fn edit_projects_are_opt_in_and_do_not_grant_control() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let peer = ba_farm::iroh::SecretKey::from_bytes(&[7; 32]).public();
    let first = dir.path().join("first project");
    let second = dir.path().join("second");
    let flags = [
        "--edit-project".into(),
        first.to_str().unwrap().into(),
        "--read-only".into(),
        "--edit-project".into(),
        second.to_str().unwrap().into(),
    ];
    for role in [Role::Home, Role::Worker] {
        let policy = Policy::load(dir.path())?;
        assert!(policy.edit_projects.is_empty());
        let policy = policy.with_options(BrokerOptions::parse(role, &flags)?);
        assert_eq!(policy.edit_projects, [first.clone(), second.clone()]);
        assert!(policy.read_only);
        assert!(!policy.control_peers.contains(peer));
    }
    Ok(())
}

#[test]
fn edit_options_replace_roots_and_can_only_tighten_read_only() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let peer = ba_farm::iroh::SecretKey::from_bytes(&[7; 32]).public();
    let path = dir.path().join("farm-policy.json");
    let saved = dir.path().join("saved");
    let selected = dir.path().join("selected");
    fs::write(
        &path,
        serde_json::to_vec(&serde_json::json!({
            "edit_projects": [saved],
            "control_peers": [peer.to_string()],
            "read_only": true
        }))?,
    )?;
    let policy = Policy::load(dir.path())?.with_options(BrokerOptions::parse(
        Role::Worker,
        &[
            "--edit-project".into(),
            selected.to_str().unwrap().into(),
            "--cpu".into(),
        ],
    )?);
    assert_eq!(policy.edit_projects, [selected]);
    assert!(policy.read_only);
    assert!(policy.control_peers.contains(peer));
    assert_eq!(policy.device.as_deref(), Some("CPU"));

    fs::write(
        path,
        serde_json::to_vec(&serde_json::json!({"edit_projects": [saved]}))?,
    )?;
    let policy = Policy::load(dir.path())?
        .with_options(BrokerOptions::parse(Role::Home, &["--read-only".into()])?);
    assert!(policy.read_only);
    assert_eq!(policy.edit_projects, [saved]);
    Ok(())
}

#[test]
fn malformed_broker_flags_and_ambiguous_project_paths_are_rejected() -> Result<()> {
    for flags in [
        &["--edit-project"][..],
        &["--edit-project", "--read-only"],
        &["--edit-project", "relative"],
        &["--read-only", "--read-only"],
        &["--activate"],
        &["--cpu"],
    ] {
        let args = flags.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        assert!(BrokerOptions::parse(Role::Home, &args).is_err());
    }
    let dir = tempfile::tempdir()?;
    for root in [PathBuf::from("relative"), dir.path().join("a/../b")] {
        fs::write(
            dir.path().join("farm-policy.json"),
            serde_json::to_vec(&serde_json::json!({"edit_projects": [root]}))?,
        )?;
        assert!(Policy::load(dir.path()).is_err());
    }
    Ok(())
}

#[test]
fn auto_prefers_hardware_but_never_probes_after_opt_out() {
    let policy = Policy::default();
    let cfg = BaConfig::default();
    assert_eq!(cfg.gpu, ba_protocol::GpuMode::Auto);
    assert!(cfg.gpu_slots > 0);
    let cpu = Policy::default()
        .with_options(BrokerOptions::parse(Role::Worker, &["--cpu".into()]).unwrap());
    assert_eq!(
        cpu.candidates(&cfg, || panic!("--cpu")).unwrap(),
        [Device::Cpu]
    );
    for gpu in [
        Device::Metal,
        Device::Optix,
        Device::Cuda,
        Device::Hip,
        Device::Oneapi,
    ] {
        assert_eq!(
            policy.candidates(&cfg, || vec![gpu]).unwrap(),
            [gpu, Device::Cpu]
        );
    }
    assert_eq!(policy.candidates(&cfg, Vec::new).unwrap(), [Device::Cpu]);
    for text in [
        r#"{"gpu":"off"}"#,
        r#"{"gpu_slots":0}"#,
        r#"{"cycles_device":"CPU"}"#,
    ] {
        let cfg = serde_json::from_str(text).unwrap();
        assert_eq!(
            policy.candidates(&cfg, || panic!("opted out")).unwrap(),
            [Device::Cpu]
        );
    }
    let pinned = Policy {
        device: Some("CPU".into()),
        ..Default::default()
    };
    assert_eq!(
        pinned.candidates(&cfg, || panic!("pinned")).unwrap(),
        [Device::Cpu]
    );
}

#[tokio::test]
async fn occupied_home_port_is_replaced_only_without_existing_routes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let net = Network {
        loopback: true,
        ..Network::default()
    };
    let port_file = dir.path().join("home.port");
    let taken = std::net::UdpSocket::bind("127.0.0.1:0")?;
    let port = taken.local_addr()?.port();
    let cohort = ba_farm::broker::Cohort {
        abi: [1; 32],
        device: Device::Cpu,
        profile: [2; 32],
    };
    let home = Home::new(
        Trust::open(&dir.path().join("home"), Role::Home)?,
        dir.path().join("runs"),
        vec![cohort],
    )?;
    fs::write(&port_file, port.to_string())?;
    let server = listen(
        &home,
        net,
        &port_file,
        watch::Service::new(dir.path().into(), ba_farm::watch::Peers::home(home.clone())),
    )
    .await?;
    assert_ne!(server.port()?, port);
    assert_eq!(fs::read_to_string(&port_file)?, server.port()?.to_string());
    let worker = Trust::open(&dir.path().join("worker"), Role::Worker)?;
    home.host(worker.id(), [1; 16], server.address()?)?;
    server.shutdown().await?;
    fs::write(&port_file, port.to_string())?;
    assert!(
        listen(
            &home,
            net,
            &port_file,
            watch::Service::new(dir.path().into(), ba_farm::watch::Peers::home(home.clone()))
        )
        .await
        .is_err()
    );
    assert_eq!(fs::read_to_string(port_file)?, port.to_string());
    Ok(())
}

#[test]
fn inherited_gpu_profile_failure_keeps_home_cpu_but_respects_pins() {
    let certify = |device, _| {
        ensure!(device == Device::Cpu, "missing NVIDIA card information");
        Ok(ba_farm::broker::Cohort {
            device,
            abi: [1; 32],
            profile: [2; 32],
        })
    };
    let cfg = BaConfig {
        cycles_device: "OPTIX".into(),
        ..Default::default()
    };
    let home = Policy::default().home_cohorts(&cfg, certify).unwrap();
    assert_eq!(home.len(), 1);
    assert_eq!(home[0].device, Device::Cpu);
    let pinned = Policy {
        device: Some("CUDA".into()),
        ..Default::default()
    };
    assert!(pinned.home_cohorts(&cfg, certify).is_err());
    assert_eq!(pinned.devices(&cfg).unwrap(), [Device::Cuda]);
}

#[test]
fn cpu_only_home_computes_deterministic_mixed_gpu_abi_without_local_gpu() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let ocio_a = dir.path().join("ocio-a");
    let ocio_b = dir.path().join("ocio-b");
    fs::write(&ocio_a, b"ocio_profile_version: 2\n")?;
    fs::write(&ocio_b, b"ocio_profile_version: 2\nmodified: true\n")?;

    let gpu_abi_1 = launcher::mixed_gpu_abi_for_ocio(&ocio_a)?;
    let gpu_abi_2 = launcher::mixed_gpu_abi_for_ocio(&ocio_a)?;
    let gpu_abi_other = launcher::mixed_gpu_abi_for_ocio(&ocio_b)?;
    assert_eq!(gpu_abi_1, gpu_abi_2);
    assert_ne!(gpu_abi_1, [0; 32]);
    assert_ne!(gpu_abi_1, gpu_abi_other);

    let cfg: BaConfig = serde_json::from_str(r#"{"gpu":"off"}"#)?;
    let policy = Policy {
        mixed: Some(true),
        ..Default::default()
    };
    let cpu_native_abi = [0xaa; 32];
    let cohorts = policy.home_cohorts(&cfg, |device, _| {
        ensure!(device == Device::Cpu, "CPU-only Home must not probe GPUs");
        Ok(ba_farm::broker::Cohort {
            device,
            abi: cpu_native_abi,
            profile: [2; 32],
        })
    })?;
    assert_eq!(cohorts.len(), 1);
    assert_eq!(cohorts[0].device, Device::Cpu);
    assert_ne!(cohorts[0].abi, gpu_abi_1);

    let home = Home::new(
        Trust::open(&dir.path().join("home"), Role::Home)?,
        dir.path().join("runs"),
        cohorts,
    )?
    .with_mixed_gpu_profiles(policy.mixed(Device::Optix))
    .with_mixed_gpu_abi(Some(gpu_abi_1))
    .with_document_check(|name, id| name == "shot" && id == [5; 16]);

    let addr =
        ba_farm::iroh::EndpointAddr::new(home.id()).with_ip_addr(([127, 0, 0, 1], 9000).into());
    let (id, _) = home.invite("shot", [5; 16], addr, 60)?;
    assert_eq!(home.invite_state(&id), "pending");
    Ok(())
}
