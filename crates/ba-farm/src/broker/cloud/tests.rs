use super::*;
use crate::{
    CancellationToken, Device, Recipe, Unit,
    broker::{Cohort, Event},
    endpoint::Network,
    trust::{Role, Trust},
    watch::Peers,
    wire::{Message, Reason},
    worker::{Renderer, Worker},
};
use iroh::SecretKey;
use std::{
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
use tokio::time::{sleep, timeout};

const DOC: Id = [3; 16];
const LAN: Id = [7; 16];
const NET: Network = Network {
    loopback: true,
    mdns: false,
    relay: false,
};
const CPU: Cohort = Cohort {
    abi: [1; 32],
    profile: [2; 32],
    device: Device::Cpu,
};
const SCENE: &[u8] = b"BLENDER test scene";

fn spec() -> RunSpec {
    RunSpec {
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
        frames: (1..=8).collect(),
        chunk_size: 1,
    }
}

fn broker(dir: &Path) -> Result<Home> {
    let trust = Trust::open(&dir.join("home"), Role::Home)?;
    Ok(Home::new(trust, dir.join("runs"), vec![CPU])?
        .with_generation_check(|name, generation| name == "film" && generation == LAN))
}

#[test]
fn signed_bootstrap_binds_once_and_dies_with_the_broker() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let home = broker(tmp.path())?;
    let addr = EndpointAddr::new(home.id()).with_ip_addr("127.0.0.1:4433".parse()?);
    assert!(home.invite("film", DOC, addr.clone(), 30).is_err());
    let home = home.with_document_check(|name, id| name == "film" && id == DOC);
    for lifetime in [0, 86_401, u64::MAX] {
        assert!(home.invite("film", DOC, addr.clone(), lifetime).is_err());
    }
    assert!(home.invite("other", DOC, addr.clone(), 30).is_err());
    assert!(home.invite("film", LAN, addr.clone(), 30).is_err());
    assert!(
        home.invite("film", DOC, EndpointAddr::new(home.id()), 30)
            .is_err()
    );
    let peer = SecretKey::generate().public();
    let other = SecretKey::generate().public();
    assert!(!home.can_handshake(&home.lock(), peer));
    let (first, _) = home.invite("film", DOC, addr.clone(), 10)?;
    assert!(home.active());
    assert!(home.can_handshake(&home.lock(), peer));
    assert!(home.revoke(&first)?);
    assert!(!home.active());

    let (id, token) = home.invite("film", DOC, addr.clone(), 600)?;
    assert!(token.starts_with("bkt1_"));
    assert!(invite::Invite::decode(&token, peer).is_err());
    let mut corrupt = token.as_bytes().to_owned();
    let last = corrupt.last_mut().unwrap();
    *last = if *last == b'a' { b'b' } else { b'a' };
    assert!(invite::pairing(std::str::from_utf8(&corrupt)?, peer).is_err());
    assert!(invite::pairing(&format!("{token}00"), peer).is_err());
    let proof = invite::pairing(&token, peer)?;
    assert_eq!(proof.addr, addr);
    let Message::Pair {
        invite_id,
        token: nonce,
    } = proof.message
    else {
        panic!("missing proof")
    };
    assert_eq!(identifier(&id), Some(invite_id));
    let lan = home.host(other, LAN, addr.clone())?.unwrap();
    assert!(
        home.pair(&mut home.lock(), other, invite_id, nonce)
            .is_err()
    );
    assert!(
        home.pair(&mut home.lock(), peer, invite_id, [0; 32])
            .is_err()
    );
    // A permanent pairing remains reserved, even after revocation.
    home.pair(&mut home.lock(), other, lan.id, lan.token)?;
    assert!(
        home.pair(&mut home.lock(), other, invite_id, nonce)
            .is_err()
    );
    home.revoke(&other.to_string())?;
    assert!(
        home.pair(&mut home.lock(), other, invite_id, nonce)
            .is_err()
    );
    let epoch = home.lock().trust.epoch();
    home.pair(&mut home.lock(), peer, invite_id, nonce)?;
    assert!(home.pair(&mut home.lock(), peer, invite_id, nonce).is_err());
    assert!(
        home.pair(
            &mut home.lock(),
            SecretKey::generate().public(),
            invite_id,
            nonce
        )
        .is_err()
    );
    assert!(home.host(peer, LAN, addr.clone()).is_err());
    assert_eq!(home.resume(&home.lock(), peer)?, Some(invite_id));
    assert!(!home.can_handshake(&home.lock(), other));
    assert_eq!(home.lock().trust.epoch(), epoch);

    let (pending, _) = home.invite("film", DOC, addr, 600)?;
    {
        let mut s = home.lock();
        for g in s.cloud.grants.values_mut() {
            assert!(
                !g.window
                    .live(g.window.start + Duration::from_secs(600), 600)
            );
            g.window.issued -= invite::TTL_SECS;
        }
    }
    home.expire_invites();
    assert_eq!(home.invite_state(&pending), "gone");
    assert_eq!(home.invite_state(&id), "pending");
    drop(home);
    let home = broker(tmp.path())?.with_document_check(|_, _| true);
    assert_eq!(home.invite_state(&id), "gone");
    assert!(home.resume(&home.lock(), peer).is_err());
    assert_eq!(home.lock().trust.epoch(), epoch);
    Ok(())
}

struct Lane {
    fail_probe: bool,
    // One remote receipt followed by a live, interruptible lease.
    sent: AtomicBool,
}

fn image() -> Vec<u8> {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, 8, 8);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&[128; 256])
            .unwrap();
    }
    bytes
}

impl Renderer for Lane {
    fn busy(&self) -> bool {
        false
    }

    async fn warmup(&self) -> Result<(), Reason> {
        if self.fail_probe {
            Err(Reason::Failed)
        } else {
            Ok(())
        }
    }

    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        _: Recipe,
        _: Unit,
        stop: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        assert_eq!(std::fs::read(&*scene).unwrap(), SCENE);
        if self.sent.swap(true, Ordering::SeqCst) {
            stop.cancelled().await;
            return Err(Reason::Cancelled);
        }
        Ok(image())
    }
}

async fn worker(dir: &Path, name: &str, fail_probe: bool) -> Result<Worker<Lane>> {
    let trust = Trust::open(&dir.join(name), Role::Worker)?;
    Ok(Worker::bind(
        trust,
        NET,
        dir.join(format!("{name}-cas")),
        CPU,
        Lane {
            fail_probe,
            sent: AtomicBool::new(false),
        },
    )
    .await?
    .with_probe_retry(fail_probe))
}

async fn wait(ready: impl Fn() -> bool) -> Result<()> {
    timeout(Duration::from_secs(15), async {
        while !ready() {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .context("broker transition timed out")
}

fn start(home: &Home, permit: &str) -> Result<Option<RunHandle>> {
    home.start_cloud_stream(spec(), None, permit, SCENE.len() as u64, SCENE)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn real_probe_resume_selection_and_mid_lease_fencing() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let home = broker(tmp.path())?.with_document_check(|name, doc| name == "film" && doc == DOC);
    let server = home.listen(NET).await?;
    let addr = server.address()?;
    let (first, ticket) = home.invite("film", DOC, addr.clone(), 300)?;
    let mut a = worker(tmp.path(), "a", true).await?;
    let initial = a.connect(Some(&ticket)).await?;
    wait(|| home.lock().peers.contains_key(&a.id())).await?;
    assert_eq!(home.invite_state(&first), "pending");
    assert!(
        home.permit("film", DOC, std::slice::from_ref(&first))
            .is_err()
    );
    a.serve(initial).await?;
    assert!(a.probe_failed());
    wait(|| !home.lock().peers.contains_key(&a.id())).await?;
    a.retry_probe(CPU, false, |lane| lane.fail_probe = false)?;
    let a = Arc::new(a);
    let session = a.connect(None).await?;
    let peer = a.clone();
    let serving_a = tokio::spawn(async move { peer.serve(session).await });
    wait(|| home.invite_state(&first) == "idle").await?;
    let (second, next_ticket) = home.invite("film", DOC, addr.clone(), 300)?;
    let replay = worker(tmp.path(), "replay", false).await?;
    assert!(replay.connect(Some(&ticket)).await.is_err());
    assert!(replay.connect(None).await.is_err());
    replay.shutdown().await?;
    let b = Arc::new(worker(tmp.path(), "b", false).await?);
    let session = b.connect(Some(&next_ticket)).await?;
    let peer = b.clone();
    let serving_b = tokio::spawn(async move { peer.serve(session).await });
    wait(|| home.invite_state(&second) == "idle").await?;

    let watch = Peers::home(home.clone());
    assert!(watch.paired_ids().is_empty());
    assert!(!watch.allowed(a.id(), "film", Some(DOC)));
    assert!(watch.channels(a.id()).is_err());
    assert!(a.session_peers().paired_ids().is_empty());
    assert!(!a.is_paired());
    assert!(home.roster(LAN).workers.is_empty());
    assert!(!home.exact_worker(&a.id().to_string(), Device::Cpu));
    assert!(!home.can_start(LAN, &spec()));
    assert!(home.start(spec(), LAN, SCENE)?.is_none());
    assert!(home.permit("film", DOC, &[]).is_err());
    assert!(
        home.permit("film", LAN, std::slice::from_ref(&first))
            .is_err()
    );
    assert!(
        home.permit("film", DOC, &[first.clone(), first.clone()])
            .is_err()
    );
    let ids = std::slice::from_ref(&first);
    let stale = home.permit("film", DOC, ids)?;
    home.lock()
        .cloud
        .permits
        .get_mut(&identifier(&stale).unwrap())
        .unwrap()
        .window
        .issued -= PERMIT_SECONDS;
    assert!(!home.can_start_cloud("film", &stale, &spec()));
    assert!(start(&home, &stale)?.is_none());
    let permit = home.permit("film", DOC, ids)?;
    assert!(home.can_start_cloud("film", &permit, &spec()));
    assert!(!home.can_start_cloud("other", &permit, &spec()));
    let mut wrong = spec();
    wrong.recipe.product = Product::Tile;
    assert!(!home.can_start_cloud("film", &permit, &wrong));
    wrong = spec();
    wrong.calibration = ba_protocol::farm::Calibration::Off;
    assert!(!home.can_start_cloud("film", &permit, &wrong));
    wrong = spec();
    wrong.worker = Some(a.id().to_string());
    assert!(!home.can_start_cloud("film", &permit, &wrong));

    // Revoke an unrelated LAN invitation without disrupting either live grant.
    let pending = home
        .host(SecretKey::generate().public(), LAN, addr.clone())?
        .unwrap();
    home.revoke(&hex::encode(pending.id))?;
    let mut run = start(&home, &permit)?.context("cloud-only run")?;
    assert!(start(&home, &permit)?.is_none());
    let owner = home.lock().peers[&a.id()].owner;
    wait(|| {
        let s = home.lock();
        let r = &s.runs[&run.id()];
        r.scheduler.verified() == 1 && !r.scheduler.held_by(owner).is_empty()
    })
    .await?;
    assert_eq!(home.invite_state(&first), "busy");
    // A reconnected transport can have no new credit while its rebound
    // scheduler attempt is still live. It must not re-enter the boot timeout.
    home.lock().peers.get_mut(&a.id()).unwrap().state = "warming";
    assert_eq!(home.invite_state(&first), "busy");
    assert_eq!(home.invite_state(&second), "idle");
    assert_eq!(b.snapshot()["workers"][0]["input_bytes_sent"], 0);
    assert!(home.revoke(&first)?);
    assert_eq!(home.invite_state(&first), "gone");
    assert!(
        home.lock().runs[&run.id()]
            .scheduler
            .held_by(owner)
            .is_empty()
    );
    let _ = timeout(Duration::from_secs(10), serving_a).await??;
    let mut verified = 0;
    loop {
        match run.next().await? {
            Event::Render { attempt, unit } => run.rendered(attempt, unit, image(), 10).await?,
            Event::Verified { .. } => verified += 1,
            Event::Complete => break,
        }
    }
    assert_eq!(verified, spec().frames.len());
    assert!(run.home_only().is_none());
    drop(run);
    let permit = home.permit("film", DOC, std::slice::from_ref(&second))?;
    let run = start(&home, &permit)?.context("second worker")?;
    let owner = home.lock().peers[&b.id()].owner;
    wait(|| {
        !home.lock().runs[&run.id()]
            .scheduler
            .held_by(owner)
            .is_empty()
    })
    .await?;
    {
        let mut s = home.lock();
        let grant = s
            .cloud
            .grants
            .get_mut(&identifier(&second).unwrap())
            .unwrap();
        grant.window.issued -= 300;
        assert!(!home.allowed(&s, b.id(), owner, &s.runs[&run.id()]));
    }
    home.expire_invites();
    assert!(!home.active());
    assert!(
        home.lock().runs[&run.id()]
            .scheduler
            .held_by(owner)
            .is_empty()
    );
    let _ = timeout(Duration::from_secs(10), serving_b).await??;
    drop(run);
    a.shutdown().await?;
    b.shutdown().await?;
    server.shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_lan_and_mixed_runs_have_independent_document_fences() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let current = Arc::new(AtomicBool::new(true));
    let check = current.clone();
    let home = broker(tmp.path())?.with_document_check(move |name, doc| {
        name == "film" && doc == DOC && check.load(Ordering::SeqCst)
    });
    let server = home.listen(NET).await?;
    let lan = Arc::new(worker(tmp.path(), "lan", false).await?);
    let ticket = home.host(lan.id(), LAN, server.address()?)?.unwrap();
    let session = lan.connect(Some(&ticket.encode())).await?;
    let peer = lan.clone();
    let serving_lan = tokio::spawn(async move { peer.serve(session).await });
    let cloud = Arc::new(worker(tmp.path(), "cloud", false).await?);
    let (id, token) = home.invite("film", DOC, server.address()?, 300)?;
    let session = cloud.connect(Some(&token)).await?;
    let peer = cloud.clone();
    let serving_cloud = tokio::spawn(async move { peer.serve(session).await });
    wait(|| home.ready(LAN, Device::Cpu) && home.invite_state(&id) == "idle").await?;
    let roster = home.roster(LAN);
    assert_eq!(roster.workers.len(), 1);
    assert_eq!(roster.workers[0].id, lan.id().to_string());
    let bare = home.start(spec(), LAN, SCENE)?.context("LAN run")?;
    wait(|| home.lock().runs[&bare.id()].scheduler.verified() == 1).await?;
    assert_eq!(home.invite_state(&id), "idle");
    let permit = home.permit("film", DOC, std::slice::from_ref(&id))?;
    let mut mixed = home
        .start_cloud_stream(spec(), Some(LAN), &permit, SCENE.len() as u64, SCENE)?
        .context("mixed run")?;
    wait(|| home.lock().runs[&mixed.id()].scheduler.verified() == 1).await?;
    {
        let s = home.lock();
        let a = s.peers[&lan.id()].owner;
        let b = s.peers[&cloud.id()].owner;
        assert!(home.allowed(&s, lan.id(), a, &s.runs[&bare.id()]));
        assert!(!home.allowed(&s, cloud.id(), b, &s.runs[&bare.id()]));
        assert!(home.allowed(&s, lan.id(), a, &s.runs[&mixed.id()]));
        assert!(home.allowed(&s, cloud.id(), b, &s.runs[&mixed.id()]));
    }
    current.store(false, Ordering::SeqCst);
    home.expire_invites();
    assert_eq!(home.invite_state(&id), "gone");
    assert!(mixed.next().await.is_err());
    {
        let s = home.lock();
        let owner = s.peers[&lan.id()].owner;
        assert!(home.allowed(&s, lan.id(), owner, &s.runs[&bare.id()]));
        assert!(!home.allowed(&s, lan.id(), owner, &s.runs[&mixed.id()]));
    }
    assert!(home.revoke(&lan.id().to_string())?);
    let _ = timeout(Duration::from_secs(10), serving_lan).await??;
    let _ = timeout(Duration::from_secs(10), serving_cloud).await??;
    lan.shutdown().await?;
    cloud.shutdown().await?;
    server.shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn active_pods_and_hourly_rates_drop_with_actual_loss() -> Result<()> {
    use crate::{
        broker::telemetry::{Costs, Encoder, Pod},
        health::HealthStatus,
    };
    let tmp = tempfile::tempdir()?;
    let home = broker(tmp.path())?.with_document_check(|name, doc| name == "film" && doc == DOC);
    let server = home.listen(NET).await?;
    let addr = server.address()?;
    let (first, first_ticket) = home.invite("film", DOC, addr.clone(), 300)?;
    let (second, second_ticket) = home.invite("film", DOC, addr, 300)?;
    let a = Arc::new(worker(tmp.path(), "rates-a", false).await?);
    let session = a.connect(Some(&first_ticket)).await?;
    let peer = a.clone();
    let serving_a = tokio::spawn(async move { peer.serve(session).await });
    let b = Arc::new(worker(tmp.path(), "rates-b", false).await?);
    let session = b.connect(Some(&second_ticket)).await?;
    let peer = b.clone();
    let serving_b = tokio::spawn(async move { peer.serve(session).await });
    wait(|| home.invite_state(&first) == "idle" && home.invite_state(&second) == "idle").await?;

    let mut costs = Costs::default();
    for (invite, rate) in [(&first, 1_390_000), (&second, 2_500_000)] {
        costs.pods.insert(
            invite.clone(),
            Pod {
                instance_id: invite.clone(),
                provider: "mock".into(),
                preset: "studio".into(),
                hourly: rate,
                ttl: 60,
                retiring: false,
            },
        );
    }
    // A stale ledger row (for example a revoked or still-settling pod) must
    // remain a budget liability without inflating the live pod/rate display.
    let stale = "0".repeat(32);
    costs.hourly = 3_890_000 + 7_500_000;
    costs.spent = 500_000;
    costs.headroom = Some(8_000_000);
    costs.pods.insert(
        stale,
        Pod {
            instance_id: "stale".into(),
            provider: "mock".into(),
            preset: "studio".into(),
            hourly: 7_500_000,
            ttl: 0,
            retiring: false,
        },
    );
    home.update_costs(costs);

    let u32_at =
        |bytes: &[u8], at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let u64_at =
        |bytes: &[u8], at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    let check = |active: u32, hourly: u64, summary: &serde_json::Value| -> Result<()> {
        let snapshot = home.telemetry();
        assert_eq!(snapshot.active_pods, active);
        assert_eq!(snapshot.hourly_micro, hourly);
        assert_eq!(snapshot.spent_micro, 500_000);
        assert_eq!(snapshot.headroom_micro, Some(8_000_000));
        assert_eq!(summary["active_pods"], active);
        assert!((summary["usd_per_hour"].as_f64().unwrap() - hourly as f64 / 1e6).abs() < 1e-9);
        assert!((summary["spent_usd"].as_f64().unwrap() - 0.5).abs() < 1e-9);
        assert_eq!(summary["headroom_micro_hr"], 8_000_000);
        let mut encoder = Encoder::default();
        let bytes = encoder.encode(&snapshot).context("encode")?;
        assert_eq!(u32_at(&bytes, 0), 2);
        assert_eq!(u32_at(&bytes, 16), active);
        assert_eq!(u64_at(&bytes, 20), hourly);
        assert_eq!(u64_at(&bytes, 28), 500_000);
        assert_eq!(u64_at(&bytes, 36), 8_000_000);
        Ok(())
    };
    check(2, 3_890_000, &home.snapshot()["cloud_summary"])?;

    // Provider-confirmed termination revokes the grant in the same tick. Both
    // the JSON summary and BKU1 summary lose the pod and its rate immediately.
    assert!(home.report_cloud_health(&first, HealthStatus::Terminated));
    assert_eq!(home.invite_state(&first), "gone");
    check(1, 2_500_000, &home.snapshot()["cloud_summary"])?;

    assert!(home.revoke(&second)?);
    check(0, 0, &home.snapshot()["cloud_summary"])?;
    let _ = timeout(Duration::from_secs(10), serving_a).await??;
    let _ = timeout(Duration::from_secs(10), serving_b).await??;
    a.shutdown().await?;
    b.shutdown().await?;
    server.shutdown().await?;
    Ok(())
}

struct CloudGpuLane {
    pixel_val: u8,
    rendered: std::sync::atomic::AtomicUsize,
}

impl Renderer for CloudGpuLane {
    fn busy(&self) -> bool {
        false
    }

    async fn warmup(&self) -> Result<(), Reason> {
        Ok(())
    }

    async fn render(
        &self,
        scene: Arc<tempfile::TempPath>,
        _: Recipe,
        _: Unit,
        _: CancellationToken,
    ) -> Result<Vec<u8>, Reason> {
        assert_eq!(std::fs::read(&*scene).unwrap(), SCENE);
        self.rendered.fetch_add(1, Ordering::SeqCst);
        let mut bytes = Vec::new();
        let mut encoder = png::Encoder::new(&mut bytes, 8, 8);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&[self.pixel_val; 256])
            .unwrap();
        Ok(bytes)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cloud_only_skips_home_rendering_and_crosschecks_cloud_pods() -> Result<()> {
    const OPTIX_A: Cohort = Cohort {
        abi: [1; 32],
        profile: [10; 32],
        device: Device::Optix,
    };
    const OPTIX_B: Cohort = Cohort {
        abi: [1; 32],
        profile: [11; 32],
        device: Device::Optix,
    };

    let tmp = tempfile::tempdir()?;
    let home = broker(tmp.path())?
        .with_mixed_gpu_profiles(true)
        .with_document_check(|name, id| name == "film" && id == DOC);
    let server = home.listen(NET).await?;
    let addr = server.address()?;

    let spawn_optix_pod = |name: &'static str, cohort: Cohort, pixel_val: u8, ticket: String| {
        let root = tmp.path().to_path_buf();
        async move {
            let trust = Trust::open(&root.join(name), Role::Worker)?;
            let lane = CloudGpuLane {
                pixel_val,
                rendered: std::sync::atomic::AtomicUsize::new(0),
            };
            let w = Arc::new(
                Worker::bind(trust, NET, root.join(format!("{name}-cas")), cohort, lane).await?,
            );
            let session = w.connect(Some(&ticket)).await?;
            let peer = w.clone();
            let task = tokio::spawn(async move { peer.serve(session).await });
            Ok::<_, anyhow::Error>((w, task))
        }
    };

    let (id1, tok1) = home.invite("film", DOC, addr.clone(), 600)?;
    let (id2, tok2) = home.invite("film", DOC, addr.clone(), 600)?;
    let (pod1, t1) = spawn_optix_pod("optix-1", OPTIX_A, 128, tok1).await?;
    let (pod2, t2) = spawn_optix_pod("optix-2", OPTIX_B, 128, tok2).await?;
    wait(|| home.invite_state(&id1) == "idle" && home.invite_state(&id2) == "idle").await?;

    let strict_single = home.permit_with_options("film", DOC, std::slice::from_ref(&id1), true)?;
    let mut strict_spec = spec();
    strict_spec.calibration = ba_protocol::farm::Calibration::Strict;
    assert!(!home.can_start_cloud("film", &strict_single, &strict_spec));

    let off_single = home.permit_with_options("film", DOC, std::slice::from_ref(&id1), true)?;
    let mut off_spec = spec();
    off_spec.frames = vec![1, 2];
    off_spec.calibration = ba_protocol::farm::Calibration::Off;
    assert!(home.can_start_cloud("film", &off_single, &off_spec));
    let mut run_off = home
        .start_cloud_bytes(off_spec, None, &off_single, SCENE)?
        .context("start 1-pod cloud-only off")?;
    let mut verified_off = 0;
    loop {
        match timeout(Duration::from_secs(10), run_off.next()).await?? {
            Event::Render { .. } => panic!("Home must render 0 frames in --cloud-only mode"),
            Event::Verified { .. } => verified_off += 1,
            Event::Complete => break,
        }
    }
    assert_eq!(verified_off, 2);
    drop(run_off);
    assert_eq!(home.snapshot()["jobs"][0]["home_frames"], 0);
    assert_eq!(home.snapshot()["jobs"][0]["calibration_mode"], "off");
    assert_eq!(home.snapshot()["jobs"][0]["cycles"], "OPTIX");

    wait(|| home.invite_state(&id1) == "idle" && home.invite_state(&id2) == "idle").await?;

    let two_pod_permit =
        home.permit_with_options("film", DOC, &[id1.clone(), id2.clone()], true)?;
    let mut cross_spec = spec();
    cross_spec.calibration = ba_protocol::farm::Calibration::Strict;
    assert!(home.can_start_cloud("film", &two_pod_permit, &cross_spec));
    let mut run_cross = home
        .start_cloud_bytes(cross_spec, None, &two_pod_permit, SCENE)?
        .context("start 2-pod cloud-only crosscheck")?;
    let mut verified_cross = 0;
    loop {
        match timeout(Duration::from_secs(10), run_cross.next()).await?? {
            Event::Render { .. } => panic!("Home must render 0 frames in --cloud-only mode"),
            Event::Verified { .. } => verified_cross += 1,
            Event::Complete => break,
        }
    }
    assert_eq!(verified_cross, 8);
    drop(run_cross);
    let job = &home.snapshot()["jobs"][0];
    assert_eq!(job["home_frames"], 0);
    assert_eq!(job["skip_home"], true);
    assert_eq!(job["cycles"], "OPTIX");
    assert_eq!(job["calibration_mode"], "cloud_crosscheck");
    let probes = job["calibration"].as_array().unwrap();
    assert_eq!(
        probes.len(),
        1,
        "sibling cloud pod must cross-check ordinal 0: {job}"
    );
    assert_eq!(probes[0]["accepted"], true);

    let (id3, tok3) = home.invite("film", DOC, addr, 600)?;
    let (pod3, t3) = spawn_optix_pod("optix-bad", OPTIX_B, 12, tok3).await?;
    wait(|| home.invite_state(&id1) == "idle" && home.invite_state(&id3) == "idle").await?;
    let bad_permit = home.permit_with_options("film", DOC, &[id1.clone(), id3.clone()], true)?;
    let mut bad_run = home
        .start_cloud_bytes(spec(), None, &bad_permit, SCENE)?
        .context("start divergent cloud-only run")?;
    let failed = timeout(Duration::from_secs(10), async {
        loop {
            match bad_run.next().await {
                Ok(Event::Render { .. }) => panic!("Home must not render in --cloud-only"),
                Ok(Event::Verified { .. }) => {}
                Ok(Event::Complete) => return false,
                Err(_) => return true,
            }
        }
    })
    .await?;
    assert!(failed, "divergent cloud cross-check must fail closed");
    assert_eq!(bad_run.refusal().unwrap()["reason"], "calibration_failed");
    drop(bad_run);

    for id in [&id1, &id2, &id3] {
        let _ = home.revoke(id);
    }
    for task in [t1, t2, t3] {
        let _ = timeout(Duration::from_secs(5), task).await;
    }
    pod1.shutdown().await?;
    pod2.shutdown().await?;
    pod3.shutdown().await?;
    server.shutdown().await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cpu_only_home_admits_mixed_gpu_cloud_cohorts_and_fails_fast_on_abi_mismatch() -> Result<()>
{
    const NATIVE_CPU_ABI: Hash = [0x11; 32];
    const MIXED_CPU_ABI: Hash = [0x22; 32];
    const MIXED_GPU_ABI: Hash = [0x33; 32];
    const STALE_GPU_ABI: Hash = [0x44; 32];

    const HOME_CPU_ONLY: Cohort = Cohort {
        abi: NATIVE_CPU_ABI,
        profile: [2; 32],
        device: Device::Cpu,
    };
    const CLOUD_OPTIX: Cohort = Cohort {
        abi: MIXED_GPU_ABI,
        profile: [10; 32],
        device: Device::Optix,
    };
    const CLOUD_CUDA: Cohort = Cohort {
        abi: MIXED_GPU_ABI,
        profile: [11; 32],
        device: Device::Cuda,
    };
    const CLOUD_METAL: Cohort = Cohort {
        abi: MIXED_GPU_ABI,
        profile: [12; 32],
        device: Device::Metal,
    };
    const CLOUD_WRONG_GPU_ABI: Cohort = Cohort {
        abi: STALE_GPU_ABI,
        profile: [13; 32],
        device: Device::Optix,
    };
    const CLOUD_SPOOFED_CPU_ABI: Cohort = Cohort {
        abi: NATIVE_CPU_ABI,
        profile: [14; 32],
        device: Device::Optix,
    };
    const CLOUD_MIXED_CPU_ABI_ON_GPU: Cohort = Cohort {
        abi: MIXED_CPU_ABI,
        profile: [15; 32],
        device: Device::Optix,
    };

    let tmp = tempfile::tempdir()?;
    let trust = Trust::open(&tmp.path().join("home"), Role::Home)?;
    let home = Home::new(trust, tmp.path().join("runs"), vec![HOME_CPU_ONLY])?
        .with_mixed_profiles(false)
        .with_mixed_gpu_profiles(true)
        .with_mixed_gpu_abi(Some(MIXED_GPU_ABI))
        .with_document_check(|name, id| name == "film" && id == DOC);

    // Direct cohort admission & run-matching checks on a CPU-only Home:
    for valid_cloud_gpu in [CLOUD_OPTIX, CLOUD_CUDA, CLOUD_METAL] {
        assert!(home.can_register_cohort(valid_cloud_gpu, true));
        assert!(!home.can_register_cohort(valid_cloud_gpu, false));
        assert!(home.matches_for_run(valid_cloud_gpu, valid_cloud_gpu.device, true));
        assert!(home.matches_for_run(valid_cloud_gpu, Device::Optix, true));
        assert!(!home.matches_for_run(valid_cloud_gpu, valid_cloud_gpu.device, false));
    }
    for bad in [
        CLOUD_WRONG_GPU_ABI,
        CLOUD_SPOOFED_CPU_ABI,
        CLOUD_MIXED_CPU_ABI_ON_GPU,
    ] {
        assert!(!home.can_register_cohort(bad, true));
        assert!(!home.matches_for_run(bad, Device::Optix, true));
    }

    let server = home.listen(NET).await?;
    let addr = server.address()?;

    // 1. Genuine ABI mismatch fails fast immediately (invite_state transitions
    //    from "pending" to "gone" and records "abi_mismatch" without hanging).
    let (bad_id, bad_tok) = home.invite("film", DOC, addr.clone(), 600)?;
    assert_eq!(home.invite_state(&bad_id), "pending");
    assert_eq!(home.invite_rejection(&bad_id), None);
    let bad_worker = Arc::new(
        Worker::bind(
            Trust::open(&tmp.path().join("bad-pod"), Role::Worker)?,
            NET,
            tmp.path().join("bad-cas"),
            CLOUD_WRONG_GPU_ABI,
            CloudGpuLane {
                pixel_val: 90,
                rendered: std::sync::atomic::AtomicUsize::new(0),
            },
        )
        .await?,
    );
    let bad_session = bad_worker.connect(Some(&bad_tok)).await?;
    let bad_res = timeout(Duration::from_secs(5), bad_worker.serve(bad_session)).await?;
    assert!(
        bad_res.is_err(),
        "incompatible cloud worker must be rejected"
    );
    assert_eq!(home.invite_state(&bad_id), "gone");
    assert_eq!(home.invite_rejection(&bad_id), Some("abi_mismatch"));
    assert_eq!(home.snapshot()["reason"], "abi_mismatch");
    assert_eq!(
        bad_worker.snapshot()["workers"][0]["reason"],
        "abi_mismatch"
    );
    // expire_invites preserves the rejection diagnostic within TTL while keeping state "gone".
    home.expire_invites();
    assert_eq!(home.invite_state(&bad_id), "gone");
    assert_eq!(home.invite_rejection(&bad_id), Some("abi_mismatch"));
    assert!(home.revoke(&bad_id)?);
    assert_eq!(home.invite_rejection(&bad_id), None);
    bad_worker.shutdown().await?;

    // 2. Matching mixed-gpu/1 OptiX + CUDA cloud pods pair cleanly with the
    //    CPU-only Home and render a full --cloud-only job end-to-end.
    let (id1, tok1) = home.invite("film", DOC, addr.clone(), 600)?;
    let (id2, tok2) = home.invite("film", DOC, addr, 600)?;
    let spawn_pod = |name: &'static str, cohort: Cohort, ticket: String| {
        let root = tmp.path().to_path_buf();
        async move {
            let w = Arc::new(
                Worker::bind(
                    Trust::open(&root.join(name), Role::Worker)?,
                    NET,
                    root.join(format!("{name}-cas")),
                    cohort,
                    CloudGpuLane {
                        pixel_val: 144,
                        rendered: std::sync::atomic::AtomicUsize::new(0),
                    },
                )
                .await?,
            );
            let session = w.connect(Some(&ticket)).await?;
            let peer = w.clone();
            let task = tokio::spawn(async move { peer.serve(session).await });
            Ok::<_, anyhow::Error>((w, task))
        }
    };
    let (pod1, t1) = spawn_pod("good-optix", CLOUD_OPTIX, tok1).await?;
    let (pod2, t2) = spawn_pod("good-cuda", CLOUD_CUDA, tok2).await?;
    wait(|| home.invite_state(&id1) == "idle" && home.invite_state(&id2) == "idle").await?;

    let permit = home.permit_with_options("film", DOC, &[id1.clone(), id2.clone()], true)?;
    let mut run_spec = spec();
    run_spec.frames = vec![1, 2, 3, 4];
    run_spec.calibration = ba_protocol::farm::Calibration::Strict;
    assert!(home.can_start_cloud("film", &permit, &run_spec));
    let mut run = home
        .start_cloud_bytes(run_spec, None, &permit, SCENE)?
        .context("start cloud-only run from CPU-only Home")?;
    let mut verified = 0;
    loop {
        match timeout(Duration::from_secs(10), run.next()).await?? {
            Event::Render { .. } => panic!("CPU-only Home must render 0 frames in --cloud-only"),
            Event::Verified { .. } => verified += 1,
            Event::Complete => break,
        }
    }
    assert_eq!(verified, 4);
    drop(run);
    let job = &home.snapshot()["jobs"][0];
    assert_eq!(job["home_frames"], 0);
    assert_eq!(job["skip_home"], true);
    assert!(
        matches!(job["cycles"].as_str(), Some("OPTIX" | "CUDA")),
        "unexpected effective cloud GPU backend: {job}"
    );
    assert_eq!(job["calibration_mode"], "cloud_crosscheck");

    for id in [&id1, &id2] {
        let _ = home.revoke(id);
    }
    for task in [t1, t2] {
        let _ = timeout(Duration::from_secs(5), task).await;
    }
    pod1.shutdown().await?;
    pod2.shutdown().await?;
    server.shutdown().await?;
    Ok(())
}
