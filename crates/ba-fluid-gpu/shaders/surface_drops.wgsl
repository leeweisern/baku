// Appended to surface_chart.wgsl. The state is Lagrangian; bins only
// accelerate swept disk contacts. Neither footprints nor paths are quantized.
struct DropParams {
    counts: vec4<u32>,   // capacity, initially sliding, seed, step
    bins: vec4<u32>,     // hash entries, total words, hits, vacancy summaries
    extent: vec4<f32>,   // dimensions in metres, min/max footprint in mm
    fluid: vec4<f32>,    // density, surface tension, viscosity, wind gain
    cap: vec4<f32>,      // V/a^3 at rest, receding, advancing; delta cos
    forcing: vec4<f32>,  // dt, world wind xy, inverse bin pitch
    air: vec4<f32>,      // relative air xyz, retained tangential impulse fraction
    accel: vec4<f32>,    // surface acceleration xyz, step end time
    climate: vec4<f32>,  // dew minus glass, edge cooling, refog and dry factors
    atlas: vec4<u32>,    // resolution xy (zero disables weather), site count, unused
    blade: vec4<f32>,    // pivot xy, inner and outer radii
    arc: vec4<f32>,      // previous/current angles, stroke active, unused
}

// 64-byte stride. All decisions derived from unordered lists are integer
// min/max or exact integer sums; no insertion order enters the next frame.
struct Contact {
    centre: vec4<f32>,   // swept midpoint, enclosing radius
    path: vec4<f32>,     // displacement, footprint radius
    link: u32,           // bin links and rain links are 1-based
    partner: atomic<u32>,
    offer: atomic<u32>,  // rain birth, then splash, then capillary donor
    request: u32,        // vacancy requested by this trail
    first_hit: atomic<u32>,
    max_volume: atomic<u32>,
    max_speed: atomic<u32>, // moment scale and strongest local pulse use tail padding
    wake: atomic<u32>,
}
@group(0) @binding(2) var<uniform> p: DropParams;
@group(0) @binding(3) var<storage, read_write> beads: array<Bead>;
@group(0) @binding(4) var<storage, read_write> predicted: array<Bead>;
@group(0) @binding(5) var<storage, read_write> heads: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> nodes: array<Contact>;
@group(1) @binding(0) var<storage, read> rain: array<vec4<f32>>;
@group(1) @binding(1) var<storage, read_write> routes: array<vec2<u32>>;

const NONE = 0xffffffffu;
const SPLASH = 0x40000000u;
const SHED = 0x80000000u;
const PI = 3.14159265;

fn scramble(x: u32) -> u32 {
    var h = (x ^ (x >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return h ^ (h >> 16u);
}

fn unit(x: u32) -> f32 {
    return f32(scramble(x) >> 8u) * (1.0 / 16777216.0);
}

fn metric(b: Basis, uv: vec2<f32>) -> vec2<f32> {
    return uv * b.uv_scale + vec2<f32>(uv.y * b.skew, 0.0);
}

fn to_uv(b: Basis, xy: vec2<f32>) -> vec2<f32> {
    let dv = xy.y / b.uv_scale.y;
    return vec2<f32>((xy.x - b.skew * dv) / b.uv_scale.x, dv);
}

fn gravity(b: Basis) -> vec2<f32> {
    return -9.81 * vec2<f32>(b.u.z, b.v.z);
}

fn tangent(b: Basis, v: vec3<f32>) -> vec2<f32> {
    return vec2<f32>(dot(v, b.u), dot(v, b.v));
}

fn radius(volume: f32, coefficient: f32) -> f32 {
    return 0.001 * pow(volume / coefficient, 1.0 / 3.0);
}

// At a pinned contact line a volume change first changes the height/angle.
// The rim only moves once a limiting angle has been reached.
fn footprint(volume: f32, old: f32) -> f32 {
    if (old <= 0.0) { return radius(volume, p.cap.x); }
    let a = old * 1000.0;
    let a3 = a * a * a;
    if (volume < p.cap.y * a3) { return radius(volume, p.cap.y); }
    if (volume > p.cap.z * a3) { return radius(volume, p.cap.z); }
    return old;
}

@compute @workgroup_size(128)
fn seed_beads(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.counts.x) { return; }
    let key = scramble(i ^ p.counts.z);
    let mobile = i < p.counts.y;
    // A condensate-covered pane can keep a quarter of the static cohort
    // free for live rainfall without spending any moving or micro slots.
    if (p.atlas.z > 0u && p.counts.x > 16u && i >= p.counts.x - (p.counts.x - p.counts.y)/4u) {
        beads[i] = Bead();
        return;
    }
    let q = unit(key + 2u);
    let mm = mix(p.extent.z, p.extent.w, select(0.78 * q*q*q, 0.8 + 0.2*q, mobile));
    let uv = vec2<f32>(unit(key), unit(key + 1u)) * p.extent.xy;
    var b = Bead();
    b.body = vec4<f32>(uv, p.cap.x * mm*mm*mm, 0.001 * mm);
    if (mobile) {
        let basis = chart(uv);
        var g = gravity(basis);
        if (p.atlas.x > 0u) { g -= tangent(basis, p.accel.xyz); }
        let v = g * (0.006 + 0.006 * unit(key + 3u));
        b.motion = vec4<f32>(to_uv(basis, v), 1.0, 0.0);
    }
    beads[i] = b;
}

// Circular segment seen edge-on by the air. Solve t^3 + 3t = 6V/(pi a^3)
// for t=h/a; the contact-angle limits bound t below one.
fn lateral_area(volume: f32, a: f32) -> f32 {
    let rhs = 6e-9 * volume / (PI * a*a*a);
    var t = rhs / 3.0;
    for (var i = 0u; i < 3u; i++) {
        t = (2.0*t*t*t + rhs) / (3.0*t*t + 3.0);
    }
    let sphere = a * (1.0 + t*t) / (2.0*t);
    return sphere*sphere * (2.0*atan(t)) - a * (sphere - a*t);
}

// A fixed field on the pane, independent of which slot occupies a site.
// The pinning wavelength scales with the capillary length.
fn grain_phase(basis: Basis, uv: vec2<f32>) -> f32 {
    let scale = sqrt(9.81 * p.fluid.x / p.fluid.y);
    return dot(metric(basis, uv), vec2<f32>(0.6, 0.8)) * scale + 2.0*PI*unit(p.counts.z);
}

fn pin_force(a: f32, phase: f32) -> f32 {
    return PI * a * p.fluid.y * p.cap.w * (1.0 + 0.18*sin(phase));
}

// Turn a fraction of the incident flow towards the free sides of the
// pane. Resolve both distances in the tangent frame, so a rotated chart
// does not bake a particular vehicle or camera direction into the wind.
fn slipstream(basis: Basis, uv: vec2<f32>, normal: f32) -> vec2<f32> {
    let flow = tangent(basis, p.air.xyz);
    let speed = length(flow);
    if (normal >= 0.0 || speed < 1e-5) { return flow; }
    let along = flow / speed;
    let side = vec2<f32>(-along.y, along.x);
    let half_u = metric(basis, vec2<f32>(0.5 * p.extent.x, 0.0));
    let half_v = metric(basis, vec2<f32>(0.0, 0.5 * p.extent.y));
    let offset = metric(basis, uv - 0.5 * p.extent.xy);
    let width = abs(dot(side, half_u)) + abs(dot(side, half_v));
    let reach = abs(dot(along, half_u)) + abs(dot(along, half_v));
    let crosswind = clamp(dot(side, offset) / max(width, 1e-8), -1.0, 1.0);
    let downstream = smoothstep(-reach, reach, dot(along, offset));
    // Bounded even near stagnation; strongest relief at downstream corners.
    let turn = min(-normal, speed) * (0.08 + 0.38 * downstream);
    return flow + side * (turn * crosswind);
}

fn weather_velocity(b: Bead, basis: Basis, mass: f32) -> vec2<f32> {
    let dt = p.forcing.x;
    let r = b.body.w;
    let v = metric(basis, b.motion.xy);
    let normal = dot(basis.normal, p.air.xyz);
    let air = slipstream(basis, b.body.xy, normal);
    let slip = air - v;
    // SI Schiller-Naumann drag, rho_air=1.2 kg/m^3, mu_air=18.1 uPa s.
    // Freeze C_D |slip| but solve (air - v_new) implicitly with wall drag.
    let speed = length(vec3<f32>(slip, normal));
    let re = max(1e-6, 2.0 * 1.2 * r * speed / 1.81e-5);
    let cd = max(0.44, 24.0/re * (1.0 + 0.15*pow(re, 0.687)));
    // Bound the oblique silhouette below by the projected footprint.
    // Use full airspeed for dynamic pressure, but transmit only tangent force.
    let area_speed = max(lateral_area(b.body.z, r) * speed, PI*r*r * abs(normal));
    let k = 0.6 * cd * area_speed * p.fluid.w / mass;
    let g = gravity(basis) - tangent(basis, p.accel.xyz);
    let phase = grain_phase(basis, b.body.xy);
    let pin = pin_force(r, phase) / mass;
    let drive = g + k*slip;
    if (b.motion.z < 0.5 && length(v + dt*drive) <= dt*pin) {
        return vec2<f32>(0.0);
    }
    // Follow the transverse component of the defect gradient downhill.
    // A stationary cap cannot acquire a direction from normal wind alone.
    let side = vec2<f32>(-drive.y, drive.x) / max(1e-12, length(drive));
    let slope = 0.18*cos(phase)*dot(side, vec2<f32>(0.6, 0.8));
    let bend = -side * slope * min(pin, length(drive));
    // Kinetic retention is lower than static retention. Shrinking the
    // trial momentum toward zero arrests the line without reversing it.
    let trial = v + dt * (g + k*air + bend);
    let wall = 16.0 + 85.0 * p.fluid.z * r / mass;
    // A receding line can catch again at the peaks of the same pinned
    // field. Ramp resistance with speed rather than snapping to cruise.
    let trap_strength = smoothstep(0.65, 1.0, sin(phase));
    let retention = pin * (0.20 + 0.32 * trap_strength);
    let drag = wall + k + 28.0 * min(dot(v, v), 0.55 * 0.55);
    let rate = min(0.55, max(0.0, length(trial) - dt*retention) / (1.0 + dt*drag));
    return trial * (rate / max(1e-12, length(trial)));
}

// Semicircular pinned contact line: pi a gamma (cos(theta_r)-cos(theta_a)).
// Weight and projected wind stress compete with pinning. Friction drops on a wet track.
// Backward Euler drag stays dissipative even for highly viscous drops.
fn drift(i: u32, src: Bead, basis: Basis) -> Bead {
    var b = src;
    let dt = p.forcing.x;
    let uv = b.body.xy;
    var r = footprint(b.body.z, b.body.w);
    if(b.history.w>0.0 && b.motion.w<0.35){
        // A merged cap initially bulges at the advancing angle. Relax its
        // footprint over the capillary-inertial time and viscous time,
        // conserving the exact same volume while the height settles.
        let rest = radius(b.body.z,p.cap.x);
        let tau = 4.0*sqrt(p.fluid.x*rest*rest*rest/p.fluid.y)
                + p.fluid.z*rest/p.fluid.y;
        r = mix(r,rest,1.0-exp(-dt/max(tau,0.001)));
    }
    b.body.w = r;
    b.motion.w += dt;
    let mass = 1e-9 * p.fluid.x * b.body.z;
    var duv: vec2<f32>;
    var rate: f32;
    if (p.atlas.x > 0u) {
        let velocity = weather_velocity(b, basis, mass);
        rate = length(velocity);
        duv = to_uv(basis, velocity);
    } else {
        let wind = vec2<f32>(dot(p.forcing.yz, basis.u.xy), dot(p.forcing.yz, basis.v.xy));
        let drive = gravity(basis) + (1.9 * p.fluid.w * r*r / mass) * length(wind) * wind;
        let force = length(drive);
        let vel = metric(basis, src.motion.xy);
        let sliding = src.motion.z > 0.5 || dot(vel, vel) > 1e-10;
        let key = scramble(i ^ p.counts.z);
        let retention = PI * r * p.fluid.y * p.cap.w / mass;
        let pin = retention * (0.68 + 0.45 * unit(key));
        if (!sliding && force <= pin) { return b; }

        // Spatially correlated defects modulate both release and lateral creep.
        let grain = dot(uv, vec2<f32>(152.0, 217.0)) + 6.2831853 * unit(key + 8u);
        let bend = sin(grain) + 0.45 * sin(0.37 * grain + 2.1);
        let accel = drive + 0.21 * bend * vec2<f32>(drive.y, -drive.x);
        let free = vel + dt * accel;
        let speed = length(free);
        // Local pin sites arrest a receding line until another hit frees it.
        let defect = smoothstep(0.78, 1.0, sin(0.71*grain + 1.1));
        let slip = pin * (0.14 + 0.057 * sin(1.73 * grain) + 0.27*defect);
        let drag = 16.0 + 85.0 * p.fluid.z * r / mass;
        rate = min(0.55, max(0.0, speed - dt * slip) / (1.0 + dt * drag));
        duv = to_uv(basis, free * (rate / max(speed, 1e-12)));
    }
    if (rate < 1e-6) {
        b.motion = vec4<f32>(0.0, 0.0, 0.0, b.motion.w);
        return b;
    }

    let end = uv + dt * duv;
    b.motion = vec4<f32>(duv, 1.0, b.motion.w);
    // Entrained film occupies the swept width times its capillary-number
    // dependent thickness. Debit the head exactly once, including at exits.
    let last = clamp(end, vec2<f32>(0.0), p.extent.xy);
    let travel = length(metric(basis, last - uv));
    let ca = p.fluid.z * rate / p.fluid.y;
    let thickness = r * clamp(0.34 * pow(ca, 2.0 / 3.0), 0.0004, 0.035);
    let width = 0.58 * r;
    let wet = min(0.12 * b.body.z, travel * width * thickness * 1e9);
    if (wet > 0.0) {
        if (b.trail.z == 0.0) {
            b.trail = vec4<f32>(uv, 0.0, width);
            b.history = vec4<f32>(0.5 * (uv + last), 2.2 * r, b.history.w);
        } else {
            // Preserve the mean of the old quadratic and the new segment.
            // A quadratic's mean is the centroid of its three controls.
            let prev = length(metric(basis, uv - b.trail.xy));
            let fraction = travel / (prev + travel);
            let turn = (uv - b.trail.xy) + (uv - b.history.xy) + 1.5 * (last - uv);
            let bend_uv = b.history.xy + (uv - last) + fraction * turn;
            let control = clamp(bend_uv, vec2<f32>(0.0), p.extent.xy);
            b.history = vec4<f32>(control, max(b.history.z, 2.2 * r), b.history.w);
        }
        b.trail.z += wet;
        b.trail.w = mix(b.trail.w, width, wet / b.trail.z);
    }
    b.body = vec4<f32>(end, b.body.z - wet, radius(b.body.z - wet, p.cap.x));
    return b;
}

// Analytic plane/cylinder coordinates are isometric after unrolling.
// Triangulated charts instead use the actual embedded sweep in three axes.
fn bin_position(uv: vec2<f32>) -> vec3<f32> {
    if (chart_params.grid.x > 0.0) { return chart(uv).origin; }
    return vec3<f32>(uv, 0.0);
}

fn bucket(cell: vec3<i32>) -> u32 {
    let q = bitcast<vec3<u32>>(cell);
    // A plane and an unrolled cylinder have a dense, bounded address
    // space. Row-major buckets preserve locality; masking only aliases
    // bins on extremely elongated panes. Narrow phase still checks XYZ.
    if (chart_params.grid.x == 0.0) {
        let stride = u32(p.extent.x*p.forcing.w)+1u;
        return (q.y*stride+q.x) & (p.bins.x-1u);
    }
    let h = (q.x * 73856093u) ^ (q.y * 19349663u) ^ (q.z * 83492791u);
    return scramble(h) & (p.bins.x - 1u);
}

fn cell_of(pos: vec3<f32>) -> vec3<i32> {
    return vec3<i32>(floor(pos * p.forcing.w));
}

// A two-level vacancy bitmap is deterministic even when many slots empty
// together. A residual trail always retains exclusive ownership of its slot.
fn vacancy_except(key: u32, skip: vec2<u32>) -> u32 {
    let ticket = key % p.counts.x;
    let base = p.bins.y - p.bins.w;
    for (var k = 0u; k < p.bins.w; k++) {
        let block = (ticket / 1024u + k) % p.bins.w;
        var words = atomicLoad(&heads[base + block]);
        while (words != 0u) {
            let after = words & (NONE << ((ticket / 32u) & 31u));
            let word = 32u * block + firstTrailingBit(select(words, after, after != 0u));
            var bits = atomicLoad(&heads[p.bins.x + word]);
            if (skip.x / 32u == word) { bits &= ~(1u << (skip.x & 31u)); }
            if (skip.y / 32u == word) { bits &= ~(1u << (skip.y & 31u)); }
            if (bits != 0u) {
                let tail = bits & (NONE << (ticket & 31u));
                return 32u * word + firstTrailingBit(select(bits, tail, tail != 0u));
            }
            words &= ~(1u << (word & 31u));
        }
    }
    return NONE;
}

fn vacancy(key: u32) -> u32 {
    return vacancy_except(key, vec2<u32>(NONE));
}

@compute @workgroup_size(128)
fn advance(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.counts.x) { return; }
    let src = beads[i];
    atomicStore(&nodes[i].partner, NONE);
    atomicStore(&nodes[i].offer, NONE);
    atomicStore(&nodes[i].first_hit, 0u);
    atomicStore(&nodes[i].max_volume, 0u);
    if (p.atlas.x > 0u) {
        atomicStore(&nodes[i].max_speed, 0u);
        atomicStore(&nodes[i].wake, 0u);
    }
    nodes[i].request = NONE;
    let orphan = src.body.z <= 0.0;
    if (orphan) {
        if (src.trail.z <= 0.0) {
            atomicOr(&heads[p.bins.x + i / 32u], 1u << (i & 31u));
            atomicOr(&heads[p.bins.y - p.bins.w + i / 1024u], 1u << ((i / 32u) & 31u));
        }
        predicted[i] = src;
        if (src.trail.z <= 0.0 || p.arc.z == 0.0) { return; }
    }
    let basis = chart(src.body.xy);
    var b = src;
    if (orphan) {
        // A detached filament still owns water. Test its tips and centre
        // before permitting any pinch-off behind a passing blade.
        for (var k = 0u; k < 3u; k++) {
            let uv = along(src, 0.5 * f32(k));
            var film = src;
            film.body = vec4<f32>(uv, 0.0, src.trail.w);
            b = weather_step(film, film, chart(uv));
            if (b.body.z > 0.0) { break; }
        }
        if (b.body.z == 0.0) { return; }
    } else {
        b = drift(i, src, basis);
        if (p.atlas.x > 0u) { b = weather_step(src, b, basis); }
    }
    predicted[i] = b;
    var start = select(vec3<f32>(src.body.xy, 0.0), basis.origin, chart_params.grid.x > 0.0);
    var delta = vec3<f32>(0.0);
    if (p.arc.z > 0.0 && b.trail.z == 0.0 && (orphan || any(src.body.xy != b.body.xy))) {
        // The blade collected this water on its arc. Only the new ridge
        // can collide: the straight chord would cross the cleared sector,
        // steal unrelated beads and scan thousands of empty hash cells.
        start = bin_position(b.body.xy);
    } else if(any(src.body.xy != b.body.xy)){
        delta = bin_position(clamp(b.body.xy, vec2<f32>(0.0), p.extent.xy)) - start;
    }
    let mid = start + 0.5 * delta;
    let r = max(src.body.w, b.body.w);
    nodes[i].centre = vec4<f32>(mid, r + 0.5 * length(delta));
    nodes[i].path = vec4<f32>(delta, r);
    nodes[i].link = atomicExchange(&heads[bucket(cell_of(mid))], i + 1u);
}

// The larger enclosing disk owns this comparison. Both ends vote for the
// same closest-approach key, breaking ties by stable slot number. Only
// reciprocal votes merge; a three-way collision cannot consume twice.
fn compare_pair(i: u32, j: u32, centre: vec4<f32>, path: vec4<f32>) {
    let other = nodes[j].centre;
    if (other.w > centre.w || (other.w == centre.w && j >= i)) { return; }
    let offset = centre.xyz - other.xyz;
    let reach = centre.w + other.w;
    if (dot(offset, offset) > reach * reach) { return; }
    let relative = path.xyz - nodes[j].path.xyz;
    let t = clamp(-dot(offset, relative) / max(dot(relative, relative), 1e-18), -0.5, 0.5);
    let gap = offset + t * relative;
    let r = path.w + nodes[j].path.w;
    let d2 = dot(gap, gap);
    if (d2 <= r*r) {
        if (p.atlas.x > 0u && chart_params.grid.x > 0.0 &&
            dot(chart(predicted[i].body.xy).normal, chart(predicted[j].body.xy).normal) < 0.85) {
            return;
        }
        let key = u32(min(65534.0, 65534.0 * d2 / (r*r))) << 16u;
        atomicMin(&nodes[i].partner, key | j);
        atomicMin(&nodes[j].partner, key | i);
    }
}

fn scan_cell(i:u32, cell:vec3<i32>, centre:vec4<f32>, path:vec4<f32>) {
    var link = atomicLoad(&heads[bucket(cell)]);
    while (link != 0u) {
        let j = link - 1u;
        if(j!=i){ compare_pair(i, j, centre, path); }
        link = nodes[j].link;
    }
}

fn find_contacts(i: u32) {
    let centre = nodes[i].centre;
    let path = nodes[i].path;
    var span = vec3<f32>(2.0 * centre.w);
    if (chart_params.grid.x == 0.0) { span.z = 0.0; }
    let lo = cell_of(centre.xyz - span);
    let hi = cell_of(centre.xyz + span);
    // Most pinned micro-beads are wholly inside a single bin.
    if(all(lo==hi)){
        scan_cell(i,lo,centre,path);
        return;
    }
    let size = vec3<f32>(hi - lo) + vec3<f32>(1.0);
    // Large splats on very small panes can cover more bins than there
    // are beads. Switch to the equivalent bounded linear walk in that case.
    if (size.x * size.y * size.z > f32(p.counts.x)) {
        for (var j = 0u; j < p.counts.x; j++) {
            if (predicted[j].body.z > 0.0) { compare_pair(i, j, centre, path); }
        }
        return;
    }
    for (var z = lo.z; z <= hi.z; z++) {
        for (var y = lo.y; y <= hi.y; y++) {
            for (var x = lo.x; x <= hi.x; x++) {
                scan_cell(i,vec3<i32>(x,y,z),centre,path);
            }
        }
    }
}

// Return (length, fastest-growing wavelength). The ribbon's painted
// width is not its hydraulic diameter. Match the cylinder to the actual
// retained water per metre of quadratic track (five-point Gauss-Legendre).
fn filament(b: Bead) -> vec2<f32> {
    let start = bin_position(b.trail.xy);
    let end = bin_position(b.body.xy);
    if (p.atlas.x == 0u) { return vec2<f32>(distance(start, end), 4.5*b.trail.w); }
    let mid = 0.5 * (end - start);
    let turn = start + mid - bin_position(b.history.xy);
    let a = 0.53846931 * turn;
    let c = 0.90617985 * turn;
    let len = 0.56888889 * length(mid)
            + 0.47862867 * (length(mid + a) + length(mid - a))
            + 0.23692689 * (length(mid + c) + length(mid - c));
    let r = sqrt(1e-9 * b.trail.z / (PI * max(len, 1e-8)));
    return vec2<f32>(len, 9.02*r);
}

@compute @workgroup_size(128)
fn contacts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.counts.x) { return; }
    let b = predicted[i];
    if (b.body.z > 0.0) { find_contacts(i); }
    if (b.trail.z <= 0.0) { return; }

    // A long wet filament pinches off from the tail. A detached track
    // eventually beads up completely. Water stays put if no slot is free.
    let orphan = b.body.z <= 0.0;
    let track = filament(b);
    let len = track.x;
    let key = scramble(i ^ p.counts.z ^ (p.counts.w * 7919u));
    let ratio = len/max(1e-7,b.trail.w);
    let rate = min(48.0,select(2.8,12.0,orphan)+0.34*ratio) / (1.0+8.0*p.fluid.z);
    let minimum = select(6.0 * b.trail.w, 2.0 * track.y, p.atlas.x > 0u);
    if ((!orphan && len < minimum) || unit(key) >= p.forcing.x * rate) { return; }
    let dst = vacancy(scramble(key + 1u));
    if (dst != NONE) {
        nodes[i].request = dst;
        atomicMin(&nodes[dst].offer, SHED | i);
    }
}

// A covered impact feeds the touching cap. Otherwise try to nucleate on
// bare glass. A saturated receiver folds excess hits into the nearest local
// catchment; a contested birth never drops an impact on the floor.
@compute @workgroup_size(128)
fn capture(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= p.bins.z) { return; }
    let hit = rain[id];
    if (hit.z <= 0.0) { return; }
    if (p.atlas.x > 0u) { weather_impact(hit.xy, hit.z); }
    let pos = bin_position(hit.xy);
    let home = cell_of(pos);
    let depth = select(0, 1, chart_params.grid.x > 0.0);
    let ring = select(2, 1, depth != 0);
    // Nearby pinned caps feel the strongest normal pulse in the local
    // stencil. Use D/u as contact time and screen over a capillary length.
    // Max is insensitive to both insertion order and repeated hash buckets.
    var pulse = 0.0;
    var lc = 0.0;
    if (p.atlas.x > 0u && hit.w > 0.0) {
        let diameter = 0.001 * rain[p.bins.z + id].w;
        let duration = min(p.forcing.x, max(1e-6, diameter / hit.w));
        pulse = 0.08e-9 * p.fluid.x * hit.z * hit.w / duration;
        lc = sqrt(p.fluid.y / (9.81 * p.fluid.x));
    }
    var best = NONE;
    // Exclude distant hash aliases from saturated catchments.
    var dist = 6.25 / (p.forcing.w * p.forcing.w);
    for (var z = -depth; z <= depth; z++) {
        for (var y = -ring; y <= ring; y++) {
            for (var x = -ring; x <= ring; x++) {
                var link = atomicLoad(&heads[bucket(home + vec3<i32>(x, y, z))]);
                while (link != 0u) {
                    let j = link - 1u;
                    let path = nodes[j].path;
                    let offset = pos - nodes[j].centre.xyz;
                    let t = clamp(dot(offset, path.xyz) / max(dot(path.xyz, path.xyz), 1e-18), -0.5, 0.5);
                    let gap = offset - path.xyz * t;
                    let d2 = dot(gap, gap) - path.w * path.w;
                    if (pulse > 0.0 && d2 > 0.0 && dot(gap,gap) < 36.0*lc*lc) {
                        let wake = pulse * exp(-length(gap) / lc);
                        atomicMax(&nodes[j].wake, bitcast<u32>(wake));
                    }
                    if (d2 < dist || (d2 == dist && j < best)) {
                        best = j;
                        dist = d2;
                    }
                    link = nodes[j].link;
                }
            }
        }
    }
    var available = NONE;
    if (dist > 0.0) {
        available = vacancy(0x9e3779b9u * id + scramble(p.counts.z ^ p.counts.w));
        if (available != NONE) { atomicMin(&nodes[available].offer, id); }
    }
    routes[id] = vec2<u32>(available, best);
}

// Empty neighbourhoods occur for sparse or highly stretched charts. This
// slower path also handles an all-trail snapshot without reusing a wet slot.
fn overflow(uv: vec2<f32>, available: u32) -> u32 {
    let pos = bin_position(uv);
    var best = NONE;
    var dist = 1e30;
    // Most misses are contested births in sparse parts of the pane. Even
    // one full scan stalls every lane of its wave. Query the same immutable
    // hash as capture, this time measuring distance to the swept midpoint.
    // A cell outside this square is at least `ring` pitches away on one
    // axis. Thus this early exit is exact, even with hash collisions.
    if (p.atlas.x > 0u && chart_params.grid.x == 0.0 && p.counts.x >= 512u) {
        let home = cell_of(pos);
        for (var ring = 3; ring <= 24; ring += 3) {
            for (var y = -ring; y <= ring; y++) {
                for (var x = -ring; x <= ring; x++) {
                    if (ring > 3 && max(abs(x), abs(y)) <= ring - 3) { continue; }
                    var link = atomicLoad(&heads[bucket(home + vec3<i32>(x, y, 0))]);
                    while (link != 0u) {
                        let j = link - 1u;
                        let d = nodes[j].centre.xyz - pos;
                        let d2 = dot(d, d);
                        if (d2 < dist || (d2 == dist && j < best)) { best = j; dist = d2; }
                        link = nodes[j].link;
                    }
                }
            }
            let bound = f32(ring) / p.forcing.w;
            if (dist < bound * bound) { return best; }
        }
        best = NONE;
        dist = 1e30;
    }
    var wet = 0u;
    var wet_dist = 1e30;
    for (var i = 0u; i < p.counts.x; i++) {
        let b = predicted[i];
        if (b.body.z > 0.0) {
            let d = nodes[i].centre.xyz - pos;
            let d2 = dot(d, d);
            if (d2 < dist) { best = i; dist = d2; }
        } else if (b.trail.z > 0.0) {
            let d2 = distance(pos, bin_position(b.body.xy));
            if (d2 < wet_dist) { wet = i; wet_dist = d2; }
        }
    }
    if (best != NONE) { return best; }
    return select(wet, available, available != NONE);
}

// Each side gets at most 2% of the sampled water. Bound both the surface
// footprint radius and volume-equivalent airborne diameter to 0.2..1 mm.
fn satellite_volume(volume: f32) -> f32 {
    return min(0.02 * volume, min(p.cap.x, PI/6.0));
}

fn splash_axis(id: u32) -> vec2<f32> {
    let angle = 2.0 * PI * unit(id ^ p.counts.z ^ (7919u*p.counts.w));
    return vec2<f32>(cos(angle), sin(angle));
}

fn splash_offset(id: u32, hit: vec4<f32>) -> vec2<f32> {
    let r = radius(satellite_volume(hit.z), p.cap.x);
    let reach = max(9.01*r, radius(hit.z, p.cap.x) + 2.0*r);
    return to_uv(chart(hit.xy), reach * splash_axis(id));
}

// The primary birth wins over every splash, independent of issue order.
// Reuse the spent catchment word for two distinct 16-bit regular slots
// (micro sites are separate). Zero cannot encode a distinct pair.
fn propose_splash(id: u32, primary: u32, hit: vec4<f32>, diameter_mm: f32) -> u32 {
    let we = 0.001 * p.fluid.x * diameter_mm * hit.w * hit.w / p.fluid.y;
    if (we <= 40.0 || satellite_volume(hit.z) < 0.008*max(p.cap.x, PI/6.0)) { return 0u; }
    let key = scramble(id ^ p.counts.z ^ (7919u*p.counts.w));
    let a = vacancy_except(key, vec2<u32>(primary));
    if (a == NONE) { return 0u; }
    let b = vacancy_except(a + 1u, vec2<u32>(primary, a));
    if (b == NONE || any(abs(splash_offset(id, hit)) > min(hit.xy, p.extent.xy - hit.xy))) {
        return 0u;
    }
    atomicMin(&nodes[a].offer, SPLASH | id);
    atomicMin(&nodes[b].offer, SPLASH | id);
    return a | (b << 16u);
}

// Both children and the incident ledger use the same post-dispatch test.
// Losing either election returns the *entire* pair budget to the primary.
fn won_splash(id: u32) -> bool {
    let pair = routes[id].y;
    return pair != 0u && atomicLoad(&nodes[pair & 65535u].offer) == (SPLASH | id)
        && atomicLoad(&nodes[pair >> 16u].offer) == (SPLASH | id);
}

@compute @workgroup_size(128)
fn route_hits(@builtin(global_invocation_id) gid: vec3<u32>) {
    let id = gid.x;
    if (id >= p.bins.z) { return; }
    let hit = rain[id];
    if (hit.z <= 0.0) { return; }
    let route = routes[id];
    var dst = route.y;
    if (route.x != NONE && atomicLoad(&nodes[route.x].offer) == id) {
        dst = route.x;
    }
    if (dst == NONE) { dst = overflow(hit.xy, route.x); }
    if (p.atlas.x > 0u) {
        let flight = rain[p.bins.z + id];
        let speed = max(length(flight.xyz), hit.w);
        atomicMax(&nodes[dst].max_speed, bitcast<u32>(speed));
        routes[id].y = propose_splash(id, route.x, hit, flight.w);
    }
    atomicMax(&nodes[dst].max_volume, bitcast<u32>(hit.z));
    routes[id].x = atomicExchange(&nodes[dst].first_hit, id + 1u);
}

struct Delivery {
    hit: vec4<f32>,
    impulse: vec3<f32>, // incident V * (v_u, v_v, normal speed), mm^3 m/s
}

fn delivery(id: u32) -> Delivery {
    var hit = rain[id];
    if (p.atlas.x == 0u) { return Delivery(hit, vec3<f32>(0.0)); }
    let velocity = rain[p.bins.z + id].xyz;
    let impulse = hit.z * vec3<f32>(tangent(chart(hit.xy), velocity), hit.w);
    // The two radial ejecta have zero net momentum. Their water leaves
    // exactly this hit; all retained tangential impulse goes to its head.
    if (won_splash(id)) { hit.z -= 2.0 * satellite_volume(hit.z); }
    return Delivery(hit, impulse);
}

// Convert two's-complement limbs to magnitude *before* conversion to
// float, so even a tiny negative residual after cancellation survives.
fn signed_total(lo: vec3<u32>, hi: vec3<u32>) -> vec3<f32> {
    let neg = hi >= vec3<u32>(0x80000000u);
    let low = select(lo, ~lo + vec3<u32>(1u), neg);
    let high = select(hi, ~hi + vec3<u32>(lo == vec3<u32>(0u)), neg);
    let value = 4.0*vec3<f32>(high) + vec3<f32>(low) * (1.0/1073741824.0);
    return select(value, -value, neg);
}

// A single hit passes through unchanged. For a list, normalize by the
// largest volume and use a two-word fixed-point sum for volume and first
// moments. 31 fraction bits plus 19 count bits for 500k simultaneous hits.
// This avoids both float atomics and order-dependent reductions.
fn collect(i: u32) -> Delivery {
    var link = atomicLoad(&nodes[i].first_hit);
    if (link == 0u) { return Delivery(); }
    if (routes[link - 1u].x == 0u) { return delivery(link - 1u); }
    let largest = bitcast<f32>(atomicLoad(&nodes[i].max_volume));
    var lo = vec3<u32>(0u);
    var hi = vec3<u32>(0u);
    var mom_lo = vec3<u32>(0u);
    var mom_hi = vec3<u32>(0u);
    var scale = 1.0;
    if (p.atlas.x > 0u) {
        scale = max(1.0, bitcast<f32>(atomicLoad(&nodes[i].max_speed)));
    }
    var speed = 0.0;
    while (link != 0u) {
        let j = link - 1u;
        let incoming = delivery(j);
        let hit = incoming.hit;
        let w = (hit.z / largest) * 2147483648.0;
        let add = vec3<u32>(round(vec3<f32>(hit.xy / p.extent.xy, 1.0) * w));
        let sum = lo + add;
        hi += vec3<u32>(sum < lo);
        lo = sum;
        if (p.atlas.x > 0u) {
            // Signed Q30, sign-extend each addend and propagate the carry.
            let q = vec3<i32>(round((incoming.impulse / largest) * (1073741824.0 / scale)));
            let next = mom_lo + bitcast<vec3<u32>>(q);
            mom_hi += vec3<u32>(next < mom_lo) - vec3<u32>(q < vec3<i32>(0));
            mom_lo = next;
        }
        speed = max(speed, hit.w);
        link = routes[j].x;
    }
    let total = 2.0 * vec3<f32>(hi) + vec3<f32>(lo) * (1.0 / 2147483648.0);
    let hit = vec4<f32>(p.extent.xy * (total.xy / total.z), largest * total.z, speed);
    return Delivery(hit, signed_total(mom_lo, mom_hi) * (largest * scale));
}

fn fresh(uv: vec2<f32>, volume: f32) -> Bead {
    var b = Bead();
    b.body = vec4<f32>(uv, volume, radius(volume, p.cap.x));
    return b;
}

fn shed_fraction(b: Bead) -> f32 {
    // Release one unstable wavelength per successful vacancy claim.
    // Orphan tracks contract in several steps instead of popping into a
    // single bead at the midpoint. No vacancy => no loss of trail mass.
    let track = filament(b);
    let len = track.x;
    let wavelength = track.y;
    if (p.atlas.x > 0u) {
        if (b.body.z <= 0.0 && (len < 2.0*wavelength || b.trail.z < 0.002)) { return 1.0; }
        return min(0.5, wavelength / max(1e-8, len));
    }
    if(b.body.z<=0.0 && (len<1.5*wavelength || b.trail.z<0.002)){return 1.0;}
    return clamp(wavelength/max(1e-8,len),0.14,0.50);
}

fn along(b: Bead, t: f32) -> vec2<f32> {
    let a = mix(b.trail.xy, b.history.xy, t);
    let c = mix(b.history.xy, b.body.xy, t);
    return mix(a, c, t);
}

fn splash_child(i: u32, id: u32) -> Bead {
    if (!won_splash(id)) { return Bead(); }
    let hit = rain[id];
    let side = select(-1.0, 1.0, (routes[id].y & 65535u) == i);
    let uv = hit.xy + side * splash_offset(id, hit);
    var b = fresh(uv, satellite_volume(hit.z));
    let v = side * min(0.55, 0.08*hit.w) * splash_axis(id);
    b.motion = vec4<f32>(to_uv(chart(uv), v), 1.0, 0.0);
    return b;
}

fn receive(i: u32, src: Bead, incoming: Delivery) -> Bead {
    var b = src;
    let hit = incoming.hit;
    let wake = bitcast<f32>(atomicLoad(&nodes[i].wake));
    if (hit.z <= 0.0 && wake <= 0.0) { return b; }
    let old = b.body.z;
    if (hit.z > 0.0) {
        if (old == 0.0 && b.trail.z == 0.0) {
            b = fresh(hit.xy, hit.z);
        } else {
            // Saturated all-track snapshot: revive the head at the wet end.
            b.body.z += hit.z;
            b.body.w = footprint(b.body.z, b.body.w);
        }
    }
    let basis = chart(b.body.xy);
    let impulse = p.air.w * incoming.impulse.xy;
    if (hit.z > 0.0) {
        let v = (old * metric(basis, b.motion.xy) + impulse) / b.body.z;
        b.motion = vec4<f32>(to_uv(basis, v), b.motion.zw);
    }
    // A normal impulse may break static retention but cannot invent a
    // lateral direction. Gravity/air determine slip on the following step.
    let kick = 1e-9 * p.fluid.x * (length(impulse) + 0.08*incoming.impulse.z);
    let hold = pin_force(b.body.w, grain_phase(basis, b.body.xy));
    if (kick > p.forcing.x * hold || wake > hold) { b.motion.z = 1.0; }
    return b;
}

// Read only immutable predictions and completed integer claims. The donor
// and recipient evaluate the identical split without any cross-slot writes.
fn transfer(i: u32) -> Bead {
    var b = predicted[i];
    let offer = atomicLoad(&nodes[i].offer);
    if (offer != NONE && offer >= SHED) {
        let donor = predicted[offer - SHED];
        let f = shed_fraction(donor);
        let uv = clamp(along(donor, 0.5 * f), vec2<f32>(0.0), p.extent.xy);
        return fresh(uv, f * donor.trail.z);
    }
    if (offer != NONE && offer >= SPLASH) { return splash_child(i, offer - SPLASH); }
    let dst = nodes[i].request;
    if (dst != NONE && atomicLoad(&nodes[dst].offer) == (SHED | i)) {
        let f = shed_fraction(b);
        if (f == 1.0) {
            b = Bead();
        } else {
            let start = along(b, f);
            b.trail = vec4<f32>(start, b.trail.z - f * b.trail.z, b.trail.w);
            b.history = vec4<f32>(mix(b.history.xy, b.body.xy, f), b.history.zw);
        }
    }
    if (p.bins.z == 0u) {return b;}
    let incoming = collect(i);
    if (p.atlas.x > 0u) { return receive(i, b, incoming); }
    let hit = incoming.hit;
    if (hit.z > 0.0) {
        if (b.body.z == 0.0 && b.trail.z > 0.0) {
            b.trail.z += hit.z;
            return b;
        }
        let volume = b.body.z + hit.z;
        if (b.body.z == 0.0) {
            b = fresh(hit.xy, hit.z);
        } else {
            // Normal impacts supply no net tangential momentum.
            b.motion = vec4<f32>(b.motion.xy * (b.body.z / volume), b.motion.zw);
            b.body.z = volume;
            b.body.w = footprint(volume, b.body.w);
        }
        // A normal splat can overcome the contact line's holding impulse;
        // gravity and wind then determine the actual direction of slip.
        let kick = 0.08e-9 * p.fluid.x * hit.z * hit.w;
        let hold = p.forcing.x * PI * b.body.w * p.fluid.y * p.cap.w;
        if (kick > hold) { b.motion.z = 1.0; }
    }
    return b;
}

fn without_head(b: Bead) -> Bead {
    var result = b;
    result.body = vec4<f32>(clamp(b.body.xy, vec2<f32>(0.0), p.extent.xy), 0.0, 0.0);
    result.motion = vec4<f32>(0.0);
    result.history.w = 0.0;
    return result;
}

fn coalesce(i: u32) -> Bead {
    var b = transfer(i);
    let proposal = atomicLoad(&nodes[i].partner);
    if (proposal == NONE) { return b; }
    let j = proposal & 65535u;
    let reciprocal = atomicLoad(&nodes[j].partner);
    if (reciprocal == NONE || (reciprocal & 65535u) != i) { return b; }
    let other = transfer(j);
    if (b.body.z < other.body.z || (b.body.z == other.body.z && j < i)) {
        return without_head(b);
    }
    let volume = b.body.z + other.body.z;
    let f = other.body.z / volume;
    let uv = mix(b.body.xy, other.body.xy, f);
    var vel = mix(b.motion.xy, other.motion.xy, f);
    if (p.atlas.x > 0u) {
        let a = metric(chart(b.body.xy), b.motion.xy);
        let c = metric(chart(other.body.xy), other.motion.xy);
        vel = to_uv(chart(uv), mix(a, c, f));
    }
    b.motion = vec4<f32>(vel, max(b.motion.z, other.motion.z), 0.0);
    b.body = vec4<f32>(uv, volume, footprint(volume, b.body.w));
    if (p.atlas.x > 0u) { b.body.w = radius(volume, p.cap.z); }
    b.history.w += 1.0 + other.history.w;
    return b;
}

@compute @workgroup_size(128)
fn settle(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.counts.x) { return; }
    var b = coalesce(i);
    if (b.body.z == 0.0) { b.body.w = 0.0; }
    // Only the head crossing the finite boundary drains; its clipped wet
    // track survives, just like the two independent tracks after a merge.
    if (any(b.body.xy < vec2<f32>(0.0)) || any(b.body.xy > p.extent.xy)) {
        b = without_head(b);
    }
    beads[i] = b;
    // No consumer of the broad phase remains. WebGPU zero-initializes
    // heads on the first frame; this clears them for every subsequent one.
    for (var j = i; j < p.bins.y; j += p.counts.x) {
        atomicStore(&heads[j], 0u);
    }
}
