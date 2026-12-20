// Indexed lenses, wet ribbons and the optional condensation layer. Appended to
// surface_chart.wgsl. One group owns one regular slot or active micro-lens.
struct MeshParams {
    slots: u32,
    pane_offset: u32,
    dims: vec2<u32>,
    regular: u32,
    weather: u32,
    climate: vec2<f32>, // dew point minus glass temperature, edge cooling
    micro_count: u32,
    unresolved_radius: f32,
    padding: vec2<u32>,
}
@group(0) @binding(2) var<uniform> mesh_info: MeshParams;
@group(0) @binding(3) var<storage, read> mesh_records: array<vec4<f32>>; // Beads then site bodies
@group(0) @binding(4) var<storage, read> mesh_jobs: array<vec4<u32>>; // first, sides, spans, cols/site
@group(0) @binding(5) var<storage, read_write> mesh_positions: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> mesh_normals: array<vec4<f32>>;
// Legacy Q16 sweep target, or the immutable interleaved clear/wet atlas.
@group(0) @binding(7) var<storage, read_write> mesh_mask: array<atomic<u32>>;

// Micron separation from the glass, and between the three optical layers.
const MIST_BASE: f32 = 0.000002;
const TRACK_BASE: f32 = 0.000004;
const CAP_BASE: f32 = 0.000006;

fn mesh_vertex(i: u32, pos: vec3<f32>, n: vec3<f32>, coverage: f32) {
    mesh_positions[i] = vec4<f32>(pos, coverage);
    mesh_normals[i] = vec4<f32>(normalize(n), 0.0);
}

// Invert the local triangular Jacobian, including shear. A circle in the
// orthonormal tangent frame generally isn't circular in chart coordinates.
fn mesh_uv(b: Basis, d: vec2<f32>) -> vec2<f32> {
    let dv = d.y / b.uv_scale.y;
    return vec2<f32>((d.x - dv * b.skew) / b.uv_scale.x, dv);
}

fn mesh_metric(b: Basis, d: vec2<f32>) -> vec2<f32> {
    return b.uv_scale * d + vec2<f32>(d.y * b.skew, 0.0);
}

// In millimetres solve h^3 + 3 a^2 h = 6 V / pi. Both individual terms
// give upper bounds. Newton from the tighter one descends monotonically on
// the positive (convex) branch, including when the footprint is pinned.
fn cap_height(volume: f32, radius: f32) -> f32 {
    let rhs = volume * 1.9098593171;
    let a = radius * 1000.0;
    let q = 3.0 * a * a;
    var h = min(rhs / q, pow(rhs, 1.0 / 3.0));
    for (var i = 0u; i < 5u; i++) {
        h = (2.0 * h * h * h + rhs) / (3.0 * h * h + q);
    }
    return h * 0.001;
}

fn mesh_cap(body: vec4<f32>, velocity:vec2<f32>, first: u32, sides: u32, rings: u32, lane: u32) {
    let base = chart(body.xy);
    let h = cap_height(body.z, body.w);
    let gravity = -vec2<f32>(base.u.z,base.v.z);
    let flow = mesh_metric(base,velocity);
    let mobile = smoothstep(0.0,0.25,length(flow));
    // Bond-scale sag vanishes on a horizontal panel. Three shears and
    // reciprocal scales have unit Jacobian, preserving the lens volume.
    let aim = gravity + 5.0*flow;
    let force = length(aim);
    let forward = select(vec2<f32>(0.0,1.0),aim/max(1e-8,force),force>1e-8);
    let across = vec2<f32>(forward.y,-forward.x);
    let bond = min(1.0,body.w*body.w*136250.0) * min(1.0,force);
    let tilt = smoothstep(0.5,1.0,force);
    let elongation = 1.0 + 0.11*mobile + 0.028*bond*tilt;
    let asymmetry = 0.13*bond*tilt+0.18*mobile;
    let sag = min(0.4*max(0.0,(body.w*body.w-h*h)/(2.0*h*body.w)),0.24*bond+0.16*mobile);
    // Surface tension dominates micro-beads. A full-size lateral shear on
    // a sub-mm contact disk makes the silhouette swim between exposures.
    let bias = 0.055*sin(dot(body.xy,vec2<f32>(1721.0,1147.0)))*tilt*max(bond,mobile);
    let shift = sag*h-0.5*asymmetry*body.w;
    let apex = shift*forward + (bias*shift*shift/body.w)*across;
    let twice_r = (body.w * body.w + h * h) / h;
    let max_half_angle = atan2(h, body.w);
    if (lane == 0u) {
        let pole = chart(body.xy + mesh_uv(base, apex));
        mesh_vertex(first, pole.origin + (CAP_BASE + h) * pole.normal, pole.normal, 0.0);
        mesh_normals[first].w = h;
        mesh_vertex(first + 1u + (rings + 1u) * sides, base.origin + CAP_BASE * base.normal, -base.normal, 0.0);
    }
    for (var k = lane; k < sides * rings; k += 64u) {
        let j = k % sides;
        let ring = k / sides + 1u;
        let phi = f32(j) * (6.28318530718 / f32(sides));
        let radial = vec2<f32>(cos(phi), sin(phi));
        // Equal angular steps avoid a coarse last band at high contact angles.
        let half_theta = max_half_angle * (f32(ring) / f32(rings));
        let s = sin(half_theta);
        let c = cos(half_theta);
        let rho = select(twice_r * s * c, body.w, ring == rings);
        let z = CAP_BASE + select(h - twice_r * s * s, 0.0, ring == rings);
        // A broad leading shoulder and a receding tail, with a small
        // lateral deflection at irregular contact sites. Differentiate the
        // same transform for the inverse-transpose normal below.
        let x = dot(radial,across)*rho/elongation;
        let y = dot(radial,forward)*rho*elongation;
        let longitudinal = y + asymmetry*(x*x/body.w-0.5*body.w) + sag*(z-CAP_BASE);
        let lateral = x + bias*(longitudinal*longitudinal/body.w);
        let b = chart(body.xy + mesh_uv(base, across*lateral+forward*longitudinal));
        let pos = b.origin + z * b.normal;
        // A normal lift changes the circumferential metric on a cylinder.
        let stretch = max(1.0 - chart_params.origin.w * z, 0.001);
        let slope_x = 2.0*asymmetry*x/body.w;
        let slope_y = 2.0*bias*longitudinal/body.w;
        let nx = dot(radial,across)*elongation;
        let ny = dot(radial,forward)/elongation;
        let gx = nx-slope_x*ny;
        let gy = ny-slope_y*gx;
        let gradient = across*gx + forward*gy;
        let tangent = b.u * (gradient.x / stretch) + b.v * gradient.y;
        let n = b.normal * (1.0 - 2.0 * s * s - sag*ny*(2.0*s*c)) + tangent * (2.0 * s * c);
        let i = first + 1u + k;
        mesh_vertex(i, pos, n, 0.0);
        mesh_normals[i].w = max(0.0,z-CAP_BASE);
        if (ring == rings) {
            // Share the exact position but never smooth the optical interface
            // into the front. The reverse fan closes this coincident rim.
            mesh_vertex(i + sides, pos, -b.normal, 0.0);
        }
    }
}

// Bound the bend around the chord midpoint. In particular an old control
// point left by a merger must not curl the strip back through itself.
fn track_bend(bead: Bead) -> vec2<f32> {
    let mid = 0.5 * (bead.trail.xy + bead.body.xy);
    if (all(bead.history.xy == vec2<f32>(0.0))) {
        return mid;
    }
    let d = bead.history.xy - mid;
    let limit = 0.4 * distance(bead.trail.xy, bead.body.xy);
    return mid + d * min(1.0, limit / max(1e-12, length(d)));
}

fn track_uv(bead: Bead, bend: vec2<f32>, t: f32) -> vec2<f32> {
    return mix(mix(bead.trail.xy, bend, t), mix(bend, bead.body.xy, t), t);
}

fn wet_sample(at: vec2<i32>) -> f32 {
    let dims = mesh_info.dims;
    let xy = clamp(at, vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
    let i = u32(xy.y) * dims.x + u32(xy.x);
    return bitcast<f32>(atomicLoad(&mesh_mask[2u * i + 1u]));
}

// Nonnegative cubic B-spline reconstruction in atlas sample coordinates.
// It has continuous first and second derivatives as a moving ribbon crosses
// a texel, and never rings on the sharp boundary of a wiper stroke.
fn trace_weights(t: f32) -> vec4<f32> {
    let u = 1.0 - t;
    return vec4<f32>(u*u*u, 4.0 - 6.0*t*t + 3.0*t*t*t,
                     4.0 - 6.0*u*u + 3.0*u*u*u, t*t*t);
}

fn ribbon_wet(pixel: vec2<f32>) -> f32 {
    let last = vec2<i32>(mesh_info.dims) - vec2<i32>(1);
    let p = clamp(pixel, vec2<f32>(0.0), vec2<f32>(last));
    let start = vec2<i32>(floor(p)) - vec2<i32>(1);
    let t = fract(p);
    let wx = trace_weights(t.x);
    let wy = trace_weights(t.y);
    var sum = 0.0;
    for (var y = 0u; y < 4u; y++) {
        for (var x = 0u; x < 4u; x++) {
            sum += wx[x] * wy[y] * wet_sample(start + vec2<i32>(i32(x), i32(y)));
        }
    }
    return clamp(sum / 36.0, 0.0, 1.0);
}

// Differentiate that same spline at a pane vertex: [-1 0 1]/2 along
// the derivative axis, [1 4 1]/6 across it. Shade a micron of residual
// film without blurring the actual clear/wet point attributes. Convert
// sample slopes to the orthonormal frame, including sampled-chart shear.
fn film_normal(b: Basis, xy: vec2<i32>) -> vec3<f32> {
    let dx = vec2<i32>(1, 0);
    let dy = vec2<i32>(0, 1);
    let a = wet_sample(xy - dx - dy);
    let c = wet_sample(xy + dx - dy);
    let d = wet_sample(xy - dx + dy);
    let e = wet_sample(xy + dx + dy);
    let du = (c - a) + 4.0 * (wet_sample(xy + dx) - wet_sample(xy - dx)) + (e - d);
    let dv = (d - a) + 4.0 * (wet_sample(xy + dy) - wet_sample(xy - dy)) + (e - c);
    let density = vec2<f32>(mesh_info.dims - vec2<u32>(1u)) / vec2<f32>(chart_params.u.w, chart_params.v.w);
    let slope = (1e-6 / 12.0) * vec2<f32>(du, dv) * density;
    let x = slope.x / b.uv_scale.x;
    let y = (slope.y - b.skew * x) / b.uv_scale.y;
    // Limit relief on highly compressed UV triangles.
    let scale = min(1.0, 0.1 / max(1e-8, length(vec2<f32>(x, y))));
    return b.normal - (b.u * x + b.v * y) * scale;
}

fn mesh_track(bead: Bead, bend: vec2<f32>, first: u32, spans: u32, cols: u32, lane: u32) {
    let last = (spans - 1u) * cols + 1u;
    if (lane > last) { return; }
    if (lane == 0u || lane == last) {
        let tip = chart(select(bead.trail.xy, bead.body.xy, lane == last));
        mesh_vertex(first + lane, tip.origin + TRACK_BASE * tip.normal, tip.normal, 0.0);
        return;
    }
    let t = f32(1u + (lane - 1u) / cols) / f32(spans);
    let x = 2.0 * f32((lane - 1u) % cols) / f32(cols - 1u) - 1.0;
    let uv = track_uv(bead, bend, t);
    let base = chart(uv);
    let d = mesh_metric(base, mix(bend - bead.trail.xy, bead.body.xy - bend, t));
    let side = vec2<f32>(-d.y, d.x) / max(1e-12, length(d));
    let span_m = max(1e-9, length(mesh_metric(base, bead.body.xy - bead.trail.xy)));
    let grain = 0.78+0.16*sin(947.0*uv.y+57.0*uv.x)+0.06*sin(1183.0*uv.x);
    let width = grain*min(bead.trail.w * 0.38, 0.15 * span_m);
    let taper = sqrt(smoothstep(0.0, 0.25, t) * smoothstep(0.0, 0.18, 1.0 - t));
    let point = uv + mesh_uv(base, side * (x * width * taper));
    let b = chart(point);
    // Parabolic wet cross section: area = 4/3 * half_width * peak.
    // Settle its crown under the head before entering the contact disk.
    let peak = min(0.09 * width, 0.75e-9 * bead.trail.z / max(1e-16, width * span_m));
    let a = max(bead.body.w, 1e-9);
    let to_head = length(mesh_metric(base, bead.body.xy - uv));
    let relief = peak * smoothstep(a, 1.5 * a, to_head);
    let height = TRACK_BASE + relief * taper * (1.0 - x * x);
    let slope = 2.0 * x * relief / max(1e-12, width);
    let n = b.normal + (b.u * side.x + b.v * side.y) * slope;
    let optical_depth = min(0.13,0.018+0.12*(relief/(relief+0.000025)));
    var coverage = optical_depth * taper * (1.0-x*x);
    if (mesh_info.weather != 0u && coverage > 0.0) {
        // The tail predates the head. Even a still-massive detached strip
        // becomes transparent as its local residual film evaporates.
        let st = point / vec2<f32>(chart_params.u.w, chart_params.v.w);
        let wet = ribbon_wet(st * vec2<f32>(mesh_info.dims - vec2<u32>(1u)));
        coverage *= wet * smoothstep(0.0, 0.75, t);
    }
    mesh_vertex(first + lane, b.origin + b.normal * height, n, coverage);
}

// Sample the same quadratic as the wet strip. Feather sub-texel sweeps, and
// combine coverage by max rather than accumulating haze removal at crossings.
// The bounded footprint keeps work local even on very small macro charts.
fn mesh_sweep(bead: Bead, bend: vec2<f32>, lane: u32) {
    let dims = mesh_info.dims;
    let density = vec2<f32>(dims - vec2<u32>(1u)) / vec2<f32>(chart_params.u.w, chart_params.v.w);
    let path = length((bend - bead.trail.xy) * density) + length((bead.body.xy - bend) * density);
    let steps = u32(clamp(ceil(1.6 * path), 1.0, 1536.0));
    let radius = max(0.5 * bead.history.z, bead.trail.w);
    for (var k = lane; k <= steps; k += 64u) {
        let uv = track_uv(bead, bend, f32(k) / f32(steps));
        let b = chart(uv);
        let center = uv * density;
        let shear = b.skew / b.uv_scale.y;
        let extent = vec2<f32>(sqrt(1.0 + shear * shear), 1.0) * radius * density / b.uv_scale;
        let r = clamp(extent, vec2<f32>(0.35), vec2<f32>(5.0));
        let reach = r + vec2<f32>(1.35);
        let lo = max(vec2<i32>(ceil(center - reach)), vec2<i32>(0));
        let hi = min(vec2<i32>(floor(center + reach)), vec2<i32>(dims) - vec2<i32>(1));
        for (var y = lo.y; y <= hi.y; y++) {
            for (var x = lo.x; x <= hi.x; x++) {
                let delta = vec2<f32>(f32(x), f32(y)) - center;
                let d = length(delta / reach);
                let core = min(r.x, r.y);
                let coverage = 1.0 - smoothstep(core / (core + 1.35), 1.0, d);
                if (coverage > 0.0) {
                    atomicMax(&mesh_mask[u32(y) * dims.x + u32(x)], u32(coverage * 65535.0 + 0.5));
                }
            }
        }
    }
}

// Area-filter lenses smaller than a pixel into the substrate instead of sending
// closed subpixel shells through Cycles. A bilinear footprint contributes
// at most 32767 to any vertex: even 100k coincident sites cannot wrap u32.
fn micro_area(site: u32) {
    if (site >= mesh_info.micro_count) { return; }
    let cap = mesh_records[4u * mesh_info.regular + site];
    if (cap.w <= 0.0 || cap.w >= mesh_info.unresolved_radius) { return; }
    let dims = mesh_info.dims;
    let scale = vec2<f32>(dims - vec2<u32>(1u)) / vec2<f32>(chart_params.u.w, chart_params.v.w);
    let pos = cap.xy * scale;
    let ij = min(vec2<u32>(pos), dims - vec2<u32>(2u));
    let f = clamp(pos - vec2<f32>(ij), vec2<f32>(0.0), vec2<f32>(1.0));
    let jac = chart(cap.xy).uv_scale;
    let ratio = 3.14159265 * cap.w * cap.w * scale.x * scale.y / (jac.x * jac.y);
    let start = 2u * dims.x * dims.y + ij.y * dims.x + ij.x;
    for (var k = 0u; k < 4u; k++) {
        let corner = vec2<u32>(k & 1u, k >> 1u);
        let w = select(vec2<f32>(1.0) - f, f, corner != vec2<u32>(0u));
        let amount = min(1.0, w.x * w.y * ratio);
        atomicAdd(&mesh_mask[start + corner.x + dims.x * corner.y], u32(round(32767.0 * amount)));
    }
}

@compute @workgroup_size(64)
fn mesh_drops(@builtin(workgroup_id) group_id: vec3<u32>,
              @builtin(num_workgroups) groups: vec3<u32>,
              @builtin(local_invocation_index) lane: u32) {
    let slot = group_id.y * groups.x + group_id.x;
    if (slot >= mesh_info.slots) {
        micro_area((slot - mesh_info.slots) * 64u + lane);
        return;
    }
    let job = mesh_jobs[slot];
    let rings = (job.y + 3u) / 4u;
    if (slot >= mesh_info.regular) {
        if (lane < rings * job.y) {
            let body = mesh_records[4u * mesh_info.regular + job.w];
            mesh_cap(body, vec2<f32>(0.0), job.x, job.y, rings, lane);
        }
        return;
    }
    let i = 4u * slot;
    let bead = Bead(mesh_records[i], mesh_records[i + 1u], mesh_records[i + 2u], mesh_records[i + 3u]);
    var first = job.x;
    if (job.y > 0u) {
        mesh_cap(bead.body, bead.motion.xy, first, job.y, rings, lane);
        first += 2u + (rings + 1u) * job.y;
    }
    let wipe = mesh_info.weather == 0u && mesh_info.dims.x > 0u && (job.z > 0u || bead.history.z > 0.0)
        && any(bead.trail.xy != bead.body.xy);
    if (job.z > 0u || wipe) {
        let bend = track_bend(bead);
        if (job.z > 0u) { mesh_track(bead, bend, first, job.z, job.w, lane); }
        if (wipe) { mesh_sweep(bead, bend, lane); }
    }
}

@compute @workgroup_size(64)
fn mesh_mist(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = mesh_info.dims;
    if (id.x >= dims.x * dims.y) { return; }
    let xy = vec2<u32>(id.x % dims.x, id.x / dims.x);
    let st = vec2<f32>(xy) / vec2<f32>(dims - vec2<u32>(1u));
    let b = chart(st * vec2<f32>(chart_params.u.w, chart_params.v.w));
    let i = mesh_info.pane_offset + id.x;
    if (mesh_info.weather != 0u) {
        let swept = bitcast<f32>(atomicLoad(&mesh_mask[2u * id.x]));
        let edge = min(st, vec2<f32>(1.0) - st);
        let cooling = mesh_info.climate.y * exp(-8.0 * min(edge.x, edge.y));
        let fog = clamp((mesh_info.climate.x + cooling) / 4.0, 0.0, 1.0);
        let clear = 1.0 - fog * (1.0 - swept);
        mesh_vertex(i, b.origin + b.normal * MIST_BASE, film_normal(b, vec2<i32>(xy)), clear);
        var wet = wet_sample(vec2<i32>(xy));
        if (mesh_info.micro_count != 0u) {
            let area = f32(atomicLoad(&mesh_mask[2u * dims.x * dims.y + id.x])) / 32767.0;
            wet = 1.0 - (1.0 - wet) * exp(-area);
        }
        mesh_normals[i].w = wet;
        return;
    }
    let coverage = f32(atomicLoad(&mesh_mask[id.x])) / 65535.0;
    mesh_vertex(i, b.origin + b.normal * MIST_BASE, b.normal, coverage);
}
