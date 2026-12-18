
// Appended to surface_drops.wgsl. Interleaved (clear, wet) vertices, then
// (u, v, volume_mm3, radius_m) sites. Only advance/impacts share writers;
// nonnegative IEEE floats have the same ordering as their unsigned bits.
@group(0) @binding(7) var<storage, read_write> weather_state: array<atomic<u32>>;

fn weather_load(i: u32) -> f32 {
    return bitcast<f32>(atomicLoad(&weather_state[i]));
}

fn weather_bits(value: f32) -> u32 {
    // Negative zero would win an unsigned atomicMax against every coverage.
    let v = clamp(value, 0.0, 1.0);
    return select(0u, bitcast<u32>(v), v > 0.0);
}

// The signed stroke is at most pi. Intersecting two oriented half-planes
// avoids an atan2 seam, even for a clockwise stroke across the -U axis.
fn weather_ray(angle: f32) -> vec2<f32> {
    return vec2<f32>(cos(angle), sin(angle));
}

fn weather_forward(ray: vec2<f32>) -> vec2<f32> {
    return sign(p.arc.y - p.arc.x) * vec2<f32>(-ray.y, ray.x);
}

fn weather_wipe(uv: vec2<f32>, pitch: vec2<f32>) -> f32 {
    let q = uv - p.blade.xy;
    let rho = length(q);
    let n0 = weather_forward(weather_ray(p.arc.x));
    let n1 = weather_forward(weather_ray(p.arc.y));
    // Feather outward by a projected half texel. Even a slow subpixel
    // stroke eventually fully clears every vertex the blade crosses.
    let radial = q / max(rho, 1e-10);
    let rim = min(rho - p.blade.z, p.blade.w - rho);
    let dr = rim / max(1e-10, dot(abs(radial), pitch));
    let da = dot(q, n0) / max(1e-10, dot(abs(n0), pitch));
    let db = -dot(q, n1) / max(1e-10, dot(abs(n1), pitch));
    // For a very short stroke the feathered half-planes also overlap on
    // the opposite side of the pivot. Restrict them to the forward half.
    let mid = weather_ray(0.5 * (p.arc.x + p.arc.y));
    let side = dot(q, mid) / max(1e-10, dot(abs(mid), pitch));
    return smoothstep(-0.5, 0.0, min(min(dr, side), min(da, db)));
}

@compute @workgroup_size(128)
fn heal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.atlas.x * p.atlas.y) { return; }
    let deficit = weather_load(2u * i);
    let film = weather_load(2u * i + 1u);
    if (p.arc.z == 0.0 && deficit == 0.0 && film == 0.0) { return; }
    let pitch = p.extent.xy / vec2<f32>(p.atlas.xy - vec2<u32>(1u));
    let uv = vec2<f32>(f32(i % p.atlas.x), f32(i / p.atlas.x)) * pitch;
    // Clear is the deficit from local thermal equilibrium. The host supplies
    // exp(-dt/tau) separately for each field; never diffuse across writers.
    var clear = deficit * p.climate.z;
    var dry = p.climate.w;
    if (film > 0.0 && dry > 0.0 && dry < 1.0 && any(p.air.xyz != vec3<f32>(0.0))) {
        // The upwind edge dries faster, monotonically down to the still-air
        // rate at the lee edge. Normal flow alone has no preferred direction.
        let basis = chart(uv);
        let flow = vec2<f32>(dot(p.air.xyz, basis.u), dot(p.air.xyz, basis.v));
        let dir = to_uv(basis, flow) / p.extent.xy;
        let span = max(1e-10, abs(dir.x) + abs(dir.y));
        let upwind = clamp(0.5 - dot(dir, uv / p.extent.xy - vec2<f32>(0.5)) / span, 0.0, 1.0);
        dry = min(dry, pow(dry, 1.0 + upwind * min(1.0, 0.1 * length(flow))));
    }
    var wet = film * dry;
    if (p.arc.z > 0.0) {
        let wipe = weather_wipe(uv, pitch);
        clear = max(clear, wipe);
        // A thin optical film survives the squeegee and dries independently.
        wet = mix(wet, 0.035, wipe);
    }
    atomicStore(&weather_state[2u * i], weather_bits(clear));
    atomicStore(&weather_state[2u * i + 1u], weather_bits(wet));
}

// Sweep a linearly changing disk in the orthonormal tangent frame. Scan
// along the longer atlas axis, visiting a narrow band rather than the entire
// diagonal bounding box. The inverse Jacobian includes chart shear.
fn weather_capsule(start: vec2<f32>, end: vec2<f32>, basis: Basis, radii: vec2<f32>) {
    let dims = vec2<i32>(p.atlas.xy);
    let pitch = p.extent.xy / vec2<f32>(dims - vec2<i32>(1));
    let origin = start / pitch;
    let step_px = (end - start) / pitch;
    let projection = step_px / max(1e-12, dot(step_px, step_px));
    let flip = abs(step_px.y) > abs(step_px.x);
    let a = select(origin, origin.yx, flip);
    let d = select(step_px, step_px.yx, flip);
    let bounds = select(dims, dims.yx, flip) - vec2<i32>(1);
    // Bound pathological magnification and long jumps. Typical steps get
    // up to 24 texels of radius; a full-pane jump still spans every column.
    let limit = min(24.0, 2048.0 / (48.0 + abs(d.x)));
    let shear = basis.skew / basis.uv_scale.y;
    let scale = vec2<f32>(sqrt(1.0 + shear * shear), 1.0) / (basis.uv_scale * pitch);
    let reach = vec2<f32>(1.0) + min(vec2<f32>(limit), scale * max(radii.x, radii.y));
    let pad = select(reach, reach.yx, flip);
    var slope = 0.0;
    if (abs(d.x) > 1e-8) { slope = d.y / d.x; }
    let band = pad.y + abs(slope) * pad.x;
    let first = max(0, i32(ceil(min(a.x, a.x + d.x) - pad.x)));
    let last = min(bounds.x, i32(floor(max(a.x, a.x + d.x) + pad.x)));

    let path = metric(basis, end - start);
    let run = length(path);
    let axis = path / max(run, 1e-12);
    let dr = radii.y - radii.x;
    // Minimize distance minus radius, not distance to the centreline.
    // When one end disk encloses the other the sweep is just that disk.
    let nested = run <= abs(dr);
    let shift = dr * inverseSqrt(max(1e-24, run * run - dr * dr));
    for (var x = first; x <= last; x++) {
        let centre = a.y + slope * (f32(x) - a.x);
        let lo = max(0, i32(ceil(centre - band)));
        let hi = min(bounds.y, i32(floor(centre + band)));
        for (var y = lo; y <= hi; y++) {
            let ij = select(vec2<i32>(x, y), vec2<i32>(y, x), flip);
            let px = vec2<f32>(ij) - origin;
            let m = metric(basis, px * pitch);
            let along_m = dot(m, axis);
            let across_m = abs(m.x * axis.y - m.y * axis.x);
            var t = select(0.0, 1.0, dr >= 0.0);
            if (!nested) {
                t = clamp((along_m + shift * across_m) / max(run, 1e-12), 0.0, 1.0);
            }
            let dist = length(m - t * path);
            let pixels = length(px - t * step_px);
            let aa = max(1e-12, dist / max(pixels, 1e-12));
            let edge = (dist - mix(radii.x, radii.y, t)) / aa;
            // Cap around the screen-space segment, not just the larger
            // disk, so a magnified or strongly skewed sweep stays connected.
            let nearest = clamp(dot(px, projection), 0.0, 1.0);
            let bound = length(px - nearest * step_px) - limit;
            let clear = 1.0 - smoothstep(-0.5, 1.0, max(edge, bound));
            if (clear > 0.0) {
                let word = 2u * (u32(ij.y) * p.atlas.x + u32(ij.x));
                // Less film at the receding end, full coverage under the head.
                let wet = clear * mix(0.35, 1.0, t);
                atomicMax(&weather_state[word], weather_bits(clear));
                atomicMax(&weather_state[word + 1u], weather_bits(wet));
            }
        }
    }
}

// Impacts arrive after advance. Stamp once at reception, independently of
// how a contested slot is resolved, so new rain can land in a fresh wake.
fn weather_impact(uv: vec2<f32>, volume_mm3: f32) {
    let pos = clamp(uv, vec2<f32>(0.0), p.extent.xy);
    weather_capsule(pos, pos, chart(pos), vec2<f32>(radius(volume_mm3, p.cap.x)));
}

fn weather_step(src: Bead, b: Bead, basis: Basis) -> Bead {
    let start = clamp(src.body.xy, vec2<f32>(0.0), p.extent.xy);
    let end = clamp(b.body.xy, vec2<f32>(0.0), p.extent.xy);
    if (p.arc.z > 0.0) {
        let ray = weather_ray(p.arc.y);
        let forward = weather_forward(ray);
        let q0 = start - p.blade.xy;
        let q1 = end - p.blade.xy;
        let before = dot(q0, weather_forward(weather_ray(p.arc.x)));
        let after = dot(q1, forward);
        let rho = length(q1);
        let speed_scale = max(1e-10, length(metric(basis, forward)));
        let lip = min(0.1 * rho, 0.5 * b.body.w / speed_scale);
        // Test relative motion against the blade, not the whole stroke
        // since time zero. Reject the backward extension of a short sweep.
        let mid = weather_ray(0.5 * (p.arc.x + p.arc.y));
        let eps = 1e-6 * max(0.001, rho);
        if (before >= -eps && after <= lip + eps && max(dot(q0, mid), dot(q1, mid)) >= -eps
                && rho >= p.blade.z && rho <= p.blade.w) {
            // Roll the connected filament into its own head. Carrying an
            // anchored tail would draw a chord and shed into the wiped wake.
            var ridge = b;
            let volume = src.body.z + src.trail.z;
            let r = footprint(volume, b.body.w);
            let arm = sqrt(max(0.0, rho * rho - lip * lip));
            let uv = clamp(p.blade.xy + arm * ray + lip * forward, vec2<f32>(0.0), p.extent.xy);
            let target_basis = chart(uv);
            let gain = max(1e-10, length(metric(target_basis, forward)));
            let rate = min(0.55 / gain, 0.25 * rho * abs(p.arc.y - p.arc.x) / max(p.forcing.x, 1e-8));
            ridge.body = vec4<f32>(uv, volume, r);
            ridge.motion = vec4<f32>(rate * forward, 1.0, b.motion.w);
            ridge.trail = vec4<f32>(0.0);
            ridge.history = vec4<f32>(0.0, 0.0, 0.0, b.history.w);
            // heal already swept the annular sector. Stamp the ridge,
            // never the straight chord across the arc.
            weather_capsule(uv, uv, target_basis, vec2<f32>(r));
            return ridge;
        }
    }
    if (any(start != end)) {
        weather_capsule(start, end, basis, vec2<f32>(0.58 * src.body.w, b.body.w));
    }
    return b;
}

fn weather_clear_at(q: vec2<f32>) -> f32 {
    let xy = q * vec2<f32>(p.atlas.xy - vec2<u32>(1u));
    let cell = min(vec2<u32>(xy), p.atlas.xy - vec2<u32>(2u));
    let f = xy - vec2<f32>(cell);
    let a = 2u * (cell.y * p.atlas.x + cell.x);
    let c = a + 2u * p.atlas.x;
    let lower = mix(weather_load(a), weather_load(a + 2u), f.x);
    let upper = mix(weather_load(c), weather_load(c + 2u), f.x);
    return clamp(mix(lower, upper, f.y), 0.0, 1.0);
}

// Equal-area jittered cells, including the short rows for non-square counts.
// Site identity and nucleation threshold never change with frame order.
fn weather_site(i: u32, key: u32) -> vec2<f32> {
    let n = p.atlas.z;
    let rows = u32(clamp(round(sqrt(f32(n) * p.extent.y / p.extent.x)), 1.0, f32(n)));
    let cols = n / rows;
    let split = (n % rows) * (cols + 1u);
    let width = select(cols, cols + 1u, i < split);
    let index = (i - select(split, 0u, i < split)) % width;
    let x = (f32(index) + unit(key)) / f32(width);
    let y = (f32(i - index) + f32(width) * unit(key + 1u)) / f32(n);
    return clamp(vec2<f32>(x, y), vec2<f32>(0.0), vec2<f32>(1.0));
}

@compute @workgroup_size(128)
fn nucleate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.atlas.z) { return; }
    let word = 2u * p.atlas.x * p.atlas.y + 4u * i;
    let key = scramble(i ^ p.counts.z ^ 0xade1b927u);
    let q = weather_site(i, key);
    let uv = q * p.extent.xy;
    let edge = min(min(q.x, q.y), min(1.0 - q.x, 1.0 - q.y));
    let fog = clamp((p.climate.x + p.climate.y * exp(-8.0 * edge)) / 4.0, 0.0, 1.0);
    var available = fog * (1.0 - weather_clear_at(q));
    if (p.arc.z > 0.0) {
        // Even a sub-texel blade crossing removes the site itself.
        let pitch = p.extent.xy / vec2<f32>(p.atlas.xy - vec2<u32>(1u));
        available *= 1.0 - weather_wipe(uv, pitch);
    }
    var volume = 0.0;
    var r = 0.0;
    if (unit(key + 2u) < available) {
        // Grow V = C*r_mm^3 at a site-specific flux. A cleared site loses
        // its age, so it restarts small even long after the simulation began.
        let u = unit(key + 3u);
        let mm = mix(0.05, 0.8, u * u * u);
        let seed_volume = p.cap.x * 0.000125;
        let capacity = p.cap.x * mm * mm * mm;
        let flux = (capacity - seed_volume) * (0.1 + 0.3 * unit(key + 4u));
        let old = max(seed_volume, weather_load(word + 2u));
        volume = min(capacity, old + p.forcing.x * available * flux);
        r = clamp(radius(volume, p.cap.x), 0.00005, 0.0008);
    }
    atomicStore(&weather_state[word], bitcast<u32>(uv.x));
    atomicStore(&weather_state[word + 1u], bitcast<u32>(uv.y));
    atomicStore(&weather_state[word + 2u], bitcast<u32>(volume));
    atomicStore(&weather_state[word + 3u], bitcast<u32>(r));
}
