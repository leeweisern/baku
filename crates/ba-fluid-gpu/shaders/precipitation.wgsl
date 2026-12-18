// Baku precipitation, SI world Z up. No frame history or float atomics.
// The two receiver buffers are the existing capillary Sheet.force arrays.
struct Params {
    counts: vec4<u32>, // streams, seed, frame, roofs
    dims: vec4<u32>, // water XY, film UV
    low: vec4<f32>, // domain low, frame dt
    span: vec4<f32>, // domain extent, shutter duration
    spectrum: vec4<f32>, // min mm, exponential tail, inverse slope, speed scale
    wind: vec4<f32>, // base xy, curl strength, vertical shear
    look: vec4<f32>, // diameter scale, sleet fraction, splash fraction, volume per quantized unit
    eye: vec4<f32>, // location, near
    front: vec4<f32>, // normalized, far (zero disables camera)
    right: vec4<f32>, // normalized, tan half FOV x
    up: vec4<f32>, // normalized, tan half FOV y
    water: vec4<f32>, // XY origin, extent
    plane: vec4<f32>, // origin, z of shallow surface
    u: vec4<f32>, // unit tangent + film width
    v: vec4<f32>, // unit tangent + film height
    normal: vec4<f32>, // film normal, near fade
    modes: vec4<u32>, // stable basin, beads (2 = weather), expose, surface vz bits
}
struct Roof { rect: vec4<f32>, z: vec4<f32> }
struct Streak { head: vec4<f32>, tail: vec4<f32>, motion: vec4<f32> }
struct Cell { volume: atomic<u32>, kick: atomic<u32> }
struct Flight {
    origin: vec3<f32>,
    velocity: vec3<f32>,
    params: vec4<f32>, // diameter mm, phase, ice, glint
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> roofs: array<Roof>;
@group(0) @binding(2) var<storage,read_write> scratch: array<Streak>;
@group(0) @binding(3) var<storage,read_write> output_rows: array<Streak>;
@group(0) @binding(4) var<storage,read_write> deposits: array<Cell>;
@group(0) @binding(5) var<storage,read_write> puddle: array<vec4<f32>>;
@group(0) @binding(6) var<storage,read_write> wall: array<vec4<f32>>;
@group(0) @binding(7) var<storage,read_write> totals: array<atomic<u32>>;

fn mix_bits(x: u32) -> u32 {
    var h = (x ^ (x >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return h ^ (h >> 16u);
}
fn unit(x: u32) -> f32 { return f32(mix_bits(x) >> 8u) * (1.0 / 16777216.0); }
// Q0.32 phase preserves sub-frame separation even at frame 1,048,574.
// Form the high word using 16-bit limbs; no u64 or float atomics.
fn cycle_number(frame:u32, step:u32, carry:bool) -> u32 {
    let a = frame >> 16u;
    let b = frame & 65535u;
    let c = step >> 16u;
    let d = step & 65535u;
    let t = b*c + ((b*d)>>16u);
    let q = a*d + (t & 65535u);
    return a*c + (t>>16u) + (q>>16u) + u32(carry);
}
fn launch(seed:u32, phase:f32, cycle:u32, d:f32, speed:f32, ice:f32) -> Flight {
    let key = mix_bits(seed + 19u * cycle);
    let uv = vec2<f32>(unit(key),unit(key+1u));
    // Horizontal curl of a z-directed potential. Reduce the time argument
    // in blocks of 256 flights to keep long shots in a small trig range.
    let omega = vec2<f32>(1.73,-1.1)*(p.span.z/speed);
    let turn = vec2<f32>(6.2831853);
    let block = fract(omega*256.0/turn)*f32(cycle>>8u);
    let a = uv*p.span.xy*0.58 + fract(block)*turn + omega*(f32(cycle&255u)-phase);
    let curl = vec2<f32>(sin(a.x)*cos(a.y),-cos(a.x)*sin(a.y));
    let wind = p.wind.xy*(1.0+p.wind.w*(uv.y-0.5)) + curl*p.wind.z;
    let g = unit(key+2u);
    let origin = p.low.xyz + vec3<f32>(uv*p.span.xy,p.span.z);
    return Flight(origin,vec3<f32>(wind,-speed),vec4<f32>(d,unit(key+3u),ice,0.18+1.32*g*g*g));
}
fn wrap_xy(xy:vec2<f32>) -> vec2<f32> {
    return p.low.xy+fract((xy-p.low.xy)/p.span.xy)*p.span.xy;
}
fn inside(x: vec2<f32>, bounds: vec4<f32>) -> bool {
    return all(x>=bounds.xy) && all(x<=bounds.zw);
}
fn film_uv(position: vec3<f32>) -> vec2<f32> {
    let r = position - p.plane.xyz;
    return vec2<f32>(dot(r,p.u.xyz)/p.u.w,dot(r,p.v.xyz)/p.v.w);
}
struct Contact { time:f32, layer:u32, point:vec3<f32>, uv:vec2<f32>, n:vec3<f32> }
fn flat(t:f32,layer:u32,pos:vec3<f32>) -> Contact {
    return Contact(t,layer,pos,vec2<f32>(0.0),vec3<f32>(0.0,0.0,1.0));
}

// Flight XY already follows the vehicle-relative tile. Only the vertical
// terminal speed still needs to be expressed in the frame of the glass.
fn incident(vel:vec3<f32>) -> vec3<f32> {
    return vec3<f32>(vel.xy,vel.z-bitcast<f32>(p.modes.w));
}

// Walk the periodic images crossed by this flight, not just the image
// containing its launch point. Host validation bounds the traversal.
fn intercept_wall(origin:vec3<f32>, vel:vec3<f32>, vn:f32, hit:Contact) -> Contact {
    let dir = sign(vel.xy);
    let size = p.span.xy;
    let step = dir*size;
    let corner = p.low.xy+select(vec2<f32>(0.0),size,dir>vec2<f32>(0.0));
    let speed = max(abs(vel.xy),vec2<f32>(1e-10));
    var edge = abs(corner-origin.xy)/speed;
    edge = select(vec2<f32>(1e12),edge,dir!=vec2<f32>(0.0));
    var start = origin;
    var t0 = 0.0;
    for(var j=0u;j<64u;j++){
        let t1 = min(edge.x,edge.y);
        if(p.modes.y!=0u){
            let part = surface_hit(start+t0*vel,vel,min(t1,hit.time)-t0);
            let t = t0+part.time;
            if(part.time>=0.0 && t<=hit.time &&
               (p.modes.y!=2u || dot(incident(vel),part.normal)<0.0)){
                return Contact(t,4u,start+t*vel,part.uv,part.normal);
            }
        } else {
            let t = dot(p.plane.xyz-start,p.normal.xyz)/vn;
            if (t>=t0-1e-6 && t<=t1+1e-6 && t>=0.0 && t<hit.time) {
                let point = start+t*vel;
                let uv = film_uv(point);
                if (all(uv>=vec2<f32>(0.0)) && all(uv<vec2<f32>(1.0))) {
                    return Contact(t,2u,point,uv,p.normal.xyz);
                }
            }
        }
        if (t1>hit.time){break;}
        let cross_edge = edge<=vec2<f32>(t1);
        start = start-vec3<f32>(select(vec2<f32>(0.0),step,cross_edge),0.0);
        edge += select(vec2<f32>(0.0),size/speed,cross_edge);
        t0 = t1;
    }
    return hit;
}
fn contact(origin:vec3<f32>, vel:vec3<f32>, life:f32) -> Contact {
    var hit = flat(life,0u,vec3<f32>(wrap_xy(origin.xy+vel.xy*life),p.low.z));
    if (p.dims.x>0u) {
        let t = min(life,(p.plane.w-origin.z)/vel.z);
        let point = wrap_xy(origin.xy+t*vel.xy);
        let uv = (point-p.water.xy)/p.water.zw;
        if (t>=0.0 && t<=hit.time && all(uv>=vec2<f32>(0.0)) && all(uv<vec2<f32>(1.0))) {
            hit = flat(t,1u,vec3<f32>(point,p.plane.w));
        }
    }
    for(var i=0u;i<p.counts.w;i++) {
        let roof = roofs[i];
        let t = (roof.z.x-origin.z)/vel.z;
        let point = wrap_xy(origin.xy+t*vel.xy);
        if(t>=0.0 && t<=hit.time && inside(point,roof.rect)){
            hit = flat(t,3u,vec3<f32>(point,roof.z.x));
        }
    }
    let vn = dot(vel,p.normal.xyz);
    if(p.modes.y!=0u || (p.dims.z>0u && vn < -0.00001)) {
        return intercept_wall(origin,vel,vn,hit);
    }
    return hit;
}

// Clip the exposure interval against world-space planes, before projection.
fn clip(interval:vec2<f32>, a:f32, b:f32) -> vec2<f32> {
    if(a < 0.0 && b < 0.0){return vec2<f32>(1.0,0.0);}
    if(a < 0.0){return vec2<f32>(max(interval.x, a/(a-b)),interval.y);}
    if(b < 0.0){return vec2<f32>(interval.x,min(interval.y, a/(a-b)));}
    return interval;
}
fn project(start:vec3<f32>, end:vec3<f32>, vel:vec3<f32>, width:f32, glint:f32, kind:f32) -> Streak {
    var a = start;
    var b = end;
    var fade = 1.0;
    if (p.front.w>0.0) {
        let x = a-p.eye.xyz;
        let y = b-p.eye.xyz;
        let depth = vec2<f32>(dot(x,p.front.xyz),dot(y,p.front.xyz));
        var seg = clip(vec2<f32>(0.0,1.0),depth.x-p.eye.w,depth.y-p.eye.w);
        seg = clip(seg,p.front.w-depth.x,p.front.w-depth.y);
        let side = vec2<f32>(dot(x,p.right.xyz),dot(y,p.right.xyz));
        let vertical = vec2<f32>(dot(x,p.up.xyz),dot(y,p.up.xyz));
        let h = depth*p.right.w+width;
        let v = depth*p.up.w+width;
        seg = clip(seg,h.x+side.x,h.y+side.y);
        seg = clip(seg,h.x-side.x,h.y-side.y);
        seg = clip(seg,v.x+vertical.x,v.y+vertical.y);
        seg = clip(seg,v.x-vertical.x,v.y-vertical.y);
        if(seg.x>=seg.y){return Streak();}
        a = mix(start,end,seg.x);
        b = mix(start,end,seg.y);
        if(p.normal.w>0.0){
            let clipped = mix(vec2<f32>(depth.x),vec2<f32>(depth.y),seg);
            fade = smoothstep(0.0,p.normal.w,max(clipped.x,clipped.y)-p.eye.w);
        }
    }
    if(fade<=0.0){return Streak();}
    return Streak(vec4<f32>(b,width*fade),vec4<f32>(a,glint),vec4<f32>(vel,kind));
}
fn deposit(uv:vec2<f32>, dims:vec2<u32>, offset:u32, d:f32, speed:f32) {
    let xy = min(vec2<u32>(max(uv,vec2<f32>(0.0))*vec2<f32>(dims)), dims-1u);
    let cell = offset + xy.y*dims.x + xy.x;
    // 2 flights * 250k streams, 5^3 * 64 units per drop: even a single-cell
    // worst case stays below u32::MAX. Integer sums are order independent.
    atomicAdd(&deposits[cell].volume, u32(round(d*d*d*64.0)));
    atomicAdd(&deposits[cell].kick, u32(min(8000.0,round(d*d*speed*40.0))));
}
fn shaded(pos:vec3<f32>) -> bool {
    for(var i=0u;i<p.counts.w;i++){
        let r = roofs[i];
        if(pos.z<r.z.x && inside(pos.xy,r.rect)){return true;}
    }
    return false;
}

// Exclude the whole swept segment from the dry column, including rays
// entering a narrow roof's side and leaving it again within the shutter.
fn sheltered(a:vec3<f32>, b:vec3<f32>) -> bool {
    for(var i=0u;i<p.counts.w;i++){
        let r = roofs[i];
        if(min(a.z,b.z)>=r.z.x){continue;}
        var s = clip(vec2<f32>(0.0,1.0),r.z.x-a.z,r.z.x-b.z);
        s = clip(s,a.x-r.rect.x,b.x-r.rect.x);
        s = clip(s,a.y-r.rect.y,b.y-r.rect.y);
        s = clip(s,r.rect.z-a.x,r.rect.z-b.x);
        s = clip(s,r.rect.w-a.y,r.rect.w-b.y);
        if(s.x<=s.y){return true;}
    }
    return false;
}

fn expose(base:u32, f:Flight, life:f32, age:f32, close:f32, remaining:f32, newborn:bool, lanes:u32) -> u32 {
    let origin = f.origin;
    let vel = f.velocity;
    let hit = contact(origin,vel,life);
    let d = f.params.x;
    let w = d*0.001*p.look.x;
    let ice = f.params.z;
    let duration = max(p.span.w*mix(1.0,0.12,ice),w / -vel.z);
    let begin = max(age,close+remaining-duration);
    let finish = min(close,hit.time);
    var mask = lanes;
    if(p.modes.z!=0u && finish>begin){
        let point = origin+vel*finish;
        let head = select(vec3<f32>(wrap_xy(point.xy),point.z),hit.point,finish==hit.time);
        // Translate the whole exposure together, never connect opposite edges.
        let tail = head-vel*(finish-begin);
        if(!sheltered(head,tail)){
            let streak = project(tail,head,vel,w*(1.0+ice),f.params.w,ice);
            if(streak.head.w>0.0){
                // A second primary can replace the optional mist lane.
                let slot = select(0u,4u,(mask&1u)!=0u);
                scratch[base+slot]=streak;
                mask|=1u<<slot;
            }
        }
    }
    if ((!newborn && hit.time<=age) || hit.time>close) {return mask;}
    let pos = hit.point;
    if (shaded(pos)) {return mask;}
    atomicAdd(&totals[0],1u);
    let n = hit.n;
    var incoming = vel;
    if(hit.layer==1u) {
        deposit((pos.xy-p.water.xy)/p.water.zw,p.dims.xy,0u,d,-vel.z);
    } else if(hit.layer==2u) {
        deposit(hit.uv,p.dims.zw,p.dims.x*p.dims.y,d,-dot(vel,n));
    } else if(hit.layer==4u){
        // A stream can hit once on each side of a lifetime crossing.
        // Thin-film and droplet receivers are exclusive, so use binding 6
        // as a fixed-address stream, with no append order or CPU count.
        let volume = round(d*d*d*64.0)*p.look.w*1e9;
        let slot = 2u*(base/5u)+u32(newborn);
        if(p.modes.y==2u){
            incoming = incident(vel);
            wall[2u*p.counts.x+slot] = vec4<f32>(incoming,d);
        }
        // Front faces use cross(U,V): -X and an uphill -Y,+Z tangent
        // face +Y,+Z, so a +Y vehicle meets the rain from the front.
        wall[slot] = vec4<f32>(hit.uv,volume,-dot(incoming,n));
    }
    if(p.modes.z==0u){return mask;}
    let speed = max(-dot(n,incoming),0.0);
    let weber = d*speed*speed/0.072;
    if (weber<=40.0 || f.params.y>=p.look.z){return mask;}
    let axis = select(vec3<f32>(0.0,1.0,0.0),vec3<f32>(1.0,0.0,0.0),abs(n.y)>0.95);
    let u = normalize(cross(axis,n));
    let v = cross(n,u);
    let age_s = close+remaining-hit.time;
    // Three crown tips plus a faster satellite, integrated over the
    // portion of the shutter for which the secondary exists.
    for(var j=0u;j<4u;j++){
        if ((mask&(2u<<j))!=0u){continue;}
        let angle = 6.2831853*(f.params.y+f32(j)/3.0);
        let dir = u*cos(angle)+v*sin(angle);
        let mist = j==3u;
        let launch_v = (dir*0.18+n*select(0.19,0.35,mist))*speed;
        let t = max(age_s-p.span.w*0.35,0.0);
        let start = pos+launch_v*t+vec3<f32>(0.0,0.0,-4.905*t*t);
        let end = pos+launch_v*age_s+vec3<f32>(0.0,0.0,-4.905*age_s*age_s);
        if (!sheltered(start,end)) {
            let tip=project(start,end,launch_v,w*select(0.68,0.4,mist),
                f.params.w*0.72,select(2.0,3.0,mist));
            if(tip.head.w>0.0){scratch[base+1u+j]=tip;mask|=2u<<j;}
        }
    }
    return mask;
}

fn generate(id:u32) -> u32 {
    let seed = mix_bits(id ^ p.counts.y);
    let d = p.spectrum.x - log(max(1e-6,1.0-p.spectrum.y*unit(seed)))*p.spectrum.z;
    let ice = unit(seed+1u)<p.look.y;
    let speed = (9.65-10.3*exp(-0.6*d))*p.spectrum.w*select(1.0,0.83,ice);
    let life = p.span.z/speed;
    let phase = min((f32(id)+unit(seed+2u))/f32(p.counts.x),0.99999994);
    let frame = p.counts.z-1u;
    let step = u32((p.low.w/life)*4294967296.0);
    let offset = u32(phase*4294967296.0);
    let first = step*frame+offset;
    let last = first+step;
    let cycle = cycle_number(frame,step,first<offset);
    let age = f32(first)*(life/4294967296.0);
    let close = f32(last)*(life/4294967296.0);
    let f = launch(seed,phase,cycle,d,speed,f32(ice));
    // Even the fastest supported drop takes >1 frame to cross the tile.
    // Split (open,close] at the floor and include t=0 on the successor.
    if(last<first) {
        let mask = expose(5u*id,f,life,age,life,close,false,0u);
        let next = launch(seed,phase,cycle+1u,d,speed,f32(ice));
        return expose(5u*id,next,life,0.0,close,0.0,true,mask);
    }
    return expose(5u*id,f,life,age,close,0.0,frame==0u && first==0u,0u);
}

// Stable compaction. The mask records populated lanes; the upper bits
// are a local exclusive offset. No global atomic append or CPU sort.
var<workgroup> scan: array<u32,128>;
fn inclusive(lane:u32,count:u32) -> u32 {
    scan[lane]=count;
    for(var stride=1u;stride<128u;stride*=2u){
        workgroupBarrier();
        let sum = scan[lane]+select(0u,scan[lane-min(lane,stride)],lane>=stride);
        workgroupBarrier();
        scan[lane]=sum;
    }
    return scan[lane];
}

@compute @workgroup_size(128)
fn emit(@builtin(global_invocation_id) gid:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let id = gid.x;
    var mask = 0u;
    if(id < p.counts.x){mask = generate(id);}
    // A hidden/priming frame still produces all receiver hits but has
    // no camera stream to scan. This branch is uniform within the group.
    if(p.modes.z==0u){return;}
    let count = countOneBits(mask);
    let rank = inclusive(lane,count);
    if(id < p.counts.x){atomicStore(&totals[2u+id],mask|((rank-count)<<5u));}
    if(lane==127u){atomicStore(&totals[2u+p.counts.x+id/128u],rank);}
}

// Scan at most 1954 block totals in one group; each lane owns <=16.
@compute @workgroup_size(128)
fn prefix(@builtin(local_invocation_index) lane:u32){
    let groups = (p.counts.x+127u)/128u;
    let run = (groups+127u)/128u;
    let base = 2u+p.counts.x;
    let begin = base+lane*run;
    let end = min(base+groups,begin+run);
    var count=0u;
    for(var i=begin;i<end;i++){
        count+=atomicLoad(&totals[i]);
    }
    let rank = inclusive(lane,count);
    var offset=rank-count;
    for(var i=begin;i<end;i++){
        let n=atomicLoad(&totals[i]);
        atomicStore(&totals[i],offset);
        offset+=n;
    }
    if(lane==127u){atomicStore(&totals[1],rank);}
}

fn scatter(id:u32){
    let item = atomicLoad(&totals[2u+id]);
    var mask = item&31u;
    var dst = atomicLoad(&totals[2u+p.counts.x+id/128u])+(item>>5u);
    while(mask!=0u){
        let bit = firstTrailingBit(mask);
        output_rows[dst]=scratch[id*5u+bit];
        mask &= mask-1u;
        dst++;
    }
}
@compute @workgroup_size(128)
fn resolve(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = gid.x + gid.y*128u*groups.x;
    if(p.modes.z!=0u && i<p.counts.x){scatter(i);}
    let water_count = p.dims.x*p.dims.y;
    let film = i>=water_count;
    let dims = select(p.dims.xy,p.dims.zw,film);
    let offset = select(0u,water_count,film);
    if(i-offset>=dims.x*dims.y){return;}
    let extent = select(p.water.zw,vec2<f32>(p.u.w,p.v.w),film);
    let cell_area = (extent.x*extent.y)/f32(dims.x*dims.y);
    let depth = f32(atomicLoad(&deposits[i].volume))*p.look.w/cell_area;
    let kick = min(0.24,f32(atomicLoad(&deposits[i].kick))*0.00012);
    // A pinned basin is already full. Overflow leaves at the spillway;
    // keep its impulse, not a growing layer of water outside the rim.
    let dh = select(min(depth,0.002),0.0,!film && p.modes.x!=0u);
    let force = vec4<f32>(dh,-kick,0.0,0.0);
    if(film){wall[i-offset]=force;}else{puddle[i]=force;}
}
