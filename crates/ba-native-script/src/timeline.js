// Timeline, keyframe and pose facade. Included inside the API closure.
const __timeline_edit = () => {
    if (typeof changed === "function") changed();
};

const __timeline_quote = s => '"' + String(s).replace(/\\/g, "\\\\").replace(/"/g, '\\"') + '"';

const __timeline_path = path => {
    const out = [];
    let i = 0;
    const n = path.length;
    while (i < n) {
        if (path[i] === ".") { i++; continue; }
        if (path[i] === "[") {
            i++;
            while (i < n && /\s/.test(path[i])) i++;
            if (path[i] === '"' || path[i] === "'") {
                const q = path[i++];
                let s = "";
                while (i < n && path[i] !== q) {
                    if (path[i] === "\\" && i + 1 < n) {
                        i++;
                        const c = path[i];
                        s += c === "n" ? "\n" : c === "t" ? "\t" : c;
                    } else {
                        s += path[i];
                    }
                    i++;
                }
                if (i < n && path[i] === q) i++;
                while (i < n && /\s/.test(path[i])) i++;
                if (i < n && path[i] === "]") i++;
                out.push(s);
            } else {
                let s = "";
                while (i < n && path[i] !== "]") s += path[i++];
                if (i < n && path[i] === "]") i++;
                s = s.trim();
                if (/^-?\d+$/.test(s)) out.push(Number(s));
                else if ((s[0] === '"' && s[s.length - 1] === '"') ||
                         (s[0] === "'" && s[s.length - 1] === "'"))
                    out.push(s.slice(1, -1));
                else if (s.length) out.push(s);
            }
            continue;
        }
        let s = "";
        while (i < n && path[i] !== "." && path[i] !== "[") s += path[i++];
        if (s.length) out.push(s);
    }
    return out;
};

const __timeline_step = (obj, key) => {
    if (obj === null || obj === undefined) return undefined;
    const v = obj[key];
    if (v !== undefined) return v;
    if (typeof obj.get === "function") {
        const r = obj.get(key);
        if (r !== undefined) return r;
    }
    return undefined;
};

const __timeline_read = (root, tokens) => {
    let cur = root;
    for (const key of tokens) cur = __timeline_step(cur, key);
    return cur;
};

const __timeline_write = (root, tokens, value) => {
    if (!tokens.length) return;
    let cur = root;
    for (let i = 0; i + 1 < tokens.length; i++)
        cur = __timeline_step(cur, tokens[i]);
    if (cur === null || cur === undefined) return;
    cur[tokens[tokens.length - 1]] = value;
};

const __timeline_components = v => {
    if (typeof v === "number") return [v];
    if (typeof v === "boolean") return [Number(v)];
    if (v === null || v === undefined) return [0];
    if (Array.isArray(v) || ArrayBuffer.isView(v)) return Array.from(v, Number);
    if (typeof v === "object") {
        if (typeof v.toArray === "function") return Array.from(v.toArray(), Number);
        if (typeof v.to_tuple === "function") return Array.from(v.to_tuple(), Number);
        if (typeof v.length === "number") {
            const a = [];
            for (let i = 0; i < v.length; i++) a.push(Number(v[i]));
            return a;
        }
        if ("w" in v) return [Number(v.w), Number(v.x || 0), Number(v.y || 0), Number(v.z || 0)];
        if ("x" in v || "y" in v || "z" in v)
            return [Number(v.x || 0), Number(v.y || 0), Number(v.z || 0)];
    }
    return [Number(v)];
};

const __timeline_is_vector = v =>
    v !== null && typeof v === "object" &&
    (Array.isArray(v) || ArrayBuffer.isView(v) || typeof v.length === "number" ||
     typeof v.toArray === "function" || typeof v.to_tuple === "function" ||
     ("x" in v) || ("w" in v));

const __timeline_get_bone = (owner, name) => {
    if (!state.poses[owner]) state.poses[owner] = {bones: {}};
    if (!state.poses[owner].bones) state.poses[owner].bones = {};
    const bones = state.poses[owner].bones;
    if (!bones[name]) {
        bones[name] = {
            location: [0, 0, 0],
            rotation_euler: [0, 0, 0],
            rotation_quaternion: [1, 0, 0, 0],
            rotation_axis_angle: [0, 0, 1, 0],
            scale: [1, 1, 1],
            rotation_mode: "QUATERNION",
        };
    }
    return bones[name];
};

const __timeline_live_vector = (get, set, size) => {
    const v = {
        get length() { return size; },
        toJSON() { return get().slice(); },
        toArray() { return get().slice(); },
        toString() { return get().join(", "); },
        [Symbol.iterator]() { return get()[Symbol.iterator](); },
    };
    const names = ["x", "y", "z", "w"];
    for (let i = 0; i < size; i++) {
        const getter = () => get()[i];
        const setter = x => {
            const a = get().slice();
            a[i] = Number(x);
            set(a);
        };
        Object.defineProperty(v, i, {enumerable: true, configurable: true, get: getter, set: setter});
        if (i < names.length)
            Object.defineProperty(v, names[i], {enumerable: true, configurable: true, get: getter, set: setter});
    }
    return closed("pose.bone", v);
};

const __timeline_pose_cache = Object.create(null);
const __timeline_bone_cache = Object.create(null);

const __timeline_bone = (owner, bone_name) => {
    const ck = owner + "\u0000" + bone_name;
    if (__timeline_bone_cache[ck]) return __timeline_bone_cache[ck];
    const data = __timeline_get_bone(owner, bone_name);
    let bone;
    const prefix = "pose.bones[" + __timeline_quote(bone_name) + "].";
    const numvec = (prop, size) => (v) => {
        const a = __timeline_components(v);
        const out = [];
        for (let i = 0; i < size; i++) out.push(Number(a[i] === undefined ? (prop === "scale" ? (i === 3 ? 1 : 1) : (prop === "rotation_quaternion" && i === 0 ? 1 : 0)) : a[i]));
        data[prop] = out;
        __timeline_edit();
    };
    bone = closed("pose.bones[" + __timeline_quote(bone_name) + "]", {
        get name() { return bone_name; },
        get rotation_mode() { return data.rotation_mode; },
        set rotation_mode(v) { data.rotation_mode = String(v); __timeline_edit(); },
        get location() { return __timeline_live_vector(() => data.location, numvec("location", 3), 3); },
        set location(v) { numvec("location", 3)(v); },
        get rotation_euler() { return __timeline_live_vector(() => data.rotation_euler, numvec("rotation_euler", 3), 3); },
        set rotation_euler(v) { numvec("rotation_euler", 3)(v); },
        get rotation_quaternion() { return __timeline_live_vector(() => data.rotation_quaternion, numvec("rotation_quaternion", 4), 4); },
        set rotation_quaternion(v) { numvec("rotation_quaternion", 4)(v); },
        get rotation_axis_angle() { return __timeline_live_vector(() => data.rotation_axis_angle, numvec("rotation_axis_angle", 4), 4); },
        set rotation_axis_angle(v) { numvec("rotation_axis_angle", 4)(v); },
        get scale() { return __timeline_live_vector(() => data.scale, numvec("scale", 3), 3); },
        set scale(v) { numvec("scale", 3)(v); },
        keyframe_insert(...args) {
            return keyframe("OBJECT", owner, bone, args, prefix);
        },
    });
    __timeline_bone_cache[ck] = bone;
    return bone;
};

function poseFor(name) {
    if (!name) return null;
    const ob = D.objects.get(name);
    if (!ob) return null;
    if (__timeline_pose_cache[name]) return __timeline_pose_cache[name];
    if (!state.poses[name]) state.poses[name] = {bones: {}};
    if (!state.poses[name].bones) state.poses[name].bones = {};
    const bones = closed("bpy.data.objects[" + __timeline_quote(name) + "].pose.bones", {},
        key => __timeline_bone(name, String(key)),
        key => call("unsupported", {path: "pose.bones." + String(key)}));
    const pose = closed("bpy.data.objects[" + __timeline_quote(name) + "].pose", {
        get name() { return name; },
        get bones() { return bones; },
    });
    __timeline_pose_cache[name] = pose;
    return pose;
}

const __timeline_owner = (kind, owner) => {
    if (kind === "SHADER") {
        const m = D.materials.get(owner);
        return m ? m.node_tree : null;
    }
    if (kind === "WORLD") {
        const w = D.worlds.get(owner);
        return w ? w.node_tree : null;
    }
    if (kind === "CAMERA") return D.cameras.get(owner);
    if (kind === "LIGHT") return D.lights.get(owner);
    return D.objects.get(owner);
};

const __timeline_eval = (curve, frame) => {
    const keys = curve.keys;
    if (!keys.length) return 0;
    const n = keys.length;
    if (frame <= keys[0].frame) return keys[0].value;
    if (frame >= keys[n - 1].frame) return keys[n - 1].value;
    let i = 0;
    while (i + 1 < n && keys[i + 1].frame <= frame) i++;
    const a = keys[i];
    if (a.frame === frame) return a.value;
    const b = keys[i + 1];
    if (!b) return a.value;
    const dt = b.frame - a.frame;
    if (dt <= 0) return b.value;
    const t = (frame - a.frame) / dt;
    const interp = String(a.interpolation || "BEZIER").toUpperCase();
    if (interp === "CONSTANT") return a.value;
    if (interp === "LINEAR") return a.value + (b.value - a.value) * t;
    const slope = j => {
        if (j <= 0 || j >= n - 1) return 0;
        const h0 = keys[j].frame - keys[j - 1].frame;
        const h1 = keys[j + 1].frame - keys[j].frame;
        if (h0 <= 0 || h1 <= 0) return 0;
        const d0 = (keys[j].value - keys[j - 1].value) / h0;
        const d1 = (keys[j + 1].value - keys[j].value) / h1;
        if (d0 === 0 || d1 === 0 || (d0 > 0) !== (d1 > 0)) return 0;
        return (d0 + d1) / 2;
    };
    const m0 = slope(i), m1 = slope(i + 1);
    const t2 = t * t, t3 = t2 * t;
    const h00 = 2 * t3 - 3 * t2 + 1;
    const h10 = t3 - 2 * t2 + t;
    const h01 = -2 * t3 + 3 * t2;
    const h11 = t3 - t2;
    return h00 * a.value + h10 * dt * m0 + h01 * b.value + h11 * dt * m1;
};

function keyframe(kind, owner, target, args, prefix = "") {
    kind = String(kind || "OBJECT").toUpperCase();
    if (!["OBJECT", "CAMERA", "LIGHT", "SHADER", "WORLD"].includes(kind))
        return call("unsupported", {path: "keyframe_insert " + kind});
    const a = Array.isArray(args) ? args : (args === undefined ? [] : [args]);
    let data_path = "";
    let index = -1;
    let frame;
    let group = "";
    let keytype = "KEYFRAME";
    let interpolation = "BEZIER";
    let has_index = false;
    let has_frame = false;
    let option_values = [];
    const add_options = opt => {
        if (opt === undefined || opt === null) return;
        if (typeof opt === "string") { option_values.push(opt); return; }
        if (typeof opt === "object") {
            if (Array.isArray(opt) || typeof opt[Symbol.iterator] === "function") {
                for (const item of opt) add_options(item);
                return;
            }
            if (typeof opt.data_path === "string") data_path = opt.data_path;
            if (typeof opt.path === "string" && !data_path) data_path = opt.path;
            if (opt.index !== undefined) { index = Number(opt.index); has_index = true; }
            if (opt.frame !== undefined) { frame = Number(opt.frame); has_frame = true; }
            if (opt.group !== undefined) group = String(opt.group);
            if (opt.keytype !== undefined) keytype = String(opt.keytype);
            if (opt.interpolation !== undefined)
                interpolation = String(opt.interpolation).toUpperCase();
            if (opt.options !== undefined) add_options(opt.options);
        }
    };
    for (let i = 0; i < a.length; i++) {
        const arg = a[i];
        if (arg === undefined || arg === null) continue;
        if (typeof arg === "string") {
            if (!data_path) { data_path = arg; continue; }
            if (!group) { group = arg; continue; }
            option_values.push(arg);
            continue;
        }
        if (typeof arg === "number" || typeof arg === "bigint") {
            const n = Number(arg);
            if (!has_index) { index = n; has_index = true; }
            else if (!has_frame) { frame = n; has_frame = true; }
            else if (!group) { group = String(n); }
            continue;
        }
        add_options(arg);
    }
    if (!data_path) return call("unsupported", {path: "keyframe_insert data_path"});
    if (!has_frame) frame = state.scene.frame_current;
    if (!Number.isFinite(frame))
        return call("unsupported", {path: "keyframe_insert frame"});
    if (!Number.isInteger(index) || index < -1)
        return call("unsupported", {path: "keyframe_insert index"});
    prefix = prefix ? String(prefix) : "";
    const full_path = prefix && !String(data_path).startsWith(prefix)
        ? prefix + data_path : String(data_path);

    let raw;
    const tokens = __timeline_path(String(data_path));
    if (kind === "OBJECT" && tokens[0] === "pose" && tokens[1] === "bones" &&
        tokens.length >= 4) {
        const bone = poseFor(owner);
        raw = bone ? __timeline_read(bone.bones[tokens[2]], tokens.slice(3)) : undefined;
    } else if (target !== null && target !== undefined) {
        raw = __timeline_read(target, tokens);
    } else {
        const root = __timeline_owner(kind, owner);
        raw = root ? __timeline_read(root, __timeline_path(full_path)) : undefined;
    }
    if (raw === undefined || raw === null)
        return call("unsupported", {path: "keyframe_insert " + full_path});
    const vals = __timeline_components(raw);
    if (vals.some(v => !Number.isFinite(v)))
        return call("unsupported", {path: "keyframe_insert value " + full_path});
    let indices;
    if (index === -1) {
        indices = vals.map((_, i) => i);
    } else {
        if (index >= vals.length)
            return call("unsupported", {path: "keyframe_insert index " + index});
        indices = [index];
    }
    for (const idx of indices) {
        let curve = state.curves.find(c =>
            c.kind === kind && c.owner === owner &&
            c.path === full_path && c.index === idx);
        if (!curve) {
            curve = {kind, owner, path: full_path, index: idx, keys: []};
            state.curves.push(curve);
        }
        const value = vals[idx];
        const existing = curve.keys.find(k => k.frame === frame);
        if (existing) {
            if (value === existing.value &&
                option_values.includes("INSERTKEY_NEEDED")) continue;
            existing.value = value;
            existing.interpolation = interpolation;
        } else {
            let keep = false;
            if (option_values.includes("INSERTKEY_NEEDED") && curve.keys.length) {
                const evaluated = __timeline_eval(curve, frame);
                keep = Math.abs(evaluated - value) < 1e-9;
            }
            if (!keep)
                curve.keys.push({frame, value, interpolation});
        }
        curve.keys.sort((x, y) => x.frame - y.frame);
        if (keytype && typeof keytype !== "string")
            return call("unsupported", {path: "keyframe_insert keytype"});
    }
    __timeline_edit();
    return true;
}

const __timeline_apply = (root, tokens, channels) => {
    if (!root) return;
    const base = __timeline_read(root, tokens);
    const is_vec = channels.length > 1 || channels.some(c => c.index > 0) ||
        __timeline_is_vector(base);
    if (!is_vec) {
        __timeline_write(root, tokens, channels[0].value);
        return;
    }
    let vals = __timeline_is_vector(base) ? __timeline_components(base) : [];
    if (!vals.length) vals = [0];
    for (const c of channels) {
        while (vals.length <= c.index) vals.push(0);
        vals[c.index] = c.value;
    }
    __timeline_write(root, tokens, vals);
};

function evaluateFrame(f) {
    const frame = Number(f);
    if (!Number.isFinite(frame))
        return call("unsupported", {path: "scene.frame_current"});
    state.scene.frame_current = frame;
    const groups = [];
    const index = Object.create(null);
    for (const curve of state.curves) {
        const key = curve.kind + "\u0000" + curve.owner + "\u0000" + curve.path;
        let g = index[key];
        if (!g) {
            g = {kind: curve.kind, owner: curve.owner, path: curve.path, channels: []};
            index[key] = g;
            groups.push(g);
        }
        g.channels.push({index: curve.index, value: __timeline_eval(curve, frame)});
    }
    for (const g of groups) {
        const tokens = __timeline_path(g.path);
        let root;
        let rest = tokens;
        if (g.kind === "OBJECT" && tokens[0] === "pose" && tokens[1] === "bones" &&
            tokens.length >= 4) {
            const pose = poseFor(g.owner);
            if (!pose) continue;
            root = pose.bones[tokens[2]];
            rest = tokens.slice(3);
        } else {
            root = __timeline_owner(g.kind, g.owner);
            if (!root && g.kind !== "OBJECT") root = D.objects.get(g.owner);
        }
        if (!root) continue;
        __timeline_apply(root, rest, g.channels);
    }
    __timeline_edit();
    return frame;
}

function actions() {
    if(!state.actions)state.actions=[];
    const records=()=> {
        const result=state.actions.slice();
        for(const curve of state.curves) {
            const name=curve.owner+"Action";
            if(!result.some(a=>a.name===name))result.push({name,owner:curve.owner});
        }
        return result;
    };
    const bounds=names=>{
        let lo=Infinity,hi=-Infinity;
        for(const c of state.curves){
            if(!names.some(o=>c.owner===o))continue;
            for(const k of c.keys){if(k.frame<lo)lo=k.frame;if(k.frame>hi)hi=k.frame;}
        }
        return Number.isFinite(lo)?[lo,hi]:[0,0];
    };
    const wrapAction=a=>group("Action",{
        name:a.name,
        get fcurves(){
            return state.curves.filter(c=>c.owner===a.owner).map(c=>group("FCurve",{
                data_path:c.path,array_index:c.index,
                evaluate:f=>__timeline_eval(c,f),
                range:()=>{
                    if(!c.keys.length)return [0,0];
                    return [c.keys[0].frame,c.keys[c.keys.length-1].frame];
                },
                get keyframe_points(){
                    return c.keys.map(k=>closed("Keyframe",{
                        get co(){return [k.frame,k.value];},
                        get interpolation(){return k.interpolation;},
                        set interpolation(v){
                            if(!["CONSTANT","LINEAR","BEZIER"].includes(v))return unsupported("Keyframe.interpolation: "+v);
                            k.interpolation=v;changed();
                        }
                    }));
                }
            }));
        },
        get frame_range(){return bounds([a.owner]);},
        get frame_start(){return bounds([a.owner])[0];},
        get frame_end(){return bounds([a.owner])[1];}
    });
    return list("bpy.data.actions",records,wrapAction,{
        new:name=>{
            const a={name:unique(records(),name)};
            state.actions.push(a);changed();return wrapAction(a);
        }
    });
}
