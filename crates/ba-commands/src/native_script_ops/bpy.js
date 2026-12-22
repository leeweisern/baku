/* bpy on the document engine: D (bpy.data), C (bpy.context), bpy.ops and bpy.path over the
 * __rna host functions. A data-block or record is one object for the run (ob === D.objects.get(ob.name));
 * its properties are read from the document at each read and written through the engine, which
 * refuses a bad write with a code (RNA_LINKED, RNA_DRIVEN, RNA_RANGE, RNA_VALUE, RNA_READ_ONLY,
 * RNA_REMOVED) before the document changes. */
import { Vector as __Vector, Matrix as __Matrix, Euler as __Euler, Quaternion as __Quaternion, Color as __Color } from "mathutils";
import { bind as __blops_bind, has as __blops_has, poll as __blops_poll, call as __blops_call, warnings as __blops_take_warnings, report_warning as __blops_report_warning } from "bl_ops";

function __err(Type, message, code) { const e = new Type(message); e.code = code; return e; }
function __fixed(name) { return function () { throw new TypeError("cannot overwrite member '" + name + "'"); }; }
function __method(p, name, fn) { Object.defineProperty(p, name, { configurable: true, get() { return fn; }, set: __fixed(name) }); }
function __member(p, name, get, set) { Object.defineProperty(p, name, { configurable: true, get, set: set === undefined ? __fixed(name) : set }); }
function __hidden(o, name, value) { Object.defineProperty(o, name, { value }); return o; }

/* What the engine takes for a value: a data-block as its handle, a mathutils value or a live
   vector as its numbers. */
function __unwrap(v) {
  if (v !== null && typeof v === "object") {
    if (v.__h !== undefined) return { __r: v.__h };
    if (typeof v.toFlat === "function") return v.toFlat();
    if (typeof v.toArray === "function") return v.toArray();
    if (ArrayBuffer.isView(v)) return Array.from(v);
  }
  return v;
}
function __plain(v) {
  if (v !== null && typeof v === "object" && v.__h !== undefined) { throw __err(TypeError, "a custom property holds numbers, strings, booleans, arrays and objects of them, not a data-block", "RNA_TYPE"); }
  return __unwrap(v);
}

/* ---- live vectors: ob.location.x = 1 writes the document ---- */
/* The host functions as this module found them: a program that replaces the global, or a
   member of it, changes nothing here. */
const __host = __rna;
Object.freeze(__host);
const __KINDS = { location: "v", scale: "v", translation: "v", rotation: "v", relative_offset_displace: "v", constant_offset_displace: "v", delta_location: "v", delta_scale: "v", head: "v", tail: "v", instance_offset: "v", rotation_euler: "u", delta_rotation_euler: "u", rotation_quaternion: "q", color: "k", diffuse_color: "k" };
function __leaf(key) { const i = key.lastIndexOf("."); return i < 0 ? key : key.slice(i + 1); }
function __seti(self, n, value) { if (self.__set !== undefined) { const a = self.toArray(); a[n] = value; self.__set(a); return; } __host.seti(self.__o, self.__k, n, value); }
const __VB = {
  toArray() { return this.__get !== undefined ? this.__get() : __host.get(this.__o, this.__k); },
  [Symbol.iterator]() { return this.toArray()[Symbol.iterator](); },
  toJSON() { return this.toArray(); },
  toString() { return "[" + this.toArray().join(", ") + "]"; },
  slice(a, b) { return this.toArray().slice(a, b); },
  map(f) { return this.toArray().map(f); },
  forEach(f) { this.toArray().forEach(f); },
  join(s) { return this.toArray().join(s); },
  indexOf(v) { return this.toArray().indexOf(v); },
};
const __EORDERS = ["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"];
function __vmath(p, len, sub) {
  const def = (name, fn) => Object.defineProperty(p, name, { configurable: true, value: fn });
  const write = function (self, v, count) { const a = []; for (let i = 0; i < count; i++) { a.push(v[i]); } if (self.__set !== undefined) { self.__set(a); return; } __host.set(self.__o, self.__k, a); };
  const M = { v: __Vector, u: __Euler, q: __Quaternion, k: __Color }[sub];
  Object.defineProperty(p, "__mu", { value: M.prototype.__mu });
  def(Symbol.toPrimitive, M.prototype[Symbol.toPrimitive]);
  def("toString", function () { return (sub === "u" ? M(this.toArray(), this.order) : M(this.toArray())).toString(); });
  if (sub === "v") {
    const V = function (self) { return __Vector(self.toArray()); };
    def("copy", function () { return V(this); });
    for (const name of ["add", "sub", "mul", "div", "dot", "cross", "project", "reflect", "rotation_difference"]) { def(name, function (o) { return V(this)[name](o); }); }
    def("neg", function () { return V(this).neg(); });
    def("normalized", function () { return V(this).normalized(); });
    def("normalize", function () { write(this, V(this).normalized(), len); return this; });
    def("lerp", function (o, t) { return V(this).lerp(o, t); });
    def("slerp", function (o, t) { return V(this).slerp(o, t); });
    def("angle", function (o, fallback) { return V(this).angle(o, fallback); });
    def("to_track_quat", function (t, u) { return V(this).to_track_quat(t, u); });
    const magnitude = { configurable: true, get() { const a = this.toArray(); let s = 0; for (let i = 0; i < a.length; i++) { s += a[i] * a[i]; } return Math.fround(Math.sqrt(s)); } };
    Object.defineProperty(p, "magnitude", magnitude);
    Object.defineProperty(p, "length", magnitude);
    Object.defineProperty(p, "length_squared", { configurable: true, get() { const a = this.toArray(); let s = 0; for (let i = 0; i < a.length; i++) { s += a[i] * a[i]; } return Math.fround(s); } });
  }
  if (sub === "u") {
    const mode = function (self) { const m = __host.get(self.__o, "rotation_mode"); return __EORDERS.indexOf(m) >= 0 ? m : undefined; };
    Object.defineProperty(p, "order", { configurable: true, get() { return mode(this) || "XYZ"; }, set(o) { if (__EORDERS.indexOf(o) < 0) { throw new Error("euler.order: invalid euler order '" + o + "'"); } __host.set(this.__o, "rotation_mode", o); } });
    def("copy", function () { return __Euler(this.toArray(), this.order); });
    def("to_matrix", function () { return __Euler(this.toArray(), this.order).to_matrix(); });
    def("to_quaternion", function () { return __Euler(this.toArray(), this.order).to_quaternion(); });
    def("rotate", function (o) { const e = __Euler(this.toArray(), this.order); e.rotate(o); write(this, e, 3); return this; });
    def("rotate_axis", function (a, g) { const e = __Euler(this.toArray(), this.order); e.rotate_axis(a, g); write(this, e, 3); return this; });
  }
  if (sub === "q") {
    const Q = function (self) { return __Quaternion(self.toArray()); };
    [["w", 0], ["x", 1], ["y", 2], ["z", 3]].forEach(([k, n]) => Object.defineProperty(p, k, { configurable: true, get() { return this.toArray()[n]; }, set(v) { __seti(this, n, v); } }));
    def("copy", function () { return Q(this); });
    for (const name of ["normalized", "conjugated", "inverted", "to_matrix", "to_axis_angle"]) { def(name, function () { return Q(this)[name](); }); }
    for (const name of ["mul", "matmul", "dot", "to_euler"]) { def(name, function (o) { return Q(this)[name](o); }); }
    def("normalize", function () { write(this, Q(this).normalized(), 4); return this; });
    def("slerp", function (o, t) { return Q(this).slerp(o, t); });
    Object.defineProperty(p, "magnitude", { configurable: true, get() { const a = this.toArray(); return Math.fround(Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3])); } });
  }
  if (sub === "k") {
    def("copy", function () { return __Color(this.toArray()); });
    for (const c of ["h", "s", "v"]) { Object.defineProperty(p, c, { configurable: true, get() { return __Color(this.toArray())[c]; }, set(x) { const col = __Color(this.toArray()); col[c] = x; write(this, col, 3); } }); }
  }
}
const __VP = new Map();
function __vec_proto(len, sub) {
  const id = len + ":" + sub; let p = __VP.get(id); if (p !== undefined) return p;
  p = Object.create(__VB);
  for (let n = 0; n < len; n++) { Object.defineProperty(p, n, { get() { return this.toArray()[n]; }, set(v) { __seti(this, n, v); } }); }
  if (sub !== "q") { [["x", 0], ["y", 1], ["z", 2], ["w", 3], ["r", 0], ["g", 1], ["b", 2], ["a", 3]].forEach(([k, n]) => { if (n < len) Object.defineProperty(p, k, { configurable: true, get() { return this.toArray()[n]; }, set(v) { __seti(this, n, v); } }); }); }
  if (sub !== "v") { Object.defineProperty(p, "length", { value: len }); }
  if (sub !== undefined) { __vmath(p, len, sub); }
  __VP.set(id, p); return p;
}
function __live(h, key, len) {
  let sub = __KINDS[__leaf(key)];
  /* mathutils' Color is three channels: an RGBA property is a plain live array. */
  if ((sub === "k" || sub === "u") && len !== 3) sub = undefined;
  if (sub === "q" && len !== 4) sub = undefined;
  const v = Object.create(__vec_proto(len, sub));
  __hidden(v, "__o", h); __hidden(v, "__k", key);
  return Object.preventExtensions(v);
}
function __custom_vec(len, sub, get, set) {
  const v = Object.create(__vec_proto(len, sub));
  __hidden(v, "__get", get);
  if (set !== undefined) __hidden(v, "__set", set);
  return Object.preventExtensions(v);
}
function __out(h, key, r) {
  if (r === null || r === undefined || typeof r !== "object") return r;
  if (r.__r !== undefined) return __wrap(r.__r);
  if (Array.isArray(r) && r.length > 0 && typeof r[0] === "number") {
    if (r.length === 16 && __leaf(key).startsWith("matrix")) { return __Matrix.__owned(() => __Matrix(__host.get(h, key)).m, (a) => __host.set(h, key, Array.from(a))); }
    return __live(h, key, r.length);
  }
  return r;
}

/* ---- records: a data-block, or a record it owns ---- */
const __SUBS = { Scene: ["render", "eevee", "view_settings", "cycles", "cycles_curves", "display_settings", "unit_settings"], Image: ["colorspace_settings"], Node: ["texture_mapping"] };
const __SC = new Map();
function __sub(h, prefix, type) {
  const id = h + ":" + prefix; let o = __SC.get(id); if (o !== undefined) return o;
  const sub_proto = {};
  __method(sub_proto, "is_property_set", function (k) {
    return prefix === "cycles" ? __host.cycset(h, String(k)) : __host.has(h, prefix + "." + String(k));
  });
  o = __host.hi(sub_proto, function (k) {
    if (k === "then" || k === "toJSON") return undefined;
    if (prefix === "render" && k === "image_settings") return __sub(h, "render.image_settings", type);
    const r = __host.get(h, prefix + "." + k);
    return r === undefined ? undefined : __out(h, prefix + "." + k, r);
  }, function (k, v) {
    const path = prefix + "." + k;
    if (!__host.has(h, path)) { throw __err(TypeError, "'" + type + "." + path + "' is not a property this engine writes", "RNA_TYPE"); }
    __host.set(h, path, __unwrap(v));
  });
  __SC.set(id, o); return o;
}
const __RG = function (k) {
  if (k === "then" || k === "toJSON") return undefined;
  const subs = this.__subs;
  if (subs !== undefined && subs.includes(k)) return __sub(this.__h, k, this.__type);
  const r = __host.get(this.__h, k);
  if (r !== undefined) return __out(this.__h, k, r);
  return __host.pg(this.__h, k);
};
/* ob.name = v writes the property; ob['key'] = v, for a name the type has no property of, sets
   the custom property. A plain ob.typo = v is refused: it would silently become a custom
   property, or stand for a Blender property this engine does not write. */
const __RS = function (k, v, computed) {
  if (__host.has(this.__h, k)) { __host.set(this.__h, k, __unwrap(v)); return; }
  if (computed) { __host.ps(this.__h, k, __plain(v)); return; }
  throw __err(TypeError, "'" + this.__type + "' object has no property '" + k + "' this engine writes; ob['" + k + "'] = value sets a custom property", "RNA_TYPE");
};
const __RD = function (k) { if (__host.pg(this.__h, k) === undefined) { throw __err(Error, "KeyError: '" + k + "'", "RNA_TYPE"); } __host.pdel(this.__h, k); return true; };
const __SB = {};
/* Read inside the property hook: a missing one would be the hook's own key. */
__hidden(__SB, "__subs", undefined);
__hidden(__SB, "__type", "Struct");
__method(__SB, "get", function (k, d) { const v = __host.pg(this.__h, String(k)); return v === undefined ? (d === undefined ? null : d) : v; });
__method(__SB, "keys", function () { return __host.pk(this.__h); });
__method(__SB, "values", function () { return this.keys().map((k) => __host.pg(this.__h, k)); });
__method(__SB, "items", function () { return this.keys().map((k) => [k, __host.pg(this.__h, k)]); });
__method(__SB, "pop", function (k, d) { const v = __host.pg(this.__h, String(k)); if (v === undefined) { if (d === undefined) { throw __err(Error, "KeyError: '" + k + "'", "RNA_TYPE"); } return d; } __host.pdel(this.__h, String(k)); return v; });
__method(__SB, "keyframe_insert", function (data_path, index, frame) { if (index !== null && typeof index === "object") { frame = index.frame; index = index.index; } return __host.kf(this.__h, data_path, index === undefined || index === null ? -1 : index, frame === undefined ? null : frame); });
__method(__SB, "keyframe_delete", function (data_path, opts, frame) { let index = -1; if (opts !== undefined && opts !== null && typeof opts === "object") { index = opts.index === undefined ? -1 : opts.index; frame = opts.frame; } else if (typeof opts === "number") { index = opts; } return __host.kfd(this.__h, data_path, index, frame === undefined ? null : frame); });
__method(__SB, "driver_add", function (data_path, index) { const r = __host.drvadd(this.__h, data_path, index === undefined ? -1 : index).map(__wrap); return index === undefined || index < 0 ? (r.length === 1 ? r[0] : r) : r[0]; });
__method(__SB, "driver_remove", function (data_path, index) { return __host.drvrem(this.__h, data_path, index === undefined ? -1 : index); });
__method(__SB, "animation_data_create", function () { return __wrap(__host.adtmake(this.__h)); });
__method(__SB, "id_properties_ui", function (k) {
  const self = this, key = String(k);
  if (__host.pg(self.__h, key) === undefined) { throw __err(Error, "KeyError: '" + key + "'", "RNA_TYPE"); }
  return {
    update(opts) {
      if (opts === undefined || opts === null || typeof opts !== "object" || Array.isArray(opts)) {
        throw __err(TypeError, "id_properties_ui.update(): expected an object of options", "RNA_TYPE");
      }
      __host.idpui(self.__h, key, JSON.stringify(opts));
    },
  };
});
__method(__SB, "copy", function () { return __wrap(__host.copyid(this.__h)); });
__method(__SB, "toString", function () { return "<" + this.__type + ">"; });
__member(__SB, "id_data", function () { return __wrap(__host.iddata(this.__h)); });
__member(__SB, "session_uid", function () { return __host.uid(this.__h); });
const __ID_TYPES = { Object: "OBJECT", Mesh: "MESH", Material: "MATERIAL", Scene: "SCENE", Collection: "COLLECTION", Camera: "CAMERA", Light: "LIGHT", Armature: "ARMATURE", Action: "ACTION", World: "WORLD", Image: "IMAGE", Text: "TEXT", VectorFont: "FONT", Volume: "VOLUME", Curves: "CURVES", Key: "KEY", Library: "LIBRARY", NodeTree: "NODETREE", ShaderNodeTree: "NODETREE" };
__member(__SB, "id_type", function () { return __ID_TYPES[this.__type]; });
__member(__SB, "is_editable", function () { const library = this.library; return library === null || library === undefined; });

/* A mesh's element collections: their length, per-element views, and whole columns by foreach_get/foreach_set. */
const __RAW = ["Float32Array", "Int32Array", "Uint32Array", "Uint8Array", "Uint8ClampedArray"];
function __column(name, arr) { const n = arr && arr.constructor ? arr.constructor.name : ""; if (!__RAW.includes(n)) { throw new TypeError(name + " takes a Float32Array, Int32Array, Uint32Array or Uint8Array, got " + (n || typeof arr)); } return n; }
function __index_of(k, len) { const n = +k; if (!Number.isInteger(n) || String(n) !== String(k)) return -1; const idx = n < 0 ? len + n : n; return idx >= 0 && idx < len ? idx : -1; }
function __indexed_view(proto, get_len, make_item) {
  __method(proto, Symbol.iterator, function () {
    const self = this, n = get_len(); let i = 0;
    return { next() { return i < n ? { value: make_item(i++), done: false } : { value: undefined, done: true }; } };
  });
  return __host.hi(proto, function (k) {
    if (k === "then" || k === "toJSON") return undefined;
    const idx = __index_of(k, get_len());
    return idx < 0 ? undefined : make_item(idx);
  }, function () { throw __err(TypeError, "mesh element collection is read-only; mutate element properties or use foreach_set", "RNA_READ_ONLY"); });
}
function __mesh_elem(h, name, i) {
  const e = { index: i };
  if (name === "vertices") {
    __member(e, "co", function () { return __custom_vec(3, "v", () => __host.mget(h, "vertices", "co", i), (a) => __host.mset(h, "vertices", "co", i, a)); }, function (v) { __host.mset(h, "vertices", "co", i, __unwrap(v)); });
    __member(e, "normal", function () { return __custom_vec(3, "v", () => __host.mget(h, "vertices", "normal", i), (a) => __host.mset(h, "vertices", "normal", i, a)); }, function (v) { __host.mset(h, "vertices", "normal", i, __unwrap(v)); });
  } else if (name === "polygons") {
    __member(e, "material_index", function () { return __host.mget(h, "polygons", "material_index", i); }, function (v) { __host.mset(h, "polygons", "material_index", i, v); });
    __member(e, "use_smooth", function () { return __host.mget(h, "polygons", "use_smooth", i); }, function (v) { __host.mset(h, "polygons", "use_smooth", i, !!v); });
    __member(e, "loop_start", function () { return __host.mget(h, "polygons", "loop_start", i); });
    __member(e, "loop_total", function () { return __host.mget(h, "polygons", "loop_total", i); });
    __member(e, "loop_indices", function () { const s = __host.mget(h, "polygons", "loop_start", i), n = __host.mget(h, "polygons", "loop_total", i), out = []; for (let k = 0; k < n; k++) out.push(s + k); return out; });
    __member(e, "vertices", function () { return __host.mget(h, "polygons", "vertices", i); });
  } else if (name === "edges") {
    __member(e, "vertices", function () { return __host.mget(h, "edges", "vertices", i); });
    __member(e, "use_seam", function () { return __host.mget(h, "edges", "use_seam", i); }, function (v) { __host.mset(h, "edges", "use_seam", i, !!v); });
    __member(e, "use_edge_sharp", function () { return __host.mget(h, "edges", "use_edge_sharp", i); }, function (v) { __host.mset(h, "edges", "use_edge_sharp", i, !!v); });
  } else if (name === "loops") {
    __member(e, "vertex_index", function () { return __host.mget(h, "loops", "vertex_index", i); });
    __member(e, "edge_index", function () { return __host.mget(h, "loops", "edge_index", i); });
  }
  return e;
}
function __elements(mesh, name) {
  const p = {};
  __member(p, "length", function () { return __host.mlen(mesh.__h, name); });
  __method(p, "foreach_get", function (attr, arr) { __host.foreach(mesh.__h, name, attr, arr, false, __column("foreach_get", arr)); });
  __method(p, "foreach_set", function (attr, arr) { __host.foreach(mesh.__h, name, attr, arr, true, __column("foreach_set", arr)); });
  __method(p, "toString", function () { return "<Mesh " + name + ">"; });
  return __indexed_view(p, () => __host.mlen(mesh.__h, name), (i) => __mesh_elem(mesh.__h, name, i));
}
/* A mesh's attributes: all of them (attributes) and the colours among them (color_attributes,
   vertex_colors) are views of one list, each an array of the attributes with bpy's lookups. */
function __attribute(mesh, row) {
  const [name, domain, data_type] = row;
  const elements = { POINT: "vertices", EDGE: "edges", FACE: "polygons", CORNER: "loops" }[domain];
  const coll = "attributes." + name;
  const p = {};
  __member(p, "length", function () { return __host.mlen(mesh.__h, elements); });
  __method(p, "foreach_get", function (attr, arr) { __host.foreach(mesh.__h, coll, attr, arr, false, __column("foreach_get", arr)); });
  __method(p, "foreach_set", function (attr, arr) { __host.foreach(mesh.__h, coll, attr, arr, true, __column("foreach_set", arr)); });
  const data = __indexed_view(p, () => __host.mlen(mesh.__h, elements), (i) => {
    const item = {};
    if (data_type === "FLOAT_COLOR" || data_type === "BYTE_COLOR") {
      const vec = () => __custom_vec(4, undefined, () => __host.mget(mesh.__h, coll, "color", i), (a) => __host.mset(mesh.__h, coll, "color", i, a));
      __member(item, "color", vec, function (v) { __host.mset(mesh.__h, coll, "color", i, __unwrap(v)); });
      __member(item, "color_srgb", vec, function (v) { __host.mset(mesh.__h, coll, "color", i, __unwrap(v)); });
    } else if (data_type === "FLOAT_VECTOR") {
      __member(item, "vector", function () { return __custom_vec(3, "v", () => __host.mget(mesh.__h, coll, "vector", i), (a) => __host.mset(mesh.__h, coll, "vector", i, a)); }, function (v) { __host.mset(mesh.__h, coll, "vector", i, __unwrap(v)); });
    } else if (data_type === "FLOAT2") {
      __member(item, "vector", function () { return __custom_vec(2, "v", () => __host.mget(mesh.__h, coll, "vector", i), (a) => __host.mset(mesh.__h, coll, "vector", i, a)); }, function (v) { __host.mset(mesh.__h, coll, "vector", i, __unwrap(v)); });
    } else if (data_type === "QUATERNION") {
      __member(item, "value", function () { return __custom_vec(4, "q", () => __host.mget(mesh.__h, coll, "value", i), (a) => __host.mset(mesh.__h, coll, "value", i, a)); }, function (v) { __host.mset(mesh.__h, coll, "value", i, __unwrap(v)); });
    } else {
      __member(item, "value", function () { return __host.mget(mesh.__h, coll, "value", i); }, function (v) { __host.mset(mesh.__h, coll, "value", i, __unwrap(v)); });
    }
    return item;
  });
  return { name, domain, data_type, data };
}
function __attr_args(what, args, names) {
  /* Positional values, or one object of named ones. */
  const first = args[0];
  if (args.length === 1 && first !== null && typeof first === "object" && !Array.isArray(first)) {
    for (const k of Object.keys(first)) { if (!names.includes(k)) { throw __err(TypeError, "Mesh." + what + ".new(): unknown argument '" + k + "'; arguments are " + names.join(", "), "RNA_TYPE"); } }
    return names.map((k) => first[k]);
  }
  return names.map((_, i) => args[i]);
}
function __attr_name(what, v, fallback) { if (v === undefined || v === null) { return fallback; } if (typeof v !== "string" || v === "") { throw __err(TypeError, "Mesh." + what + ".new(): name is a non-empty string", "RNA_TYPE"); } return v; }
function __attr_choice(what, key, v, items) { if (!items.includes(v)) { throw __err(TypeError, "Mesh." + what + ".new(): " + key + " " + (v === undefined || v === null ? "is required" : "'" + v + "' not found") + "; it is one of " + items.join(", "), "RNA_VALUE"); } return v; }
function __attribute_list(mesh, what, pick, make) {
  const rows = __host.attrs(mesh.__h).filter(pick);
  const names = rows.map((row) => row[0]);
  const list = rows.map((row) => __attribute(mesh, row));
  __method(list, "keys", function () { return names.slice(); });
  __method(list, "values", function () { return list.slice(); });
  __method(list, "items", function () { return list.map((a) => [a.name, a]); });
  __method(list, "get", function (k, d) { const found = typeof k === "number" ? list[k < 0 ? names.length + k : k] : list[names.indexOf(String(k))]; return found === undefined ? (d === undefined ? null : d) : found; });
  for (const a of list) { if (!(a.name in list)) { __hidden(list, a.name, a); } }
  __method(list, "new", function (...args) { const made = make(...args); return __attribute(mesh, __host.attrs(mesh.__h).find((row) => row[0] === made)); });
  __method(list, "remove", function () { throw __err(Error, "Mesh." + what + ".remove: this engine removes no attribute yet", "RNA_ERROR"); });
  return list;
}
const __COLOR_TYPES = ["FLOAT_COLOR", "BYTE_COLOR"];
const __COLOR_DOMAINS = ["POINT", "CORNER"];
function __is_color(row) { return __COLOR_TYPES.includes(row[2]) && __COLOR_DOMAINS.includes(row[1]); }
function __color_list(mesh, what, pick, make) {
  const list = __attribute_list(mesh, what, pick, make);
  /* The mesh names its active and render colour; without a name it is the first. */
  const named = function (key) { const name = __host.get(mesh.__h, key); const found = typeof name === "string" && name !== "" ? list.get(name) : null; return found === null ? (list.length === 0 ? null : list[0]) : found; };
  __member(list, "active_color", function () { return named("active_color_attribute"); }, function (a) { __host.set(mesh.__h, "active_color_attribute", a === null ? "" : a.name); });
  __member(list, "active", function () { return named("active_color_attribute"); });
  __member(list, "active_color_name", function () { const a = named("active_color_attribute"); return a === null ? "" : a.name; }, function (name) { __host.set(mesh.__h, "active_color_attribute", String(name)); });
  __member(list, "default_color_name", function () { const a = named("default_color_attribute"); return a === null ? "" : a.name; }, function (name) { __host.set(mesh.__h, "default_color_attribute", String(name)); });
  __member(list, "active_color_index", function () { const a = named("active_color_attribute"); return a === null ? -1 : list.indexOf(list.get(a.name)); });
  __member(list, "render_color_index", function () { const a = named("default_color_attribute"); return a === null ? -1 : list.indexOf(list.get(a.name)); });
  return list;
}function __pydata(message) { return __err(TypeError, "from_pydata(): " + message, "RNA_VALUE"); }
function __mesh_members(p) {
  for (const name of ["vertices", "edges", "polygons", "loops"]) { __member(p, name, function () { return __elements(this, name); }); }
  __member(p, "uv_layers", function () {
    const mesh = this;
    const names = __host.uvnames(mesh.__h);
    /* An array of the maps, so it iterates, indexes and maps as one; a map is also found by its name. */
    const layers = names.map(function (name) {
      const coll = "uv_layers." + name;
      const p = {};
      __member(p, "length", function () { return __host.mlen(mesh.__h, "loops"); });
      __method(p, "foreach_get", function (attr, arr) { __host.foreach(mesh.__h, coll, attr, arr, false, __column("foreach_get", arr)); });
      __method(p, "foreach_set", function (attr, arr) { __host.foreach(mesh.__h, coll, attr, arr, true, __column("foreach_set", arr)); });
      const o = __indexed_view(p, () => __host.mlen(mesh.__h, "loops"), (i) => {
        const el = {};
        const vec = () => __custom_vec(2, "v", () => __host.mget(mesh.__h, coll, "uv", i), (a) => __host.mset(mesh.__h, coll, "uv", i, a));
        __member(el, "uv", vec, function (v) { __host.mset(mesh.__h, coll, "uv", i, __unwrap(v)); });
        __member(el, "vector", vec, function (v) { __host.mset(mesh.__h, coll, "uv", i, __unwrap(v)); });
        return el;
      });
      const layer = { name, uv: o, data: o };
      __member(layer, "active", function () { const cur = __host.get(mesh.__h, "active_uv_map_attribute"); return (cur ? cur : names[0]) === name; }, function (on) { if (on) __host.set(mesh.__h, "active_uv_map_attribute", name); });
      __member(layer, "active_render", function () { const cur = __host.get(mesh.__h, "default_uv_map_attribute"); return (cur ? cur : names[0]) === name; }, function (on) { if (on) __host.set(mesh.__h, "default_uv_map_attribute", name); });
      return layer;
    });
    const active_idx = function () { if (layers.length === 0) return -1; const cur = __host.get(mesh.__h, "active_uv_map_attribute"); const idx = cur ? names.indexOf(cur) : 0; return idx < 0 ? 0 : idx; };
    __method(layers, "keys", function () { return names.slice(); });
    __method(layers, "values", function () { return layers.slice(); });
    __method(layers, "items", function () { return layers.map((l) => [l.name, l]); });
    __method(layers, "get", function (k, d) { const found = typeof k === "number" ? layers[k < 0 ? names.length + k : k] : layers[names.indexOf(String(k))]; return found === undefined ? (d === undefined ? null : d) : found; });
    __member(layers, "active", function () { const i = active_idx(); return i < 0 ? null : layers[i]; }, function (l) { __host.set(mesh.__h, "active_uv_map_attribute", l === null ? "" : String(l.name)); });
    __member(layers, "active_index", active_idx, function (i) { const n = +i; if (Number.isInteger(n) && n >= 0 && n < names.length) __host.set(mesh.__h, "active_uv_map_attribute", names[n]); });
    for (const l of layers) { if (!(l.name in layers)) { __hidden(layers, l.name, l); } }
    __method(layers, "new", function (...args) {
      const [name, do_init] = __attr_args("uv_layers", args, ["name", "do_init"]);
      const made = __host.attrnew(mesh.__h, __attr_name("uv_layers", name, "UVMap"), "FLOAT2", "CORNER", do_init === undefined || do_init === null ? true : !!do_init);
      return mesh.uv_layers.get(made);
    });
    return layers;
  });
  __member(p, "attributes", function () {
    const mesh = this;
    return __attribute_list(mesh, "attributes", () => true, function (...args) {
      const [name, type, domain] = __attr_args("attributes", args, ["name", "type", "domain"]);
      return __host.attrnew(mesh.__h, __attr_name("attributes", name, undefined), __attr_choice("attributes", "type", type, ["FLOAT", "INT", "FLOAT_VECTOR", "FLOAT_COLOR", "BYTE_COLOR", "BOOLEAN", "FLOAT2", "QUATERNION"]), __attr_choice("attributes", "domain", domain, ["POINT", "EDGE", "FACE", "CORNER"]), false);
    });
  });
  __member(p, "color_attributes", function () {
    const mesh = this;
    return __color_list(mesh, "color_attributes", __is_color, function (...args) {
      const [name, type, domain] = __attr_args("color_attributes", args, ["name", "type", "domain"]);
      return __host.attrnew(mesh.__h, __attr_name("color_attributes", name, undefined), __attr_choice("color_attributes", "type", type, __COLOR_TYPES), __attr_choice("color_attributes", "domain", domain, __COLOR_DOMAINS), false);
    });
  });
  /* The byte colours on face corners, by their old name. */
  __member(p, "vertex_colors", function () {
    const mesh = this;
    return __color_list(mesh, "vertex_colors", (row) => row[2] === "BYTE_COLOR" && row[1] === "CORNER", function (...args) {
      const [name] = __attr_args("vertex_colors", args, ["name", "do_init"]);
      return __host.attrnew(mesh.__h, __attr_name("vertex_colors", name, "Col"), "BYTE_COLOR", "CORNER", false);
    });
  });
  __method(p, "from_pydata", function (vertices, edges, faces) {
    const verts = vertices === undefined || vertices === null ? [] : vertices;
    const edge_list = edges === undefined || edges === null ? [] : edges;
    const face_list = faces === undefined || faces === null ? [] : faces;
    const co = new Float32Array(verts.length * 3);
    for (let i = 0; i < verts.length; i++) { const v = __unwrap(verts[i]); if (!v || v.length !== 3) { throw __pydata("vertices[" + i + "] must be [x, y, z]"); } co[i * 3] = v[0]; co[i * 3 + 1] = v[1]; co[i * 3 + 2] = v[2]; }
    const pairs = new Int32Array(edge_list.length * 2);
    for (let i = 0; i < edge_list.length; i++) { const e = edge_list[i]; if (!e || e.length !== 2) { throw __pydata("edges[" + i + "] must be [v0, v1]"); } pairs[i * 2] = e[0]; pairs[i * 2 + 1] = e[1]; }
    const sizes = new Int32Array(face_list.length); let total = 0;
    for (let i = 0; i < face_list.length; i++) { const f = face_list[i]; if (!f || f.length < 3) { throw __pydata("faces[" + i + "] needs at least three vertices"); } sizes[i] = f.length; total += f.length; }
    const corners = new Int32Array(total); let at = 0;
    for (let i = 0; i < face_list.length; i++) { const f = face_list[i]; for (let j = 0; j < f.length; j++) { corners[at++] = f[j]; } }
    __host.pydata(this.__h, co, corners, sizes, pairs);
  });
  __method(p, "update", function () {});
  __method(p, "validate", function () { return false; });
  __method(p, "shade_flat", function () { const n = this.polygons.length; if (n > 0) { this.polygons.foreach_set("use_smooth", new Uint8Array(n)); } });
  __method(p, "shade_smooth", function () { const n = this.polygons.length; if (n > 0) { this.polygons.foreach_set("use_smooth", new Uint8Array(n).fill(1)); } });
}
function __eval_ob(h) {
  const base = __wrap(h);
  const eo = Object.create(Object.getPrototypeOf(base));
  __hidden(eo, "__h", h);
  __hidden(eo, "__eval", true);
  __member(eo, "location", function () { return eo.matrix_world.to_translation(); });
  __member(eo, "dimensions", function () { return __custom_vec(3, "v", () => __host.obdim(h, true)); });
  __member(eo, "bound_box", function () { return __host.obbb(h, true); });
  __method(eo, "ray_cast", function (origin, direction, opts) { const dist = typeof opts === "number" ? opts : (opts && typeof opts === "object" ? opts.distance : undefined); const [hit, loc, nor, idx] = __host.obray(h, __unwrap(origin), __unwrap(direction), dist, true); return [hit, __Vector(loc), __Vector(nor), idx]; });
  return __host.hi(eo, __RG, __RS, __RD);
}
function __object_members(p) {
  __method(p, "select_set", function (state) { __host.sel(this.__h, !!state); });
  __method(p, "select_get", function () { return __host.selget(this.__h); });
  __method(p, "visible_get", function () { return !this.hide_viewport; });
  __method(p, "shape_key_add", function (opts, from_mix) {
    let name = "Key", mix = false;
    if (typeof opts === "string") { name = opts; if (typeof from_mix === "boolean") mix = from_mix; else if (from_mix && typeof from_mix === "object" && from_mix.from_mix !== undefined) mix = !!from_mix.from_mix; }
    else if (opts !== undefined && opts !== null && typeof opts === "object") { if (opts.name !== undefined) name = String(opts.name); if (opts.from_mix !== undefined) mix = !!opts.from_mix; }
    return __wrap(__host.skadd(this.__h, name, mix));
  });
  __method(p, "shape_key_remove", function (kb) { if (!kb || kb.__h === undefined) { throw __err(TypeError, "Object.shape_key_remove(key): expected a ShapeKey", "RNA_TYPE"); } __host.skrem(this.__h, __unwrap(kb)); });
  __method(p, "shape_key_clear", function () { __host.skclear(this.__h); });
  __member(p, "active_shape_key", function () { const d = this.data; if (!d || !d.shape_keys) return null; const blocks = d.shape_keys.key_blocks; return blocks.length === 0 ? null : blocks[Math.min(Math.max(this.active_shape_key_index || 0, 0), blocks.length - 1)]; });
  __member(p, "dimensions", function () { const ob = this, ev = !!this.__eval; return __custom_vec(3, "v", () => __host.obdim(ob.__h, ev), (target) => { const cur = __host.obdim(ob.__h, ev), sc = ob.scale.toArray(); ob.scale = [cur[0] > 1e-8 ? sc[0] * (target[0] / cur[0]) : sc[0], cur[1] > 1e-8 ? sc[1] * (target[1] / cur[1]) : sc[1], cur[2] > 1e-8 ? sc[2] * (target[2] / cur[2]) : sc[2]]; }); }, function (v) { const t = __unwrap(v), cur = __host.obdim(this.__h, !!this.__eval), sc = this.scale.toArray(); this.scale = [cur[0] > 1e-8 ? sc[0] * (t[0] / cur[0]) : sc[0], cur[1] > 1e-8 ? sc[1] * (t[1] / cur[1]) : sc[1], cur[2] > 1e-8 ? sc[2] * (t[2] / cur[2]) : sc[2]]; });
  __member(p, "bound_box", function () { return __host.obbb(this.__h, !!this.__eval); });
  __method(p, "evaluated_get", function () { return __eval_ob(this.__h); });
  __method(p, "ray_cast", function (origin, direction, opts) { const dist = typeof opts === "number" ? opts : (opts && typeof opts === "object" ? opts.distance : undefined); const [hit, loc, nor, idx] = __host.obray(this.__h, __unwrap(origin), __unwrap(direction), dist, !!this.__eval); return [hit, __Vector(loc), __Vector(nor), idx]; });
  __method(p, "property_overridable_library_set", function () { return true; });
  __method(p, "update_from_editmode", function () { return this.mode === "EDIT"; });
  __member(p, "users_collection", function () { const out = []; for (const c of __D.collections) { if (c.objects.values().includes(this)) { out.push(c); } } for (const s of __D.scenes) { const c = s.collection; if (c !== null && c.objects.values().includes(this)) { out.push(c); } } return out; });
  __member(p, "children_recursive", function () { const out = []; const walk = (parent) => { for (const child of parent.children) { out.push(child); walk(child); } }; walk(this); return out; });
  /* A slot holds a material or none; the object's slots are its data's. */
  __member(p, "material_slots", function () { const ob = this; return __host.mslots(ob.__h).map((e, i) => { const slot = {}; __member(slot, "material", function () { const now = __host.mslots(ob.__h)[i]; return now === null || now === undefined ? null : __wrap(now); }, function (m) { __host.msset(ob.__h, i, m === null ? null : m === undefined ? undefined : m.__h); }); __member(slot, "name", function () { const m = this.material; return m === null ? "" : m.name; }); __member(slot, "link", function () { return "DATA"; }); return slot; }); });
  __member(p, "active_material", function () { const slots = __host.mslots(this.__h); if (slots.length === 0) return null; const e = slots[Math.min(Math.max(__host.get(this.__h, "active_material_index") || 0, 0), slots.length - 1)]; return e === null || e === undefined ? null : __wrap(e); }, function (m) { const slots = __host.mslots(this.__h); const h = m === null ? null : m === undefined ? undefined : m.__h; if (slots.length === 0) { __host.msset(this.__h, null, h); return; } __host.msset(this.__h, Math.min(Math.max(__host.get(this.__h, "active_material_index") || 0, 0), slots.length - 1), h); });
}
function __scene_members(p) {
  __method(p, "frame_set", function (frame, opts) { const sub = opts !== null && typeof opts === "object" ? opts.subframe : opts; __host.frame(frame, sub === undefined ? 0 : sub); });
}
const __VL = new Map();
function __view_layer_members(p) {
  __method(p, "update", function () { __host.vlupdate(); });
  __member(p, "objects", function () {
    /* The scene's objects, with the layer's own members. The keyed lookups are a host object's:
       a plain object made over one would not have them. */
    const all = __C.scene.objects;
    let o = __VL.get(all.__h);
    if (o === undefined) {
      o = __host.hi(Object.getPrototypeOf(all), __CG, __CS, __CD);
      __hidden(o, "__h", all.__h);
      __member(o, "active", function () { return __wrap(__host.active()); }, function (ob) { if (ob === undefined) { throw __err(TypeError, "C.view_layer.objects.active = undefined: assign an object, or null for none", "RNA_VALUE"); } __host.setactive(ob === null ? null : __unwrap(ob)); });
      __member(o, "selected", function () { return this.filter((ob) => ob.select_get()); });
      __VL.set(all.__h, o);
    }
    return o;
  });
}
function __text_members(p) {
  __method(p, "as_string", function () { return __host.text(this.__h); });
  __method(p, "from_string", function (body) { __host.settext(this.__h, String(body)); });
  __method(p, "write", function (body) { __host.fnrefuse("Text", "write", true); __host.settext(this.__h, __host.text(this.__h) + String(body)); });
  __method(p, "clear", function () { __host.settext(this.__h, ""); });
}
function __camera_members(p) {
  /* Blender's Camera.view_frame: the frame's four corners at the display depth, top right
     first, then bottom right, bottom left and top left. */
  __method(p, "view_frame", function (opts) {
    const n = (v, d) => (typeof v === "number" ? v : d);
    const scene = opts !== undefined && opts !== null && opts.scene !== undefined && opts.scene !== null ? opts.scene : null;
    const fit = this.sensor_fit;
    let ax = 1, ay = 1;
    if (scene !== null) {
      const r = scene.render;
      const x = r.resolution_x * n(r.pixel_aspect_x, 1), y = r.resolution_y * n(r.pixel_aspect_y, 1);
      if (fit === "HORIZONTAL" || (fit !== "VERTICAL" && x > y)) { ay = y / x; } else { ax = x / y; }
    }
    const size = n(this.display_size, 1);
    let fx, fy, sx, sy, depth;
    if (this.type === "ORTHO") {
      const s = n(this.ortho_scale, 6);
      fx = 0.5 * s * ax; fy = 0.5 * s * ay; sx = n(this.shift_x, 0) * s; sy = n(this.shift_y, 0) * s; depth = -size;
    } else {
      const half = 0.5 * (fit === "VERTICAL" ? n(this.sensor_height, 24) : n(this.sensor_width, 36));
      const fac = size / 2;
      depth = (fac * n(this.lens, 50)) / -half; fx = fac * ax; fy = fac * ay; sx = n(this.shift_x, 0) * fac * 2; sy = n(this.shift_y, 0) * fac * 2;
    }
    return [[sx + fx, sy + fy], [sx + fx, sy - fy], [sx - fx, sy - fy], [sx - fx, sy + fy]].map((c) => __host.Vector([c[0], c[1], depth]));
  });
}
/* Data functions that read or write a file: none runs on this engine, and a program the
   .blend carries is told it may not call one. */
function __driver_var_members(p) {
  __member(p, "name", function () { return __host.drvvarname(this.__h); }, function (v) { __host.drvvarname(this.__h, String(v)); });
  __member(p, "type", function () { return __host.drvvartype(this.__h); }, function (v) { __host.drvvartype(this.__h, String(v)); });
  __member(p, "targets", function () {
    const vh = this.__h, n = __host.drvtgtlen(vh), list = [];
    for (let i = 0; i < n; i++) {
      const t = {};
      __member(t, "id", function () { return __wrap(__host.drvtgtid(vh, i)); }, function (v) { __host.drvtgtid(vh, i, v === null ? null : v === undefined ? undefined : v.__h); });
      __member(t, "id_type", function () { return __host.drvtgtprop(vh, i, "id_type"); }, function (v) { __host.drvtgtprop(vh, i, "id_type", String(v)); });
      __member(t, "data_path", function () { return __host.drvtgtpath(vh, i); }, function (v) { __host.drvtgtpath(vh, i, String(v)); });
      __member(t, "bone_target", function () { return __host.drvtgtbone(vh, i); }, function (v) { __host.drvtgtbone(vh, i, String(v)); });
      __member(t, "transform_type", function () { return __host.drvtgtprop(vh, i, "transform_type"); }, function (v) { __host.drvtgtprop(vh, i, "transform_type", String(v)); });
      __member(t, "transform_space", function () { return __host.drvtgtprop(vh, i, "transform_space"); }, function (v) { __host.drvtgtprop(vh, i, "transform_space", String(v)); });
      __member(t, "rotation_mode", function () { return __host.drvtgtprop(vh, i, "rotation_mode"); }, function (v) { __host.drvtgtprop(vh, i, "rotation_mode", String(v)); });
      __member(t, "context_property", function () { return __host.drvtgtprop(vh, i, "context_property"); }, function (v) { __host.drvtgtprop(vh, i, "context_property", String(v)); });
      list.push(t);
    }
    return list;
  });
}
function __fcurve_members(p) {
  __member(p, "driver", function () {
    const curve = this;
    if (__host.drvexpr(curve.__h) === null) return null;
    const driver = {};
    __member(driver, "type", function () { return __host.drvtype(curve.__h); }, function (v) { __host.drvtype(curve.__h, String(v)); });
    __member(driver, "expression", function () { return __host.drvexpr(curve.__h); }, function (text) { __host.drvexpr(curve.__h, String(text)); });
    __member(driver, "is_valid", function () { return __host.drvvalid(curve.__h); });
    __member(driver, "variables", function () {
      const list = __host.drvvars(curve.__h).map(__wrap);
      for (const v of list) { if (!(v.name in list)) __hidden(list, v.name, v); }
      __method(list, "get", function (k, d) { const found = typeof k === "number" ? list[k < 0 ? list.length + k : k] : list.find((v) => v.name === String(k)); return found === undefined ? (d === undefined ? null : d) : found; });
      __method(list, "new", function () { return __wrap(__host.drvvarnew(curve.__h)); });
      __method(list, "remove", function (v) { if (v === null || v === undefined || v.__h === undefined) { throw __err(TypeError, "ChannelDriver.variables.remove(v): expected a DriverVariable", "RNA_TYPE"); } __host.drvvarrem(v.__h); });
      return list;
    });
    return driver;
  });
  __member(p, "keyframe_points", function () {
    const curve = this, kp = {};
    __member(kp, "length", function () { return __host.fckplen(curve.__h); });
    __method(kp, "add", function (count) { __host.fckpadd(curve.__h, count === undefined ? 1 : count); });
    __method(kp, "foreach_get", function (attr, arr) { __host.fckpforeach(curve.__h, String(attr), arr, false, __column("foreach_get", arr)); });
    __method(kp, "foreach_set", function (attr, arr) { __host.fckpforeach(curve.__h, String(attr), arr, true, __column("foreach_set", arr)); });
    return __indexed_view(kp, () => __host.fckplen(curve.__h), (i) => {
      const pt = {};
      __member(pt, "co", function () { return __custom_vec(2, "v", () => __host.fckpget(curve.__h, i), (a) => __host.fckpset(curve.__h, i, a)); }, function (v) { __host.fckpset(curve.__h, i, __unwrap(v)); });
      return pt;
    });
  });
  __method(p, "update", function () { __host.fcupd(this.__h); });
}
function __action_members(p) {
  __method(p, "fcurve_ensure_for_datablock", function (datablock, data_path, opts) {
    if (datablock === null || datablock === undefined || datablock.__h === undefined) { throw __err(TypeError, "Action.fcurve_ensure_for_datablock: datablock is an ID", "RNA_TYPE"); }
    let index = 0;
    if (typeof opts === "number") index = opts;
    else if (opts !== null && typeof opts === "object" && opts.index !== undefined) index = opts.index;
    return __wrap(__host.actfc(this.__h, datablock.__h, String(data_path), index));
  });
}
function __nodetree_members(p) {
  __member(p, "interface", function () {
    const tree = this, iface = {};
    __member(iface, "items_tree", function () { return __host.ntitems(tree.__h); });
    __method(iface, "new_socket", function (name, opts) {
      let nm = name, o = opts === undefined || opts === null ? {} : opts;
      if (name !== null && typeof name === "object" && !Array.isArray(name)) { o = name; nm = o.name; }
      const in_out = o.in_out === undefined ? "INPUT" : String(o.in_out);
      const socket_type = o.socket_type === undefined ? "NodeSocketFloat" : String(o.socket_type);
      const description = o.description === undefined ? "" : String(o.description);
      return __host.ntsock(tree.__h, String(nm), in_out, socket_type, description);
    });
    return iface;
  });
}
function __image_members(p) {
  __method(p, "pack", function () { __host.imgpack(this.__h); });
  __method(p, "reload", function () { __host.imgreload(this.__h); });
  __method(p, "scale", function (w, h) { if (w !== null && typeof w === "object") { h = w.height; w = w.width; } __host.imgscale(this.__h, w, h); });
  __member(p, "packed_file", function () { return __host.imgpacked(this.__h); });
  __member(p, "size", function () { return __host.imgsize(this.__h); });
  __member(p, "is_dirty", function () { return __host.imgdirty(this.__h); });
  __member(p, "pixels", function () {
    const img = this, px = {};
    __member(px, "length", function () { return __host.imgpxlen(img.__h); });
    __method(px, "toArray", function () { const n = __host.imgpxlen(img.__h), a = new Float32Array(n); if (n > 0) __host.imgpx(img.__h, a, false, "Float32Array"); return Array.from(a); });
    __method(px, "slice", function (a, b) { return this.toArray().slice(a, b); });
    __method(px, Symbol.iterator, function () { return this.toArray()[Symbol.iterator](); });
    __method(px, "foreach_get", function (a, b) {
      const arr = b === undefined ? a : b;
      if (b !== undefined && a !== "pixels") { throw __err(TypeError, "Image.pixels.foreach_get: unexpected attribute '" + a + "'", "RNA_TYPE"); }
      if (arr instanceof Float32Array) { __host.imgpx(img.__h, arr, false, "Float32Array"); return; }
      throw new TypeError("foreach_get takes a Float32Array");
    });
    __method(px, "foreach_set", function (a, b) {
      const arr = b === undefined ? a : b;
      if (b !== undefined && a !== "pixels") { throw __err(TypeError, "Image.pixels.foreach_set: unexpected attribute '" + a + "'", "RNA_TYPE"); }
      const f32 = arr instanceof Float32Array ? arr : new Float32Array(arr);
      __host.imgpx(img.__h, f32, true, "Float32Array");
    });
    return __host.hi(px, function (k) {
      if (k === "then" || k === "toJSON") return undefined;
      const n = +k;
      if (!Number.isInteger(n) || String(n) !== String(k) || n < 0) return undefined;
      return __host.imgpxat(img.__h, n);
    }, function (k, v) {
      const n = +k;
      if (!Number.isInteger(n) || String(n) !== String(k) || n < 0) { throw __err(TypeError, "Image.pixels['" + k + "'] is not a pixel index", "RNA_TYPE"); }
      __host.imgpxset(img.__h, n, v);
    });
  }, function (v) {
    if (v === null || v === undefined || typeof v.length !== "number") { throw __err(TypeError, "Image.pixels = ...: expected an array or Float32Array of floats", "RNA_TYPE"); }
    const f32 = v instanceof Float32Array ? v : new Float32Array(v);
    __host.imgpx(this.__h, f32, true, "Float32Array");
  });
  __refused_members(p, "Image", ["save", "save_render", "unpack"]);
}
function __shapekey_members(p) {
  const make_data = function () {
    const kb = this, dp = {};
    __member(dp, "length", function () { return __host.sklen(kb.__h); });
    __method(dp, "foreach_get", function (attr, arr) { __host.skforeach(kb.__h, String(attr), arr, false, __column("foreach_get", arr)); });
    __method(dp, "foreach_set", function (attr, arr) { __host.skforeach(kb.__h, String(attr), arr, true, __column("foreach_set", arr)); });
    return __indexed_view(dp, () => __host.sklen(kb.__h), (i) => {
      const pt = {};
      __member(pt, "co", function () { return __custom_vec(3, "v", () => __host.skget(kb.__h, i), (a) => __host.skset(kb.__h, i, a)); }, function (v) { __host.skset(kb.__h, i, __unwrap(v)); });
      return pt;
    });
  };
  __member(p, "data", make_data);
  __member(p, "points", make_data);
}
function __vg_members(p) {
  __member(p, "index", function () { return __host.vgidx(this.__h); });
  __method(p, "add", function (index, weight, type) {
    let idx = index, w = weight, t = type;
    if (index !== null && typeof index === "object" && !Array.isArray(index) && !ArrayBuffer.isView(index)) { idx = index.index; w = index.weight; t = index.type; }
    __host.vgadd(this.__h, __unwrap(idx), w === undefined ? 1.0 : w, t === undefined ? "REPLACE" : String(t));
  });
  __method(p, "remove", function (index) {
    const idx = index !== null && typeof index === "object" && !Array.isArray(index) && !ArrayBuffer.isView(index) ? index.index : index;
    __host.vgrem(this.__h, __unwrap(idx));
  });
  __method(p, "weight", function (index) {
    const idx = index !== null && typeof index === "object" ? index.index : index;
    return __host.vgw(this.__h, idx);
  });
}
function __curves_attr_view(cv, attr_name, domain, width, prop_name) {
  const dp = {};
  __member(dp, "length", function () { return __host.cvlen(cv.__h, domain); });
  __method(dp, "foreach_get", function (attr, arr) { const f32 = arr instanceof Float32Array ? arr : null; if (!f32) { throw new TypeError("foreach_get takes a Float32Array"); } __host.cvforeach(cv.__h, attr_name, domain, width, f32, false, "Float32Array"); });
  __method(dp, "foreach_set", function (attr, arr) { const f32 = arr instanceof Float32Array ? arr : new Float32Array(arr); __host.cvforeach(cv.__h, attr_name, domain, width, f32, true, "Float32Array"); });
  return dp;
}
function __curves_members(p) {
  __method(p, "add_curves", function (sizes) {
    const arr = sizes !== null && typeof sizes === "object" && !Array.isArray(sizes) && !ArrayBuffer.isView(sizes) ? sizes.sizes : sizes;
    __host.cvadd(this.__h, __unwrap(arr));
  });
  __member(p, "position_data", function () { return __curves_attr_view(this, "position", "POINT", 3, "vector"); });
  __member(p, "attributes", function () {
    const cv = this, list = [];
    __method(list, "new", function (...args) {
      const [name, type, domain] = __attr_args("attributes", args, ["name", "type", "domain"]);
      const nm = __attr_name("attributes", name, undefined);
      const ty = __attr_choice("attributes", "type", type, ["FLOAT", "FLOAT2", "FLOAT_VECTOR", "FLOAT_COLOR"]);
      const dom = __attr_choice("attributes", "domain", domain, ["POINT", "CURVE"]);
      const width = { FLOAT: 1, FLOAT2: 2, FLOAT_VECTOR: 3, FLOAT_COLOR: 4 }[ty];
      __host.cvattrnew(cv.__h, nm, ty, dom);
      return { name: nm, domain: dom, data_type: ty, data: __curves_attr_view(cv, nm, dom, width, width === 1 ? "value" : "vector") };
    });
    return list;
  });
}
function __strip_members(p) {
  __method(p, "channelbag", function (slot) {
    const bags = this.channelbags;
    if (!bags || bags.length === 0) return null;
    return bags[0];
  });
}
const __EBC = new Map();
const __EBP = {};
__hidden(__EBP, "__type", "EditBone");
__method(__EBP, "toString", function () { return "<EditBone>"; });
__member(__EBP, "name", function () { return __host.get(this.__h, "name"); }, function (v) { __host.set(this.__h, "name", String(v)); });
__member(__EBP, "head", function () { return __custom_vec(3, "v", () => __host.ebget(this.__h, "head"), (a) => __host.ebset(this.__h, "head", a)); }, function (v) { __host.ebset(this.__h, "head", __unwrap(v)); });
__member(__EBP, "tail", function () { return __custom_vec(3, "v", () => __host.ebget(this.__h, "tail"), (a) => __host.ebset(this.__h, "tail", a)); }, function (v) { __host.ebset(this.__h, "tail", __unwrap(v)); });
__member(__EBP, "roll", function () { return __host.ebget(this.__h, "roll"); }, function (v) { __host.ebset(this.__h, "roll", v); });
__member(__EBP, "length", function () { return __host.ebget(this.__h, "length"); }, function (v) { __host.ebset(this.__h, "length", v); });
__member(__EBP, "use_connect", function () { return __host.ebget(this.__h, "use_connect"); }, function (v) { __host.ebset(this.__h, "use_connect", !!v); });
__member(__EBP, "use_deform", function () { return __host.ebget(this.__h, "use_deform"); }, function (v) { __host.ebset(this.__h, "use_deform", !!v); });
__member(__EBP, "parent", function () { return __wrap_eb(__host.ebget(this.__h, "parent")); }, function (v) { __host.ebset(this.__h, "parent", v === null ? null : __unwrap(v)); });
function __wrap_eb(h) {
  if (h === null || h === undefined || h < 0) return null;
  const known = __EBC.get(h); if (known !== undefined) return known;
  __host.info(h);
  const o = Object.create(__EBP);
  __hidden(o, "__h", h);
  __EBC.set(h, o);
  return o;
}
function __eb_install(coll) {
  __method(coll, "get", function (k, d) { const e = typeof k === "number" ? __host.at(this.__h, k) : __host.key(this.__h, String(k)); return e < 0 ? (d === undefined ? null : d) : __wrap_eb(e); });
  __method(coll, "values", function () { return __host.items(this.__h).map(__wrap_eb); });
  __method(coll, "new", function (name) { return __wrap_eb(__host.make(this.__h, name)); });
}
function __nodes_install(coll) {
  __member(coll, "active", function () { const h = __host.ntact(this.__h); return h < 0 ? null : __wrap(h); }, function (node) { __host.ntact(this.__h, node === null ? null : __unwrap(node)); });
}
function __vgs_install(coll) {
  __member(coll, "active_index", function () { return __host.vgact(this.__h); }, function (i) { __host.vgact(this.__h, i); });
  __member(coll, "active", function () { const i = __host.vgact(this.__h); return i < 0 ? null : this.get(i); }, function (vg) { if (vg && vg.__h !== undefined) __host.vgact(this.__h, vg.index); });
}
function __fcurves_install(coll) {
  __method(coll, "find", function (data_path, opts) {
    if (typeof data_path === "function") return this.values().find(data_path);
    const p = String(data_path);
    let idx = 0;
    if (typeof opts === "number") idx = opts;
    else if (opts !== null && typeof opts === "object" && opts.index !== undefined) idx = opts.index;
    return this.values().find((fc) => fc.data_path === p && fc.array_index === idx) || null;
  });
}
function __img_install(images) {
  __method(images, "load", function (filepath, opts) {
    if (typeof filepath !== "string") { throw __err(TypeError, "D.images.load(filepath, options): filepath is a string", "RNA_TYPE"); }
    const check = opts !== null && typeof opts === "object" && opts.check_existing === true;
    return __wrap(__host.imgload(filepath, check));
  });
}
function __font_install(fonts) {
  __method(fonts, "load", function (filepath, opts) {
    if (typeof filepath !== "string") { throw __err(TypeError, "D.fonts.load(filepath, options): filepath is a string", "RNA_TYPE"); }
    const check = opts !== null && typeof opts === "object" && opts.check_existing === true;
    return __wrap(__host.fontload(filepath, check));
  });
}
function __refused_members(p, type, names) { for (const name of names) { __method(p, name, function () { __host.fnrefuse(type, name); }); } }
const __PROTOS = new Map();
function __proto(type) {
  let p = __PROTOS.get(type); if (p !== undefined) return p;
  p = Object.create(__SB);
  __hidden(p, "__type", type);
  if (__SUBS[type] !== undefined) __hidden(p, "__subs", __SUBS[type]);
  if (type === "Mesh") __mesh_members(p);
  else if (type === "Object") __object_members(p);
  else if (type === "Scene") __scene_members(p);
  else if (type === "ViewLayer") __view_layer_members(p);
  else if (type === "Text") __text_members(p);
  else if (type === "Camera") __camera_members(p);
  else if (type === "FCurve") __fcurve_members(p);
  else if (type === "DriverVariable") __driver_var_members(p);
  else if (type === "Action") __action_members(p);
  else if (type === "ActionStrip") __strip_members(p);
  else if (type === "NodeTree" || type === "ShaderNodeTree" || type === "CompositorNodeTree" || type === "GeometryNodeTree") __nodetree_members(p);
  else if (type === "ShapeKey") __shapekey_members(p);
  else if (type === "VertexGroup") __vg_members(p);
  else if (type === "Curves") __curves_members(p);
  else if (type === "Image") __image_members(p);
  else if (type === "Library") __refused_members(p, type, ["reload", "unpack"]);
  __PROTOS.set(type, p); return p;
}

/* ---- collections ---- */
const __CG = function (k) { if (k === "then" || k === "toJSON") return undefined; const n = +k; const e = Number.isInteger(n) && String(n) === k ? __host.at(this.__h, n) : __host.key(this.__h, k); return e < 0 ? undefined : (this.__eb ? __wrap_eb(e) : __wrap(e)); };
const __CS = function (k) { throw __err(TypeError, this.__type + "['" + k + "'] = ...: collections are changed through their functions (new, link, remove, ...)", "RNA_TYPE"); };
const __CD = function (k) { throw __err(TypeError, this.__type + "['" + k + "']: collections are changed through their functions (remove, unlink, ...)", "RNA_TYPE"); };
const __CB = {};
__member(__CB, "length", function () { return __host.len(this.__h); });
__method(__CB, "get", function (k, d) { const e = typeof k === "number" ? __host.at(this.__h, k) : __host.key(this.__h, String(k)); return e < 0 ? (d === undefined ? null : d) : __wrap(e); });
__method(__CB, "at", function (i) { return this.get(i); });
__method(__CB, "values", function () { return __host.items(this.__h).map(__wrap); });
__method(__CB, "keys", function () { const out = []; for (const o of this.values()) { const k = o.name; if (k !== undefined && k !== null) { out.push(k); } } return out; });
__method(__CB, "items", function () { return this.values().map((o, i) => { const k = o.name; return [k === undefined || k === null ? i : k, o]; }); });
__method(__CB, Symbol.iterator, function () { return this.values()[Symbol.iterator](); });
__method(__CB, "forEach", function (f) { this.values().forEach(f); });
__method(__CB, "map", function (f) { return this.values().map(f); });
__method(__CB, "filter", function (f) { return this.values().filter(f); });
__method(__CB, "find", function (f) { if (typeof f === "function") { return this.values().find(f); } return this.values().findIndex((o) => o.name === f); });
__method(__CB, "new", function (...args) { return __wrap(__host.make(this.__h, ...args.map(__unwrap))); });
__method(__CB, "remove", function (item) { if (item === null || item === undefined || item.__h === undefined) { throw __err(TypeError, this.__type + ".remove(item): item is a member of the collection", "RNA_TYPE"); } __host.remove(this.__h, __unwrap(item)); });
__method(__CB, "clear", function () { __host.collclear(this.__h); });
__method(__CB, "link", function (item) { if (item === null || item === undefined || item.__h === undefined) { throw __err(TypeError, this.__type + ".link(item): item is a data-block", "RNA_TYPE"); } __host.link(this.__h, __unwrap(item)); });
__method(__CB, "append", function (item) { if (item === null || item === undefined || item.__h === undefined) { throw __err(TypeError, this.__type + ".append(item): item is a data-block", "RNA_TYPE"); } __host.link(this.__h, __unwrap(item)); });
__method(__CB, "unlink", function (item) { if (item === null || item === undefined || item.__h === undefined) { throw __err(TypeError, this.__type + ".unlink(item): item is a data-block", "RNA_TYPE"); } __host.unlink(this.__h, __unwrap(item)); });
__method(__CB, "load", function () { __host.fnrefuse(this.__type, "load"); });
__method(__CB, "write", function () { __host.fnrefuse(this.__type, "write"); });
__method(__CB, "toString", function () { return "<" + this.__type + ">"; });

/* ---- wrappers ---- */
const __WC = new Map();
function __wrap(h) {
  if (h === null || h === undefined || h < 0) return null;
  const known = __WC.get(h); if (known !== undefined) return known;
  const info = __host.info(h);
  let o;
  if (info.k === "coll") {
    const p = Object.create(__CB); __hidden(p, "__type", info.t);
    if (info.of === "edit_bones") { __hidden(p, "__eb", true); }
    if (info.of === "nodes") { __nodes_install(p); }
    else if (info.of === "vertex_groups") { __vgs_install(p); }
    else if (info.of === "fcurves") { __fcurves_install(p); }
    o = __host.hi(p, __CG, __CS, __CD);
    if (info.of === "Library") { __lib_install(o); }
    else if (info.of === "Image") { __img_install(o); }
    else if (info.of === "Font") { __font_install(o); }
    else if (info.of === "edit_bones") { __eb_install(o); }
  }
  else if (info.k === "rec") { o = __host.hi(__proto(info.t), __RG, __RS, __RD); }
  else { throw new TypeError("not a data-block handle"); }
  __hidden(o, "__h", h); __WC.set(h, o); return o;
}
__host.global("__wrap", __wrap);

/* ---- D and C ---- */
const __DH = __host.root(0);
const __CH = __host.root(1);
const __DP = {};
__method(__DP, "orphans_purge", function (opts) {
  const o = opts === undefined || opts === null ? {} : opts;
  const do_local = o.do_local_ids === undefined ? true : !!o.do_local_ids;
  const do_linked = o.do_linked_ids === undefined ? true : !!o.do_linked_ids;
  const do_rec = o.do_recursive === undefined ? false : !!o.do_recursive;
  return __host.purge(do_local, do_linked, do_rec);
});
const __D = __host.hi(__DP, function (k) {
  if (k === "then" || k === "toJSON") return undefined;
  const r = __host.get(__DH, k);
  return r === undefined ? undefined : __out(__DH, k, r);
}, function (k) { throw __err(TypeError, "bpy.data." + k + " is read-only; change data through its collections (D.objects.new, D.objects.remove, ...)", "RNA_READ_ONLY"); });
const __depsgraph = { update() { __host.vlupdate(); } };
/* C's members are getters on its prototype, so a context an operator makes over C (a context
   override) reads them too. */
const __CP = {};
function __cmember(k, get) { __member(__CP, k, get, function () { throw __err(TypeError, "bpy.context." + k + " is read-only; make an object active with C.view_layer.objects.active = ob", "RNA_READ_ONLY"); }); }
for (const k of ["scene", "view_layer", "tool_settings", "object", "active_object", "collection"]) { __cmember(k, function () { const r = __host.get(__CH, k); return r === undefined ? undefined : __out(__CH, k, r); }); }
__cmember("blend_data", function () { return __D; });
__cmember("mode", function () { return __host.get(__CH, "mode"); });
__cmember("selected_objects", function () { return __wrap(__host.get(__CH, "selected_objects").__r).values(); });
__cmember("selected_editable_objects", function () { return __wrap(__host.get(__CH, "selected_objects").__r).values().filter((ob) => ob.library === null); });
for (const k of ["visible_objects", "selectable_objects", "editable_objects"]) { __cmember(k, function () { return __C.scene.objects.filter((ob) => !ob.hide_viewport && (k !== "editable_objects" || ob.library === null)); }); }
__method(__CP, "evaluated_depsgraph_get", function () { __host.vlupdate(); return __depsgraph; });
const __C = __host.hi(__CP, function (k) { return undefined; }, function (k) { throw __err(TypeError, "bpy.context." + k + " is read-only; make an object active with C.view_layer.objects.active = ob", "RNA_READ_ONLY"); });

/* ---- D.libraries.load ---- */
const __LIBFLAGS = ["link", "override", "relative", "assets_only", "reuse_local"];
const __LIBLIST = ["assets_only", "types"];
function __libcall(op, params) { return JSON.parse(__host.lib(op, JSON.stringify(params))); }
function __libnothing(given) { return __err(TypeError, "D.libraries.load(path, {" + Object.keys(given).join(", ") + "}): nothing to load. Name data-blocks per bpy.data collection, e.g. {collections: ['Hero'], objects: ['Prop'], materials: ['Skin']}, or call D.libraries.load(path) without options to list the library", "RNA_TYPE"); }
function __libload(path, options) {
  if (typeof path !== "string") { throw __err(TypeError, "D.libraries.load(path, options): path is a string", "RNA_TYPE"); }
  const bare = options === undefined || options === null;
  const given = bare ? {} : options;
  const flags = {}; const datablocks = {}; let listingTypes = [];
  for (const key of Object.keys(given)) {
    if (key === "types") { listingTypes = Array.isArray(given[key]) ? given[key] : []; }
    else if (__LIBFLAGS.includes(key)) { flags[key] = given[key]; }
    else { datablocks[key] = given[key]; }
  }
  const types = Object.keys(datablocks);
  const keys = Object.keys(given);
  if (types.length === 0) {
    if (!bare && !(keys.length > 0 && keys.every((key) => __LIBLIST.includes(key)))) { throw __libnothing(given); }
    const listed = __libcall("list", { path: path, assets_only: flags.assets_only === true, types: listingTypes });
    const out = { path: listed.path, version: listed.version, assets: listed.assets };
    for (const type of Object.keys(listed.datablocks)) { out[type] = listed.datablocks[type]; }
    return out;
  }
  if (types.every((type) => Array.isArray(datablocks[type]) && datablocks[type].length === 0)) { throw __libnothing(given); }
  const got = __libcall("load", Object.assign({ path: path, datablocks: datablocks }, flags));
  const out = { path: got.path, link: got.link, override: got.override, shadowed: got.shadowed, libraries: got.libraries };
  if (got.not_in_scene !== undefined && got.not_in_scene.length > 0) { out.not_in_scene = got.not_in_scene; }
  /* A linked data-block keeps its name beside a local one of that name: pick by library. */
  const linked = got.link === true && got.override !== true;
  /* The library this load read, among the document's: two libraries may each hold a name. */
  const at = Array.isArray(got.libraries) ? got.libraries.indexOf(got.path) : -1;
  const from = linked && at >= 0 ? __D.libraries.values()[at] : undefined;
  for (const type of Object.keys(got.datablocks)) {
    const list = __D[type];
    out[type] = got.datablocks[type].map((name) => {
      if (list === undefined) return name;
      const found = list.values().filter((id) => id.name === name && (id.library !== null) === linked);
      const mine = from === undefined ? [] : found.filter((id) => id.library === from);
      if (mine.length > 0) return mine[mine.length - 1];
      return found.length === 0 ? list.get(name) : found[found.length - 1];
    });
  }
  return out;
}
function __lib_install(libraries) { __method(libraries, "load", __libload); __method(libraries, "write", function () { __host.fnrefuse("BlendDataLibraries", "write"); }); }

/* ---- bpy.ops ---- */
const __OM = new Map();
function __nm(v) { return v !== null && typeof v === "object" && v.__h !== undefined ? v.name : Array.isArray(v) ? v.map(__nm) : __unwrap(v); }
function __opargs(what, o) { if (o === undefined || o === null) return {}; if (typeof o !== "object" || Array.isArray(o) || o.__h !== undefined) { throw __err(TypeError, "bpy.ops: " + what + " is an object of named values", "RNA_TYPE"); } return o; }
/* A number with no JSON would reach the operator as null, and null as its default. */
function __finite(k, v) { if (typeof v === "number" && !Number.isFinite(v)) { throw __err(TypeError, "bpy.ops: '" + k + "' is not a finite number", "RNA_VALUE"); } return v; }
function __names(o) { o = __opargs("the arguments", o); const r = {}; for (const k of Object.keys(o)) { if (o[k] !== undefined) { r[k] = __nm(o[k]); } } return JSON.stringify(r, __finite); }
/* A context override names its objects by what they are, not by a name another may share. */
function __ov(v) { return v !== null && typeof v === "object" && v.__h !== undefined ? { __r: v.__h } : Array.isArray(v) ? v.map(__ov) : v; }
function __over(o) { o = __opargs("the context override", o); const r = {}; for (const k of Object.keys(o)) { r[k] = __ov(o[k]); } return JSON.stringify(r, __finite); }
function __opwarn(id) { try { const w = __blops_take_warnings(); if (w.length) { __host.warn(id, JSON.stringify(w)); for (let i = 0; i < w.length; i++) { __blops_report_warning(w[i]); } } } catch (e) {} }
function __opfn(id) {
  const f = function (kw, override) {
    if (!__host.hasop(id) && __blops_has(id)) {
      /* The run's policy has its say before the body runs, as it has for a host operator. The
         body itself reaches the document only through D and C, whose host functions hold the
         boundary whatever a program does to this check. */
      __host.opcheck(id, __names(kw));
      /* An operator that fails leaves nothing of itself, as a host operator does. */
      __host.opbegin();
      let done = false;
      try { const out = __blops_call(id, __C, __D, kw === undefined ? {} : kw, override); done = true; return out; } finally { __host.opend(done); __opwarn(id); }
    }
    return __host.op(id, __names(kw), override === undefined || override === null ? null : __over(override));
  };
  f.poll = function (override) {
    if (!__host.hasop(id) && __blops_has(id)) { try { __host.opcheck(id, null, true); } catch (e) { return false; } return __blops_poll(id, __C, __D, override === undefined ? null : override); }
    return __host.op(id, null, null);
  };
  return f;
}
/* The operator table as a program imports it ("bl_ops"): call and poll ask the run's policy and
   keep a failed operator's changes out of the document, as bpy.ops does. */
function __table_call(id, context, data, kw, override) {
  if (!__blops_has(id)) { return __blops_call(id, context, data, kw, override); }
  __host.opcheck(id, __names(kw));
  __host.opbegin();
  let done = false;
  try { const out = __blops_call(id, context === undefined || context === null ? __C : context, data === undefined || data === null ? __D : data, kw === undefined || kw === null ? {} : kw, override); done = true; return out; } finally { __host.opend(done); __opwarn(id); }
}
function __table_poll(id, context, data, override) {
  if (__blops_has(id)) { try { __host.opcheck(id, null, true); } catch (e) { return false; } }
  return __blops_poll(id, context === undefined || context === null ? __C : context, data === undefined || data === null ? __D : data, override === undefined ? null : override);
}
function __opmod(m) { let o = __OM.get(m); if (o === undefined) { const fns = new Map(); o = __host.hi(Object.prototype, function (n) { if (n === "then" || n === "toJSON") return undefined; let f = fns.get(n); if (f === undefined) { f = __opfn(m + "." + n); fns.set(n, f); } return f; }, undefined); __OM.set(m, o); } return o; }
const __ops = __host.hi(Object.prototype, function (m) { return m === "then" || m === "toJSON" ? undefined : __opmod(m); }, undefined);

/* ---- bpy.path ---- */
function __path_error(message) { return __err(TypeError, message, "RNA_TYPE"); }
function __path_str(fn, name, value) { if (typeof value !== "string") { throw __path_error("bpy.path." + fn + "(): " + name + " must be a string"); } return value; }
function __slashes(p) { return __host.windows ? p.replace(/\\/g, "/") : p; }
function __native(p) { return __host.windows ? p.replace(/\//g, "\\") : p; }
function __path_split(p) { p = __slashes(p); const i = p.lastIndexOf("/") + 1; const head = p.slice(0, i); return [head !== "" && !/^\/+$/.test(head) ? head.replace(/\/+$/, "") : head, p.slice(i)]; }
function __path_join(a, b) { if (b.startsWith("/")) { return b; } return a === "" || a.endsWith("/") ? a + b : a + "/" + b; }
function __path_norm(p) { p = __slashes(p); if (p === "") { return "."; } const root = p.startsWith("///") ? "/" : p.startsWith("//") ? "//" : p.startsWith("/") ? "/" : ""; const comps = []; for (const comp of p.slice(root.length).split("/")) { if (comp === "" || comp === ".") { continue; } if (comp !== ".." || (root === "" && comps.length === 0) || (comps.length > 0 && comps[comps.length - 1] === "..")) { comps.push(comp); } else if (comps.length > 0) { comps.pop(); } } return root + comps.join("/") || "."; }
function __path_splitext(p) { const sep = p.lastIndexOf("/"); const dot = p.lastIndexOf("."); if (dot > sep) { for (let i = sep + 1; i < dot; i++) { if (p.charAt(i) !== ".") { return [p.slice(0, dot), p.slice(dot)]; } } } return [p, ""]; }
function __path_abs(p) { p = __slashes(p); return __path_norm(p.startsWith("/") || /^[a-zA-Z]:\//.test(p) ? p : __path_join(__slashes(__host.cwd()), p)); }
function __path_relative(path, start) {
  if (path === "") { throw __path_error("bpy.path.relpath(): no path specified"); }
  const from = __path_abs(start).split("/").filter((c) => c !== "");
  const to = __path_abs(path).split("/").filter((c) => c !== "");
  let i = 0;
  while (i < from.length && i < to.length && from[i] === to[i]) { i++; }
  const parts = [];
  for (let n = i; n < from.length; n++) { parts.push(".."); }
  for (let n = i; n < to.length; n++) { parts.push(to[n]); }
  return parts.length === 0 ? "." : __native(parts.join("/"));
}
const __PATH_DIRTY = /[\u0000-\u002c\u002e\u002f\u003a-\u0040\u005b-\u005e\u0060\u007b-\u00fe]/g;
const __path = {
  abspath(path, opts) {
    const o = opts === undefined || opts === null ? {} : opts;
    path = __path_str("abspath", "path", path);
    if (path.slice(0, 2) !== "//") { return path; }
    /* A path a library stores is relative to the library's own file. */
    const lib = o.library === undefined || o.library === null ? null : __path.abspath(String(o.library.filepath));
    const start = lib !== null ? __path_split(lib)[0] : o.start === undefined || o.start === null ? __path_split(__D.filepath)[0] : __path_str("abspath", "start", o.start);
    const tail = __slashes(path.slice(2)).replace(/^\/+/, "");
    return start === "" ? tail : __native(__path_join(__slashes(start), tail));
  },
  relpath(path, opts) {
    const o = opts === undefined || opts === null ? {} : opts;
    path = __path_str("relpath", "path", path);
    if (path.slice(0, 2) === "//") { return path; }
    const start = o.start === undefined || o.start === null ? __path_split(__D.filepath)[0] : __path_str("relpath", "start", o.start);
    return "//" + __path_relative(path, start);
  },
  basename(path) { path = __path_str("basename", "path", path); return __path_split(path.slice(0, 2) === "//" ? path.slice(2) : path)[1]; },
  clean_name(name, opts) { const o = opts === undefined || opts === null ? {} : opts; name = __path_str("clean_name", "name", name); const replace = o.replace === undefined ? "_" : o.replace; return name.replace(__PATH_DIRTY, () => replace); },
  display_name_from_filepath(name) { name = __path_str("display_name_from_filepath", "name", name); return __path_splitext(__path_split(name)[1])[0]; },
  ensure_ext(filepath, ext, opts) { const o = opts === undefined || opts === null ? {} : opts; filepath = __path_str("ensure_ext", "filepath", filepath); ext = __path_str("ensure_ext", "ext", ext); const tail = filepath.slice(-ext.length); return (o.case_sensitive ? tail.endsWith(ext) : tail.toLowerCase().endsWith(ext.toLowerCase())) ? filepath : filepath + ext; },
  is_subdir(path, directory) { path = __path_norm(__path_str("is_subdir", "path", path)); directory = __path_norm(__path_str("is_subdir", "directory", directory)); return path.length > directory.length && path.startsWith(directory.replace(/\/+$/, "") + "/"); },
  native_pathsep(path) { path = __path_str("native_pathsep", "path", path); if (!__host.windows) { return path.replace(/\\/g, "/"); } return path.startsWith("//") ? "//" + __native(path.slice(2)) : __native(path); },
};

/* The native operators' bodies reach bpy through this one handle. */
__blops_bind({ data: __D, context: __C, ops: __ops, get path() { return __path; } });
const __app = Object.freeze({ version: Object.freeze([5, 3, 0]), version_string: "5.3.0", background: true, autoexec: false });
export { __D as data, __C as context, __ops as ops, __path as path, __table_call, __table_poll };
export default Object.freeze({ data: __D, context: __C, ops: __ops, path: __path, app: __app });

/* fs: reading a member it does not have throws a TypeError naming its methods, at the read. */
{ const __ba_fs = __host.hi(Object.prototype, function (k) { if (k === "then" || k === "toJSON") return undefined; throw new TypeError("fs has no member '" + k + "': its methods are " + Object.keys(this).map((m) => "fs." + m).join(", ") + (/append/i.test(String(k)) ? "; append: fs.write(p, (fs.exists(p) ? fs.read(p) : '') + text)" : "")); }); for (const k of Object.keys(fs)) Object.defineProperty(__ba_fs, k, { value: fs[k], enumerable: true }); __host.global("fs", __ba_fs); }