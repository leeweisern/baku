// Included inside the VM's private bpy closure. Collections hold only plain
// RNA records. No vertex buffers cross into JS unless a script asks for them.
const unsupported = path => __call("unsupported", {path});
const closed = (path,fields,read,write) => {
    const reject = key => unsupported(path+"."+key);
    return __items(fields, (key,computed) => {
        if(typeof key==="symbol" || key==="then" || key==="toJSON") return undefined;
        return read ? read(key,computed) : reject(key);
    }, write || reject, reject);
};
// A write to an existing, frozen JS field may be silently ignored. Use
// setters so replacing a read-only bpy namespace poisons even caught writes.
const group = (path,fields) => {
    for(const key of Object.keys(fields)){
        const d=Object.getOwnPropertyDescriptor(fields,key);
        if(!d.set)Object.defineProperty(fields,key,{
            get:d.get || (()=>d.value),
            set:()=>unsupported(path+"."+key),
            enumerable:true
        });
    }
    return closed(path,Object.freeze(fields));
};
const check = (path,opts,keys) => {
    for(const k of Object.keys(opts)) if(!keys.includes(k)) unsupported(path+"."+k);
};
const list = (path,items,wrap,methods={}) => {
    const get = key => {
        const a=items();
        const r = typeof key==="number" || /^-?\d+$/.test(key)
            ? a[Number(key)<0 ? a.length+Number(key) : Number(key)]
            : a.find(x=>x.name===key);
        return r==null ? null : wrap(r);
    };
    const all = () => items().map(x=>wrap(x));
    return closed(path,{
        get length(){return items().length;}, get, values:all,
        keys:()=>items().map(x=>x.name), [Symbol.iterator](){return all()[Symbol.iterator]();},
        ...methods
    },key=>get(key) ?? unsupported(path+"."+key));
};
const unique = (items,name) => {
    if(!name || typeof name!=="string" || name.length>=64 || name.includes("\0")) throw new TypeError("name required");
    let n=name;
    const used=new Set(items.map(o=>o.name));
    for(let i=1;used.has(n);i++) n=name+"."+String(i).padStart(3,"0");
    return n;
};
const initial = () => ({
    active:null,objects:[],meshes:[],fonts:[],materials:[],worlds:[],lights:[],cameras:[],
    images:[],curves:[],poses:{},collections:[{name:"Collection",children:[]}],
    scene:{frame_current:1,frame_start:1,frame_end:250,camera:null,world:null,
        render:{engine:"CYCLES",resolution_x:1920,resolution_y:1080,resolution_percentage:100,
            fps:24,fps_base:1,filepath:"",film_transparent:false,dither_intensity:1,image_settings:{file_format:"PNG",color_mode:"RGBA"}},
        cycles:{samples:64,device:"CPU",use_denoising:true,max_bounces:12,use_adaptive_sampling:true,adaptive_threshold:0.01,adaptive_min_samples:0},
        view_settings:{view_transform:"Standard",look:"None",exposure:0,gamma:1}}
});
const snapshot=__call("studio.read",{});
let state=snapshot.state || initial(), dirty=false;
const changed=()=>{dirty=true;};
// Consecutive differences on the same unchanged mesh are equivalent to one
// difference by their union. Keep the intermediate in manifold precision,
// bounded by the same triangle and cutter limits as mesh.boolean.
let pending=null;
function drain() {
    if(!pending)return;
    const p=pending;
    pending=null;
    __call("studio.boolean",p);
}
function booleanApply(name,m) {
    if(!["OBJECT","COLLECTION"].includes(m.operand_type) || !["FAST","EXACT","MANIFOLD"].includes(m.solver))
        return unsupported("BooleanModifier solver or operand");
    const operation=m.operation.toLowerCase();
    const cutters=m.operand_type==="COLLECTION"
        ? state.objects.filter(o=>o.type==="MESH" && o.collections.includes(m.collection) && o.name!==name).map(o=>o.name)
        : [m.object];
    if(!cutters.length || cutters.some(n=>!n || n===name))return unsupported("BOOLEAN: missing operand");
    if(pending && pending.base===name && operation==="difference" && pending.cutters.length+cutters.length<=4096) {
        pending.cutters.push(...cutters);
        return;
    }
    __flush();
    pending={base:name,operation,cutters};
    if(operation!=="difference")drain();
}
const __flush=()=>{
    if(dirty) {
        __call("studio.sync",state);
        dirty=false;
    }
    drain();
};
const call=(cmd,p)=>{
    if(cmd==="studio.apply" && p.modifier.type==="BOOLEAN")return booleanApply(p.object,p.modifier);
    if(pending && cmd!=="object.get")drain();
    if(cmd==="studio.apply" || cmd==="mesh.inspect" || cmd==="mesh.boolean" ||
       cmd==="object.join" || cmd==="studio.transform_apply" || cmd==="studio.duplicate" ||
       cmd==="studio.stats" || cmd==="studio.triangles" || cmd==="studio.vertex" || cmd==="session.save" || cmd==="export.glb") __flush();
    return __call(cmd,p);
};
const find=(array,name)=>array.find(r=>r.name===name);
const arrayOf=value=>Array.from(value);
const bag=(path,record,extra={})=>closed(path,extra,key=>{
    if(!Object.hasOwn(record,key)) return unsupported(path+"."+key);
    const v=record[key];
    return v && typeof v==="object" && !Array.isArray(v) ? bag(path+"."+key,v) : v;
},(key,value)=>{
    if(!Object.hasOwn(record,key)) return unsupported(path+"."+key);
    record[key]=Array.isArray(record[key]) ? arrayOf(value) : value;
    changed();
});
const identity=()=>({location:[0,0,0],rotation:[0,0,0],scale:[1,1,1]});
function recordFor(name,type,data,transform={},linked=true) {
    const rec={name,type,data,linked,selected:false,material:null,modifiers:[],
        collections:linked ? ["Collection"] : [],smooth:false,...identity(),...transform};
    state.objects.push(rec);
    return rec;
}
function registerMesh(name) {
    const info=call("object.get",{object:name});
    const data=unique(state.meshes,name);
    state.meshes.push({name:data});
    const o=recordFor(name,"MESH",data,info.transform);
    o.material=info.material;
    return o;
}
function selectOnly(o) {
    for(const r of state.objects) r.selected=r===o;
    state.active=o?.name ?? null;
    changed();
}
function live(o,key,T) {
    const read=()=>T===Quaternion?Euler(o.rotation).to_quaternion().q:new Float32Array(o[key]);
    const write=a=>{
        drain();
        o[key]=T===Quaternion?Quaternion(a).to_euler().toArray():Array.from(a);
        changed();
    };
    const v=__own(Object.create(T.prototype),T===Quaternion?"q":"v",read,write);
    if(T===Euler) v.order="XYZ";
    if(T!==Vector){
        const axes=T===Quaternion?["w","x","y","z"]:["x","y","z"];
        for (const [i,axis] of axes.entries()) {
            const d={get:()=>read()[i],set:x=>{const a=read();a[i]=x;write(a);}};
            Object.defineProperty(v,i,d);
            Object.defineProperty(v,axis,d);
        }
        for(const method of T===Euler?["rotate","rotate_axis"]:["normalize"]){
            v[method]=(...args)=>{
                const value=T(read());value[method](...args);write(value.toArray());return v;
            };
        }
    }
    return v;
}
const wrappers=new Map();
function wrap(record,make) {
    if (!record) return null;
    if(!wrappers.has(record)) wrappers.set(record,make(record));
    return wrappers.get(record);
}
const byName=name=>object(find(state.objects,name));
const active=()=>byName(state.active);
const selected=()=>state.objects.filter(r=>r.linked && r.selected).map(object);
function materialSlots(o) {
    return list("bpy.types.Mesh.materials",()=>o.material?[find(state.materials,o.material)]:[],material,{
        append:m=>{
            if(o.material) return unsupported("bpy.types.Mesh.materials: multiple slots");
            o.material=m.name;
            changed();
        },clear:()=>{o.material=null;changed();}
    });
}
function stats(o) {
    return call("studio.stats",{object:o.name});
}
function meshData(data,initialOwner) {
    const owner=()=>initialOwner || state.objects.find(r=>r.type==="MESH" && r.data===data.name);
    const countTriangles=()=>owner()?call("studio.triangles",{object:owner().name})
        :(data.pending?.faces??[]).reduce((n,f)=>n+f.length-2,0);
    const fields={
        get name(){return data.name;},
        set name(v){
            const old=data.name;
            if(old===v)return;
            data.name=unique(state.meshes,v);
            for(const r of state.objects)if(r.type==="MESH" && r.data===old)r.data=data.name;
            changed();
        },
        from_pydata:(vertices,edges,faces)=>{
            const o=owner();
            if(o){
                call("studio.from_pydata",{object:o.name,vertices,edges,faces});
                o.faces=null;o.primitive=null;
            }
            else data.pending={vertices,edges,faces};
            changed();
        },
        update:()=>{if(owner())__flush();},
        get materials(){return materialSlots(owner() || data);},
        get vertices(){
            const o=owner();
            const count=o?stats(o).vertices:data.pending?.vertices.length??0;
            return closed("Mesh.vertices",{length:count},key=>{
                if(!/^\d+$/.test(key)) return unsupported("Mesh.vertices."+key);
                return group("MeshVertex",{co:Vector(o?call("studio.vertex",{object:o.name,index:Number(key)}):data.pending.vertices[Number(key)])});
            });
        },
        get edges(){return group("Mesh.edges",{length:owner()?stats(owner()).edges:data.pending?.edges.length??0});},
        get polygons(){
            const o=owner();
            const length=o?.modifiers.length?stats(o).polygons:o?.faces?.length??data.pending?.faces.length??countTriangles();
            return group("Mesh.polygons",{length,foreach_set:(field,values)=>{
                if(field!=="material_index" || values.length!==length || values.some(x=>x!==0))
                    return unsupported("Mesh.polygons.foreach_set: single material index only");
            }});
        },
        calc_loop_triangles:__flush,
        get loop_triangles(){return group("Mesh.loop_triangles",{length:countTriangles()});}
    };
    return closed("bpy.types.Mesh",fields);
}
const cameraDefaults=()=>({type:"PERSP",lens_unit:"MILLIMETERS",lens:50,clip_start:0.1,clip_end:1000,
    sensor_width:36,sensor_height:24,shift_x:0,shift_y:0,ortho_scale:6,
    dof:{use_dof:false,focus_distance:10,aperture_fstop:2.8}});
const lightDefaults=type=>({type,energy:type==="SUN"?1:10,color:[1,1,1],size:1,
    shape:"SQUARE",size_y:1,angle:0.00918043,shadow_soft_size:0.25});
const materialDefaults=()=>({use_nodes:false,diffuse_color:[0.8,0.8,0.8,1],roughness:0.5,metallic:0,tree:{}});
function material(r,world=false) {
    return wrap(r,raw=>{
        let tree;
        const getTree=()=>tree || (tree=nodeTree(raw.name,raw.tree,world));
        return bag(world?"bpy.types.World":"bpy.types.Material",raw,{
            get name(){return raw.name;},
            get use_nodes(){return raw.use_nodes;},
            set use_nodes(v){raw.use_nodes=v;if(v)getTree();changed();},
            get node_tree(){return raw.use_nodes?getTree():null;}
        });
    });
}
function device(raw,kind) {
    return wrap(raw,r=>{
        const props={
            get name(){return r.name;},
            keyframe_insert:(...args)=>keyframe(kind,r.name,api,args)
        };
        if(kind==="CAMERA")Object.defineProperty(props,"angle",{
            get:()=>2*Math.atan(r.sensor_width/(2*r.lens)),
            set:v=>{r.lens=r.sensor_width/(2*Math.tan(v/2));changed();}
        });
        const api=bag("bpy.types."+kind,r,props);
        return api;
    });
}
function dataFor(o) {
    switch(o.type){
        case "CAMERA": return D.cameras.get(o.data);
        case "LIGHT": return D.lights.get(o.data);
        case "MESH": return meshData(find(state.meshes,o.data),o);
        case "FONT": return bag("bpy.types.TextCurve",find(state.fonts,o.data),{get materials(){return materialSlots(o);}});
        default:return null;
    }
}
function remap(old,name){
    for(const r of state.objects)for(const m of r.modifiers)
        for(const k of ["object","mirror_object","offset_object"])if(m[k]===old)m[k]=name;
    if(Object.hasOwn(state.poses,old)){
        if(name)state.poses[name]=state.poses[old];
        delete state.poses[old];
    }
    delete __timeline_pose_cache[old];
    for(const k of Object.keys(__timeline_bone_cache))if(k.startsWith(old+"\0"))delete __timeline_bone_cache[k];
}
function rename(o,value) {
    const old=o.name;
    if(old===value)return;
    const name=unique(state.objects,value);
    o.name=(o.type==="MESH" || o.type==="FONT")
        ? call("object.transform",{object:old,name}).object : name;
    if(state.active===old)state.active=o.name;
    if(state.scene.camera===old)state.scene.camera=o.name;
    remap(old,o.name);
    for(const c of state.curves)if(c.kind==="OBJECT" && c.owner===old)c.owner=o.name;
    changed();
}
function object(r) {
    return wrap(r,o=>{
        const api=closed("bpy.types.Object",{
            get name(){return o.name;},set name(value){rename(o,value);},
            get type(){return o.type;},get data(){return dataFor(o);},
            // Scripts use this as a type guard for Collection operands.
            get objects(){return undefined;},
            get users_collection(){return o.collections.map(name=>D.collections.get(name));},
            get hide_render(){return !!o.hide_render;},set hide_render(v){o.hide_render=!!v;changed();},
            get hide_viewport(){return !!o.hide_viewport;},set hide_viewport(v){o.hide_viewport=!!v;changed();},
            get location(){return live(o,"location",Vector);},
            set location(v){drain();o.location=arrayOf(v);changed();},
            get rotation_euler(){return live(o,"rotation",Euler);},
            set rotation_euler(v){drain();o.rotation=arrayOf(v);changed();},
            get rotation_quaternion(){return live(o,"rotation",Quaternion);},
            set rotation_quaternion(v){drain();o.rotation=Quaternion(v).to_euler().toArray();changed();},
            get rotation_mode(){return o.rotation_mode || "XYZ";},
            set rotation_mode(v){if(!["QUATERNION","XYZ"].includes(v))return unsupported("Object.rotation_mode:"+v);o.rotation_mode=v;changed();},
            get scale(){return live(o,"scale",Vector);},set scale(v){drain();o.scale=arrayOf(v);changed();},
            get matrix_world(){return Matrix.LocRotScale(Vector(o.location),Euler(o.rotation),Vector(o.scale));},
            get dimensions(){__flush();return Vector(stats(o).dimensions);},
            set dimensions(v){
                __flush();
                const d=stats(o).dimensions;
                o.scale=o.scale.map((x,i)=>d[i]===0?x:x*v[i]/d[i]);changed();
            },
            get active_material(){return D.materials.get(o.material);},
            set active_material(m){o.material=m?.name??null;changed();},
            get modifiers(){return modifierList(o);},
            get pose(){return poseFor(o.name);},
            keyframe_insert:(...args)=>keyframe("OBJECT",o.name,api,args),
            select_set:v=>{o.selected=!!v;changed();},select_get:()=>o.selected,
            evaluated_get:()=>{__flush();return api;}
        });
        return api;
    });
}
function remove(o,opts={}) {
    check("objects.remove",opts,["do_unlink"]);
    const r=find(state.objects,o.name);
    if(!r)throw new Error("missing object");
    if(["MESH","FONT"].includes(r.type))call("object.remove",{object:r.name});
    state.objects.splice(state.objects.indexOf(r),1);
    remap(r.name,null);
    state.curves=state.curves.filter(c=>c.kind!=="OBJECT" || c.owner!==r.name);
    if(state.active===r.name)state.active=null;
    if(state.scene.camera===r.name)state.scene.camera=null;
    changed();
}
function addObject(name,data=null) {
    let n=unique(state.objects,name);
    let type="EMPTY",record;
    if(data) {
        for(const [key,kind] of [["meshes","MESH"],["fonts","FONT"],["cameras","CAMERA"],["lights","LIGHT"]]){
            const item=find(state[key],data.name);
            if(item && D[key==="fonts"?"curves":key].get(data.name)===data){record=item;type=kind;break;}
        }
        if(!record)return unsupported("objects.new: unknown data");
    }
    if(type==="MESH" || type==="FONT") {
        if(state.objects.some(o=>o.type==="MESH" && o.data===record.name))return unsupported("objects.new: linked mesh");
        n=call("studio.empty_mesh",{name:n}).object;
        if(record.pending){call("studio.from_pydata",{object:n,...record.pending});delete record.pending;}
    }
    if((type==="LIGHT" || type==="CAMERA") && state.objects.some(r=>r.type===type && r.data===record.name))
        return unsupported("objects.new: shared device data");
    const o=recordFor(n,type,record?.name??null,{},false);
    o.material=record?.material??null;
    changed();
    return object(o);
}
function collection(raw) {
    return wrap(raw,r=>closed("bpy.types.Collection",{
        get name(){return r.name;},
        get hide_render(){return !!r.hide_render;},set hide_render(v){r.hide_render=!!v;changed();},
        get hide_viewport(){return !!r.hide_viewport;},set hide_viewport(v){r.hide_viewport=!!v;changed();},
        objects:list("Collection.objects",()=>state.objects.filter(o=>o.collections.includes(r.name)),object,{
            link:ob=>{
                const o=find(state.objects,ob.name);
                if(!o.collections.includes(r.name))o.collections.push(r.name);
                o.linked=true;changed();
            },
            unlink:ob=>{
                const o=find(state.objects,ob.name);
                o.collections=o.collections.filter(x=>x!==r.name);
                o.linked=o.collections.length!==0;changed();
            }
        }),
        children:list("Collection.children",()=>state.collections.filter(c=>r.children.includes(c.name)),collection,{
            link:child=>{if(!r.children.includes(child.name))r.children.push(child.name);changed();}
        })
    }));
}
function image(r) {
    return wrap(r,raw=>bag("bpy.types.Image",raw,{
        get name(){return raw.name;},
        set name(v){
            const old=raw.name;
            if(v===old)return;
            raw.name=unique(state.images,v);
            for(const owner of [...state.materials,...state.worlds]){
                for(const n of owner.tree.nodes??[])if(n.image===old)n.image=raw.name;
            }
            changed();
        },
        pack:()=>{raw.packed=true;changed();}
    }));
}
const fontDefaults=()=>({body:"Text",extrude:0,size:1,align_x:"LEFT",align_y:"TOP_BASELINE",space_character:1,
    bevel_depth:0,bevel_resolution:0,resolution_u:12});
function blocks(key,make,defaults) {
    return list("bpy.data."+key,()=>state[key],make,{
        new:(name,...args)=>{
            const raw={name:unique(state[key],name),...defaults(...args)};
            state[key].push(raw);changed();return make(raw);
        }
    });
}
const D=group("bpy.data",{
    objects:list("bpy.data.objects",()=>state.objects,object,{new:addObject,remove}),
    meshes:blocks("meshes",r=>wrap(r,raw=>meshData(raw,state.objects.find(o=>o.type==="MESH" && o.data===raw.name))),()=>({})),
    collections:blocks("collections",collection,()=>({children:[]})),
    curves:blocks("fonts",r=>wrap(r,raw=>bag("bpy.types.TextCurve",raw)),type=>{
        if(type!=="FONT")return unsupported("bpy.data.curves.new: "+type);
        return fontDefaults();
    }),
    cameras:blocks("cameras",r=>device(r,"CAMERA"),cameraDefaults),
    lights:blocks("lights",r=>device(r,"LIGHT"),type=>{
        if(!["SUN","POINT","AREA"].includes(type))return unsupported("bpy.data.lights.new: "+type);
        return lightDefaults(type);
    }),
    materials:blocks("materials",r=>material(r),materialDefaults),
    worlds:blocks("worlds",r=>material(r,true),()=>({color:[0.05,0.05,0.05],use_nodes:false,tree:{}})),
    images:list("bpy.data.images",()=>state.images,image,{
        load:(path,opts={})=>{
            check("images.load",opts,["check_existing"]);
            const found=state.images.find(i=>i.filepath===path);
            if(opts.check_existing && found)return image(found);
            const data=call("studio.image",{path});
            data.name=unique(state.images,data.name);
            state.images.push(data);changed();return image(data);
        }
    }),
    get actions(){return actions();}
});
function scene() {
    return bag("bpy.context.scene",state.scene,{
        get camera(){return byName(state.scene.camera);},
        set camera(o){if(o && o.type!=="CAMERA")throw new TypeError("camera required");state.scene.camera=o?.name??null;changed();},
        get world(){return D.worlds.get(state.scene.world);},
        set world(w){state.scene.world=w?.name??null;changed();},
        get collection(){return collection(state.collections[0]);},
        get objects(){return list("scene.objects",()=>state.objects.filter(o=>o.linked),object);},
        frame_set:f=>evaluateFrame(f)
    });
}
const C=group("bpy.context",{
    get active_object(){return active();},get object(){return active();},
    get selected_objects(){return selected();},get scene(){return scene();},
    get collection(){return collection(state.collections[0]);},
    view_layer:group("bpy.context.view_layer",{
        objects:closed("bpy.context.view_layer.objects",{get active(){return active();},set active(o){state.active=o?.name??null;changed();}}),
        update:__flush
    }),
    evaluated_depsgraph_get:()=>{__flush();return group("Depsgraph",{scene_eval:scene(),objects:scene().objects});}
});
function meshAdd(cmd) {
    return (opts={},...extra)=>{
        if(extra.length)return unsupported(cmd+" context override");
        const p={...opts};
        const base=p.name || ({"mesh.primitive_ico_sphere_add":"Icosphere","mesh.primitive_uv_sphere_add":"Sphere",
            "mesh.primitive_cube_add":"Cube","mesh.primitive_cone_add":"Cone","mesh.primitive_grid_add":"Grid",
            "mesh.primitive_torus_add":"Torus","mesh.primitive_cylinder_add":"Cylinder","mesh.primitive_plane_add":"Plane",
            "mesh.from_buffers":"Mesh","mesh.boolean":"Boolean"})[cmd];
        if(base)p.name=unique(state.objects,base);
        for(const k of ["positions","indices","location","rotation","scale"])
            if(p[k] && !Array.isArray(p[k]) && typeof p[k]==="object")p[k]=arrayOf(p[k]);
        const result=call(cmd,p);
        if(result.object){
            const o=registerMesh(result.object);
            if(cmd==="mesh.primitive_plane_add"){o.primitive="plane";o.faces=[[0,1,2,3]];}
            if(cmd==="mesh.primitive_cube_add")o.faces=call("studio.cube_faces",{});
            if(cmd==="mesh.from_buffers" && Array.isArray(p.faces) && p.faces.some(f=>Array.isArray(f) && f.length>3))o.faces=p.faces.map(arrayOf);
            selectOnly(o);
        }
        return result;
    };
}
const mesh={
    boolean:meshAdd("mesh.boolean"),from_buffers:meshAdd("mesh.from_buffers"),
    inspect:p=>call("mesh.inspect",p)
};
const meshOps={};
for(const shape of ["cube","uv_sphere","ico_sphere","cylinder","cone","torus","plane","grid"]) {
    const key="primitive_"+shape+"_add";
    meshOps[key]=mesh[key]=mesh[shape]=meshAdd("mesh."+key);
}
function join(opts={},ctx,...extra) {
    const a=ctx?.active_object ?? ctx?.object ?? active();
    const items=ctx?.selected_objects ?? selected();
    if(!a || !Array.isArray(items) || !items.includes(a) || items.length<2 || extra.length ||
        items.some(o=>!o || o.type!=="MESH")) return unsupported("bpy.ops.object.join context");
    check("join",opts,[]);
    if(ctx)check("join",ctx,["selected_objects","active_object","object"]);
    const names=Array.from(new Set([a.name,...items.map(o=>o.name)]));
    if(names.length<2)return unsupported("join context");
    const result=call("object.join",{objects:names});
    find(state.objects,a.name).faces=null;
    state.objects=state.objects.filter(o=>o.name===a.name || !names.includes(o.name));
    for(const name of names.slice(1))remap(name,null);
    state.curves=state.curves.filter(c=>c.kind!=="OBJECT" || c.owner===a.name || !names.includes(c.owner));
    selectOnly(find(state.objects,a.name));
    return result;
}
function addSpecial(type,opts) {
    const keys=["name","location","rotation","rotation_euler","scale"];
    if(type==="LIGHT")keys.push("type","energy","size","color");
    if(type==="CAMERA")keys.push("lens");
    if(type==="EMPTY")keys.push("type");
    check("bpy.ops.object.add",opts,keys);
    let data=null,name=opts.name || ({CAMERA:"Camera",LIGHT:"Light",FONT:"Text",EMPTY:"Empty"})[type];
    if(type==="CAMERA") {
        data=D.cameras.new(name);
        if(opts.lens!=null)data.lens=opts.lens;
    } else if(type==="LIGHT") {
        data=D.lights.new(name,(opts.type || "POINT").toUpperCase());
        for(const k of ["energy","size","color"])if(opts[k]!=null)data[k]=opts[k];
        if(opts.size!=null)data[data.type==="SUN"?"angle":data.type==="POINT"?"shadow_soft_size":"size_y"]=opts.size;
    } else if(type==="FONT") {
        data={name:unique(state.fonts,name),...fontDefaults()};
        state.fonts.push(data);
    }
    name=unique(state.objects,name);
    if(type==="FONT")name=call("studio.empty_mesh",{name}).object;
    const o=recordFor(name,type,data?.name??null);
    if(opts.location)o.location=arrayOf(opts.location);
    if(opts.rotation || opts.rotation_euler)o.rotation=arrayOf(opts.rotation || opts.rotation_euler);
    if(opts.scale)o.scale=arrayOf(opts.scale);
    if(type==="CAMERA" && !state.scene.camera)state.scene.camera=name;
    selectOnly(o);
    return {object:name};
}
function transform(p) {
    check("object.transform",p,["object","name","location","rotation","rotation_euler","scale","material"]);
    const o=byName(p.object);
    if(!o)throw new Error("unknown object: "+p.object);
    for(const k of ["name","location","rotation","rotation_euler","scale"])
        if(k in p)o[k==="rotation"?"rotation_euler":k]=p[k];
    if("material" in p) {
        if(p.material!=null && !D.materials.get(p.material))throw new Error("unknown material");
        o.active_material=D.materials.get(p.material);
    }
    return {object:o.name};
}
function targets(ctx){
    if(!ctx)return selected();
    check("operator context",ctx,["object","active_object","selected_objects"]);
    const target=ctx.object||ctx.active_object;
    return ctx.selected_objects??(target?[target]:selected());
}
function duplicate(opts={},ctx) {
    check("duplicate",opts,["linked"]);
    if(opts.linked)return unsupported("duplicate.linked");
    const copies=[];
    for(const ob of targets(ctx)) {
        const src=find(state.objects,ob.name);
        if(src.type!=="MESH")return unsupported("duplicate: "+src.type);
        const name=unique(state.objects,src.name);
        call("studio.duplicate",{object:src.name,name});
        const o=registerMesh(name);
        o.modifiers=JSON.parse(JSON.stringify(src.modifiers));
        o.smooth=src.smooth;o.angle=src.angle??null;o.shape=src.shape??false;o.faces=src.faces;o.collections=src.collections.slice();o.primitive=src.primitive??null;
        copies.push(o);
    }
    if(copies.length)selectOnly(copies[copies.length-1]);
    for(const o of copies)o.selected=true;
}
function transformApply(opts={},ctx) {
    check("transform_apply",opts,["location","rotation","scale"]);
    for(const ob of targets(ctx)) {
        if(ob.type!=="MESH")return unsupported("transform_apply: "+ob.type);
        const p={object:ob.name,location:true,rotation:true,scale:true,...opts};
        call("studio.transform_apply",p);
        const r=find(state.objects,ob.name);
        if(p.scale && r.faces && r.scale[0]*r.scale[1]*r.scale[2]<0)r.faces=r.faces.map(f=>f.slice().reverse());
        Object.assign(r,call("object.get",{object:ob.name}).transform);
        changed();
    }
}
const shade=(smooth,opts={},ctx)=>{
    check("shade",opts,["keep_sharp_edges","angle"]);
    const selectedSet=new Set(targets(ctx));
    for(const o of state.objects)if(o.type==="MESH" && selectedSet.has(object(o))){
        o.smooth=smooth;
        o.angle=opts.angle??null;
        changed();
    }
};
const objectOps={
    camera_add:(opts={})=>addSpecial("CAMERA",opts),
    light_add:(opts={})=>addSpecial("LIGHT",opts),
    text_add:(opts={})=>addSpecial("FONT",opts),
    empty_add:(opts={})=>addSpecial("EMPTY",opts),
    select_all:({action="TOGGLE"}={})=>{
        if(!["SELECT","DESELECT","TOGGLE","INVERT"].includes(action))return unsupported("select_all."+action);
        const on=action==="SELECT" || (action==="TOGGLE" && !selected().length);
        for(const r of state.objects)if(r.linked)r.selected=action==="INVERT"?!r.selected:on;
        changed();
    },
    delete:(opts={})=>{check("delete",opts,["use_global","confirm"]);for(const o of selected())remove(o);},
    join,duplicate,transform_apply:transformApply,modifier_apply:applyModifier,
    shade_smooth:(opts,ctx)=>shade(true,opts,ctx),shade_flat:(opts,ctx)=>shade(false,opts,ctx),
    shade_smooth_by_angle:(opts={},ctx)=>shade(true,{angle:Math.PI/6,...opts},ctx)
};
const save=p=>{shapeFinish();return call("session.save",p);};
const bpy=group("bpy",{context:C,data:D,ops:group("bpy.ops",{
    mesh:group("bpy.ops.mesh",meshOps),object:group("bpy.ops.object",objectOps),
    wm:group("bpy.ops.wm",{save_as_mainfile:opts=>{
        check("wm.save_as_mainfile",opts,["filepath","check_existing"]);
        return save({path:opts.filepath});
    }})
})});
const rawMaterial=m=>({...materialDefaults(),name:m.name,diffuse_color:m.base_color,
    metallic:m.metallic,roughness:m.roughness,noise_scale:m.noise_scale,bump_strength:m.bump_strength});
const ba=group("ba",{
    shape:__shapeApi,mat:shapeMat,studio:shapeStudio,
    mesh:group("ba.mesh",mesh),
    object:group("ba.object",{transform,remove:p=>{check("object.remove",p,["object"]);remove(byName(p.object));return {};}}),
    material:group("ba.material",{create:p=>{
        __flush();
        // Optical sockets live in the studio record, outside the fixed BANS material layout.
        const {emission_color,emission_strength,transmission,...base}=p;
        const result=call("material.create",base);
        state.materials.push({...materialDefaults(),...p,name:result.name,diffuse_color:p.base_color??[0.8,0.8,0.8,1]});
        changed();return result;
    }}),
    camera:group("ba.camera",{add:objectOps.camera_add,frame:shapeFrame}),
    light:group("ba.light",{add:(opts={})=>objectOps.light_add({energy:1000,...opts})}),
    session:group("ba.session",{save,reset:(opts={})=>{
        check("session.reset",opts,["width","height","fps"]);
        const result=call("session.reset",{});
        state=initial();wrappers.clear();dirty=false;shapeReset();
        for(const cache of [__timeline_pose_cache,__timeline_bone_cache])for(const k of Object.keys(cache))delete cache[k];
        for(const [k,key] of [["width","resolution_x"],["height","resolution_y"],["fps","fps"]])
            if(opts[k]!=null){state.scene.render[key]=opts[k];changed();}
        return result;
    }}),
    cloth:group("ba.cloth",{solve:(p={})=>__shapeApi.cloth(p.object??p.target??p.cloth??p,p),presets:()=>__call("shape",{kind:"cloth_presets"})}),
    fluid:group("ba.fluid",{solve:(p={})=>__shapeApi.fluid(p),presets:()=>__call("shape",{kind:"fluid_presets"})}),
    rigid:group("ba.rigid",{solve:(p={})=>__shapeApi.rigid(p.bodies??[],p)}),
    anim:group("ba.anim",{
        solve_fullbody_ik:(p={})=>call("anim.fullbody_ik",p),
        fullbody_ik:(p={})=>call("anim.fullbody_ik",p)
    }),
    asset:group("ba.asset",{import:(p={})=>__shapeApi.import(typeof p==="string"?p:p.path,typeof p==="object"?p:{})}),
    export:group("ba.export",{glb:p=>{shapeFinish();return call("export.glb",p);}})
});
__facets.set(ba.mesh,{shape:ba.shape,mat:ba.mat,studio:ba.studio});
// Include objects created through the direct command API, and migrate BANS2
// documents lazily on their first edit. A read alone never bumps revision.
for(const item of snapshot.meshes) {
    let r=find(state.objects,item.name);
    if(!r)r=registerMesh(item.name);
    Object.assign(r,item.transform);
    r.material=item.material;
}
for(const m of snapshot.materials)if(!find(state.materials,m.name))state.materials.push(rawMaterial(m));
if(!snapshot.state) {
    if(snapshot.camera){
        state.cameras.push({...cameraDefaults(),name:"Camera",lens:snapshot.camera.lens});
        recordFor("Camera","CAMERA","Camera",snapshot.camera.transform);
        state.scene.camera="Camera";
    }
    if(snapshot.light){
        const l=snapshot.light;
        state.lights.push({...lightDefaults(l.kind),name:"Light",energy:l.energy,color:l.color,size:l.size,angle:l.size,shadow_soft_size:l.size});
        recordFor("Light","LIGHT","Light",l.transform);
    }
    for(const r of state.objects)r.selected=r.name===snapshot.active;
}
state.active=snapshot.active;
return {ba,bpy,D,C,shape:__shapeApi,__flush:()=>{shapeFinish();__flush();}};
