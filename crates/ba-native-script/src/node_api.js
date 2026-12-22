// Blender socket order is part of the JS API: indexed inputs and named
// sockets must resolve to the same live object, including after a rename.
const white=[1,1,1,1],black=[0,0,0,1],zero=[0,0,0];
const catalog={
    BsdfPrincipled:["Principled BSDF",[
        ["Base Color",[0.8,0.8,0.8,1]],["Metallic",0],["Roughness",0.5],["IOR",1.5],["Alpha",1],"Thin Wall","Normal","Weight",
        "Diffuse Roughness","Subsurface Weight","Subsurface Radius","Subsurface Scale","Subsurface IOR","Subsurface Anisotropy",
        ["Specular IOR Level",0.5],"Specular Tint","Anisotropic","Anisotropic Rotation","Tangent",["Transmission Weight",0],
        "Transmission Dispersion","Transmission Dispersion Abbe Number",["Coat Weight",0],["Coat Roughness",0.03],"Coat IOR",
        "Coat Tint","Coat Normal","Sheen Weight","Sheen Roughness","Sheen Tint",["Emission Color",white],["Emission Strength",0],
        "Thin Film Thickness","Thin Film IOR"],["BSDF"]],
    Emission:["Emission",[["Color",white],["Strength",1]],["Emission"]],
    BsdfGlass:["Glass BSDF",[["Color",white],["Roughness",0],["IOR",1.45],"Normal"],["BSDF"]],
    MixShader:["Mix Shader",[["Fac",0.5],"Shader","Shader"],["Shader"]],
    Background:["Background",[["Color",[0.05,0.05,0.05,1]],["Strength",1]],["Background"]],
    OutputMaterial:["Material Output",["Surface","Volume","Displacement","Thickness"],[]],
    OutputWorld:["World Output",["Surface","Volume"],[]],
    TexCoord:["Texture Coordinate",[],["Generated","Normal","UV","Object","Camera","Window","Reflection"]],
    Mapping:["Mapping",["Vector",["Location",zero],["Rotation",zero],["Scale",[1,1,1]]],["Vector"],{vector_type:"POINT"}],
    TexImage:["Image Texture",["Vector"],["Color","Alpha"],{extension:"REPEAT",interpolation:"Linear",projection:"FLAT"}],
    TexNoise:["Noise Texture",["Vector","W",["Scale",5],["Detail",2],["Roughness",0.5],"Lacunarity","Offset","Gain","Distortion"],
        ["Fac","Color"],{noise_dimensions:"3D",normalize:true,noise_type:"FBM"}],
    TexVoronoi:["Voronoi Texture",["Vector","W","Scale","Detail","Roughness","Lacunarity","Smoothness","Exponent","Randomness"],
        ["Distance","Color","Position","W","Radius"],{voronoi_dimensions:"3D",feature:"F1",distance:"EUCLIDEAN"}],
    TexWave:["Wave Texture",["Vector","Scale","Distortion","Detail","Detail Scale","Detail Roughness","Phase Offset"],["Color","Fac"],
        {wave_type:"BANDS",bands_direction:"X",rings_direction:"X",wave_profile:"SIN"}],
    ValToRGB:["Color Ramp",[["Fac",0.5]],["Color","Alpha"]],
    Bump:["Bump",[["Strength",1],"Distance","Filter Width","Height","Normal"],["Normal"],{invert:false}],
    NormalMap:["Normal Map",["Strength","Color"],["Normal"],{space:"TANGENT",uv_map:""}],
    Mix:["Mix",["Factor","Factor","A","B","A","B","A","B","A","B"],["Result","Result","Result","Result"],{data_type:"FLOAT",blend_type:"MIX",clamp_factor:true,clamp_result:false}],
    MixRGB:["Mix",[["Fac",0.5],["Color1",black],["Color2",white]],["Color"],{blend_type:"MIX",use_clamp:false}],
    Math:["Math",[["Value",0.5],["Value",0.5],["Value",0.5]],["Value"],{operation:"ADD",use_clamp:false}],
    VectorMath:["Vector Math",["Vector","Vector","Vector","Scale"],["Vector","Value"],{operation:"ADD"}],
    SeparateXYZ:["Separate XYZ",["Vector"],["X","Y","Z"]],
    CombineXYZ:["Combine XYZ",[["X",0],["Y",0],["Z",0]],["Vector"]],
    MapRange:["Map Range",["Value","From Min","From Max","To Min","To Max","Steps"],["Result","Vector"],{interpolation_type:"LINEAR",clamp:true}],
    Fresnel:["Fresnel",["IOR","Normal"],["Fac"]],
    LayerWeight:["Layer Weight",["Blend","Normal"],["Fresnel","Facing"]],
    HueSaturation:["Hue/Saturation/Value",["Hue","Saturation","Value","Fac","Color"],["Color"]],
    BrightContrast:["Brightness/Contrast",["Color","Bright","Contrast"],["Color"]],
    AmbientOcclusion:["Ambient Occlusion",[["Color",white],["Distance",1],"Normal"],["Color","AO"],{samples:16,inside:false,only_local:false}],
    Bevel:["Bevel",[["Radius",0.05],"Normal"],["Normal"],{samples:4}],
    TexChecker:["Checker Texture",["Vector",["Color1",white],["Color2",[0.2,0.2,0.2,1]],["Scale",5]],["Color","Fac"],{}],
    TexGradient:["Gradient Texture",["Vector"],["Color","Fac"],{gradient_type:"LINEAR"}],
    TexSky:["Sky Texture",["Vector"],["Color"],{sky_type:"NISHITA",sun_disc:true,sun_size:0.009512,sun_intensity:1,sun_elevation:0.261799,sun_rotation:0,altitude:0,air_density:1,dust_density:1,aerosol_density:1,ozone_density:1,turbidity:2.2,ground_albedo:0.3,sun_direction:[0,0,1]}],
    AddShader:["Add Shader",["Shader","Shader"],["Shader"]],
    BsdfDiffuse:["Diffuse BSDF",[["Color",[0.8,0.8,0.8,1]],["Roughness",0],"Normal"],["BSDF"]],
    BsdfGlossy:["Glossy BSDF",[["Color",[0.8,0.8,0.8,1]],["Roughness",0.5],["Anisotropy",0],["Rotation",0],"Normal","Tangent"],["BSDF"],{distribution:"MULTI_GGX"}],
    BsdfRefraction:["Refraction BSDF",[["Color",[0.8,0.8,0.8,1]],["Roughness",0],["IOR",1.45],"Normal"],["BSDF"],{distribution:"GGX"}],
    BsdfTransparent:["Transparent BSDF",[["Color",white]],["BSDF"]],
    BsdfTranslucent:["Translucent BSDF",[["Color",[0.8,0.8,0.8,1]],"Normal"],["BSDF"]],
    BsdfAnisotropic:["Anisotropic BSDF",[["Color",[0.8,0.8,0.8,1]],["Roughness",0.5],["Anisotropy",0.5],["Rotation",0],"Normal","Tangent"],["BSDF"],{distribution:"GGX"}],
    BsdfToon:["Toon BSDF",[["Color",[0.8,0.8,0.8,1]],["Size",0.5],["Smooth",0],"Normal"],["BSDF"],{component:"DIFFUSE"}],
    BsdfHair:["Hair BSDF",[["Color",[0.8,0.8,0.8,1]],["Offset",0],["RoughnessU",0.1],["RoughnessV",1],"Tangent"],["BSDF"],{component:"REFLECTION"}],
    Holdout:["Holdout",[],["Holdout"]],
    VolumePrincipled:["Principled Volume",[["Color",[0.5,0.5,0.5,1]],"Color Attribute",["Density",1],["Density Attribute","density"],["Anisotropy",0],["Absorption Color",black],["Emission Strength",0],["Emission Color",white],["Blackbody Intensity",0],["Blackbody Tint",white],["Temperature",1000],["Temperature Attribute","temperature"]],["Volume"]],
    VolumeAbsorption:["Volume Absorption",[["Color",[0.8,0.8,0.8,1]],["Density",1]],["Volume"]],
    VolumeScatter:["Volume Scatter",[["Color",[0.8,0.8,0.8,1]],["Density",1],["Anisotropy",0],["IOR",1.33],["Backscatter",0.1],["Alpha",0.5],["Diameter",1],["Phase Function","HENYEY_GREENSTEIN"]],["Volume"],{phase:"HENYEY_GREENSTEIN"}],
    NewGeometry:["Geometry",[],["Position","Normal","Tangent","True Normal","Incoming","Parametric","Backfacing","Pointiness","Random Per Island"]],
    ObjectInfo:["Object Info",[],["Location","Color","Alpha","Object Index","Material Index","Random"]],
    LightPath:["Light Path",[],["Is Camera Ray","Is Shadow Ray","Is Diffuse Ray","Is Glossy Ray","Is Singular Ray","Is Reflection Ray","Is Transmission Ray","Is Volume Scatter Ray","Ray Length","Ray Depth","Diffuse Depth","Glossy Depth","Transparent Depth","Transmission Depth","Portal Depth"]],
    CameraData:["Camera Data",[],["View Vector","View Z Depth","View Distance"]],
    Attribute:["Attribute",[],["Color","Vector","Fac","Alpha"],{attribute_name:""}],
    UVMap:["UV Map",[],["UV"],{uv_map:""}],
    VertexColor:["Color Attribute",[],["Color","Alpha"],{layer_name:""}],
    TexBrick:["Brick Texture",["Vector",["Color1",[0.8,0.8,0.8,1]],["Color2",[0.2,0.2,0.2,1]],["Mortar",black],["Scale",5],["Mortar Size",0.02],["Mortar Smooth",0.1],["Bias",0],["Brick Width",0.5],["Row Height",0.25]],["Color","Fac"],{offset:0.5,offset_frequency:2,squash:1,squash_frequency:2}],
    Clamp:["Clamp",[["Value",1],["Min",0],["Max",1]],["Result"],{clamp_type:"MINMAX"}],
    SeparateColor:["Separate Color",[["Color",white]],["Red","Green","Blue"],{mode:"RGB"}],
    CombineColor:["Combine Color",[["Red",0],["Green",0],["Blue",0]],["Color"],{mode:"RGB"}],
    Gamma:["Gamma",[["Color",white],["Gamma",1]],["Color"]],
    Invert:["Invert Color",[["Fac",1],["Color",black]],["Color"]],
    Blackbody:["Blackbody",[["Temperature",1500]],["Color"]],
    Displacement:["Displacement",[["Height",0],["Midlevel",0.5],["Scale",1],"Normal"],["Displacement"],{space:"OBJECT"}],
    RGB:["RGB",[],["Color"],{default_value:white}],
    Value:["Value",[],["Value"],{default_value:0.5}]
};
function nodeTree(owner,raw,world=false){
    const path="bpy.types.ShaderNodeTree";
    const sockets=new Map(),nodes=new Map(),links=new Map();
    const socketList=(node,output)=>{
        const a=output?node.outputs:node.inputs;
        const wrapSocket=record=>{
            if(sockets.has(record))return sockets.get(record);
            const index=a.indexOf(record);
            const v=closed(path+".socket",{
                get name(){return record.name;},
                get node(){return nodeView(node);},
                get is_output(){return output;},
                get is_linked(){return raw.links.some(l=>output?l.from===node.id && l.out_index===index:l.to===node.id && l.input_index===index);},
                get default_value(){
                    if(output && (node.type==="ShaderNodeValue" || node.type==="ShaderNodeRGB")){
                        const dv=node.props.default_value;
                        return Array.isArray(dv)?dv.slice():dv;
                    }
                    return record.value;
                },
                set default_value(x){
                    if(output){
                        if(node.type==="ShaderNodeValue"){
                            node.props.default_value=Number(x);
                            record.value=node.props.default_value;
                            changed();
                            return;
                        }
                        if(node.type==="ShaderNodeRGB"){
                            node.props.default_value=Array.from(x,Number);
                            record.value=node.props.default_value.slice();
                            changed();
                            return;
                        }
                        return unsupported(path+".outputs.default_value");
                    }
                    record.value=typeof x==="object" ? Array.from(x) : x;
                    changed();
                },
                keyframe_insert:(...args)=>keyframe(world?"WORLD":"SHADER",owner,v,args,"nodes["+JSON.stringify(node.name)+"]."+(output?"outputs":"inputs")+"["+index+"].")
            });
            sockets.set(record,v);
            return v;
        };
        return list(path+".sockets",()=>a,wrapSocket);
    };
    function rampView(r){
        const sorted=()=>r.elements.sort((a,b)=>a.position-b.position);
        const element=x=>wrap(x,raw=>bag("ColorRampElement",raw));
        return bag("ColorRamp",r,{elements:list("ColorRamp.elements",sorted,element,{
            new:p=>{
                if(r.elements.length>=32)throw new RangeError("32 color stops maximum");
                const e={position:p,color:white.slice()};
                r.elements.push(e);changed();return element(e);
            },
            remove:v=>{
                const i=r.elements.findIndex(e=>element(e)===v);
                if(i<0 || r.elements.length<2)throw new RangeError("invalid stop removal");
                r.elements.splice(i,1);changed();
            }
        })});
    }
    function nodeView(n){
        if(!n)return null;
        if(nodes.has(n))return nodes.get(n);
        const fields={
            get name(){return n.name;},set name(v){if(v!==n.name)n.name=unique(raw.nodes,v);changed();},
            get bl_idname(){return n.type;},get type(){return n.type.slice(10).toUpperCase();},
            inputs:socketList(n,false),outputs:socketList(n,true)
        };
        if(n.ramp)fields.color_ramp=rampView(n.ramp);
        if(n.image_user){
            Object.defineProperty(fields,"image",{get:()=>D.images.get(n.image),set:x=>{n.image=x?.name??null;changed();}});
            fields.image_user=bag("ImageUser",n.image_user);
        }
        const api=bag(path+"."+n.type,n.props,fields);
        nodes.set(n,api);return api;
    }
    function add(type){
        if(typeof type==="object")type=type.type;
        const def=typeof type==="string" && type.startsWith("ShaderNode") && catalog[type.slice(10)];
        if(!Array.isArray(def))return unsupported(path+".nodes.new: "+type);
        const [name,inputs,outputs,props]=def;
        const n={id:raw.next++,name:unique(raw.nodes,name),type,props:{location:[0,0],label:"",...props},
            inputs:inputs.map(x=>typeof x==="string"?{name:x}:{name:x[0],value:Array.isArray(x[1])?x[1].slice():x[1]}),
            outputs:outputs.map(name=>({name}))};
        if(type==="ShaderNodeValToRGB")n.ramp={interpolation:"LINEAR",color_mode:"RGB",elements:[{position:0,color:black.slice()},{position:1,color:white.slice()}]};
        if(type==="ShaderNodeTexImage")n.image_user={frame_start:1,frame_offset:0,frame_duration:1,use_auto_refresh:false,use_cyclic:false};
        raw.nodes.push(n);changed();return nodeView(n);
    }
    const nodeRecord=v=>raw.nodes.find(n=>nodeView(n)===v);
    function linkView(l){
        if(links.has(l))return links.get(l);
        const from=nodeView(raw.nodes.find(n=>n.id===l.from)),to=nodeView(raw.nodes.find(n=>n.id===l.to));
        const api=group("NodeLink",{from_node:from,to_node:to,from_socket:from.outputs[l.out_index],to_socket:to.inputs[l.input_index]});
        links.set(l,api);return api;
    }
    function connect(a,b){
        const [out,input]=a.is_output?[a,b]:[b,a];
        const src=nodeRecord(out.node),dst=nodeRecord(input.node);
        if(!src || !dst || !out.is_output || input.is_output)return unsupported("invalid shader link");
        const out_index=src.outputs.findIndex(r=>sockets.get(r)===out);
        const input_index=dst.inputs.findIndex(r=>sockets.get(r)===input);
        const l={from:src.id,to:dst.id,out:out.name,input:input.name,out_index,input_index};
        raw.links=raw.links.filter(e=>e.to!==l.to || e.input_index!==input_index);
        raw.links.push(l);changed();return linkView(l);
    }
    if(!raw.nodes){
        raw.nodes=[];raw.links=[];raw.next=1;
        const b=add(world?"ShaderNodeBackground":"ShaderNodeBsdfPrincipled");
        const out=add(world?"ShaderNodeOutputWorld":"ShaderNodeOutputMaterial");
        connect(b.outputs[0],out.inputs[0]);
    }
    const treeApi=group(path,{
        nodes:list(path+".nodes",()=>raw.nodes,nodeView,{
            new:add,clear:()=>{raw.nodes=[];raw.links=[];changed();},
            remove:v=>{
                const r=nodeRecord(v);
                if(!r)throw new Error("node not found");
                raw.nodes=raw.nodes.filter(n=>n!==r);
                raw.links=raw.links.filter(l=>l.from!==r.id && l.to!==r.id);changed();
            }
        }),
        links:list(path+".links",()=>raw.links,linkView,{
            new:connect,clear:()=>{raw.links=[];changed();},
            remove:v=>{raw.links=raw.links.filter(l=>linkView(l)!==v);changed();}
        }),
        keyframe_insert:(...args)=>keyframe(world?"WORLD":"SHADER",owner,treeApi,args)
    });
    return treeApi;
}
