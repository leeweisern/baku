//! Bulk transfer from the surface mesher to a fresh, unlinked Blender mesh.
use super::playback;
use crate::handlers::asset::rna::R;
use ba_fluid_gpu::precipitation::DropMesh;
use blender_sys::BlenderEngine;

/// Return the face column separately: Blender clamps material indices to the
/// available slots, which are installed by RainMaterials after mesh_upload.
pub(super) fn upload(
    engine: &BlenderEngine,
    name: &str,
    mut mesh: DropMesh,
    weather: bool,
) -> Result<(R, Vec<i32>), String> {
    let vertices = mesh.positions.len();
    if vertices > i32::MAX as usize / 3
        || mesh.indices.len() > i32::MAX as usize
        || !mesh.indices.len().is_multiple_of(3)
        || mesh.materials.len() != mesh.indices.len() / 3
        || mesh.normals.len() != vertices
        || mesh.clear.len() != vertices
        || (weather && mesh.wet.len() != vertices)
        || mesh.path_m.len() != vertices
        || mesh.path_m.iter().any(|v| !v.is_finite() || *v < 0.)
        || mesh.indices.iter().any(|&i| i as usize >= vertices)
        || mesh.materials.iter().any(|&i| !(0..4).contains(&i))
        || !mesh
            .positions
            .iter()
            .chain(&mesh.normals)
            .flatten()
            .all(|v| v.is_finite())
        || !mesh.clear.iter().all(|v| (0.0..=1.0).contains(v))
        || (weather && !mesh.wet.iter().all(|v| (0.0..=1.0).contains(v)))
    {
        return Err("invalid surface drop geometry or attribute column".into());
    }

    // Smooth all faces in the same bulk call. Front and contact rim points
    // are split by the mesher so each keeps its own analytic normal.
    engine
        .mesh_upload(
            name,
            mesh.positions.as_flattened(),
            &mesh.indices,
            &vec![3; mesh.materials.len()],
            true,
        )
        .map_err(|e| e.message)?;
    let ob = R::data()?
        .ptr("objects")?
        .named(name)?
        .ok_or_else(|| format!("surface drop mesh '{name}' not found after upload"))?;
    let data = ob.ptr("data")?;
    playback::field(
        data,
        "custom_normal",
        "FLOAT_VECTOR",
        mesh.normals.as_flattened_mut(),
    )?;
    playback::field(data, "rain_clear", "FLOAT", &mut mesh.clear)?;
    if weather {
        playback::field(data, "rain_wet", "FLOAT", &mut mesh.wet)?;
    }
    playback::field(data, "rain_path_m", "FLOAT", &mut mesh.path_m)?;
    Ok((ob, mesh.materials))
}
