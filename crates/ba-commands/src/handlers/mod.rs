//! What the session supplies around the native command modules: the configuration file, job
//! control, GPU admission, the idle clock, and the adapters that give `native_assets_ops`,
//! `native_physics_bake_ops` and `native_script_ops` the session's files and commands.

pub mod anim_studio;
#[cfg(feature = "script")]
pub(crate) mod asset_operators;
pub mod assets;
pub mod config;
pub mod gpu;
pub mod jobs;
pub mod macros;
pub mod mocap;
pub mod physics;
pub mod playback;
pub mod render;
pub mod render_console;
pub mod scene;
pub mod script;
#[cfg(feature = "script")]
pub mod script_modules;
pub mod session;
mod source;
#[cfg(test)]
mod spec_defaults;
pub mod watch;

use crate::HandlerRegistry;

pub fn register_all(reg: &mut HandlerRegistry) {
    for (name, handler) in crate::native_core_ops::NativeRegistry::new().handlers() {
        reg.register(name, handler);
    }
    assets::register(reg);
    anim_studio::register(reg);
    physics::register(reg);
    script::register(reg);
    jobs::register(reg);
    macros::register(reg);
    mocap::register(reg);
    render::register(reg);
}
