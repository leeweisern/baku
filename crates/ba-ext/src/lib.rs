//! `ba-ext`: Baku's generic, domain-agnostic, 1-turn searchable extensions host.
//!
//! Pure Rust, zero Blender dependency, fail-closed integrity and confinement:
//! - RFC 8785 JCS + BLAKE3 canonical package identity (`baku.extension/1\0 || manifest_b3 || integrity_b3`)
//! - Embedded defaults: read-only CAS overlay, shadowed by explicitly bound pins.
//! - Project lockfile (`baku.extensions.lock`) with CAS blob store and atomic generations
//! - Offline inverted index with precomputed <=512B cards, exact `tag:`/`cap:`/`id:` filters,
//!   ranked free-text search, `QUERY_REQUIRED` guard (never dumps full catalog), <=2 KiB replies
//! - Verified Psychoscript ESM pin resolver (`ext:<32hex>`) enforcing closed per-operation
//!   import graphs, pre-invocation opt-in grant checks, and `INDEX_CHANGED` fencing.
//!   Enabled extensions run in `script.run`'s normal Psychoscript sandbox (no network,
//!   no processes, no native code, full atomic rollback); `effects`/`grants` are declared
//!   metadata and pre-invocation gates, not an in-realm JS sandbox.

pub mod archive;
pub mod assets;
pub mod overlay;
pub mod panel;
mod transport;
pub use overlay::{
    GizmoMode, MAX_OVERLAY_BYTES, OverlayBone, OverlayHandle, OverlaySpec, validate_overlay,
};
pub use panel::{MAX_PANEL_BYTES, PanelSpec, validate_panel};
#[cfg(feature = "test-hooks")]
pub use transport::resolve_scripted;
pub mod error;
pub mod esm_scan;
pub mod index;
pub mod jcs;
pub mod lock;
pub mod manifest;
pub mod path_hygiene;
pub mod policy;
pub mod registry;
pub mod runtime;
pub mod semver;

pub use error::{ExtError, ExtErrorCode, ExtResult};
pub use index::{
    DEEP_HELP_HINT, ExtensionIndex, HOST_ENTRYPOINT_TEMPLATE, HOST_IMPORT_TEMPLATE,
    MAX_DEEP_HELP_BYTES, MAX_QUERY_BYTES, MAX_QUERY_TERMS, MAX_REPLY_BYTES, MAX_SEARCH_LIMIT,
    SearchCard, SearchReply, UNTRUSTED_DATA_NOTICE, describe_extension, describe_selector,
    search_project, validate_query, validate_selector_syntax,
};
pub use jcs::{
    PACKAGE_ROOT_DOMAIN, blake3_hex, blake3_raw, compute_package_root, compute_package_root_hex,
    jcs_blake3_hex, jcs_blake3_raw, parse_json_strict, to_jcs_string,
};
pub use lock::{
    ENV_EXTENSIONS_PROJECT, InstallReceipt, LOCKFILE_NAME, LOCKFILE_SCHEMA, LockedAsset,
    LockedExtension, Lockfile, RemoveReceipt, VerifyReceipt, build_integrity_table, install,
    install_from_map, load_lockfile, remove, set_grants, verify_project, write_blob,
};
pub use manifest::{
    AssetSpec, EXTENSION_SCHEMA, ExtensionManifest, HOST_BLENDER_VERSION, HOST_RUNTIME_ABI,
    IntegrityEntry, IntegrityTable, KNOWN_EFFECTS, MAX_CARD_BYTES, OperationCardSpec,
    OperationSpec, QuickstartSpec, RuntimeSpec, validate_json_schema,
};
pub use policy::{Policy, set_enabled};
pub use registry::Registry;
pub use runtime::{
    EXT_FILE_PREFIX, ResolvedOperation, current_selectors, parse_ext_file_id,
    resolve_ext_relative_import, resolve_selector,
};

use std::path::PathBuf;

/// Primary environment variable for explicitly binding an extensions project.
pub const ENV_EXTENSIONS: &str = "BAKU_EXTENSIONS";

/// Resolve the explicitly opted-in extensions project directory from:
/// 1. `BAKU_EXTENSIONS` environment variable
/// 2. `BAKU_EXTENSIONS_PROJECT` environment variable (alias)
/// 3. User-level config file OUTSIDE any project (`$XDG_CONFIG_HOME/baku/extensions.json` or
///    `~/.config/baku/extensions.json`, or `%APPDATA%/baku/extensions.json` on Windows),
///    containing `{"project": "<absolute_dir>"}`.
///
/// NEVER reads from `cwd` or project `root`: extensions require explicit user opt-in.
pub fn env_extensions_project() -> Option<PathBuf> {
    if let Some(v) = std::env::var_os(ENV_EXTENSIONS).filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(v));
    }
    if let Some(v) = std::env::var_os(ENV_EXTENSIONS_PROJECT).filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(v));
    }
    user_config_extensions_project()
}

fn user_config_extensions_project() -> Option<PathBuf> {
    let cfg_path = user_extensions_config_path()?;
    let raw = std::fs::read_to_string(cfg_path).ok()?;
    let val = parse_json_strict(&raw).ok()?;
    let dir = val.get("project")?.as_str()?.trim();
    if dir.is_empty() {
        return None;
    }
    let path = PathBuf::from(dir);
    path.is_absolute().then_some(path)
}

/// Path to the user-level opt-in extensions binding file outside any project directory.
pub fn user_extensions_config_path() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("APPDATA")
            .filter(|v| !v.is_empty())
            .map(|dir| PathBuf::from(dir).join("baku").join("extensions.json"))
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(xdg).join("baku").join("extensions.json"));
        }
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(|home| {
                PathBuf::from(home)
                    .join(".config")
                    .join("baku")
                    .join("extensions.json")
            })
    }
}
