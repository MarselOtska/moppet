//! `moppet_core` — Pure-Rust, zero-C native kernels for `moppet`.
//!
//! Exports a stable `extern "C"` ABI consumed via Python `ctypes` so the exact same
//! shared library runs inside `moppet/.venv`, system Python, and Blender's embedded Python.

pub mod geom_rig;
pub mod sculpt_anim;
pub mod skin_hair;
pub mod wardrobe_lod;

/// Stable ABI version checked by `moppet.core.rust_accel`.
#[no_mangle]
pub extern "C" fn moppet_core_abi_version() -> u32 {
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_version_is_positive() {
        assert_eq!(moppet_core_abi_version(), 1);
    }
}
