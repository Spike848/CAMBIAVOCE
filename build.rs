//! The exe's icon: `assets/icona.res` holds `assets/icona.ico`, ready for the
//! linker, so building needs no resource compiler.

fn main() {
    println!("cargo:rerun-if-changed=assets/icona.res");
    let var = |name| std::env::var(name).unwrap_or_default();
    if var("CARGO_CFG_TARGET_OS") == "windows" && var("CARGO_CFG_TARGET_ENV") == "msvc" {
        println!("cargo:rustc-link-arg-bins={}/assets/icona.res", var("CARGO_MANIFEST_DIR"));
    }
}
