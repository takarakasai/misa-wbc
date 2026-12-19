use std::{env, path::PathBuf};

fn on(feature: &str) -> bool {
    env::var_os(format!("CARGO_FEATURE_{}", feature.to_uppercase())).is_some()
}

fn main() {
    println!("cargo:rerun-if-env-changed=MISA_QP_NATIVE_ROOT");
    println!("cargo:rerun-if-changed=native/bridge.cpp");
    println!("cargo:rerun-if-changed=native/qpswift_shim.c");
    let features = [
        "proxqp",
        "eiquadprog",
        "qpoases",
        "osqp",
        "hpipm",
        "daqp",
        "daqp_multistage",
        "elastiqp",
        "piqp",
        "qpswift",
    ];
    if !features.iter().any(|f| on(f)) {
        return;
    }
    let root = PathBuf::from(
        env::var_os("MISA_QP_NATIVE_ROOT").unwrap_or("/tmp/articara-native-qp".into()),
    );
    assert!(
        root.join("generated").exists(),
        "Run bash native/setup.sh (in the misa-wbc checkout) first; set MISA_QP_NATIVE_ROOT if using a custom location"
    );
    let mut b = cc::Build::new();
    b.cpp(true)
        .std("c++17")
        .opt_level(3)
        .warnings(false)
        .include("/usr/include/eigen3")
        .include(root.join("generated"))
        .file("native/bridge.cpp");
    for f in features {
        if !on(f) {
            continue;
        }
        b.define(&format!("MISA_{}", f.to_uppercase()), None);
        match f {
            "proxqp" => {
                b.include(root.join("proxsuite/include"));
            }
            "eiquadprog" => {
                b.include(root.join("eiquadprog/include"))
                    .file(root.join("eiquadprog/src/eiquadprog-fast.cpp"));
            }
            "qpoases" => {
                b.include(root.join("qpoases/include"))
                    .define("__SUPPRESSANYOUTPUT__", None);
                for entry in std::fs::read_dir(root.join("qpoases/src")).unwrap() {
                    let p = entry.unwrap().path();
                    if p.extension().is_some_and(|x| x == "cpp") {
                        b.file(p);
                    }
                }
            }
            "osqp" => {
                b.include(root.join("osqp/include"))
                    .include(root.join("osqp/build/include"));
            }
            "hpipm" => {
                b.include(root.join("install/include"));
            }
            "daqp" | "daqp_multistage" => {
                // Included as <daqp/include/...>: DAQP's header names
                // (api.h, utils.h, ...) are too generic for a search path.
                b.include(&root).include(root.join("install/include"));
            }
            "elastiqp" => {
                b.include(root.join("elastiqp/include"));
            }
            "piqp" => {
                // Built by setup.sh with template instantiation and BLASFEO
                // (needed by the multistage KKT solver).
                b.include(root.join("piqp/include"))
                    .include(root.join("install/include"))
                    .define("PIQP_HAS_BLASFEO", None)
                    // setup.sh builds libpiqp with BUILD_WITH_EIGEN_MAX_ALIGN_BYTES
                    // so its Eigen ABI does not depend on the compiler's default
                    // -march (x86-64-v3 toolchains otherwise pick 32-byte align).
                    // Every Eigen user in this crate is in this one cc build.
                    .define("EIGEN_MAX_ALIGN_BYTES", "64")
                    .define("PIQP_WITH_TEMPLATE_INSTANTIATION", None);
            }
            // Plain C, compiled below; bridge.cpp only sees the shim's prototype.
            "qpswift" => {}
            _ => unreachable!(),
        }
    }
    b.compile("misa_qp_native");
    if on("daqp") || on("daqp_multistage") {
        // DAQP is plain C: compile its sources here. The multistage solver
        // (feature daqp_multistage) needs BLASFEO.
        let multistage = on("daqp_multistage");
        let mut c = cc::Build::new();
        c.opt_level(3)
            .warnings(false)
            .define("PROFILING", None)
            .include(root.join("daqp/include"));
        if multistage {
            c.define("DAQP_MULTISTAGE", None)
                .include(root.join("install/include"));
        }
        for entry in std::fs::read_dir(root.join("daqp/src")).unwrap() {
            let p = entry.unwrap().path();
            if p.extension().is_some_and(|x| x == "c")
                && (multistage || p.file_name().is_some_and(|f| f != "multistage.c"))
            {
                c.file(p);
            }
        }
        c.compile("misa_daqp");
    }
    if on("qpswift") {
        // qpSWIFT (GPL-3.0): its sources plus the header-clean shim.
        let mut c = cc::Build::new();
        c.opt_level(3)
            .warnings(false)
            .include(root.join("qpswift/include"))
            .file("native/qpswift_shim.c");
        for entry in std::fs::read_dir(root.join("qpswift/src")).unwrap() {
            let p = entry.unwrap().path();
            if p.extension().is_some_and(|x| x == "c") {
                c.file(p);
            }
        }
        c.compile("misa_qpswift");
    }
    if on("osqp") {
        println!(
            "cargo:rustc-link-search=native={}",
            root.join("osqp/build/out").display()
        );
        println!("cargo:rustc-link-lib=static=osqp");
    }
    if on("piqp") {
        println!(
            "cargo:rustc-link-search=native={}",
            root.join("piqp/build").display()
        );
        println!("cargo:rustc-link-lib=static=piqp");
    }
    if on("hpipm") {
        println!(
            "cargo:rustc-link-search=native={}",
            root.join("install/lib").display()
        );
        println!("cargo:rustc-link-lib=static=hpipm");
    }
    // BLASFEO last: HPIPM, PIQP and DAQP's multistage solver all use it.
    if on("hpipm") || on("piqp") || on("daqp_multistage") {
        println!(
            "cargo:rustc-link-search=native={}",
            root.join("install/lib").display()
        );
        println!("cargo:rustc-link-lib=static=blasfeo");
    }
}
