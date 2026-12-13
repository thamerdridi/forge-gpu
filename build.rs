fn main() {
    println!("cargo:rerun-if-changed=runtime/runtime.cpp");
    println!("cargo:rerun-if-changed=runtime/runtime.h");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .file("runtime/runtime.cpp")
        .compile("forge_gpu_runtime");
    println!("cargo:rustc-link-lib=cuda");
    println!("cargo:rustc-link-lib=nvrtc");
}
