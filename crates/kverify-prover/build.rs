use std::path::Path;

fn main() {
    let candidates = [
        "/opt/homebrew/opt/z3/lib",
        "/usr/local/opt/z3/lib",
        "/usr/local/lib",
        "/usr/lib",
    ];
    for dir in &candidates {
        let p = Path::new(dir);
        if p.join("libz3.dylib").exists() || p.join("libz3.so").exists() {
            println!("cargo:rustc-link-search=native={}", dir);
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir);
            break;
        }
    }
}
