fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        embed_resource::compile("pic/tifa.rc", embed_resource::NONE);
    }
    println!("cargo:rerun-if-changed=pic/tifa.rc");
    println!("cargo:rerun-if-changed=pic/tifa.ico");
}
