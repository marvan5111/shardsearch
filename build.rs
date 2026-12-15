fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Vendored protoc so `cargo build` works without installing protobuf-compiler.
    std::env::set_var("PROTOC", protoc_bin_vendored::protoc_bin_path()?);
    println!("cargo:rerun-if-changed=proto/shardsearch.proto");
    tonic_prost_build::compile_protos("proto/shardsearch.proto")?;
    Ok(())
}
