mod engine;

use godot::prelude::*;
use ort::session::Session;
use std::time::Instant;

struct HybridPitchExtension;

#[gdextension]
unsafe impl ExtensionLibrary for HybridPitchExtension {}

#[derive(GodotClass)]
#[class(base=Node)]
struct PitchSmokeTest {
    base: Base<Node>,
}

fn load_swiftf0() -> ort::Result<Session> {
    let env = ort::init().with_name("hybrid_pitch").build()?;
    let session = Session::builder(&env)?
        .with_intra_threads(1)?
        .commit_from_file(r"models\swiftf0.onnx")?;
    Ok(session)
}

#[godot_api]
impl INode for PitchSmokeTest {
    fn init(base: Base<Node>) -> Self {
        Self { base }
    }

    fn ready(&mut self) {
        let t0 = Instant::now();
        match load_swiftf0() {
            Ok(_) => godot_print!("[OK] ort loaded swiftf0.onnx in {:?}", t0.elapsed()),
            Err(e) => { godot_error!("[FAIL] ort failed: {:?}", e); }
        }
    }
}
