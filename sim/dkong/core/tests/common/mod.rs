use killscreen_dkong_core::{MotionTables, Scene};

/// The made-up tables of the synthetic scene.
pub fn made_up_tables() -> MotionTables {
    let scene = include_str!("../../../validation/synthetic_scene.json");
    Scene::from_json(scene).expect("valid synthetic scene").tables
}
