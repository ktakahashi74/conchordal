pub mod frame;
#[cfg(all(target_arch = "wasm32", feature = "browser"))]
pub use frame as viewdata;
#[cfg(all(target_arch = "wasm32", feature = "browser"))]
mod browser;
#[cfg(all(target_arch = "wasm32", feature = "browser"))]
#[path = "../../src/core/db/amplitude.rs"]
mod db;
#[cfg(all(target_arch = "wasm32", feature = "browser"))]
#[path = "../../src/core/db/floor.rs"]
mod db_floor;
#[cfg(all(target_arch = "wasm32", feature = "browser"))]
mod ui;
