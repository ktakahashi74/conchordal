use super::db_floor::EPS_POWER;

/// Convert amplitude ratio to dB (20*log10).
pub fn amp_to_db(a: f32) -> f32 {
    20.0 * (a.max(EPS_POWER.sqrt())).log10()
}
