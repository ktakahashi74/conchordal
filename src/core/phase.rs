use std::f32::consts::{PI, TAU};

#[inline]
pub fn wrap_0_tau(x: f32) -> f32 {
    x.rem_euclid(TAU)
}

/// Normalize to the range [-PI, PI).
#[inline]
pub fn wrap_pm_pi(x: f32) -> f32 {
    (x + PI).rem_euclid(TAU) - PI
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_0_tau_in_range() {
        let values = [-10.0 * TAU, -TAU, -PI, -0.1, 0.0, PI, TAU, 3.5 * TAU];
        for v in values {
            let w = wrap_0_tau(v);
            assert!((0.0..TAU).contains(&w), "wrap_0_tau out of range: {w}");
        }
    }

    #[test]
    fn wrap_pm_pi_in_range() {
        let values = [-10.0 * TAU, -TAU, -PI, -0.1, 0.0, PI, TAU, 3.5 * TAU];
        for v in values {
            let w = wrap_pm_pi(v);
            assert!((-PI..PI).contains(&w), "wrap_pm_pi out of range: {w}");
        }
    }
}
