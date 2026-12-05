pub(crate) const DEFAULT_ATTACK_COST_FRACTION: f32 = 0.02;
pub(crate) const DEFAULT_ATTACK_RECHARGE_FRACTION: f32 = 0.5;

#[derive(Debug, Clone, Default)]
pub struct LifecycleConfig {
    pub endurance_sec: Option<f32>,
    pub recovery_sec: Option<f32>,
    pub attack_cost_fraction: Option<f32>,
    pub attack_recharge_fraction: Option<f32>,
    pub continuous_recharge_score_low: Option<f32>,
    pub continuous_recharge_score_high: Option<f32>,
    pub selection_environment: bool,
    pub dissonance_penalty: f32,
}
