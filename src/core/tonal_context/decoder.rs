//! Author-rule approximation: tabulated probe PP, retaining the observed L and G.
use super::*;

const PERIOD: usize = STEP * 2560;
const LOW_LOG2: f64 = 5.78135971352466 - 7. / 8.;
const GRID_CENTS: f64 = 1.;

fn probe(j: usize, hz: f64) -> f64 {
    if j >= 28800 {
        return 0.;
    }
    let u = j as f64 / 48000.;
    let e = if u < 0.01 {
        (1. - (std::f64::consts::PI * u / 0.01).cos()) / 2.
    } else if u >= 0.59 {
        (1. - (std::f64::consts::PI * (0.6 - u) / 0.01).cos()) / 2.
    } else {
        1.
    };
    0.1 * e * (2. * std::f64::consts::PI * hz * u).sin()
}

#[derive(Debug)]
struct Table {
    first: isize,
    rows: Vec<[f64; W]>,
}
impl Table {
    fn new(blank: &Model, hz: f64, previous: &[[f64; W]]) -> Self {
        let mut model = blank.clone();
        let first = model.pitch.frame as isize - previous.len() as isize - 147;
        let mut rows = previous.to_vec();
        for j in 0..40000 {
            if let Some(frame) = model.push(probe(j, hz)) {
                rows.push(frame.pp);
                if frame.index >= 147 + 61 {
                    break;
                }
            }
        }
        assert!(rows.len() > 70);
        Self { first, rows }
    }
    fn sample(&self, time: f64, lag: usize) -> Option<f64> {
        let x = time - self.first as f64;
        if x < 0. {
            return None;
        }
        let i = x.floor() as usize;
        let a = self.rows.get(i)?[lag];
        let b = self.rows.get(i + 1)?[lag];
        Some(a + (b - a) * x.fract())
    }
}

pub(crate) struct Decoder {
    tables: Vec<Table>,
}
impl std::fmt::Debug for Decoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Decoder")
            .field("tables", &self.tables.len())
            .finish()
    }
}

impl Decoder {
    #[cfg(test)]
    pub(crate) fn unqueried_for_test() -> Arc<Self> {
        Arc::new(Self { tables: Vec::new() })
    }

    pub(crate) fn new() -> Self {
        let mut blank = Model::new(48000);
        let mut previous = Vec::new();
        for _ in 0..PERIOD {
            if let Some(frame) = blank.push(0.) {
                previous.push(frame.pp);
            }
        }
        let previous = &previous[previous.len() - 2..];
        let count = ((8000_f64.log2() - LOW_LOG2) * 1200. / GRID_CENTS).ceil() as usize + 1;
        let tables = (0..count)
            .map(|i| {
                let hz = (LOW_LOG2 + i as f64 * GRID_CENTS / 1200.).exp2();
                Table::new(&blank, hz, previous)
            })
            .collect();
        Self { tables }
    }
    pub(super) fn query_memory(
        &self,
        n0: u64,
        frame: u64,
        local: &[f64; W],
        glob: &[f64; W],
        hz: f64,
    ) -> Option<f64> {
        if frame == 0 || !(55. * 2_f64.powf(-7. / 8.)..=8000.).contains(&hz) {
            return None;
        }
        let x = ((hz.log2() - LOW_LOG2) * 1200. / GRID_CENTS).max(0.);
        let lo = x.floor() as usize;
        let a = self.tables.get(lo)?;
        let b = self.tables.get(lo + 1)?;
        let mut local = *local;
        let mut glob = *glob;
        let al = 2_f64.powf(-1. / (FA / STEP as f64 * 0.1));
        let ag = 2_f64.powf(-1. / (FA / STEP as f64 * 1.5));
        let first = ((n0 + 9600) * 147).div_ceil(PERIOD as u64);
        let end = ((n0 + 28800) * 147).div_ceil(PERIOD as u64);
        let origin = n0 as f64 * 147. / PERIOD as f64;
        let mut sum = 0.;
        for k in frame..end {
            for i in 0..W {
                let pa = a.sample(k as f64 - origin, i)?;
                let pb = b.sample(k as f64 - origin, i)?;
                let pp = pa + (pb - pa) * x.fract();
                local[i] = al * local[i] + pp;
                glob[i] = ag * glob[i] + pp;
            }
            if k >= first {
                sum += pearson(&local, &glob)?;
            }
        }
        (end > first).then_some(sum / (end - first) as f64)
    }
}
