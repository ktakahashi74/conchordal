//! Observation namespaces of the sounding inhabitants. `core` treats them as opaque.
//! VOICE and FLORA equal the `harmonic_relations::Source::kind` values that enter
//! dedicated random draws, so they must not change.
use crate::core::stream::loo::OwnerKey;

pub(crate) const VOICE: u8 = 0;
pub(crate) const FLORA: u8 = 1;
pub(crate) const RAIN: u8 = 2;

pub(crate) fn voice(id: u64, generation: u32) -> OwnerKey {
    OwnerKey {
        namespace: VOICE,
        id,
        generation,
    }
}

pub(crate) fn flora(id: u64) -> OwnerKey {
    OwnerKey {
        namespace: FLORA,
        id,
        generation: 0,
    }
}

pub(crate) fn rain(id: u64) -> OwnerKey {
    OwnerKey {
        namespace: RAIN,
        id,
        generation: 0,
    }
}
