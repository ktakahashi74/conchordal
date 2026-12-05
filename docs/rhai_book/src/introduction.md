# Introduction

[日本語版](/ja/docs/rhai/)

Conchordal is a psychoacoustic instrument for generative composition. Rhai is
its scenario language: it directs the instrument without reducing a piece to a
fixed note schedule. You shape a shared acoustic **Habitat** — its perceptual
consonance terrain and shared meter — and place inhabitants inside it whose
behavior is determined solely by the sound they radiate and hear.

The engine's psychoacoustic core does not fix a closed set of inhabitant kinds:
any resident shares the same `place()`, routing, live-update, and `release()`
contract. The current release provides **Populations** of living **Voices** as
the instrument's Core foundation, alongside **Flora** and **Rain** as
Experimental authored inhabitants. Together all placed residents form the
runtime **Community**. Harmony emerges from psychoacoustic roughness and
harmonicity; rhythm emerges from a single shared meter driven solely by the
sound the Community radiates. The script is a director, not a sequencer.

Conchordal v0.5.0 is an alpha release for composers, researchers, and
developers exploring this model directly. The model is described in its own
terms rather than hidden behind conventional DAW vocabulary.

## How this book is organized

- **Tutorial** gets a first sound out, sets up editor support, and walks through
  performing, replaying, and inspecting a run:
  [Quick Start](tutorial/quick_start.md),
  [Editor Setup (LSP)](tutorial/editor_setup.md), and
  [Performance](tutorial/observing.md).
- **Concepts** defines the shared **Habitat** and the inhabitants currently
  built on it, then develops the ecological, perceptual, and structural model:
  [Habitat and Inhabitants — Sound-Coupled Ecology](concepts/inhabitants.md)
  ([Population — Voices with Identity](concepts/voice_life.md),
  [Flora — Growth over a Band](concepts/flora.md),
  [Rain — Impacts and What They Strike](concepts/rain.md)),
  [Voice and Landscape — Sound–Environment Feedback](concepts/ecological_loop.md),
  [Consonance Field — A Terrain for Evaluating Pitch](concepts/consonance.md),
  [Rhythm — Opportunities, Actions, and Rest](concepts/rhythm.md),
  [Musical Memory and Form](concepts/memory_and_form.md),
  [Routing and the Listener Twin](concepts/routing.md),
  [Timeline and Structure](concepts/timeline.md), and
  [Mechanism Evidence and Choices](concepts/evidence.md).
- **Reference** contains the generated
  [API Reference](reference/api.md) and the 18-sample
  [Curated Samples](reference/samples.md) listening path. The API is organized
  into four tiers — **Core API**, **Experimental**, **Mechanism Tuning**, and
  **Research Controls**. Start with Core and Experimental; reach for the lower
  tiers only when a piece specifically requires them.

Every `rhai` code block in this book is compiled against the real script engine
by the test suite so the examples stay in sync with the current API.
