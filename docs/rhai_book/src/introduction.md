# Introduction

[日本語版](/ja/docs/rhai/)

Conchordal is a psychoacoustic instrument for generative composition. Rhai is
its scenario language: it directs the instrument without reducing a piece to a
fixed note schedule. You shape a perceptual consonance field and a shared
rhythmic terrain, then let populations of living voices, spectral growth, and
impact textures move, survive, and reorganize inside them.

A scenario script builds **PopulationSpecs** (and optional **FloraSpecs** or
**RainSpecs**), places each one into the field as a stable **Population**, and
guides the terrain its **Voices** inhabit. Together those inhabitants form the
runtime **Community**. Harmony emerges from psychoacoustic roughness and
harmonicity; rhythm emerges from a single shared meter driven solely by the
sound the Community radiates. The script is a director, not a sequencer.

Conchordal v0.6.0 is an alpha release for composers, researchers, and
developers exploring this model directly. The model is described in its own
terms rather than hidden behind conventional DAW vocabulary.

## How this book is organized

- **Tutorial** gets a first sound out, sets up editor support, and walks through
  performing, replaying, and inspecting a run:
  [Quick Start](tutorial/quick_start.md),
  [Editor Setup (LSP)](tutorial/editor_setup.md), and
  [Performance](tutorial/observing.md).
- **Concepts** builds the instrument from a single Population to the full
  ecological and temporal model:
  [Population — A Persistent Unit of Voices](concepts/voice_life.md),
  [Voice and Landscape — Sound–Environment Feedback](concepts/ecological_loop.md),
  [Consonance Field — A Terrain for Evaluating Pitch](concepts/consonance.md),
  [Rhythm — Opportunities, Actions, and Rest](concepts/rhythm.md),
  [Flora and Rain](concepts/flora.md),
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
