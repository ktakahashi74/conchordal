+++
title = "Technical Note: The Physics of Conchordal"
description = "A deep dive into the psychoacoustic algorithms, logarithmic signal processing, and artificial life strategies powering the Conchordal ecosystem."
template = "page.html"
[extra]
author = "Koichi Takahashi"
last_updated = "2026-12-22"
source_version = "0.6.0"
revision_scope = "Unified meter driven by heard attacks, direct MeterState, VoiceLife/TonePool/Voice actuator architecture, Rain and Room acoustics, filterbank power in place of NSGT, partitioned room convolution, and present-tense mathematical synthesis"
+++

# 1. Introduction: The Bio-Acoustic Paradigm

Conchordal departs from the symbolic conventions of generative music and computational audio. Where traditional systems operate on quantized pitch grids (MIDI, equal temperament) and discretized time (BPM, bar lines), Conchordal runs a continuous, biologically grounded simulation of auditory perception. Musical structure is treated not as an artifact of symbolic sequencing, but as an emergent property of acoustic survival.

This technical note describes the running system through its mathematics, signal processing, and ecological dynamics. It details how Conchordal combines principles of psychoacoustics—critical-band interference, virtual pitch fusion, and neural beat resonance—with an autonomous ecosystem of living acoustic inhabitants. In this habitat, Voices, Flora, and Rain interact strictly through radiated sound and the shared perceptual terrains derived from it.

The document follows the four architectural pillars mirroring the Manifesto's two perceptual axes:

1. **The Psychoacoustic Coordinate System** (§2): `Log2Space` and the ERB scale replacing linear Hertz and discrete note numbers.
2. **The Frequency Axis — the Auditory Landscape** (§3): the causal DSP pipeline deriving Roughness ($R$), Harmonicity ($H$), Consonance ($C$), habituation, and harmonic support from audio.
3. **The Temporal Axis — the Emergent Meter** (§4): a single beat oscillator driven by heard attacks and integer-ratio hierarchy that infers metrical structure from the habitat's own sound.
4. **The Life Engine** (§5): the agent and population models governing Voices, Flora, and Rain, along with optional cognitive memory and form layers.

Mechanisms throughout the system are classified by their evidentiary basis: **principles** (published sensory or psychoacoustic models active by default), **candidates** (published formal hypotheses exposed as opt-in composer controls), and **author rules** (compositional or ecological dynamics authored specifically for the instrument). Detailed design history, numerical registrations, and acceptance records live in the repository's design ledger ([`docs/design-notes/technote-ledger.md`](https://github.com/ktakahashi74/conchordal/blob/main/docs/design-notes/technote-ledger.md)).

# 2. The Psychoacoustic Coordinate System

Human pitch perception is logarithmic: perceived intervals depend on frequency ratios rather than linear differences in Hertz. Conchordal aligns all spectral analysis, kernel projection, and ecological navigation to a cochlear-inspired coordinate system, `Log2Space`.

## 2.1 The Log2 Space Foundation

`Log2Space` maps physical frequency $f$ (Hz) to logarithmic pitch coordinate $l$ (octaves) and back:

$$ l(f) = \log_2(f), \qquad f(l) = 2^l $$

An increment of $1.0$ corresponds to one octave. The space is discretized by a resolution parameter `bins_per_oct` ($B$, typically $48$ or $96$), yielding constant step size $\Delta l = 1/B$ across the entire spectrum. Over a configured frequency range $[f_{\min}, f_{\max}]$, the grid contains

$$ N = \left\lfloor \frac{\log_2(f_{\max}) - \log_2(f_{\min})}{\Delta l} \right\rfloor + 1 $$

bins with precomputed parallel tables `centers_log2` ($l_i = \log_2(f_{\min}) + i\,\Delta l$) and `centers_hz` ($f_i = 2^{l_i}$), avoiding repeated `log2` and `pow` evaluations inside inner DSP loops. Every exposed terrain vector (`_scan`) is strictly aligned to `Log2Space` bins and indexed via log2-to-bin interpolation.

## 2.2 Constant-Q Bandwidth Characteristics

On `Log2Space`, bin width $\Delta f_i$ scales proportionally with center frequency $f_i$, giving a constant quality factor $Q = f / \Delta f$. This geometry matches octave invariance for harmonic templates. Frequency selectivity in the causal auditory front end (§3.1) is instead determined by ERB-dependent filter bandwidths, independent of output-bin spacing.

## 2.3 The Equivalent Rectangular Bandwidth (ERB) Scale

Critical bands on the basilar membrane are wider at low frequencies than a pure logarithmic grid implies. Sensory roughness therefore operates on the Equivalent Rectangular Bandwidth (ERB) scale of Glasberg & Moore (1990) in `core/erb.rs`:

$$ E(f) = 21.4 \log_{10}(0.00437 f + 1), \qquad \mathrm{BW}_{\mathrm{ERB}}(f) = 24.7(0.00437 f + 1) $$

The engine maintains a dual view of the spectrum: `Log2Space` for pitch geometry and harmonic templates, and the ERB domain for critical-band masking and roughness interference.

# 3. The Frequency Axis: The Auditory Landscape

Consonance arises from two separable auditory percepts. **Sensory dissonance** (roughness) is bottom-up: partials within the same critical band interfere on the basilar membrane, producing rapid beating that peaks near a quarter critical band and fades beyond one critical band (Plomp & Levelt). **Tonal fusion** (harmonicity) is structural: phase-locked auditory brainstem templates bind harmonically related partials into a single real or virtual fundamental (Stumpf; Terhardt). Consonance integrates low roughness with strong fusion.

Conchordal computes both fields continuously from its own radiated audio and stores them in the shared **Landscape**—a `Log2Space`-aligned scalar field read by every inhabitant. Because agents interact through the shared field rather than pairwise, ecological evaluation scales as $O(N)$ with population size rather than $O(N^2)$.

## 3.1 Causal Auditory Analysis

`AuditoryFrontEnd` (`core/auditory_frontend.rs`) converts real PCM into a `Log2Space`-aligned subjective-intensity density. The same causal front end analyzes habitat audio for the ecology, presentation audio for `ListenerTwin`, and subtracted `mix − own` PCM for self-exclusion.

### 3.1.1 Filterbank and Hop Statistics

Each channel is a cascade of four complex one-pole filters with positive pole angle, unity peak gain at its center $f_c$, and bandwidth

$$ b_c = \frac{1}{4}\cdot 1.0186\left(24.7 + \frac{f_c}{9.265}\right)\,\mathrm{Hz}. $$

Channel centers lie on the LTFAT ERB-number scale $e(f) = 9.2645\ln(1 + 0.00437f)$ at intervals of $0.1875$, anchored at $1000\,\mathrm{Hz}$. At $48\,\mathrm{kHz}$ the analysis grid spans roughly $20.0\,\mathrm{Hz}$ to $12.45\,\mathrm{kHz}$ (stopping where standard ISO 226 equal-loudness data end), flanked by a $0.375$ ERB-number margin giving $198$ channels from $14.57\,\mathrm{Hz}$ to $12.89\,\mathrm{kHz}$. Autonomous Voice pitch targets operate within $30.0\,\mathrm{Hz}$ to $8000\,\mathrm{Hz}$.

Over each hop of $N$ samples, channel $c$ accumulates energy $E_h = \sum |z[n]|^2$ and lag-one complex correlation $S_h = \sum z[n]\overline{z[n-1]}$, retaining a sliding boxcar of $n_c = \max\!\big(1, \lceil f_s / (N\cdot 0.75\,\mathrm{ERB}(f_c))\rceil\big)$ hops so low-frequency channels integrate over longer windows than high-frequency ones. Frequency reassignment and real mean-square power come from the same complex correlation:

$$ \hat f_c = \frac{f_s}{2\pi}\arg\sum_h S_h, \qquad d_c = \frac{2\left|\sum_h S_h\right|}{n_c N\,G(\hat f_c)}, \qquad G(f) = \sum_j |H_j(f)|^2 $$

where $G(f)$ is the precomputed filterbank coverage function. Incoherent noise drives $\sum S_h \to 0$, suppressing spurious tonal deposits.

### 3.1.2 Critical-Band Weighting and Subjective-Intensity Density

Reassigned powers form a local critical-band context via a fourth-power ERB-width kernel (computed efficiently with sixth-order moments in $1/32$-ERB buckets within $\pm 4$ ERB units):

$$ P_{\mathrm{cb}}(x) = \sum_j d_j \left[1 + \left(\frac{x_j - x}{1.0186\,\mathrm{ERB}(x)}\right)^2\right]^{-4}. $$

For each deposit with context $P = \max(P_{\mathrm{cb}}, d)$ and interpolated cell width $du$ in ERB units, a continuous silence gate $\gamma = \max(0, 1 - 10^{-6}/(P/du))$ and A-weighting power gain $A_w(x)$ yield the compressed mass:

$$ m = \gamma\,\frac{d}{P}\left(\frac{A_w(x)\,P}{P_{\mathrm{ref}}}\right)^{\texttt{loudness\_exp}} $$

with default `loudness_exp = 0.23`. Masses are linearly interpolated onto adjacent `Log2Space` bins, divided by bin cell widths, and smoothed by a leaky integrator with time constant `analysis.tau_ms` (default $10\,\mathrm{ms}$). The resulting `subjective_intensity` density feeds both Roughness and Harmonicity; its integral gives `loudness_mass`.

### 3.1.3 Conditional Spectral Power and `ListenerTwin`

Physical power comes from the same causal filterbank and is projected only when an active consumer needs it (report export, Flora resource analysis, or opt-in temporal taps); spectral history summarizes it for reports. Each channel's hop energy is placed at the channel's instantaneous frequency $f$, split linearly between the two nearest `Log2Space` bins, and divided by the bank's summed squared response $C(f)$ there, so a sine of amplitude $A$ contributes $A^2/2$. Voice and Flora H/R self-exclusion observers skip this projection. A self-exclusion observer whose own PCM has been silent since birth hears exactly the stream's input, so it reads the stream's analysis until the first hop that differs and then continues on a copy of the stream's state.

At hop $K$, the simulation worker reads analysis frame $K-1$ (stamped at frame end). Any input discontinuity resets filter and boxcar state and holds publication until a full analysis window (`window_samples`, $16{,}384$ samples / $341.3\,\mathrm{ms}$ at $48\,\mathrm{kHz}$) fills.

A parallel analysis stream runs **`ListenerTwin`** on the presentation bus—what the audience actually hears—computing adapted stability, nearby reachable improvement, static pull, and sensory salience. `ListenerTwin` groups positive bin masses by ascent to local mass maxima so a single sounding component spread across adjacent bins contributes once. A passive short-horizon predictor also tracks presentation-side arrival score and conditional entropy (uncertainty over five outcome classes—unchanged, audible entry, lower, higher, silence—within one presentation beat) for visualization and telemetry; this predictor never drives sound generation. When Direct Cognitive Coupling (`[dcc]`) is enabled, only the presentation-derived `static_pull_level` feeds back into Voice pitch-search temperature (§6.2).

## 3.2 Roughness ($R$): The Plomp–Levelt Model

### 3.2.1 The Interference Kernel

`core/roughness_kernel.rs` defines the ERB-domain interference kernel $K_{\mathrm{rough}}(\Delta z)$ between partials separated by $\Delta z$ ERB-rate units. Using a Sethares difference-of-exponentials core with normalized separation $u = |\Delta z|/\kappa$, directional masking asymmetry $A(\Delta z)$, center-suppression dip $M(\Delta z)$, and an optional neural Gaussian term $N(\Delta z)$:

$$ S(\Delta z) = G\,\max\!\big(0,\, e^{-bu} - e^{-cu}\big)\,A(\Delta z) $$

$$ M(\Delta z) = \left(1 - e^{-\Delta z^2 / (2\sigma_{\mathrm{sup}}^2)}\right)^p, \qquad N(\Delta z) = e^{-\Delta z^2 / (2\sigma_n^2)} $$

$$ K_{\mathrm{rough}}(\Delta z) = (1 - w_n)\,S(\Delta z)M(\Delta z) + w_n N(\Delta z). $$

The default $w_n = 0$ selects the cochlear Sethares path peaking near $0.25\,\mathrm{ERB}$, with $M(0) = 0$ eliminating self-roughness of an isolated pure tone.

### 3.2.2 ERB-Domain Convolution

To evaluate roughness in $O(N)$ time rather than $O(N^2)$ pairwise summations, the `Log2Space` subjective-intensity density is resampled onto a uniform ERB grid $A(z)$ and convolved with the precomputed kernel:

$$ R_{\mathrm{shape}}(z) = (A * K_{\mathrm{rough}})(z) = \int A(z - \tau)\,K_{\mathrm{rough}}(\tau)\,d\tau. $$

### 3.2.3 Physiological Saturation Mapping

Raw convolution output $R_{\mathrm{shape}}$ is normalized by reference roughness levels $r_{\mathrm{ref,peak}}$ and $r_{\mathrm{ref,total}}$ to obtain dimensionless ratios $x$, then mapped into $R_{01} \in [0,1]$ through a continuous piecewise saturation curve parameterized by `roughness_k` ($k > 0$, default $(1/0.7) - 1 \approx 0.4286$):

$$
R_{01}(x; k) = \begin{cases}
0 & \text{if } x \le 0 \\
\dfrac{x}{1 + k} & \text{if } 0 < x < 1 \\
1 - \dfrac{k}{x + k} & \text{if } x \ge 1.
\end{cases}
$$

The curve is linear below the reference ($x < 1$), continuous at $x = 1$ with value $1/(1+k)$, and saturates smoothly toward $1$ as $x \to \infty$. `roughness_k` belongs to the sensation model; how strongly the ecology penalizes roughness is controlled separately by composer valuation (§3.4).

## 3.3 Harmonicity ($H$): The Sibling Projection Algorithm

While roughness segregates clashing components, **Harmonicity ($H$)** attracts agents toward tonal fusion by approximating virtual-root detection in log-frequency space.

Any spectral component at frequency $f$ implies candidate roots at its subharmonics $f/k$ ($k = 1, 2, \dots, K$). On `Log2Space`, harmonic ratios are constant bin offsets $\log_2(k)$, permitting a two-pass projection:

1. **Downward Projection (Root Search)**: Each bin gathers harmonic evidence from above with decaying weights $k^{-\rho}$ and compression exponent $\gamma$:

   $$ \mathrm{Roots}[i] = \left(\sum_{k=1}^{K} k^{-\rho}\,A\!\left[i + \log_2(k)\right]\right)^{\gamma}. $$

2. **Upward Projection (Harmonic Resonance)**: Each virtual root projects tonal stability upward onto all of its natural harmonics, subtracting an adjustable self-diagonal bias controlled by $w_{\mathrm{diag}}$:

   $$ H[i] = \max\!\left(0,\; \sum_{m=1}^{K} m^{-\rho}\,\mathrm{Roots}\!\left[i - \log_2(m)\right] - (1 - w_{\mathrm{diag}})\left(\sum_{k=1}^{K} k^{-2\rho}\right) A[i]\right). $$

An optional absolute-frequency temporal fine-structure (TFS) gate tapers fusion above the phase-locking limit, and $H$ is peak-normalized to $H_{01} \in [0, 1]$.

No interval names exist in the engine, yet the integer-ratio harmonic templates naturally sculpt tonal gravity wells: a single tone at $200\,\mathrm{Hz}$ projects a strong virtual root at $100\,\mathrm{Hz}$ ($f/2$), which in turn illuminates $300\,\mathrm{Hz}$ ($3{:}2$, perfect fifth) and $500\,\mathrm{Hz}$ ($5{:}2$, major tenth), inviting agents to condense into an open-position triad purely through spectral overlap.

## 3.4 Consonance Integration and Harmonic Support

Consonance integrates $H_{01}$ and $R_{01}$ in two layers.

**Layer 1 — Bilinear Consonance Kernel:**

$$ C_{\mathrm{score}} = a\,H_{01} + b\,R_{01} + c\,H_{01}R_{01} + d $$

Default coefficients are $a = 1.0$, $b = -1.35$, $c = 1.0$, $d = 0.0$. Because $b < 0$, roughness penalizes fitness; because $c > 0$, strong harmonic fusion partially mitigates roughness. Two composer valuation controls modulate this kernel without altering sensed $H_{01}$ or $R_{01}$:

- `set_roughness_aversion(w)` (default $1$, clamped to $[0, 100]$) scales $b$, $c$, and the density gain $\rho$ by $w$ ($\rho_{\mathrm{eff}} = \rho w$). Setting $w = 0$ makes valuation indifferent to roughness.
- `set_harmonicity_preference(w_H)` (default $1$, clamped to $[0, 100]$) scales $a$ by $w_H$ and raises density harmonicity to $H_{01}^{w_H}$ (with $0^0 = 1$).

**Layer 2 — Representations (Base and Habituation-Eroded):**

| Quantity | Formula | Range | Role |
| :--- | :--- | :--- | :--- |
| $C_{\mathrm{score}}$ | $aH_{01} + bR_{01} + cH_{01}R_{01} + d$ | $(-\infty, +\infty)$ | Base bilinear fitness |
| $C_{\mathrm{level01}}$ | $\sigma(\beta(C_{\mathrm{score}} - \theta))$ | $[0, 1]$ | Un-eroded sigmoid level ($\beta=2, \theta=0$) |
| $C_{\mathrm{density\_mass}}$ | $\max\!\big(0,\; H_{01}^{w_H}(1 - \rho_{\mathrm{eff}} R_{01})\big)$ | $[0, +\infty)$ | Base spawn density mass |
| $C_{\mathrm{score}}^{\mathrm{eff}}$ | $\theta + (C_{\mathrm{score}} - \theta)(1 - h)$ | $(-\infty, +\infty)$ | Eroded score for movement and prediction |
| $C_{\mathrm{level01}}^{\mathrm{eff}}$ | $\sigma(\beta(C_{\mathrm{score}}^{\mathrm{eff}} - \theta))$ | $[0, 1]$ | Eroded level for metabolism and listener |
| $C_{\mathrm{density\_mass}}^{\mathrm{eff}}$ | $(1 - h)\,C_{\mathrm{density\_mass}}$ | $[0, +\infty)$ | Eroded mass for range-local spawn |

where $\sigma(x) = 1/(1 + e^{-x})$ and $h \in [0, 1]$ is the Landscape habituation state (§3.5). Field placement (`SpawnStrategy::Field`) slices the requested frequency extent, masks occupied bins, normalizes locally, and falls back to unoccupied-uniform then full-range uniform if mass is zero. Voices placed with `consonance()` or born through `respawn_consonance()` then tune by ear: the partials sounding in the last third of a second of habitat sound are read from its spectrum, and the pitch moves by at most one bin (12.5 cents) to where the Voice's own partials beat most slowly against them. Free moves by `seek_consonance()` land the same way, and a landing within one cent of the held pitch counts as no move. In research builds, setting `birth_surrogate = true` in configuration replaces point sampling at birth with an ERB-weighted integral of a direct single-body density model over the terrain for supported `Sine` and `Harmonic` recipes.

### Reference-Dependent Harmonic Support and Temporal Relations

Beyond point-wise $C_{\mathrm{score}}$, two opt-in author-rule families evaluate how a candidate body reshapes the collective harmonic-root support distribution $r = A e$ (where $A$ is the downward harmonicity operator and $e$ is the heard auditory density). These generation rules require a `--features research` build and have zero default weights. The native and browser Harmony displays use the observation layer in the default build.

1. **Instantaneous support valuation** (`set_support_focus_preference`, `set_support_conflict_preference`, `set_related_novelty_preference`): publishes log-grid gradients $g_C = \partial C/\partial e$ (focus concentration), $g_D = \partial D/\partial e$ (template conflict), and $k = Ke$ (shared-support relatedness). For a body's cached single-body partials $(y_k, q_k)$,

   $$ V_{\mathrm{body}}(f) = \sum_k q_k\big[w_C\,g_C(y_k) + w_D\,g_D(y_k)\big] + w_N\,\frac{4\sum_k k(y_k)\max(0,\,q_k - e(y_k))}{\left(\sum e + \sum q\right)^2}. $$

   At legal action opportunities, focus and novelty also compare time-averaged local trajectory previews (onset, wait, hold, release) over the next decision window against the heard reference.
2. **Temporal harmonic relations** (`follow_harmonic_relations`, `follow_harmonic_continuation`, signed weights in $[-1, 1]$): For endless scores, `observe_harmonic_relations(max_sources)` reserves observation. The model learns recurrent support transitions exclusively from sample-timestamped acoustic support and executed renderer events during the current performance—with no key profiles, chord labels, or external corpus. Candidate previews form additive root distributions $r' = r + \sum_k q_k a_{y_k}$, $p' = r'/\sum r'$, and retrieve up to $16$ bounded correspondence hypotheses in a square-root support embedding. Relations score changing destinations; continuation scores retaining, waiting, or declining birth.

## 3.5 Landscape Habituation and Per-Voice Adaptation

Consonance is not treated as an inexhaustible resource. When `[psychoacoustics.habituation]` is enabled (the default), `HabituationField` maintains a per-bin erosion state $h_i \in [0, 1]$ on both the habitat and presentation streams. In the default `channel_p` mode, the drive follows where sound actually occurs:

$$ d_i^{\mathrm{raw}} = \frac{s_i}{\max_j s_j}, \qquad d_i = \frac{d_i^{\mathrm{raw}}}{d_i^{\mathrm{raw}} + r_{\mathrm{ref}}} $$

(zero in silence). Alternative configuration modes drive habituation from `root_projection` ($L_i P_i$, eroding silent harmonic relatives) or `channel_q` (averaging states at a candidate's partial positions). The state relaxes asymmetrically:

$$ h_i(t + \Delta t) = a\,h_i(t) + (1 - a)\,d_i, \qquad a = e^{-\Delta t/\tau} $$

with $\tau = \tau_e = T_s / \ln 10$ while rising (`satiation_sec = 5.0`) and $\tau = \tau_r = T_r / \ln 10$ while recovering (`recovery_sec = 8.0`), and `ref_drive = 0.25`. As $h_i$ rises, $C_{\mathrm{score}}^{\mathrm{eff}}$ relaxes toward the neutral threshold $\theta$ and density mass scales by $(1 - h_i)$. Voices and `ListenerTwin` read effective views; Flora growth reads un-eroded base views (using its own band-resource depletion instead), while Flora's radiated sound still drives shared habituation.

Separately from shared habituation, each Voice's `AdaptationContext` maintains fast boredom and slow familiarity over *other* Voices' part of the fundamental-occupancy field, adding a local candidate offset during pitch search.

# 4. The Temporal Axis: The Emergent Meter

Musical time comprises three distinct percepts: **rhythm** (the surface pattern of onsets), **pulse** (the inferred tactus), and **meter** (hierarchical nested periodicities of subdivision, beat, and measure). Rather than scheduling notes on a master metronome, Conchordal models meter as a percept inferred from sound and fed back into ecological timing.

## 4.1 The Single `MeterNetwork`

The habitat has **one** production `MeterNetwork` (`core/meter.rs`), driven solely by the attacks heard in the habitat audio—never by internal commanded onset triggers. Voices, Flora, and Rain all observe this same production meter, and `rhythm_role` influences the pulse strictly through radiated onset amplitude. A second independent instance, with the same composer-set tempo range and stability, runs on the presentation bus for `ListenerTwin`.

**Heard attacks.** `core/attack_listener.rs` reads 32 critical bands, 1 ERB wide and 1 ERB apart from 30 Hz to 8 kHz, 200 times a second. The power $P_b$ of a band becomes a loudness by Stevens' power law, and a trace $M_b$ holds what was heard and fades with $\tau = 0.4\,\mathrm{s}$, as forward masking does:

$$ L_b = \left(\frac{P_b}{P_0} + 1\right)^{0.3} - 1, \qquad s = \frac{\sum_{40\,\mathrm{ms}} \sum_b \left[L_b - M_b\right]_+}{\max\!\left(\sum_b M_b,\,1\right)}. $$

The salience $s$ is the share of the heard loudness that is new. An attack is confirmed when $s$ reaches $0.15$, at least $60\,\mathrm{ms}$ after the previous one and after $s$ has fallen below half that value. Its time is where the gain began. The constants are engineering values. A held sound and its ripple gain nothing, so they are not counted as attacks.

**Acting on the beat.** A Voice is heard later than its command, and a cloud of drops is heard from its first drop on. If they acted on the heard beat itself, beat and players would follow each other and the tempo would drift to an edge of its range. Every reader of the habitat meter therefore acts on the beat advanced by one learned lead $\lambda$, corrected at each attack by $0.3\,c\,e$, where $c$ is beat confidence and $e$ the time from the beat to the heard attack ($|\lambda|, |e| \le 60\,\mathrm{ms}$).

`MeterNetwork` pairs a self-sustaining forced Hopf limit-cycle oscillator with acoustic recurrence corroboration. Between heard attacks, radius $r$ and phase $\varphi$ evolve as

$$ \dot r = \alpha r + \beta r^3 + F_a\,g\,s(t)\cos\varphi, \qquad \dot\varphi = \omega $$

with $\alpha = 1$, $\beta = -1$, $F_a = 1$, and $g = 1 + \mathrm{stability}$. Because the unforced limit cycle has unit radius, the pulse coasts smoothly across rests and syncopations.

At each heard attack $j$, the meter measures pre-correction phase error $\epsilon_j$, then adjusts period $T$ from the preceding error and phase $\varphi$ from the current error (Large & Jones 1999 gains $\eta_\varphi = 0.6$, $\eta_p = 0.1$):

$$ T^+ = T^-\left(1 + \eta_p\,g\,\frac{\sin\epsilon_{j-1}}{2\pi}\right), \qquad \varphi^+ = \varphi^- - \eta_\varphi\,g\,\sin\epsilon_j. $$

To confirm tempo from acoustic structure rather than chance transients, the meter keeps a $4.06\,\mathrm{s}$ history ($2 \times 2\,\mathrm{s} + 60\,\mathrm{ms}$) of detected onset times. A candidate lag $p$ is corroborated when onsets match one-to-one within $w(p) = \min(0.2p, 60\,\mathrm{ms})$, scored by normalized triangular matching mass $R(p) = M(p)/N$. From a corroborated base rate $f_o = 1/p$, integer-ratio candidates $f_r = r f_o$ for $r \in \{1, \tfrac12, \tfrac13, \tfrac14, 2, 3, 4\}$ inside the tactus band (default $0.5\text{–}4\,\mathrm{Hz}$) are ranked by $S_r\,W(f_r)$, where $S_r = \min(r, 1/r)$ penalizes spurious subdivisions and $W(f) = (1 - s) + s\,P(f)$ applies the composer's temporal prior (§4.4).

First corroboration anchors $\varphi = 0$ to that onset without counting the onset as evidence for itself. Once established, the tactus persists across missing beats (an interval matching $2, 3,$ or $4$ current periods retains the beat). Subdivision phases follow $2\varphi, 3\varphi, 4\varphi$, while measure groupings ($2, 3,$ or $4$ beats per measure) track periodic accent recurrence on the unwrapped beat count.

In research builds, an optional continuous input path (`temporal_meter_t2 = true`, default false) feeds positive rises of the 30×4 AMT 1.6 modulation bands (§5.4) into lag-overlap recurrence inside this same production meter, while heard attacks continue to supply phase and intensity.

## 4.2 Beat Confidence: Phase Locking and Pattern Recurrence

Until a lag is first corroborated, beat, subdivision, and measure confidences remain zero. Afterward, every subsequent detected onset contributes a unit phasor at its pre-correction predicted phase; leaky resultant length over leaky count gives the phase-locking value ($\mathrm{PLV}$, decay time constant $2.5\,\mathrm{s}$; measure accents use $6.0\,\mathrm{s}$).

Each post-confirmation onset also issues a future echo target at $t_i + p$. Matching later onsets against targets within $w(p)$ yields leaky predicted, observed, and matched masses $(N_p, N_o, M)$ and pattern Jaccard score $J = M / (N_p + N_o - M)$. Single-position histories report $\mathrm{PLV}\times\mathrm{presence}$; multi-position rhythmic patterns report $\max(\mathrm{PLV}, J S_r)\times\mathrm{presence}$, allowing syncopated recurring patterns to sustain high confidence without placing every event on beat zero. Subdivision confidence combines harmonic coherence with $\tfrac12(1 - \mathrm{beat\ PLV})$ so an unadorned beat train does not falsely certify subdivisions. In the optional continuous T2 mode, future component overlap supplies $S_R = \rho M/(Q + O - M)$ with $\rho = \min(r, 1/r)$. In silence, the oscillator keeps turning while evidence decays smoothly to zero.

## 4.3 Direct `MeterState` Projection

`MeterNetwork` publishes `MeterState` directly—without an intermediate modulation-band wrapper—containing three `MeterBand` records (`beat`, `subdivision`, `measure`, each carrying `phase`, `freq_hz`, and `confidence`), `attention_level` (attack salience kept distinct from entrainment confidence), `subdivision_ratio` ($0, 2, 3, 4$), and `measure_ratio` ($0, 2, 3, 4$).

Every temporal consumer reads `MeterState` directly:

- `metric()` Voices attract their private `CouplingClock` to `beat.freq_hz`, `beat.phase`, and `beat.confidence`, and optionally modulate onset strength from `measure`.
- Flora advances its private beat clock from `beat` and unlocks subdivision allocation from `subdivision` when `pace()` exceeds $20$.
- Rain optionally weights instantaneous impact probability across `beat`, `subdivision`, and `measure` phases via `follow_meter()`.

## 4.4 Director Priors: Shaping the Temporal Terrain

Two Director priors bend the temporal terrain without ever placing a grid:

- `meter_stability(v)` ($v \in [0, 1]$, default $0$): increases oscillator forcing gain $g = 1 + v$, lowers evidence-presence thresholds while keeping the confidence ceiling at $1$, and weights integer-ratio candidate selection toward the basin center (or $2\,\mathrm{Hz}$ when no basin is declared).
- `temporal_basin(min_hz, max_hz)`: seeds the beat oscillator at the band's arithmetic mean, restricts candidate adoption and tempo adaptation to `[min_hz, max_hz]`, and applies a gentle confidence-attenuated restoring pull proportional to `meter_stability`.

`temporal_basin` also initializes the starting rate of `metric()` Voices and Flora private clocks at its arithmetic center (default $2\,\mathrm{Hz}$), with independent initial phases and zero coupling until sound confirms a beat. `entrained()` and `flow()` Voices keep their separate bodily scale (`intrinsic_rate(hz)`, default $2\,\mathrm{Hz}$).

# 5. The Life Engine: Inhabitants and Autonomy

The Life Engine simulates three acoustic inhabitants inside the shared habitat—**Voices** (organized into Populations), **Flora** (growing spectral biomass), and **Rain** (stochastic impacts and resonant objects)—linked exclusively through radiated sound and sharing common temporal primitives in `life::time/` (`BeatClock`, `Span`, `Sway`, `OnsetResponseCore`).

## 5.1 Voice Architecture and the Sound Pipeline

### 5.1.1 `SoundBody` and Synthesis Backends

Each Voice projects a spectral footprint through one of three `BodyMethod` types:

- **`Sine`**: pure sinusoidal oscillator, minimal spectral spread.
- **`Harmonic`**: additive partial series governed by `TimbreGenotype`—`stiffness` (inharmonic stretching), `brightness` (spectral slope), `comb` (even-harmonic attenuation), `damping` (energy-dependent thinning of upper partials via a slow ~0.5 s energy envelope), `jitter` (1/f pitch fluctuation in cents RMS, set by `motion(cents)`), `unison`/`spread` (detuned layers spanning $\pm 24\cdot\mathrm{spread}$ cents with normalized weights $\mathrm{spread}^{|u|}$), and harmonic vs. metallic partial series.
- **`Modal`**: damped resonator bank (`ModalEngine`) supporting `harmonic`, `odd`, `power`, `stiff_string`, `custom`, `modal_table`, and landscape-derived mode patterns.

`AnyBackend` dispatches `Sine` and `Harmonic` to a cache-friendly struct-of-arrays `OscillatorBank` (64-sample pitch and 1/f motion refresh) and `Modal` to a Damped Modified Coupled Form `ModalEngine`.

The default renderer applies output ADSR directly to body output. In research builds, setting `render_prototype = true` selects an excitation renderer that shapes excitation before body radiation: `Sine` and `Harmonic` respond immediately and stop radiating at effective Off, while `Modal` retains mode-specific free decay after Off, separating effective Off from final Tone disposal.

### 5.1.2 Voice Components

A `Voice` (`life/voice.rs`) coordinates four orthogonal subsystems rather than hard-wiring them together:

- **`PitchController`** (`life/pitch_core.rs`): proposes frequency targets on `Log2Space` via either `PitchHillClimbPitchCore` (local gradient/Metropolis exploration with `neighbor_step_log2`, `tessitura_gravity`, `landscape_weight`, `move_cost`, and `temperature`) or `PitchPeakSamplerCore` (softmax peak sampling with `window_cents`, `top_k`, `sigma_cents`, `random_candidates`, and shared `temperature`).
- **`PhonationEngine`** (`life/phonation_engine.rs`): manages timing clocks (`CouplingClock` or acoustic participation), note duration, `ShapePolicy` (Base/Connect articulation inertia), and `TiePolicy` (same-pitch extension).
- **`VoiceLife`** (`life/voice_life.rs`): encapsulates normalized energy, metabolic drain/recharge, vitality scaling, and viability gating.
- **Voice actuator** (`life/voice_actuator.rs`, implemented on `Voice`): executes one chronological hop pass unifying continuous glide, deferred or thresholded reattack, `ShapePolicy`, `TiePolicy`, habituation spans, and execution-ordered pitch memory.

Habitat-routed Voices carry a subtle `DroneSway` render modulator (author rule: $0.05\,\mathrm{Hz}$ low-frequency breath sway with confidence-weighted depth); presentation-only Voices run unmodulated. Intention and feedback stay decoupled through control-plane **Planned** (proposed target, jump distance, salience) and **Error** (current body pitch vs. target) signals; `PitchController` never reads `Error`.

### 5.1.3 Rendering, `TonePool`, `ExecutionLog`, and Room Acoustics

`ScheduleRenderer` (`life/schedule_renderer.rs`) consumes `PhonationBatch` commands and mixes active audio onto the **habitat bus** and **presentation bus**. Rather than allocating map nodes per onset, active tones reside in a sorted `TonePool` that preserves deterministic `ToneKey` mixdown order while recycling finished `Tone` buffers in steady state and retaining overlapping release tails when a new Tone replaces an old one. Rendering runs block-major across all voices (including phrase-boundary sources), recording completed execution receipts in a preallocated, bounded `ExecutionLog`.

Optional room acoustics (`room()` / `site()`, `core/room.rs`) convolve bus audio with synthesized finite room impulse responses derived from measured ten-octave $T_{30}$ decay profiles and direct-to-reflected ratios for four physical spaces: *Maes Howe*, *St Andrew's Lyddington*, *R1 Reactor Hall*, and *York Minster*. Stereo presentation decorrelation preserves monaural habitat analysis while placing the audience inside the chosen acoustic space. The convolution is non-uniformly partitioned and has zero latency: stages with blocks of 1, 4, 16 and 64 hops cover successively later parts of the response, each through a real FFT and a SIMD complex multiply-accumulate, and output stays exactly zero outside the response's finite support. In `room("both")` without sites, the habitat reflection reuses the presentation result until the two dry buses first differ by a bit.

## 5.2 Lifecycle, Metabolism, and Respawn

`VoiceLife` models acoustic survival on normalized energy $E \in [0, 1]$ (`LifecycleConfig::Sustain`, alongside transient `Decay` articulations):

$$ b = \frac{1}{T_e(1 + p_d)}, \qquad \Delta E_{\mathrm{basal}} = -b\big[1 + p_d(1 - C_{\mathrm{level01}}^{\mathrm{eff}})\big]\,\Delta t $$

$$ \Delta E_{\mathrm{recovery}} = \frac{V(C^{\mathrm{eff}})}{T_r}\,\Delta t, \qquad \Delta E_{\mathrm{attack}} = -f_c + f_r\,C_{\mathrm{level01}}^{\mathrm{eff}} $$

Here $T_e$ is `endurance_sec` (depletion time at zero consonance with recovery and attacks disabled), $p_d$ is `dissonance_penalty` (extending lifetime in consonant regions while preserving zero-fit endurance), $T_r$ is optional `recovery_sec`, $V(C^{\mathrm{eff}})$ is the consonance-viability window signal, and $f_c, f_r$ are `attack_cost_fraction` and `attack_recharge_fraction`. When onset economy is active, amplitude scales with vitality $E^{0.5}$. Energy depletion halts retriggering and fades the Voice out; `phonate_when_viable()` withholds the initial attack until the viability window opens.

By default, metabolism reads $C_{\mathrm{level01}}^{\mathrm{eff}}$ at the Voice's fundamental. Enabling `[body_metabolism]` in a research build instead subtracts each supported Voice's own habitat PCM round-robin (`updates_per_hop`, default budget 2) and integrates the effective consonance score against the Voice's representative body density over ERB cells.

Population-level **respawn** (`respawn_random`, `respawn_hereditary`, `respawn_consonance`) replaces depleted Voices up to `respawn_capacity`, closing the Darwinian loop: fit niches persist and reproduce, while dissonant or habituated regions turn over.

## 5.3 Pitch Retargeting, Crowding, and Self-Exclusion

### 5.3.1 Pitch Application Policies

Three flat, orthogonal policies determine how adopted pitch targets become sound:

- **`glide()` / `glide(tau)`**: continuous exponential portamento toward each adopted target (default for sustained unclocked Voices and sustained participation).
- **`gate_snap()`**: holds the latest adopted target until the next sounded onset opportunity, then jumps and attacks at that pitch (default for gated non-sustained Voices).
- **`reattack_above(cents)`**: compares each adopted target against the last actual onset pitch (exact bin distance on `Log2Space` centers, continuous log2 distance otherwise). Displacements strictly above `cents` attack at the new pitch (immediately for unclocked sustain, or deferred to the next sounded opportunity under sustained participation); displacements at or below `cents` glide smoothly. `reattack_above(0)` reattacks on every adopted pitch change.

Two initial-only articulation modifiers refine sustained clocked motion:

- **`articulation_persistence(p)`** (with positive `reattack_above(cents)`): maintains a private `Base`/`Connect` policy (`ShapePolicy`). Small moves and voluntary skips propose `Connect` (gliding and withholding sounded attacks); large moves and sounded opportunities propose `Base`. Opposing proposals retain the current state with probability $p$.
- **`tie(p)`** (with `gate_snap()` or `reattack_above()`): extends a living Tone across a legal opportunity with probability $p$ whenever no pending pitch change awaits (default $1$ for sustained `metric()`, $0$ for sustained `entrained()`/`flow()`).
- **`tie_repeats(p)`** (in place of `tie`): extends the Tone with probability $p$ whenever the next attack would repeat the sounding frequency, so a target that moved away and returned also counts as a repeat.

A Voice settled on a consonance peak finds no better pitch, and only `temperature` moves it, by accepting a worse one. **`move_on(rate)`** (Author rule, default $0$) separates leaving from landing. A settled Voice leaves with probability $1 - e^{-\mathrm{rate}\,\Delta t}$ over the time $\Delta t$ since its last proposal, whatever the proposal interval. Its destination is drawn with weight $e^{\mathrm{score}/T}$ from the maxima of its own score that lie at least $50\,\mathrm{cents}$ away; $T = 0$ takes the highest.

### 5.3.2 Crowding, Leave-Self-Out, and Tail Roughness

Both mutual repulsion (`avoid_neighbors`) and pitch adaptation read one shared fundamental-occupancy field: a Gaussian penalty over raw $f_0$ with width `crowding_sigma_cents` (default $60\,\mathrm{cents}$) and strength `crowding_strength`, plus a pairwise split bias preventing collapse onto identical frequencies.

`leave_self_out(true)` subtracts the Voice's actual habitat PCM from the mixed habitat PCM before running the full causal auditory front end, H/R kernels, and habituation erosion. `viability_scope("environment")` reads this same self-excluded field for continuous metabolic recharge.

The research-only control `tail_roughness_aversion(w)` ($w \in [0, 1]$, default $0$, author rule) applies when `leave_self_out(true)` is active and a candidate pitch would replace a held Tone through Off/On: it evaluates roughness as $R_w = (1 - w)R_{\mathrm{external}} + w R_{\mathrm{mixed}}$ while keeping external $H$, allowing a moving Voice to avoid clashing with its own decaying release tail.

## 5.4 Onset Timing: Synchronization, Participation, Rest, and Response

Voices choose among three timing relations, all issuing sound through `PhonationEngine`:

| Intention | Timing Mechanism | `entrainment(x)` |
| :--- | :--- | :--- |
| **`metric()`** | Private `CouplingClock` attracted to the confirmed habitat beat and optional `microtiming` phase offset; free-runs at the basin center before confirmation | Beat-rate and phase attraction (default $0.95$) |
| **`entrained()`** | Acoustic participation: adapts its period toward supported habitat recurrence near its fixed `intrinsic_rate(hz)` scale and selects onset timing, wait, or skip from acoustic context costs | Context-cost and cadence-adaptation weight (default $0.5$) |
| **`flow()`** | Bounded renewal intervals modulated by shared 1/f `Sway`, without recurrence cadence adaptation; acoustic context still weighs waiting and skipping | Acoustic timing-cost weight (default $0.05$) |

### Synchronized Timing (`metric()`)

`CouplingClock` offers an onset opportunity at each integer phase crossing. Effective frequency blends intrinsic rate $f_{\mathrm{int}}$ with the confirmed habitat beat $f_{\mathrm{beat}}$, weighted by $\ell = \kappa\,c$ (coupling $\kappa$ times beat confidence $c$), and pulls phase toward $\varphi_{\mathrm{beat}}$ (plus optional `microtiming`):

$$ f_{\mathrm{eff}} = (1 - \ell)\,f_{\mathrm{int}} + \ell\,f_{\mathrm{beat}}, \qquad \dot\varphi = f_{\mathrm{eff}}\big(1 + \ell K\,\mathrm{err}(\varphi_{\mathrm{beat}} - \varphi)\big) $$

where $\mathrm{err}(\cdot) \in [-0.5, 0.5]$ is wrapped phase error in cycles and $K$ keeps $\dot\varphi > 0$. Each Voice's `rhythm_role` scales its radiated onset amplitude—`beat` ($1.0$), `subdivision` ($0.7$), `accent` ($2.5$), `texture` ($0.85$)—so recurring accents naturally lead the meter to induce a measure without internal signaling. Optional `measure_accent(amount)` multiplies onset strength by $1 + 0.35\cdot\mathrm{amount}\cdot c_{\mathrm{meas}}\cos\varphi_{\mathrm{meas}}$ relative to the observed accent circular mean.

`listen_first(w)` (Candidate, set at creation, default $0$) starts a metric clock with motion $1-w$. Zero leaves the clock unchanged. Below $0.1$ motion the clock offers no onset opportunities. At $w=1$ someone must start with a sound the habitat can detect as an attack. If everyone waits, the group stays silent. The initial held note of `sustain()` starts independently of this clock.

The clock takes only phase from the attack. Its starting rate comes from the center of `temporal_basin()`. Beat confidence draws the attack phase toward the estimated beat before the `microtiming()` offset is added. The less motion the clock has, the more it adjusts its phase. Attacks in agreement reinforce motion. If the next beat passes without an attack, motion decays toward its initial value with a time constant of three cycles.

### Acoustic Participation (`entrained()` and `flow()`)

Participation separates causal habitat observation from bodily due time. Subtracting known self PCM from the habitat mix, the observer projects recurrence cycles and a 57-feature cumulative regression energy forecast (§6.5) across a ~4-second horizon at $20\,\mathrm{ms}$ resolution. Candidate timing cost combines squared displacement in participation periods, distance from experienced external 3-band energy contexts in two post-onset windows, and a 3-band overlap integral against the Voice's duration/ADSR envelope proxy (or 16-bin body footprint). Voluntary omission incurs cost $1 + n_{\mathrm{skips}}$, preventing bounded acoustic costs from silencing a Voice permanently.

`entrained()` adapts its participation period toward corroborated recurrence weighted by a half-octave Gaussian affinity around `intrinsic_rate(hz)` (default $2\,\mathrm{Hz}$), relaxing back toward `intrinsic_rate` when references fade. `flow()` preserves its intrinsic scale for irregular renewal intervals, whose spread is bounded relative to the requested rate, modulated by 1/f `Sway`.

In research builds, an optional **T2 preprocessing path** implements an AMT 1.6 auditory modulation chain—30 gammatone bands on `erbspacebw(80, 8000, 1, 1000)`, half-wave rectification and $1\,\mathrm{kHz}$ IHC low-pass filtering, five adaptation loops (`limit = 10`), and four modulation outputs (LP $2.5\,\mathrm{Hz}$, signed BP $5$ and $10\,\mathrm{Hz}$, absolute BP $50/3\,\mathrm{Hz}$). Beyond feeding optional continuous meter recurrence (`temporal_meter_t2 = true`), explicit `[temporal_t2]` and `[temporal_onset_comparison]` configurations can form group-attributed accents and periodic next-arrival costs $\kappa\,w_{\mathrm{arr}}(1 - P)$.

### Shared Rhythm (`follow_rhythm()`)

Participation weighs one Voice's attack against its surroundings, but it does not tell Voices which coming moments belong together. `follow_rhythm(w)` (Author rule, default $0$) adds that term as a landscape over time. From the first Voice that uses it, an attack listener follows the habitat mix at $200\,\mathrm{Hz}$ through the auditory bank and confirms attacks without source labels. Each attack updates 97 linear resonators from $0.5$ to $8\,\mathrm{Hz}$, 24 per octave, each forgetting over eight of its own cycles.

The support $s_k$ of a rate is the agreement in phase over distinct pairs of attacks, weighted by recency. The value of a coming moment averages the resonators by support and scales the mean by the best one, where $\theta_k(t)$ is the phase that resonator $k$ predicts at $t$ and $\tau_k(t)$ is the time since the last attack in its cycles:

$$ L(t) = \max_k s_k \cdot \frac{\sum_k s_k\,e^{-\tau_k(t)/8}\cos\theta_k(t)}{\sum_k s_k} $$

No single beat or meter is chosen. The reading of rhythm with resonators graded in rate follows Large, Herrera and Velasco (2015); their nonlinear oscillators and connected layers are not implemented. All Voices share one $L$. A Voice subtracts $w\,L$ from its timing cost and considers times up to half of its own cycle around its due time, including the peaks of $L$. The due time itself advances by the body's own period, so $L$ moves attacks and leaves rates alone. The Voice learns how late its own attack is heard and revises its plan as new attacks arrive, until $60\,\mathrm{ms}$ before it sounds.

### A Moving Body (`move_along()` and `gather_moves()`)

The shared rhythm gives Voices a common pulse, but an even pulse does not say which attack begins a group. `move_along(s)` (Candidate, default: no body) gives an `entrained()` Voice that follows the shared rhythm a body that moves with the heard attacks. `gather_moves(g)` (Candidate, default $0$) lets the slow movement of that body decide at which turns the Voice attacks.

The body has five parts from slow to fast: whole body, leg, arm, hand and finger, with natural rates of $0.4$, $0.8$, $1.6$, $3.2$ and $6.4\,\mathrm{Hz}$ and weights of $1$, $0.16$, $0.05$, $0.006$ and $0.001$. The weights are the shares of the body mass in Dempster's segment table as given by Winter (2009), and the rate of the whole body is that of standing sway (Soames and Atha 1982). The other rates are engineering values. Each body follows the attacks of the shared rhythm with 145 resonators of the same kind from $0.125$ to $8\,\mathrm{Hz}$. At every attack the parts take rates on one ladder whose neighboring levels are a ratio of two or three apart. A part can be tuned within $0.6$ octave of its natural rate and rests when no level lies within that reach. The ladder chosen maximizes, over the parts, the support $s_k$ of each rate weighted by the ease of moving the part $d$ octaves from its natural rate, $(s_k + 0.05)\,e^{-d^2 / (2 \cdot 0.4^2)}$. A step of three costs $0.05$, so the body groups in twos unless the times of the attacks say three, and a part that the sound already moves resists a change of level.

Each part keeps a phase and a motion $m \in [0, 1]$. An attack adds to the motion of a part that expected it, because the earlier attacks placed its level or placed a faster part that arrives at the same time. Motion fades over three of the part's cycles, and a part takes up half of the motion of a neighbor that moves more. An even pulse therefore moves the part at its rate and, unheard, the slower parts that group it. The felt movement of a part is its weight times its motion, so most of it lies in the heaviest part that moves, far below the rate of the pulse. That part keeps its place in the group, and a lighter part that starts again falls in with it. The size of an attack is the new loudness that it adds: the highest value that the numerator of its salience $s$ reaches (see Heard attacks). The share $s$ itself is near $1$ for every attack after a silence, so it cannot tell a strong attack from a weak one. Where attacks bigger than the usual keep one place in the cycle of a part, that place becomes the head of its group, so where the sound says it, the group begins there. Sizes do not enter the choice of the ladder: an even pulse is grouped in twos even when every third attack is stronger. With $s > 0$ the heaviest moving part keeps the share $s$ of its movement up without sound for as long as the attacks are remembered, eight of its cycles.

An even pulse leaves the head of a group open, and a body keeps the one it has. Two bodies that began to listen at different times could therefore group the same sound differently. Voices with the same $s$ share one listening body that has followed the attacks since the first of them entered, or that heard the preceding 20 seconds again if the sound was there before. A Voice that enters later moves with it from the start, as a player who has been listening. The body reads only the attacks heard in the habitat, never another Voice's clock.

The Voice takes the part nearest its `intrinsic_rate()`. While that part moves, the Voice's turn comes when the part arrives, earlier by the delay with which its own attacks are heard, and its cycle is the part's. With `gather_moves(g)`, a Voice compares the felt movement $a$ that arrives with a turn to its mean over the arrivals of its part, and passes the turn with probability

$$ P_{\mathrm{pass}} = g\,\bigl(1 - \min(1, a)\bigr) $$

A Voice that passes keeps a pitch that it has moved to for a later turn. Repeats of a pitch are passed as well. Attacks and moved pitches then sound where much of the body arrives, so the slow level of the bodies becomes audible as a grouping. The rule holds for held notes and for notes of a set length. By default the first attack sounds without this delay. Each Voice attacks less often, and `move_on()` supplies more moves when the texture should stay dense.

On `entrained()` with `follow_rhythm()` and `move_along()`, `listen_first()` takes the endpoints $0$ and $1$. Zero leaves entry unchanged. At $1$ even a held note waits for the first arrival of its part. A Voice whose part never arrives stays silent.

If `gather_moves()` defers the first note, the Voice keeps taking turns at the exact arrival while its part moves. Once it has had a turn, it can use its own next turn if the part stops. Movement returning before that turn gives the lead back to the part. After the first note the ordinary timing rules apply.

Slow levels of a meter in the heavier parts of the body is the hypothesis of Toiviainen, Luck and Thompson (2010). Burger et al. (2014) found the levels divided by the direction of movement more than by the part, and in people body size relates only weakly to preferred tempo (MacDougall and Moore 2005; Dahl et al. 2014). The ladder, the thresholds and every rate and constant here are author rules with provisional values.

### Duration, Rest, Dwell, and Onset Response

Note length is configured independently of timing: `sustain()` (held until release or replacement) or `cycles(n)` (multiples of the intrinsic period). Combining `sustain()` + `entrained()`/`flow()` + finite duration + `rest(periods)` lets each note complete its full release tail, then wait `periods` intrinsic cycles before reopening participation.

Three initial-only author rules (all default $0$) couple timing to local habitat dynamics:

- **`rest_on_habituation(w)`** (sustained clocked Voices): reads a shared audio-only history of heard attacks at the Voice's pitch; habituation scales stochastic exit from a sounding span at a legal opportunity, and return waits for tail completion plus private recovery.
- **`dwell(w)`** (research build only, free `seek_consonance()` Voices): scales pitch-proposal clock advance by environmental effective level $L$:

  $$ \Delta\varphi = \Delta t\,\max\!\big\{0,\; 1 + w(1 - 2L)\big\}, $$

  slowing search on consonant peaks and accelerating departure from poor regions.
- **`respond_to_onsets(w)`** (shared `OnsetResponseCore` in `life/time/onset_response.rs`): each heard rise $\rho$ in the external onset history credits $w\,\tau_{\mathrm{sat}}\,\rho$ extra deliberation seconds (where $\tau_{\mathrm{sat}} = T_s / \ln 10$), spent at up to $w\,\Delta t$ per step so external attacks prompt quicker harmonic re-evaluation.

## 5.5 Cognitive Memory, Phrase, and Form Layers

Research builds (`--features research`) expose the optional cognitive layers and macro-form controls below. Their weights default to zero. The default build retains `harmonic_rhythm()` and uses neutral sensory listener settings.

- **`follow_own_sequence(w)`**: trains a **PPM-Decay** predictor (Harrison, Bianco, Chait & Pearce 2020: order $4$, $15$-item buffer, long-term weight $0.6$, half-life $3.5\,\mathrm{s}$, retrieval noise $0.8$) on executed self semitone intervals $\mathrm{round}(12\log_2(f/f_{\mathrm{prev}}))$ (without quantizing output pitch), adding $w\big(\log_2 p(\mathrm{cand}) - \log_2 p(\mathrm{curr})\big)$ to stepwise sustained pitch candidates.
- **`melodic_continuity(w)`**: implements von Hippel (2000) AR(1) pitch proximity ($\mu = m + r(x_{\mathrm{last}} - m)$, $v = s^2(1 - r^2)$) from committed self-onset statistics. Once four onsets establish positive variance, its continuous log-density replaces fixed-center tessitura gravity and movement cost.
- **`follow_tonal_context(w)`**: uses the **IPEM** sensory short-term memory model (Leman 2000; Bigand et al. 2014: 40-channel auditory nerve image, periodicity pitch, $0.1\,\mathrm{s}$ local and $1.5\,\mathrm{s}$ global half-lives) on habitat PCM (or `mix − own`), adding weighted correlation $w q$ to pitch candidates and dwell scoring at $48\,\mathrm{kHz}$. Endless scores declare `observe_tonal_context()` before time advances.
- **`remember_pitch_set(w)`**: scene-wide initial setting accumulating normalized IPEM periodicity evidence over audible habitat time to contribute up to two continuous memory-peak candidates and affinity weights to free HillClimb search.
- **`harmonic_rhythm(N)`**: scene-wide initial author rule offering every $N$-th beat crossing of one habitat-following clock to Flora and eligible held, free-pitch reattacking Voices.
- **`phrase_boundary(w)`**: feeds completed `ExecutionLog` receipts into Cambouropoulos's (2001) **LBDM** (weights $0.25$ pitch / $0.50$ IOI / $0.25$ rest, online 6-onset normalization), scaling the next eligible Tone's gain by $1/(1 + wB)$ after a confirmed local boundary.
- **`expressive_section(name, arch, ritard, callback)`**: applies Todd's (1992) intensity arch and Friberg–Sundberg's (1999) $q=3$ ritardando timing curve across a composer-declared final section while keeping DSP, metabolism, perception, and release tails in physical time.
- **`listener_profile("sensory" | "tonal")`**: initial Director preset. `"sensory"` (default) keeps all cognitive layers neutral; `"tonal"` sets audition weights for sequence, melodic continuity, phrase boundary, and final-section expression while honoring explicit per-Population overrides and preserving each mechanism's evidentiary label.

## 5.6 Flora: Sound as a Growing Spectral Mass

Flora (`life/flora.rs`) models sound as a continuous, non-negative spectral biomass distributed across a bounded `Log2Space` extent. Unlike discrete Voices, a Flora grows where un-eroded base consonance and harmonicity are high, depletes its own local band resource while sounding, spreads via local diffusion, and retires when support withdraws. Coupling between Flora and Voices occurs exclusively through radiated sound.

Local consumer–resource equations govern biomass growth, diffusion, consumption, and resource recovery with an Allee half-saturation density of $0.144$ mass per octave. By default (`leave_self_out(true)`), a habitat-routed Flora subtracts its own habitat PCM before computing both external band resource consumption (via its own filterbank power projection) and base C/H for growth; setting `leave_self_out(false)` allows a Flora to self-sustain on its own partials. ERB cells decompose biomass into tracked tonal lanes (`sine()` / `resonant()`) and optional diffuse noise (`residual(true)`).

Every Flora shares the single habitat meter through a private `BeatClock` (coupling $0.95$, seeded at the scene's `temporal_basin` center). When a beat is confirmed, tonal lane births and discrete replacements open on beat crossings (falling back to continuous allocation when no beat holds). `pace(k)` (default $1$, minimum $1/64$, live-patchable) scales ecological time relative to clock velocity $f$ (Hz) and opportunity ratio $r$ (switching to confirmed subdivision $r \in \{2, 3, 4\}$ when $k > 20$):

$$ p = \frac{f}{2}\min\{k,\, 20r\}, \qquad \Delta t_{\mathrm{eco}} = p\,\Delta t $$

saturating at one full resource renewal ($10$ ecological seconds) per nominal opportunity. `glide()` (default) lets sounding lanes track moving peaks continuously; `reattack()` holds each lane's pitch through retirement and replaces it when the peak moves more than $50\,\mathrm{cents}$ away. Initial-only `rest_on_habituation(w)` and `respond_to_onsets(w)` share the same span/gap and `OnsetResponseCore` primitives as Voices.

## 5.7 Rain: Stochastic Impact Textures and Resonant Objects

Rain (`life/rain.rs`) models transient impact textures paired with a small bank of sympathetic modal resonators:

- **Time-Rescaled Poisson Impact Stream**: up to $256$ recycled impact slots synthesize short modal transients (up to $8$ partials per strike from `impact_modes`, raised-cosine onset $0.5\text{–}1.5\,\mathrm{ms}$, frequency-scaled first-mode decay $\tau_0(f) = 0.025(3200/f)^{0.5}\,\mathrm{s}$ with log-normal spread). Subtracting instantaneous per-sample rate from a unit-exponential budget maintains an exact inhomogeneous Poisson process as rate varies.
- **1/f `Sway` Modulation**: `sway(octaves)` multiplies impact rate by $2^{\mathrm{sway}\cdot g(t)}$, where $g(t)$ is the shared unit-variance 1/f process in `life/time/sway.rs`—nine octave-spaced AR(1) poles from $0.4\,\mathrm{s}$ to $102\,\mathrm{s}$ spanning $\approx 0.0016\text{–}0.4\,\mathrm{Hz}$, staying below the pulse band so activity swells organically without creating a beat.
- **Field and Meter Coupling**: each hop rebuilds a `Log2Space` CDF over the placed extent (`random`, `consonance`, `dissonance`, `edge`, or `gap`). `ring(octaves)` lengthens impact decay by up to $2^{\mathrm{ring}}$ in high-consonance bins; `leave_drops_out(true)` excludes the Rain's own impacts from the habitat field it reads while keeping its resonant objects audible to it. `follow_meter(focus)` weights per-sample impact rate across active `MeterState` levels $m$ (`beat`, `subdivision`, `measure`) via normalized von Mises densities:

  $$ w(\boldsymbol{\varphi}) = \frac{1}{Z}\exp\!\left(\sum_m \kappa_m (\cos\varphi_m - 1)\right) $$

  with concentrations $\kappa_m$ derived from Fisher's inverse-$A_1$ approximation scaled by `focus` and level confidence, normalized over one full cycle so mean impact rate stays invariant.
- **Resonant Objects**: up to $16$ `ResonatorBank` bodies (`objects(n)`, struck with probability `hit(p)`, decay `object_decay(sec)`) initialize on consonance peaks separated by at least $1\,\mathrm{ERB}$. Unless fixed with `anchor()`, each strike lets an object drift up to one semitone toward higher consonance when the gain exceeds movement cost. With `objects_follow_drops()`, an object that has rung completely silent ($-60\,\mathrm{dB}$) retunes directly to the center frequency of the next impact that strikes it.

# 6. System Architecture and Implementation Details

Conchordal is implemented in Rust to pair real-time audio synthesis with numerical auditory analysis. The instrument binary `conchordal` never writes audio to disk (upholding the Manifesto's ephemeral performance air-gap); offline WAV rendering is provided separately by `conchordal-render`.

## 6.1 Threading Model

The runtime coordinates up to six thread contexts:

1. **Audio Thread (Real-Time Priority)**: managed by `cpal` (`audio/output.rs`). Lock-free and allocation-free; pops samples from a ring buffer, applies the output gain (`[audio].output_gain_db`, by default set per room: $-5.0\,\mathrm{dB}$ for the default presentation room and $+4.0\,\mathrm{dB}$ without a room, plus the scene's `output_gain()`) and the selected output guard (`peak-limiter`, `soft-clip`, or `none`) in place, and feeds the output device.
2. **Analysis Thread**: runs `AnalysisStream` (`core/analysis_worker.rs`) on habitat-bus hops, computing subjective intensity, Roughness, Harmonicity, and conditional physical power, returning raw `Landscape` snapshots over a bounded channel.
3. **Listener-Analysis Thread**: runs the `ListenerTwin` pipeline on presentation-bus hops for UI telemetry, reports, and optional DCC feedback.
4. **Worker Thread**: runs the main simulation loop (`runtime/worker.rs`): merges analysis snapshots, updates habituation, dispatches Conductor actions, steps Voices, Flora, and Rain, advances the single habitat `MeterNetwork`, renders audio through `ScheduleRenderer` and `RoomBuses`, and feeds the audio ring buffer.
5. **GUI Thread (Main)**: runs the `eframe`/`egui` visualizer from bounded `UiFrame` snapshots without blocking simulation.
6. **Script Thread (endless pieces)**: owns the Rhai engine and publishes paced score items into a preallocated bounded outbox (§6.4).

## 6.2 Data Flow

Every simulation hop executes one deterministic perception–action cycle:

1. Rendered habitat audio flows to the **Analysis Thread**; presentation audio flows to the **Listener-Analysis Thread** (passing through `RoomBuses` when room acoustics are active).
2. The **Analysis Thread** produces raw `Landscape` fields ($R_{01}, H_{01}$, subjective intensity, and conditional power/support data).
3. The **Worker Thread** merges the snapshot, computes base Consonance representations, advances `HabituationField`, and publishes effective views.
4. The **Worker Thread** advances the single habitat `MeterNetwork` strictly from attacks heard in the habitat audio (`AttackListener`) and publishes `MeterState` directly.
5. `Community` advances Voices (pitch search, `VoiceLife`, `PhonationEngine`, Voice actuator, respawn), Flora (biomass, resource, lanes), and Rain (Poisson impacts, `Sway`, resonant objects).
6. When `[dcc]` coupling is nonzero, `ListenerTwin` `static_pull_level * coupling_strength` adds a bounded temperature bonus to Voice pitch search.
7. `ScheduleRenderer` applies `PhonationBatch` commands against `TonePool`, renders block-major into habitat and presentation buses, and records completed receipts in `ExecutionLog`.
8. Presentation samples enter the lock-free ring buffer for the **Audio Thread**.

## 6.3 The Conductor: Scripting with Rhai

The Conductor embeds [Rhai](https://rhai.rs/) so the composer shapes macro-form, initial conditions, and listener enculturation while micro-structure emerges locally. The authoring surface is documented completely in the Rhai Guide (`docs/rhai_book`, published at `/docs/rhai/`); architecturally it rests on two principles:

- **Explicit Lifetimes**: reusable blueprints (`PopulationSpec`, `FloraSpec`, `RainSpec`) become live runtime handles (`Population`, `Flora`, `Rain`) exclusively at `place(spec, placement)`, and terminate cleanly at `release()` or scope exit (`section`, `play`). Live handles expose only runtime patches (including time-varying `ramp(from, to, sec)` envelopes), keeping initialization contracts cleanly separated from live control.
- **Typed Exclusive Per-Axis IR**: builder methods on `PopulationSpec` write orthogonal axes—timing (`metric`/`entrained`/`flow`), duration (`sustain`/`cycles`/`rest`), pitch behavior (`anchor`/`seek_consonance`), pitch application (`glide`/`gate_snap`/`reattack_above`), lifecycle, and respawn—independently of call order, resolved and validated once at `place()`.

Director-level calls shape global terrain (`set_roughness_aversion`, `set_harmonicity_preference`, `set_pitch_objective`, `set_global_coupling`, `meter_stability`, `temporal_basin`, `harmonic_rhythm`, `room`, `site`) and timeline structure (`wait`, `flush`, `seed`, `section`, `play`, `parallel`, `endless`).

<a id="open-ended-performance"></a>

## 6.4 Open-Ended Performance

### 6.4.1 Declaring and Ending a Performance

`endless()` marks a scenario as open-ended before any playback action or `wait()`. Returning from an endless script flushes pending actions without scheduling Finish; silence or an empty queue never ends the run. GUI **End** or a first **Ctrl-C** closes the score, releases all Populations, Flora, and Rain, and waits for active fades and body tails before finishing cleanly. `--duration <sec>` bounds headless, offline render, and compile-only runs at an exact sample-tick boundary.

### 6.4.2 Incremental Score Delivery

Endless scripts execute on a dedicated thread paced to a $64$-hop lead ($\approx 0.68\,\mathrm{s}$ at $48\,\mathrm{kHz}$ / hop $512$). The worker dispatches hop tick $a$ once the script's committed watermark satisfies $\mathrm{round}(\mathrm{watermark\_sec}\cdot f_s) > a$ or the outbox closes. The preallocated outbox bounds capacity to $C = 131{,}072$ actions and $B = C \cdot \mathrm{size\_of}\langle\mathrm{Action}\rangle$ bytes; popped items remain charged until dispatch consumes them, returning credit in $O(1)$ without worker-side queue allocation. Header declarations (`seed`, `meter_stability`, `temporal_basin`, `observe_tonal_context`, `observe_harmonic_relations`, etc.) precede the first time advance, and every placement inside an unbounded loop must be released explicitly or via scope cleanup.

### 6.4.3 Time Representation and Audio Supervision

Absolute comparisons run on `u64` sample ticks; script cursors, IR timestamps, and UI/report seconds use `f64` (converted once via $\mathrm{round}(\mathrm{sec}\cdot f_s)$); local intervals and phases use `f32`. Meter beat cycles wrap modulo $12$, and recurrence timestamps derive directly from hop ticks rather than cumulative float sums.

Audio supervision tracks `Running`, `Recovering`, and terminal `Failed` states, automatically rebuilding dropped or stalled output streams with exponential backoff up to $1\,\mathrm{s}$ while preserving ring-buffer producer ownership. `--telemetry` logs periodic summaries of RSS, hop latency, xruns, active inhabitants, and watermark margin without per-hop retention.

<a id="cumulative-estimator-numerics"></a>

## 6.5 Cumulative Estimator Numerics

To remain numerically stable across arbitrarily long performances, the 57-feature ridge-0.01 cumulative history-energy predictor accumulates its Gram matrix in compensated `f64` sums, updates its Cholesky factor via rank-1 steps with staggered refactorization every 10 issues, and solves projections using up to 12 double-double iterative refinement passes. Response vectors fold terms via `TwoSum`; scalar forecast-learning statistics accumulate products in double-double precision directly from `f32` operands, avoiding catastrophic cancellation in `(square - cross) / square`. Failed factor updates freeze the last committed state cleanly without corrupting output. Event Recurrence computes `f64` times relative to the oldest retained onset's integer sample tick so precision does not degrade over hours of runtime.

# 7. Case Studies: Emergent Behavior in the Bundled Samples

The bundled `samples/` directory demonstrates how simple local rules produce contrasting musical ecologies:

1. **Three Timing Intentions (`07_heartbeat.rhai`, `08_murmuration.rhai`, `09_flow.rhai`)**: `07_heartbeat` explicitly demonstrates `metric()` synchronization using a dedicated beat-carrier Voice (the sole top-level sample with an explicit beat scaffold, because synchronization is its subject). `08_murmuration` uses `entrained()` acoustic participation without any beat carrier, letting voices cluster and adapt through radiated sound. `09_flow` combines `flow()` clustered renewal with consonance-seeking pitch motion.
2. **Emergence and Resolution (`11_emergence_and_resolution.rhai`)**: pairs a habitat-only harmonic root with a `metric()` colony and a transient `flow()` population. No beat carrier exists; the colony's own radiated onsets establish the meter while Director temperature and root shifts guide macro tension and release.
3. **Flora (`03_flora.rhai`)**: places a sustained harmonic Population at $110\,\mathrm{Hz}$ alongside a Flora spanning $110\text{–}1760\,\mathrm{Hz}$. When only the Population retunes to $146.83\,\mathrm{Hz}$, the Flora's biomass and tonal lanes migrate purely in response to the changed acoustic Landscape.
4. **Rain on Glass (`04_rain_on_glass.rhai`)**: streams 1/f-swaying glass impacts over `gap(150, 5000)` while a habitat-only harmonic drone—inaudible to the audience—sculpts the hidden consonance terrain. The four resonant bars struck by the drops drift toward the silent harmonic field and turn again when that field transposes by a fourth.

# 8. Conclusion

Conchordal replaces symbolic musical abstractions with continuous physiological models: `Log2Space` and ERB critical bands, causal filterbank roughness and Sibling Projection harmonicity, a single emergent meter driven by heard attacks, and living populations of Voices, Flora, and Rain coupled solely through sound. Controlled experiments reported in *"Conchordal: Emergent Harmony via Direct Cognitive Coupling in a Psychoacoustic Landscape"* (arXiv:2603.25637) established self-organization, selection, synchronization, and hereditary accumulation on this terrain.

The current v0.6.0 architecture unifies the temporal axis onto one `MeterNetwork` driven by heard attacks and direct `MeterState`, consolidates voice execution into `VoiceLife`, the Voice actuator, recycled `TonePool`, and block-major rendering, adds stochastic `Rain` and measured room acoustics alongside `Flora`, and exposes composer-level cognitive memory and form controls with transparent evidentiary boundaries.

# 9. Manifesto Correspondence and Open Problems

This chapter summarizes which commitments of the Manifesto the running instrument fulfills and which remain open. Design rationale, experimental registrations, and revision history are maintained in [`docs/design-notes/technote-ledger.md`](https://github.com/ktakahashi74/conchordal/blob/main/docs/design-notes/technote-ledger.md).

## 9.1 The Ledger

| Manifesto Commitment | Mechanism | Section | Status |
| :--- | :--- | :--- | :--- |
| Generation without symbolic intermediaries | `Log2Space` + Landscape; no note names, scales, or time signatures in the engine | §2–4 | Implemented |
| Frequency-axis terrain (cochlea/brainstem) | Causal filterbank, Roughness convolution, Sibling Projection Harmonicity, bilinear Consonance | §3 | Implemented |
| Temporal-axis terrain (neural resonance) | Single `MeterNetwork` driven by heard attacks (forced Hopf + onset recurrence; T2 recurrence in research builds) + direct `MeterState`; `metric()`, `entrained()`, `flow()` | §4, §5.4 | Partial (cross-condition persistence and opt-in measure accent remain active research) |
| Landscape variability (culture, habituation) | Consonance kernel, `set_roughness_aversion`, `set_harmonicity_preference`, default-on `HabituationField` | §3.4–3.5 | Partial (cultural tuning systems open) |
| Adaptation and expectation | `AdaptationContext`, `HabituationField`, recurrence/energy forecasts, PPM-Decay / AR(1) / IPEM / LBDM / temporal harmonic relations | §3.4–3.5, §5.5 | Partial (opt-in cognitive layers implemented; unified long-context phrase planning open) |
| Acoustic life: perception, metabolism, autonomy | `VoiceLife`, `PitchController`, `PhonationEngine`, Voice actuator, viability & respawn | §5.1–5.3 | Implemented |
| Non-Voice acoustic inhabitants | `Flora` spectral consumer–resource biomass and `Rain` Poisson impacts + resonant objects | §5.6–5.7 | Implemented (author rules, Experimental API) |
| No central conductor | Local perception only; one shared habitat meter read by all inhabitants | §4–5 | Implemented |
| Scenario as macro direction | Rhai Conductor with typed per-axis IR and Director terrain priors | §6.3 | Implemented |
| Room and body physics | Measured finite room impulse responses (`room`/`site`) and optional excitation renderer (`render_prototype`, research build) | §5.1, §5.1.3 | Implemented (excitation renderer opt-in) |
| DCC stage two: biosignal closed loop | `ListenerTwin` static-pull feedback to pitch temperature (`[dcc]`) | §3.1.3, §6.2 | Simulated loop implemented (default off); physical biosignal loop open |
| Living performance without recording | Air-gap binary boundary (`conchordal` has no disk-write path; offline rendering in `conchordal-render`) | §6 | Implemented |
| Performance without predetermined end | `endless()`, paced incremental outbox, tick/f64 clocks, audio recovery, stabilized cumulative numerics | §6.4–6.5 | Implemented (long-duration hardware recovery & overload characterization open) |
| Spatial landscapes, timbre heredity, role dissolution | Hereditary pitch respawn assays | — | Horizon |

## 9.2 Open Problems

- Cultural tuning systems and individualized hearing profiles as continuous landscape parameters.
- Persistence of emergent temporal relations across diverse textures for `entrained()` and `flow()`.
- Unified perception-driven phrase structure, cadence, and long-horizon memory beyond opt-in local predictors.
- Cognitive stream segregation and retention across dense overlapping soundscapes.
- Physical biosignal closing of Direct Cognitive Coupling (stage two).
- Body-aware birth/metabolism and representative-onset footprints for native Modal bodies in the excitation renderer.
- Indefinite real-time acceptance under hardware overload and large populations.

# Appendix A: Key System Parameters

| Parameter | Module | Unit | Description |
| :--- | :--- | :--- | :--- |
| `bins_per_oct` | `Log2Space` | Int | Log-frequency grid resolution (typically $48$ or $96$). |
| `loudness_exp` | `LandscapeParams` | Float | Compressive loudness exponent in the auditory front end (default $0.23$). |
| `tau_ms` | `LandscapeParams` | ms | Leaky smoothing time constant for subjective intensity (default $10$). |
| `roughness_k` | `LandscapeParams` | Float | Saturation shoulder for $R_{01}$ (default $(1/0.7)-1 \approx 0.4286$). |
| `kernel.a, b, c, d` | `ConsonanceKernel` | Float | Bilinear consonance weights (defaults $1.0, -1.35, 1.0, 0.0$). |
| `beta`, `theta` | `ConsonanceRepresentationParams` | Float | Sigmoid steepness ($2.0$) and neutral threshold ($0.0$) for $C_{\mathrm{level01}}$. |
| `roughness_aversion` | `LandscapeParams` | Float | Composer valuation multiplier on $b, c, \rho$ (default $1.0$). |
| `harmonicity_preference` | `LandscapeParams` | Float | Composer valuation weight on $a$ and density $H_{01}$ exponent (default $1.0$). |
| `habituation.satiation_sec` | `HabituationParams` | s | 90% satiation time under sustained drive (default $5.0$). |
| `habituation.recovery_sec` | `HabituationParams` | s | 90% recovery time after drive withdrawal (default $8.0$). |
| `habituation.ref_drive` | `HabituationParams` | Float | Half-saturation drive constant (default $0.25$). |
| `stability` | `MeterShaping` | $[0, 1]$ | Beat attractor depth (`meter_stability`, default $0$). |
| `basin_hz` | `MeterShaping` | Hz pair | Tempo prior band (`temporal_basin`); seeds beat and `metric()`/Flora clocks. |
| `entrainment` | `CoupledTimingSpec` | $[0, 1]$ | Shared-beat attraction (`metric`, $0.95$) or acoustic-context coupling (`entrained` $0.5$, `flow` $0.05$). |
| `microtiming` | `CoupledTimingSpec` | cycles | Signed beat-phase offset for `metric()` Voices. |
| `intrinsic_rate` | `CoupledTimingSpec` | Hz | Fixed bodily rate for `entrained()`/`flow()` (default $2.0$). |
| `follow_rhythm` | `PhonationControl` | $[0, 1]$ | Weight of the shared rhythm in the attack times of `entrained()`/`flow()` Voices (default $0$). |
| `listen_first` | `PhonationControl` | $[0, 1]$ | Gives up initial motion on `metric()`. With `entrained()`, `follow_rhythm()` and `move_along()`, use $1$ to wait for a body turn. Default $0$. |
| `move_along` | `PhonationControl` | $[0, 1]$ | Gives an `entrained()` Voice with `follow_rhythm()` a moving body; the value is how much the body keeps moving on its own (default: no body). |
| `gather_moves` | `PhonationControl` | $[0, 1]$ | How surely a Voice with a moving body passes a turn at which little of the body arrives, keeping a moved pitch for a later one (default $0$). |
| `temperature` | `PitchCore` | Float $\ge 0$ | Pitch-search stochasticity ($0$ greedy; higher explores). |
| `move_on` | `PitchCore` | $\mathrm{s}^{-1} \ge 0$ | Rate of leaving a settled pitch for another peak of the score (default $0$). |
| `crowding_strength` / `sigma` | `PitchCore` | Float / cents | Fundamental-occupancy repulsion strength and Gaussian width (default $60\,\mathrm{cents}$). |
| `endurance_sec` / `recovery_sec` | `LifecycleConfig` | s | Zero-fit depletion time and full-viability refill time in `VoiceLife`. |
| `dissonance_penalty` | `LifecycleConfig` | Float $\ge 0$ | Scales consonant lifetime extension while keeping zero-fit endurance fixed. |
| `dcc.coupling_strength` | `DccConfig` | $[0, 1]$ | `ListenerTwin` static-pull feedback weight (default $0.0$). |

# Appendix B: Mathematical Summary

**Consonance Kernel, Sigmoid Level, and Density Mass:**

$$ C_{\mathrm{score}} = a\,H_{01} + b\,R_{01} + c\,H_{01}R_{01} + d $$

$$ C_{\mathrm{level01}} = \frac{1}{1 + e^{-\beta(C_{\mathrm{score}} - \theta)}}, \qquad C_{\mathrm{density\_mass}} = \max\!\big(0,\; H_{01}^{w_H}(1 - \rho_{\mathrm{eff}} R_{01})\big) $$

**Landscape Habituation and Effective Views:**

$$ d_i^{\mathrm{raw}} = \frac{s_i}{\max_j s_j}, \qquad d_i = \frac{d_i^{\mathrm{raw}}}{d_i^{\mathrm{raw}} + r_{\mathrm{ref}}}, \qquad h_i(t + \Delta t) = a\,h_i(t) + (1 - a)\,d_i, \quad a = e^{-\Delta t/\tau} $$

$$ C_{\mathrm{score},i}^{\mathrm{eff}} = \theta + (C_{\mathrm{score},i} - \theta)(1 - h_i), \qquad C_{\mathrm{density\_mass},i}^{\mathrm{eff}} = (1 - h_i)\,C_{\mathrm{density\_mass},i} $$

**Roughness Convolution and Saturation:**

$$ R_{\mathrm{shape}}(z) = \int A(\tau)\,K_{\mathrm{rough}}(z - \tau)\,d\tau, \qquad R_{01}(x; k) = \begin{cases} 0 & x \le 0 \\ \frac{x}{1+k} & 0 < x < 1 \\ 1 - \frac{k}{x+k} & x \ge 1 \end{cases} $$

**Harmonicity (Sibling Projection):**

$$ \mathrm{Roots}[i] = \left(\sum_{k=1}^{K} k^{-\rho}\,A[i + \log_2(k)]\right)^{\gamma} $$

$$ H[i] = \max\!\left(0,\; \sum_{m=1}^{K} m^{-\rho}\,\mathrm{Roots}[i - \log_2(m)] - (1 - w_{\mathrm{diag}})\left(\sum_{k=1}^{K} k^{-2\rho}\right) A[i]\right) $$

**Emergent Meter (Hopf Oscillator and Onset Correction):**

$$ \dot r = \alpha r + \beta r^3 + F_a\,g\,s(t)\cos\varphi, \qquad T^+ = T^-\!\left(1 + \eta_p g\frac{\sin\epsilon_{j-1}}{2\pi}\right), \qquad \varphi^+ = \varphi^- - \eta_\varphi g\sin\epsilon_j $$

**Voice Metabolism (`VoiceLife`, $E \in [0, 1]$):**

$$ b = \frac{1}{T_e(1 + p_d)}, \qquad \Delta E_{\mathrm{basal}} = -b\big[1 + p_d(1 - C_{\mathrm{level01}}^{\mathrm{eff}})\big]\,\Delta t, \qquad \Delta E_{\mathrm{recovery}} = \frac{V(C^{\mathrm{eff}})}{T_r}\,\Delta t, \qquad \Delta E_{\mathrm{attack}} = -f_c + f_r\,C_{\mathrm{level01}}^{\mathrm{eff}} $$

**Voice `CouplingClock`, Flora Ecological Pace, and Rain Meter Weight:**

$$ f_{\mathrm{eff}} = (1 - \ell)f_{\mathrm{int}} + \ell f_{\mathrm{beat}}, \qquad \dot\varphi = f_{\mathrm{eff}}\big(1 + \ell K\,\mathrm{err}(\varphi_{\mathrm{beat}} - \varphi)\big), \qquad \ell = \kappa\,c $$

$$ p_{\mathrm{flora}} = \frac{f}{2}\min\{k, 20r\}, \qquad w_{\mathrm{rain}}(\boldsymbol{\varphi}) = \frac{1}{Z}\exp\!\left(\sum_m \kappa_m(\cos\varphi_m - 1)\right) $$
