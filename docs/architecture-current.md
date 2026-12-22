# Conchordal 現行アーキテクチャ正本

基準 revision は `work/py-dsl-20261202`（2026-12-05、リズム・発音・拍・Rhai IR 再設計 S1〜S7 反映時点）。`src/` は計 180,268 行 / 381 `.rs` ファイル。

本書は「いま動いている楽器」の構造を示す。設計経緯・陰性結果・詳細検証の記録は歴史アーカイブ（`docs/design-notes/technote-ledger.ja.md`、`docs/design-notes/dcc-neurocognitive-hierarchy.md`）に収録する。

---

## 1. 中核原則（変わらない契約）

1. **直接認知結合（DCC）**：音名・音階・拍子記号をエンジン内部に持たず、`Log2Space`（対数周波数軸）上の聴覚認知ポテンシャル場（R・H・C・慣れ）を環境として音を生成する。
2. **音だけで結合する（Only through sound）**：Population（Voice）・Flora・Rain の聴覚による相互作用は、habitat バス上の実音と共通の聴覚モデルを介する。場から初期音高を決める `spacing` は、habitat バスに送る既存の Voice の基音と、同じ配置で確保済みの音高を参照する。演奏中の間隔には既定で無効の作者規則もある。`avoid_neighbors`（Weave）は近接回避に、`respawn_spacing`（Colony）は再出生する音高の選択に、habitat バスに送る生存中の Voice の基音を直接使う。提示専用の Voice は対象外とし、解析側の無音の Voice は含む。
3. **根拠の3区分（台帳 §9.3.104）**：すべての機構を `Principle`（聴覚原理）／`Candidate`（公刊モデル候補）／`Author rule`（作者・作曲者規則）に分け、原理は既定で働く。候補と作者規則の新規軸は既定で中立とし、既存の基礎動作は維持する。
4. **Air-Gap**：楽器バイナリ `conchordal` は演奏の音声を保存しない。`--report` を指定したときは解析値をローカルに記録する（スペクトルの履歴は `--report-spectral-history` を加えたときだけ）。Web 版は音声と音声由来の値を保存・送信しない。オフラインの音声書き出しは別バイナリ `conchordal-render` が担う。
5. **単一コア共有**：`native`（GUI / cpal / WAV）と `web`（`StepEngine`・単一スレッド・ファイル/音声I/Oなし）が同じエンジンコアを共有する。

---

## 2. 1 hop の信号・制御フロー

```text
Rhai 台本 (finite: 一括評価 / endless: 逐次スレッド)
  └─▶ Conductor (時刻順 Action 配信)
        └─▶ Community (advance_population)
              ├── Populations / Voices  (離散個体: 移動・発音・代謝・再出生)
              ├── Flora                 (スペクトル植生: バイオマス力学・レーン合成)
              └── Rain                  (衝撃分布 + 共鳴物体)
                    │
                    ▼ render_and_route_audio (ScheduleRenderer)
              ┌─────┴─────────────────────────┐
              ▼ habitat bus (生態の耳)          ▼ presentation bus (聴き手の耳)
     [room=both 時は部屋適用 + LOO]      [room=presentation/both 時はステレオ部屋]
              │                               │
              ▼                               ├──▶ Limiter ─▶ AudioOutput / WAV / WebAudio
     AuditoryFrontend (因果複素FB, 1/4 ERB,   └──▶ ListenerTwin (提示専用解析 + E0 予測)
       位相再割当て, 臨界帯域圧縮, S6 密度)              │ (dcc.coupling_strength > 0 時のみ
              │                                          │  static_pull_level を温度へ還流)
              ▼                                          ▼
     Landscape (R, H, C, Habituation, Meter,   UiFrame (viewdata / viewdata_web, wire v6) ─▶ GUI
       OwnerKey ごとの LOO 観測/Tonal/Support)
              │
              └─▶ 次 hop の Community へ還流
```

- **解析空間**：既定 48 kHz・hop 512 標本（10.667 ms）・約 20.015 Hz〜12.5 kHz（892 bin / 198 チャンネル）。物理パワーの scan（Flora の資源、report に求めた spectral history、研究の tap）は、聴覚前段のバンクの各チャンネルのエネルギーを瞬時周波数の位置に置き、その位置のバンクの二乗応答の和で割って作る（`AuditoryFrontEnd::linear_power_scan`）。振幅 A の正弦は合計 A²/2 になる。読む者がいる時だけ作る。NSGT は 2026-12-05 に撤去した。
- **自己音除外（LOO）**：観測を要求した音源（Voice・Flora・Rain）の実 habitat PCM を捕捉し、混合 habitat PCM から引いて聴覚前段へ通す（`src/core/stream/loo.rs`）。誕生から自分の PCM が無音の間は、混合の stream と同じ入力を聞いているので、混合の stream が要求をすべて計算していれば、自分の解析を持たずに混合の結果を読む。最初に入力が食い違う hop、または間隙・リセットの前に、混合の処理前の状態を複製して独立し、共有には戻らない。音源は不透明な `OwnerKey`（名前空間・id・世代）と `ObservationRequest`（H/R、オンセット履歴、資源パワー、密度質量、水準、調性文脈）を渡す。`core` は住人の種別を知らない。名前空間の値は `src/life/owner.rs` が決める。
- **部屋（`[room]`）**：`off`（D/D・モノラル）、`presentation`（D/W・ステレオ 2ch、Jeub 2011 両耳コヒーレンス、48 kHz での既定。ほかのレートの既定は off）、`both`（W/W・研究用、個体別 strict 自己除去）。`site` により音源距離（12 m 聴衆基準）を設定可能。部屋の畳み込みは、段ごとに区間の長さを変える分割の FFT 畳み込み（NUPC、`realfft`）である。`both` で地点が無い時は、habitat の乾音が presentation とビットで初めて食い違うまで、habitat の部屋を計算せずに presentation の結果を使う（時計のリセットの後は、また共有から始める）。

---

## 3. 3つの住人（発音系）

| 住人 | 主モジュール | 役割 | 音の作り方 |
|---|---|---|---|
| **Population / Voice** | `src/life/voice.rs`, `voice_life.rs`, `voice_actuator.rs`, `pitch_core.rs`, `phonation_engine.rs`, `time/`, `sound/` | 輪郭を持つ離散個体。協和地形を探索し、エネルギー代謝・寿命・再出生を行う | `Sine` / `Harmonic` / `Modal`（`ScheduleRenderer` の再利用 `TonePool` と `ExecutionLog` 経由） |
| **Flora** | `src/life/flora.rs`, `flora_metric.rs`, `flora_respond.rs`, `time/` | 地形上で育ち、資源を消費し枯れるスペクトル植生（和声の面・床） | トーンレーン＋残差帯域を直接合成 |
| **Rain** | `src/life/rain.rs`, `time/sway.rs` | 1/f 揺らぎを持つポアソン衝撃列と、打撃で鳴る共鳴物体 | 衝撃スロット（256）＋モーダル物体（最大16） |

Flora と Rain は、実行時の共通契約 `PlacedSource`（`src/life/placed.rs`）を実装する。観測の要求、自分の habitat PCM、描画、終わりの解放、余韻、終了の判定、Habitat パネルへの投影を共通のループで扱う。保存は具体の型（`Community::flora` と `Community::rain`）のままで、共通ループは常に Flora、Rain の順に回る。この順が habitat の f32 加算の順を決める。両者の増減のランプは `time/ramp.rs` の `LinearRamp`（`ceil(秒 × fs)` 標本、閉形式）を共有する。拍の観測は `time::MeterObservation` を共有する。

GUI の Habitat パネルは、住人の種別で分岐しない。`UiFrame` の `HabitatFrame`（wire v6）が運ぶのは次の三つで、パネルはそれを描くだけである。
- 地面または天蓋に付く正規化した帯
- 点（水準、重み、鳴っているか、目標）
- 凡例（住人の名前空間と Rhai の `place` 呼び出し箇所で集約し、呼び出し箇所に固定した色・変数名・行番号を表示する。出所が無い時は実行時 id を使う）

Voice の身体は `SoundBodyFactory` が構築し、`SoundBody` が自己モデルを提供する。PCM 合成は `sound/` のバックエンドが担う。`BodySnapshot` は代表オンセットのハッシュに身体情報を書き込み、自己モデルの適合判定と身体構造の比較を担う。

身体の module の外のコードは、具体の身体で分岐しない。揺れの時計が要るか、実行音高を一つ報告できるかは、身体に問う。身体のモデルは、Voice の側（`SoundBody`）と描画の側（`BodySnapshot` から `AnyBackend`）の二つがあり、統一していない。

---

## 4. モジュール責務と規模

行数は追跡対象の `src/**/*.rs` の物理行（テスト込み）。

| モジュール | 総行数 | 責務 | 現在の主な課題 |
|---|---:|---|---|
| `src/life/` | 71,938 | Voice・Flora・Rain・Community・発音・共有時間プリミティブ（`time/`）・レンダラ | `community.rs` と `schedule_renderer.rs` の規模。`TonePool`・`VoiceActuator`・`VoiceLife`・`ExecutionLog` へ整理済み |
| `src/core/` | 32,232 | 聴覚前段・R/H/C・物理パワー・慣れ・単一音響フラックス拍（`MeterNetwork`/`MeterState`）・LOO・部屋 | `NeuralRhythms` は廃止済み。`Landscape` は音響場・観測・和声拡張の3束を持つ |
| `src/temporal_cognition/` | 23,543 | 筋・群・身体観測・到着・和声時間関係・opt-in T2 | 研究専用16サブモジュール（43ファイル）を `research` feature へ隔離済み（`harmonic_relations` も研究ビルド専用） |
| `src/scripting/` | 19,316 | Rhai エンジン・軸別型付き IR・文書登録表・型定義/API 自動生成 | `PopulationSpec` を軸別型付き IR へ整理済み（`glide`/`reattack_above`/`gate_snap`、Flora `glide`/`reattack`） |
| `src/runtime/` | 14,524 | スレッド配線・worker loop・`StepEngine`・単一拍観測・予約・監視 | Voice・Flora・Rain・felt・T2 が単一の音響フラックス `MeterNetwork` を共有 |
| `src/ui/` | 2,754 | egui 描画・UI モデル | — |
| `src/listener_twin/` | 2,328 | 提示専用聴き手モデル・E0 予測 | — |
| `src/audio/` | 1,645 | cpal 出力・Limiter・WAV ライタ・復旧 | — |
| `src/scenario/` + `src/scenario.rs` | 2,034 | シナリオ IR・制御設定・ライフサイクル設定 | — |
| `src/synth/` | 959 | モーダル共振器バンク・モード表 | — |
| `src/bin/` | 2,115 | オフライン WAV レンダラ（`conchordal-render`）・比較試聴 CLI（`conchordal-atelier`）・Rhai 定義生成（`gen_rhai_defs`）の入口 | — |
| `src/` 直下の残り | 3,618 | 楽器の入口・UI 契約・TOML 設定・クロック・handoff | `config.rs` の研究 opt-in 11項目は `research` feature へ隔離済み |

---

## 5. 既定で有効なもの vs 任意・研究のもの

- **既定で有効（楽器のベースライン）**：
  - 聴覚前段（因果複素FB + S6）→ R / H / C → 共有 `HabituationField`（`channel_p`）
  - Population（Voice の移動・発音・代謝・再出生）・Flora・Rain
  - 提示専用 `ListenerTwin`（GUI 時 E0 予測表示、生成へは戻さない）
  - 部屋（48 kHz 既定は `presentation` / `york_minster` ステレオ、他レートは直接音）
- **既定 0（通常ビルドに含むが明示指定時のみ有効）**：
  - `[dcc].coupling_strength`、`[room] mode = "both"`
  - `harmonic_rhythm` は Voice、Flora、再生成へ共通の拍機会を供給する。調波支持の観測層はネイティブ版とブラウザー版の Harmony 表示が使う。
- **`research` feature 隔離済み（`--features research` 指定時のみコンパイル）**：
  - 調的文脈、周期性記憶、自己音列、旋律連続性、滞留、フレーズ境界、終結の表情と `listener_profile`。既定ビルドは中立の `"sensory"` と同じ動作をする。
  - 和声支持の生成側、`temporal_cognition::harmonic_relations` と余韻の粗さ評価（`tail_roughness_aversion`）。
  - `temporal_meter_t2`、7種の `temporal_*` 診断設定（`temporal_cognition` 16サブモジュール）、`body_metabolism`、`render_prototype`、`analysis.felt_beat`（`observe_felt_beat` / `syncopate` 実行経路）
  - research の入口は、機構ごとの port 型にまとめてある。port は research ビルドの定義（`active.rs`）と既定ビルドの定義（`inactive.rs`）を対で持つ。既定の側は大きさ0の型で、何もしない。port の形を変えるときは、両方の定義を直す。
  - `feature = "research"` の指定は `src/` に 839 箇所ある（テストを含む。テストファイルを除くと 745 箇所）。
  - 既定ビルドと research ビルドは、research の設定を使わないかぎり同じ PCM を出す（検査曲 21 曲で照合）。

---

## 6. 構造変更時の不変条件（必須ゲート）

1. **決定性**：`native` の各 SIMD 段とスカラーで bit 一致（`web` は `native` との bit 一致不要、有限出力・underrun 0 が条件）。
2. **ゼロ重み不変**：既定 0 の機構は無効時に乱数消費・PCM を 1 bit も変えない。
3. **実時間予算**：定常 `worker_loop` と cpal コールバックで新規ヒープ確保を増やさない（48 kHz / hop 512 = 10.667 ms 予算）。
4. **Rhai 表面の整合**：`src/scripting/docs.rs` と `engine.rs`、`rhai-defs/conchordal.d.rhai`、日英 API リファレンスは常に完全一致（CI 検査）。
5. **依存境界**：`runtime/` は `ui/` に依存しない（`viewdata.rs` のみ経由）。`conchordal` バイナリに演奏の音声をディスクへ書き出す経路を持たない。
