# Conchordal 設計・コード引き算 ＆ マニフェスト1周年改訂 実行指示書

作成日：2026-11-21  
完了目標：**2026-12-25**（マニフェスト初公開 2025-12-25 から1周年）  
参照正本：[現行アーキテクチャ正本](../architecture-current.md) ／ [棚卸し台帳](simplification-inventory-2026-11-21.md)

---

## 0. 本指示書の目的と原則

Conchordal は `origin/main`（`dee5a91d`）時点で `src/` **181,191 行**・Rhai **186 エントリ**・worktree **206 個（143 GB）** に成長した。本指示書は、**2026-12-25 のマニフェスト1周年改訂**に向けて、マニフェストに関わらない設計・コードの「引き算と構造整理」を先行完了させ、並行してマニフェストを磨くための実行手順を定める。

### 絶対に守る 4 原則
1. **引き算期間に新原理・新機構を足さない**：進行中の響き Phase 2（`body-phase2-20261121`）の試聴決着を唯一の例外とし、マニフェストに関わる機能追加は 12/25 以降に回す。
2. **「設計判断（削除・隔離）」と「純粋リファクタリング（構造整理）」を混ぜない**：別 commit・別単位で実行する。
3. **純粋リファクタリングは native PCM bit 一致を絶対ゲートにする**：音が変わった場合は即停止して原因を特定する。
4. **作者判断の領域を越えない**：機能の廃止（分類 C）やマニフェストの文意変更は必ず作者承認を経てから実行する。

**2026-12-24 の訂正**。作者「新しい機構を入れない決定を指示したことはない」。原則 1 は作者の指示ではなかったので、以後は適用しない。下の 11-29 の記録が「例外」と呼ぶのは、当時この原則を前提にしていたためである。

**2026-11-29 の例外（作者の指示）**。デモの三曲目 Colony のために、原則 1 の例外として次の三つを main に入れた（作者「これを demo にたそう」「いまいれて」）：`endurance()` を宣言した `brain("drone")` の収支、`respawn_spacing(cents)`（新しい語、既定 0）、`harmonic_rhythm` の下で置き換えが共有の機会ごとに一つずつ入る規則。どれも台本が求めない限り中立で、検査の 21 曲は既定と research の build で bit 一致である。経緯と数値は[台帳 §9.3.144](../design-notes/technote-ledger.ja.md#sustained-colony-cfr1-20261129)。

**2026-12-01 の修理（作者の承認）**。聴き手のテンポの値がほぼ onset のたびに置き換わる不具合を、MT-1 として直して main に入れた（作者 11-29「修理の設計にはいって。astra/carbon のレビューをへて、実装。」、12-01「いれてよい」）。確立した拍の周期を状態として持ち、それより多くの onset を説明する間隔だけが代わる。台本の語は変わらないが、既定の振る舞いが変わり、検査の 21 曲のうち 16 曲の音が変わる。経緯と数値は[台帳 §9.3.145](../design-notes/technote-ledger.ja.md#meter-beat-persistence-mt1-20261201)。

---

## 1. 主線：設計・コード改善の実行単位（Unit S0〜S4）

### Unit S0：足場固め・正本同期・worktree 整理（目安：11/21〜11/25）

**2026-11-21 の記録**。足場の文書と棚卸しは `46b172c7d04663da7f2fdb8c5fe3cfd910d79411`。共有 checkout のローカル `main` は `04c6ba7e`、登録 worktree は197本。

**2026-11-22 の記録（SIMP-S0）**。
- 共有 checkout の GUI 3ファイルの差分は、追加行がすべて `origin/main` にあることを確かめて捨て、ローカル `main` を `351bac99` へ fast-forward した。`scripts/worker-shell.el` の差分はこの単位の commit に入れた。
- 登録 worktree 197本を削除した（作業中の可能性がある `simplify-20261121` は残した）。
  - 未 commit の変更があった137本は、乗っていた branch の先端（69本）か `archive/wt-<名前>`（68本）へ未検証の退避 commit にした。どの branch からも辿れない detached HEAD の1本にも `archive/wt-<名前>` を付けた。
  - worktree 内の取得記録（`target/` の cargo 以外の子、worktree 内の `.orchestration/`、`test_report.txt`／`test_status.txt`、5 MB を超える未追跡ファイルと音声）と、登録の外れた7つのディレクトリは、`.orchestration/records/worktree-leftovers-20261122/` へ移した（約 82 GB、同じファイルシステム内の移動）。消したのは cargo のビルド出力と生成物だけである。
  - 処置の一覧、使ったスクリプト、前後の ref は `.orchestration/units/SIMP-S0/` にある。
- 残る worktree は共有 checkout と `simplify-20261121` の2本。`simplify-20261121` は 11-22 の全曲照合（S4 の項）に使った後に外し、共有 checkout の1本になった。`.worktrees/alife-fitness/conc-paper-2026` は論文 repo の worktree なので触れていない。

**前提**：`origin/main` は `dee5a91d`、ローカル `main` は `04c6ba7e`（未 commit 4ファイルあり）。

**手順**：
1. **ローカル `main` の同期**
   - `scripts/worker-shell.el` の差分（`gpt-6.2-sol` 固定）だけを patch 退避する。
   - `src/ui/plots.rs`・`src/viewdata_web.rs`（`origin/main` と一致）および `src/ui/windows.rs`（`origin/main` が上位互換）を整理し、ローカル `main` を `origin/main`（`dee5a91d`）へ fast-forward する。
   - `scripts/worker-shell.el` の変更が必要なら再適用して commit する。
   - `docs/roadmap/next-session.md` の古い「main 未統合」記述を最新化する。
2. **進行中 worktree の決着**
   - `body-phase2-20261121`（DR-39 `motion` / DR-41 `resonance`, `attack_noise`）：作者試聴を完了し、採用分のみ `main` へ commit/push。不採用分と `room-stage1-20261119` の DR-40 は研究ブランチへ退避 commit して未 commit ゼロにする。
   - `dr1-consolidate-20261119`：未吸収差分が無いことを照合して閉鎖。
3. **滞留 worktree（206個・143 GB）の段階整理**
   - **第1波（即時安全）**：[棚卸し台帳 §2](simplification-inventory-2026-11-21.md#2-全-206-worktree-の実測分類総容量-143-gb) の `clean & merged` 24本について、`.orchestration/` や `docs/` からの生パス参照と未保存証跡が無いことを確認し、`git worktree remove` で削除する（これだけで `hr2-range-20261107` 26 GB を含む大幅削減）。
   - **第2波**：`clean & unmerged` 44本はブランチを残したまま worktree だけ削除する。
   - **第3波**：`dirty` 138本（稼働中を除く）はスクリプトで `git diff` を点検し、未吸収コード差分があるものだけ `archive/wt-<name>` ブランチへ退避 commit してから worktree を削除する。`git worktree prune` を実行。

**禁止事項**：取得済み科学証跡（WAV/TSV/JSON の唯一コピー）を確認なしに消さない。

**受入ゲート**：
- `git status`（`main`）がクリーン、かつ `HEAD == origin/main`。
- `git worktree list` が 5 本以内、`.worktrees/` の不要 `target/`（90 GB）が解消されていること。

---

### Unit S1：設計の引き算 —— 棚卸し確定とドキュメント分離（目安：11/25〜12/01）

**2026-11-21 完了（SIMP-S1A / S1B）**。監査と文書分離のうち、正本・棚卸し台帳・規約の統合 commit は `46b172c7d04663da7f2fdb8c5fe3cfd910d79411`。作者承認済みの分類 C は S2-a で実施し、分類 B の実装は S2-b で扱う。

**前提**：Unit S0 完了。[現行アーキテクチャ正本](../architecture-current.md) と [棚卸し台帳 §3](simplification-inventory-2026-11-21.md#3-rhai-api186-エントリと-configrs-opt-in-機能の-4分類原案stage-1) を入力とする。

**手順**：
1. **作者レビューによる 4 分類（A/B/C/D）の確定**
   - 棚卸し台帳 §3 の全項目（特に `Tuning` 25 未使用語、`Research` 9 語、`config.rs` の opt-in 12 項目）について、作者と最終仕分けを確定する。
   - マニフェスト依存の候補層・和声拡張（分類 D：14 語＋`dcc.coupling_strength`）はここでは削らず保留する。
2. **`AGENTS.md`（1,085 行 / 74 KB）のスリム化**
   - 毎回の作業で必ず守る規約・コマンド・不変条件・Air-Gap・根拠区分を本体（目安 250〜350 行）に残す。
   - 巨大な細部リスト（個別モジュールの割当内訳や履歴細則）を `docs/operations/engineering-reference.md` へ分離し、`AGENTS.md` からリンクする。
3. **歴史アーカイブの明示**
   - `docs/design-notes/README.md` の冒頭に [現行アーキテクチャ正本](../architecture-current.md) を最優先入口として据え、`technote-ledger`・`dcc-neurocognitive-hierarchy.md` は歴史アーカイブ／詳細仕様であることを明記する。

**受入ゲート**：
- 作者承認済みの「S2 削除リスト（C）」と「S2 隔離リスト（B）」が確定していること。
- `AGENTS.md` と `docs/architecture-current.md` が現行コードと矛盾しないこと。

---

### Unit S2：コードの引き算 —— 廃止削除・研究隔離・`#[cfg(test)]` 掃除（目安：12/01〜12/08）

**2026-11-21 完了（S2-a / S2-b / S2-c）**。`2fdb8f2bcff994560992a4f29edec8fb22035257` に承認済み削除（Rhai 13入口、`use_incoherent_power`、`birth_surrogate`）と聴覚前段のテスト支援分離を統合。続く SIMP-S2B1 / S2B2 により、`Cargo.toml` の `research = []` feature（CI ゲート付き）へ `temporal_cognition` 16サブモジュール、`body_metabolism`、`render_prototype`、`felt_beat` の計 51 ファイル（約 30,700 行）を隔離完了。統合 commit は `da83b565a61cdb132b0b0d51d8c528bc6966cdf7`。

**前提**：Unit S1 で確定したリスト（分類 B・C のうちマニフェスト非依存のみ）を入力とする。削除と隔離は別 commit に分ける。

**手順**：
1. **S2-a（廃止削除：分類 C）**
   - 確定した不要フラグ（例：`birth_surrogate`, `render_prototype`, `use_incoherent_power` 等、承認分のみ）と不要 Rhai 語を削除。
   - `just gen_rhai_defs` を実行し、`rhai-defs/conchordal.d.rhai` と日英 API リファレンスを更新。
2. **S2-b（研究隔離：分類 B）**
   - `RESEARCH_FNS` や研究専用 `temporal_*` 設定・アッセイ経路を、可能な範囲で専用モジュール／Cargo feature（例：`research`）の裏へ隔離し、通常演奏の `Voice`・`WorkerState`・`AppConfig` から不要分岐を外す。
3. **S2-c（`#[cfg(test)]` の本番構造体侵食の掃除）**
   - [棚卸し台帳 §4.3](simplification-inventory-2026-11-21.md#43-cfgtest-の本番侵食上位stage-2-対象) の上位ファイル（`auditory_frontend.rs`, `pitch_core.rs`, `oscillator_bank.rs`, `voice.rs`, `worker.rs`, `flora.rs`）から、本番構造体フィールドや関数中腹に埋め込まれた `#[cfg(test)]` をテスト専用モジュール／トレイトへ退避する。

**受入ゲート**：
- 主要サンプル（`samples/*.rhai` のうち廃止語を使わない全曲）＋デモ 2 曲の `conchordal-render` 出力が変更前後で **bit 一致**（`sha256sum` 照合）。
- `cargo clippy --all-targets -- -D warnings` 通過。
- `cargo check --no-default-features --features web` 通過。
- `just test` 実行・`test_status.txt` 記録（exit=0）。

---

### Unit S3：God Struct の分解（純粋リファクタリング、目安：12/08〜12/15）

**2026-11-21 完了（SIMP-S3A / S3B / S3C）**。`Landscape` の観測・和声拡張の分離は `8cd156e3ea025170c59226719a1cef9561555c38`、Voice・Flora・Community と `WorkerState` の整理は `1046989ade872b22b35d08c95cd051a2ac628d58`。

**2026-11-23 の訂正（SIMP-REVIEW）**。上の記録と下の手順は、実装より進んで読める。実装は次のとおりである。
- S3-a：`EcologyViews` と `HarmonicExtensions` は分けた。`AcousticField` は作っていない。音響場のフィールドは `Landscape` に平らなまま残る。分けた二つの束はメソッドを持たず、全フィールドが `pub(crate)` である。
- S3-b：`VoiceSupportState` と `VoiceHarmonicState` は `Option` にしていない。有無は構造体の中の旗（`harmonic.member` など）で持つ。`Community` と `Flora` の `RefCell` の作業領域は、`&mut` で渡す形に替えた。
- S3-c：`WorkerState` のサブ構造体は作った。`src/runtime/phases.rs` の段の関数の多くは、いまも `&mut WorkerState` の全体を受け取る。

**前提**：Unit S2 完了。**機能変更・パラメータ変更は一切禁止。**

**手順**（1 構造体＝1 commit で細かく検証）：
1. **S3-a：`Landscape`（`src/core/landscape.rs`）の 3 層分離**
   - `AcousticField`（`space`, `roughness*`, `harmonicity*`, `consonance*`, `habituation*`, `subjective_intensity`, `nsgt_power`）
   - `EcologyViews`（`loo`, `flora_observations`, `tonal_observations`, `tonal_context`, `pitch_set*`, `spectral_history`）
   - `HarmonicExtensions`（`support*`, `harmonic_relations*`, `harmonic_recorder`, `harmonic_now_sample`, `harmonic_query_version`）
   - UI スナップショット生成（`src/runtime/ui_frame.rs`）で不要な観測束のクローンを避けられる形に整理。
2. **S3-b：`Voice`・`Flora`・`Community` のサブ構造体化と `RefCell` 解消**
   - `Voice`：`support_*` を `Option<VoiceSupportState>`、`harmonic_*` を `Option<VoiceHarmonicState>` へ集約。
   - `Flora`：`support_*`・`harmonic_*` を同様にサブ構造体化。
   - `Community` / `Flora` 内の `RefCell` スクラッチ類を、明示的な `&mut Scratch` 引数またはサブ構造体分離で解消。
3. **S3-c：`WorkerState`（`src/runtime/worker.rs`）の整理**
   - 再生ライフサイクル状態・UI 配信状態・解析/リスナー同期状態をサブ構造体へ分離。

**受入ゲート**：
- 全登録サンプル＋デモ曲の native PCM が S2 完了時点と **完全 bit 一致**。
- `profile-alloc`（または既存割当検証）で定常 hop の新規確保増加なし。
- `cargo clippy --all-targets -- -D warnings`、`web` feature check、`just test`（exit=0）。

---

### Unit S4：巨大ファイル分割と身体モジュール境界（目安：12/15〜12/22）

**2026-11-21 完了（S4-a）**。pitch core と Rhai 文書レジストリの分割は `e82f4f46c23e0a79cd676f0eb054bcf60ab3fe08`、Voice と Flora の分割は `acc45bb1e8bbf368cd71e92ebce48944311c95e4`。S4-b は同日、作業木で身体境界を整理し、代表4曲の native PCM 一致と担当分の検査通過を確認した。統合 commit は `77aaf829fa4c127884b7e90c8dabe6f5edd58fed`。

**2026-11-22 の全曲照合（SIMP-PCM-SWEEP）**。S2〜S4 の各単位は代表4曲で照合していた。受入ゲートの「全サンプル＋デモ曲」を閉じるため、S2 の前の `46b172c7` と最後の整理の commit `da83b565` を比べた。その次の `33060257` は意図して音を変えたので範囲に含めない。
- 対象は `samples/*.rhai` の18曲と `samples/demo/` の2曲。二つの版で台本は同じで、廃止語を使う曲は無かった。
- 条件は各単位と同じ。debug 版 `conchordal-render`、`--seed 21`、コメントだけの明示 TOML で終端まで描画した（出力はモノラル 16 bit）。
- 20曲すべてで WAV の `sha256sum` と `cmp` が一致した。一覧は `.orchestration/units/SIMP-PCM-SWEEP/compare.tsv`。

**2026-11-23 の訂正（SIMP-REVIEW、SIMP-R3）**。S4-b の時点で、身体の module の外で具体の身体を名指す分岐は、`BodyMethod::Sine` の1か所（`src/scenario/control.rs`）が残っていた。翌日の `33060257`（音高の揺れの修理と `attack_noise`）が、同じ種類の分岐を4か所足した。SIMP-R3（`14e8d348`）がこの5か所を身体への問いに替え、分岐は0になった。Voice の側（`SoundBody`）と描画の側（`BodySnapshot` から `AnyBackend`）に身体のモデルが二つある点は、そのまま残る。

**前提**：Unit S3 完了。**音・挙動を変えない純粋な構造整理のみ**を実施する（励起契約変更や音色遺伝は混ぜない）。

**手順**：
1. **S4-a：巨大本番ファイルの分割**（本番コード 1 ファイル 1,000 行以下を目安）
   - `src/life/pitch_core.rs`（2,905 行）→ `pitch_core/`（候補生成・スコア評価・選択更新・テスト）
   - `src/life/voice.rs`（2,340 行）→ 責務別の `#[path]` サブモジュール追加（既存のフラット配置規則に従う）
   - `src/life/flora.rs`（2,134 行）→ バイオマス力学・レーン合成・拡張評価へ分割
   - `src/scripting/docs.rs`（2,355 行）→ オーナー別テーブルへ分割
2. **S4-b：身体（合成）モジュール境界の確立**（`docs/design-notes/timbre.md`「Core and body modules」）
   - `src/synth/` と `src/life/sound/` に跨る既存 3 身体（`Sine` / `Harmonic` / `Modal`、および Phase 2 採用分）を、生態ロジックの `kind` 分岐から切り離す統一インターフェースの背後へ移す。
   - 目標：新しい合成方式を追加するときに `life/` の候補・エネルギー・予測側を横断修正せずに済む状態を作る。

**受入ゲート**：
- 全サンプル＋デモ曲の native PCM が S3 完了時点と **完全 bit 一致**。
- `cargo clippy --all-targets -- -D warnings`、`web` feature check、`just test`（exit=0）。
- [現行アーキテクチャ正本](../architecture-current.md) のモジュール規模表と課題欄を更新。

---

### 追補：設計レビューと整理 R1〜R4（2026-11-23）

**2026-11-23 完了（SIMP-REVIEW、SIMP-R1〜R4）**。S1〜S4 の後の `6137ae87` を読み直した。記録は `.orchestration/units/SIMP-REVIEW/review.md`。

レビューの結論は次の二つである。
- S1〜S4 は、音を変えずにフィールドをまとめ直し、ファイルを分けた。誰がどこを書けるかは狭まっていない。
- `src/` の行数は、S1〜S4 とその後の機能追加を通して 136 行しか減っていない（19,433 行を削除し 19,297 行を追加）。

指摘のうち、音を変えずに直せる4件を直した。commit は `work/simp-r-20261123` にある。
- **R1**（`3478432f`）：使い手のない再輸出、`SoundBody::set_freq`、作られない `SoundBodyConfig::Harmonic` を消した。5か所にあった splitmix64 の一歩を `core::float::splitmix64_next` にまとめた。`consonance_density_mass_scan` に `Log2Space` を渡し、各 scan の長さを表明した。
- **R3**（`14e8d348`）：身体の module の外の分岐5か所を、身体への問い（揺れの時計、実行音高を一つ報告できるか）に替えた。
- **R4**（`80193ba8`）：約 2,660 行あった `create_engine` を、持ち主ごとの登録関数5ファイル（`src/scripting/engine/`）に分けた。登録の順序は保った。
- **R2**（`9bb4b318`、`c59671a3`、`d4c5664f`、`ef7949ff`、`561957ee`）：research の入口を、機構ごとの port 型にまとめた。対象は描画の試作、身体の代謝、感じられた拍、T2 と時間の観測、発音の比較と追跡である。port は research ビルドの定義と既定ビルドの定義を対で持ち、既定の側は大きさ0の型で何もしない。
  - `feature = "research"` の指定は、`src/` の全体で 958 から 329 に、本番コードで 590 から 147 に減った。残る 147 は、設定 32、Rhai の語彙 13、その格納フィールド 2、到着の束 1、module と import の境界 99 である。
  - 行数は 970 行増えた（181,084 から 182,054）。対の定義と何もしない実装を足したためである。ファイルは 65 増えた。
  - research の側の処理は、いまも `WorkerState` の全体を受け取る。port は指定を境界へ寄せただけで、research のコードが書ける範囲は狭めていない。

**受入の記録**。
- 検査曲は 21 曲である。`samples/` の18曲とデモ2曲に、音高の揺れを持つ身体（`noise()`、`saw()`、`square()`、`modal()`）を鳴らす検査曲を1つ足した。20曲のどれも揺れの経路を通らないためである。検査曲は `.orchestration/units/SIMP-REVIEW/extra/motion-bodies.rhai` にある。
- 基準は `6137ae87` の WAV である。この版では、既定ビルドと research ビルドの WAV も 21 曲すべて一致する。
- `561957ee` で、既定ビルドと research ビルドの両方が 21 曲すべて基準と一致した（`sha256sum`）。R2 は5段のそれぞれでも同じ照合を通した。
- `561957ee` で `just test` は終了0（1,662 件通過、整理の前と同数）、`cargo test --features research` は 1,906 件通過。`cargo clippy --all-targets -- -D warnings` は両方のビルドで通過。`profile-alloc` の定常 hop の確保0の検査も通過。

**残したもの（レビューの候補 R5〜R7 は実施しない）**。R2 は指定を減らしたが、行数とファイルを増やした。境界を作る整理は、同じように行を足す。残りの候補は、足す量に見合う効き目が無いと統括が判断した。
- テスト専用のコードが本番の構造体と関数に残る（S2-c の残り。`pitch_core/scoring.rs`、`schedule_renderer.rs`、`sound/oscillator_bank.rs` など）。残っているのは、テストが内部の値を読むためのフィールドと分岐である。外へ出すには trait などの継ぎ目を足すか、テストを捨てることになる。ファイルに次に手を入れるときに、個別に見る。
- 段の関数が `WorkerState` の全体を受け取る点と、束ごとに代入できる所を1フィールドずつ移している点（S3 の残り）。全体を受け取る関数は 20 あり、うち 9 が research の port である。research のコードを `main` に置き続けるかを決めた後に見直す。
- `src/core/landscape.rs` と `temporal_cognition::harmonic_relations` が互いに依存する点。`harmonic_relations` は分類 D（12/25 の後に再判定）なので、再判定の後に扱う。
- 身体の二つのモデルの統一。これは設計が要るので、簡素化の期間の整理には入れない。

### 追補：分類 D と `research` 隔離コードの処遇決定（2026-11-26）

**2026-11-26 方針確定（作者採択、未実装）**。基準は `c973558e`。分類 D の 18 項目はいずれも既定 `0` で、現行 `samples/`（トップ 18 曲・`samples/demo/`・`samples/research/`）での使用は 0 曲である一方、`src/core/harmonic_support.rs` の観測スナップショットはネイティブ／Web GUI の Harmony 円で現役使用中であることを確認した上で、次の 4 件を採択した。

1. **`research` feature 隔離コード（51 ファイル・本番 `cfg` 147 箇所・隔離部約 2.4 万行）**：当面 `main` に `research` feature のまま残す（選択肢 A）。`WorkerState` の残り 9 port 整理は急がない。
2. **分類 D-1 候補層（`listener_profile`・`expressive_section`・`dwell`・`phrase_boundary`・`follow_tonal_context`・`observe_tonal_context`・`melodic_continuity`・`follow_own_sequence`・`remember_pitch_set`、9 語・主要 13 ファイル約 5,740 行）**：`research` feature へ隔離する（選択肢 B）。
3. **分類 D-2 和声拡張（`set_support_focus_preference`・`set_support_conflict_preference`・`set_related_novelty_preference`・`follow_harmonic_relations`・`follow_harmonic_continuation`・`observe_harmonic_relations`・`harmonic_rhythm`・`tail_roughness_aversion`、8 語・計約 10,080 行）**：GUI の Harmony 円が消費する `harmonic_support` 観測層（約 1,630 行）は本体に維持し、生成側と `temporal_cognition::harmonic_relations`（8 語・約 8,450 行）を `research` feature へ隔離して既定ビルドの `landscape.rs` 相互依存を外す（選択肢 B）。
4. **分類 D-3 `dcc.coupling_strength`（`src/dcc_coupler.rs` 129 行）**：既定 `0.0` のまま本体に維持する（選択肢 A）。

**実装時期と受入条件**：本記録は方針の確定のみであり、決定 2・3 の隔離コード変更はまだ行っていない。実装は beta デモ公開／12/25 以降に別単位で着手し、既定ビルドと `research` ビルドの双方で全曲 PCM bit 一致、`just gen_rhai_defs`、`cargo clippy --all-targets -- -D warnings`、`web` feature check、`just test` を通して閉じる（新規の試聴・取得は要らない）。

### 追補：S2-c と S3-a の残り（2026-11-27）

**2026-11-27 完了（SIMP-S2C2、SIMP-S3A2）**。作者の指示（11-26「指示書をやって」）で、手順のうち実装が届いていなかった S2-c と S3-a を進めた。commit は `99eb51cb`（S2C2）と、その上の `b73cb46e`（S3A2）。記録は `.orchestration/units/SIMP-S2C2/`、`SIMP-S3A2/`。
- **S2-c（SIMP-S2C2）**：本番の構造体と関数に入ったテスト専用のコードを、テスト用のモジュールへ移した。指示書とレビューが挙げた9ファイルで、`cfg(test)` の行は 120 から 82 になった。
  - 残る 82 は、テストが描画や学習の途中の値を読むためのフィールド、カウンタ、分岐と、テスト用モジュールの宣言である。外すには、途中の値を外へ渡す hook と記録先を足すことになるので残した。項目ごとの理由は同じ記録の報告にある。
  - 同じ種類のものは、ほかの約 70 ファイルにもある（報告の末尾の一覧）。ファイルに次に手を入れるときに見る。
- **S3-a（SIMP-S3A2）**：`Landscape` の音響場の 32 フィールドを `AcousticField`（`landscape.acoustic`）にまとめた。`pitch_objective_mode`（評価の設定）と `rhythm`（時間の変調）は `Landscape` に残した。`pub` だったフィールドのうち `tests/` が読まない 11 個を crate の中に絞った。
  - 解析の結果の取り込み（`src/runtime/analysis_sync.rs`）は、音響場を束ごとに移し、worker が持つ値（慣れの状態、`consonance_theta`、`loudness_exp`）と格子だけを引き継ぐ形にした。UI の複製も束ごとにした。観測（`EcologyViews`）と和声拡張（`HarmonicExtensions`）は、場所に固有の値と worker の設定を含むので、これまでどおり項目ごとに移す。
  - ブラウザー版 GUI の受け渡しの型も同じ入れ子にし、`serde(flatten)` で packet の header の階層を保った。header の JSON の中のキーの順は変わる。
- **S3-b は、分類 D の隔離の単位に回した。** Voice と Flora の support と harmony の状態は、分類 D-2（和声拡張の生成側）に属する。D-2 は beta デモの公開と 12/25 の後に `research` へ隔離すると決まっている（同じ日の分類 D の決定）。いま `Option` に変えると、隔離のときに作り直すことになる。

**受入の記録**。
- 21 曲の WAV が、既定ビルドと research ビルドの両方で `6137ae87` の基準と一致した。各単位と載せ直しの後に worker が照合し、`b73cb46e` で統括が走らせ直した。
- `b73cb46e` で、`just test` は 1,662 件、`cargo test --features research` は 1,906 件、`cargo test --features profile-alloc --lib` は 1,598 件通過した（定常 hop の確保0の検査を含む）。clippy は両方のビルドで通過し、ブラウザー版 GUI の check も通った。
- `src/` の行数は 182,056 から 182,636 になった（S2-c で −9、S3-a で +589）。S3-a の増分の多くは、`.acoustic` を挟んだ参照の rustfmt による改行である。`src/` 全体の `cfg(test)` の行は 632 から 594 になった。

### 追補：分類 D の隔離と v0.6.0 前の整理（2026-12-06）

**2026-12-06 完了（PRE-060-CLEANUP-20261206）**。作者の指示（12-06「v0.6.0 の期限は厳守しなくてよい。いまできる整理をリリースの前にやり切る」）で、11-26 の決定 2・3 を v0.6.0 の前に実行した。commit は `work/release-wrapup-20261205` の `35d9ee78`（C-1）、`ee7bffe1` と `c76170ce`（C-2）、`adaed717`（C-3）。記録は `.orchestration/units/PRE-060-CLEANUP-20261206/`。

- **11-26 の決定からの変更**：`harmonic_rhythm` は既定ビルドに残した。11-29 に足したデモ曲 Colony が使っているためである。隔離したのは D-1 の 9 語と D-2 の 7 語、計 16 語である。`harmonic_support` の観測層（Harmony の円）と `dcc.coupling_strength` も既定ビルドに残した。
- **C-1**：既定以外の構成で出ていた警告をなくした。`--no-default-features`、`web`、wasm32 のエンジンで、それぞれ 42 件あった。CI の 4 つの check は、警告を失敗として扱うようにした。
- **C-2**：16 語と `temporal_cognition::harmonic_relations` を、research ビルドでだけ compile するようにした。S3-b（Voice と Flora の support と harmony の状態）も同じ境界に入れた。研究用の状態は、持ち主ごとに 1 つのフィールドか port 型にまとめた。
  - 既定ビルドで展開される library の行数は、94,644 から 73,594 になった（−22%）。
  - 既定ビルドの Rhai の語は、149 から 133 になった。
  - ブラウザー版のエンジンの wasm は、5,686,866 B から 5,276,149 B になった（−7.2%）。gzip では 1,708,484 B から 1,558,250 B になった（−8.8%）。
  - 代わりに、`feature = "research"` の指定は 327 から 839 に増えた（テスト以外では 267 から 745）。`src/` の行数も 179,110 から 181,735 に増えた。研究用の処理が共有の hop の経路に入り込んでいるので、その境界の分だけ増える。
- **C-3**：計測ページの楽譜 `crates/conchordal-web/www/demo-b1.rhai` を、今の DSL に書き直した。使われていない wrapper、古い別名、効いていない lint の許可を消した（−79 行）。

**受入の記録**。
- 21 曲の WAV が、既定ビルドと research ビルドの両方で `fa06245e` の基準と一致した。C-1、C-2、C-2b、C-3 の各段で照合した。
- `adaed717` で、次の検査が通った。
  - `just test` 相当：1,373 件。213 件は、試験の対象が research だけになったので research の側へ移した。
  - `cargo test --features research`：1,828 件。生成物の一致の 3 件は既定ビルドでだけ走らせ、隔離した語を呼べることの 1 件を足した。
  - `cargo test --features profile-alloc --lib`：1,297 件。定常 hop の確保 0 の検査を含む。
  - release の `life::`・`scripting::` の試験：739 件。
  - clippy（既定と research）、5 構成の check（警告 0）、`plotcheck`、examples、両言語の mdBook。
  - デモ無し 7 頁とデモ付き 9 頁の Astro build、全曲の smoke（underrun 0、CSP 違反 0）、metrics-worker の試験。

---

## 2. 並行トラック：マニフェスト1周年改訂（Unit M1〜M5、〜2026-12-25）

対象：`web/content/manifesto.ja.md` および `web/content/manifesto.md`（英語版）。  
主線（S0〜S4）を止めず、週 1 回の作者対話で磨く。

| Unit | 期間 | 作業内容 | 成果物 |
|---|---|---|---|
| **M1** | 11/21〜11/28 | **論点と1年差分の確定**：下記の論点チェックリストを作者と詰め、「残す核」「書き換える前提」「technote へ逃がす現状注記」を決める。 | `docs/roadmap/manifesto-v2-notes.md` |
| **M2** | 11/29〜12/05 | **構成（節立て）の確定**：1周年版の章立てと各節の主張を箇条書きで確定する。 | 構成案（承認済み） |
| **M3** | 12/06〜12/12 | **日本語初稿の執筆**：思想宣言としての強度を取り戻し、現状報告書的な注記を排除する。 | `manifesto.ja.md` 草案 |
| **M4** | 12/13〜12/19 | **推敲・独立レビュー・英訳・台帳監査**：日本語稿を削ぎ落とし、英語版 `manifesto.md` を対訳作成。`technote-ledger.ja.md` §9.1 の公約表と矛盾が無いことを照合。 | 日英レビュー済み稿 |
| **M5** | 12/20〜12/25 | **最終確認・公開**：`web/` ビルド（`npm ci && npm run build`）確認後、**2026-12-25 に公開**。公開後、棚卸し台帳の **分類 D（保留14語等）** の採否へ接続する。 | 1周年改訂マニフェスト公開 |

- **M1**。2026-11-21 に論点整理を `46b172c7d04663da7f2fdb8c5fe3cfd910d79411` に収録。作者判断の完了日は未記録。
- **M2**。2026-11-21 に構成草案を作成。承認完了日と `origin/main` の統合 commit は未記録。
- **M3**。2026-11-21 に日本語初稿草案を作成。確定日と `origin/main` の統合 commit は未記録。

**2026-11-23〜11-26 の記録**。台帳 §9.3.143。
- M1：作者は 11-23 に、一周年版を初版（`42551df0`）から変えない方向にした。M1 の論点整理は、マニフェストの「重力」（調性の解決への渇望と期待）を協和と読み違えていたので、それを引き継いだ M2・M3 の草案は使わない。
- 草案：branch `work/manifesto-20261123` で、初版を基点に日英とも3か所（時間軸の節、個体の発音の選び方、シナリオの操作）だけを書き換えた。
- M4：11-26 に、草案と台帳 §9.1 の公約表を照合し（`.orchestration/units/SIMP-M4-20261126/audit.md`）、web の build を通した。作者は、初版の現在形の3文を残すこと（要求 O02 の取り下げ）と、時間軸の節の最後の英文を日本語の強さに揃えること（「is meant to link」）を採った。
- M5：公開日は 2026-12-25。作者の採択（12-25）で個体の句を初版に戻し、初版との差は2か所になった。`main` の `web/` の変更はそのままサイトに配備されるので、草案は公開まで branch に置いた。

### M1（Week 1）論点チェックリスト（すぐ議論を始められる項目）
1. **「協和の引力」の先にある「動きの原理」**：R/H/C だけでは安定点に止まるという1年の実証を踏まえ、「離れて戻る力（順応・時間文脈・生態の代謝と交替・作曲者の介入）」をどう位置づけるか。
2. **「コーパス非依存」と「文化・経験（Layer 3）」の緊張**：生成AIの統計模倣を拒否しつつ、旋律的期待の大半が聴取経験に依存するという事実をどう正直に言語化するか（第一原理／作曲者が与える文化・生態の性向／聴き手履歴の線引き）。
3. **「響き（身体・テクスチャ・空間）」の格上げ**：周波数軸・時間軸の二軸図式から、身体の共鳴・統計的テクスチャ（Flora/Rain）・共有音響空間（部屋）をどう組み込むか。
4. **作曲者の役割の再定義**：音符の配置者ではなく「環境条件・住人の性向・時間の大弧を設計する演出家（Author rule の担い手）」であることを、敗北ではなく楽器の積極的な形として書き切るか。
5. **射程と文体の整理**：時間軸節の「2026年9月時点の実装では…」のような現状注記を technote へ移し、生体信号閉ループや他芸術領域への射程を「遠い地平」として適切な重みに整えるか。

---

## 3. 実行分担：`codex sol6.2`（worker）vs 自分（統括）

| 段階 | 自分（統括）が直接やること | `codex sol6.2` を worker として進めること |
|---|---|---|
| **判断軸** | 設計境界の確定、作者との対話・採否確認、差分レビュー、`git` 破壊的操作の最終判断、マニフェスト執筆 | 範囲と受入ゲート（bit 一致・テスト・clippy・web check）が明確な**網羅監査・文書構造分離・純粋リファクタリング・確定済み削除/隔離** |
| **Stage 0（足場固め）** | ローカル `main` 同期、`body-phase2`（DR-39/41/42）試聴取りまとめ、worktree 削除の最終実行 | 206 worktree の参照・証跡チェック表作成（読み取り専用） |
| **Stage 1（設計の引き算）** | 4分類（A/B/C/D）の最終仕分け判断（作者と合意）、分割後 `AGENTS.md` のレビュー | **SIMP-S1A**：`Tuning` 25語・`Research` 9語・`config.rs` opt-in 12項目の全参照元・削減行数監査<br>**SIMP-S1B**：`AGENTS.md`（1,085行）の「必読規約本体＋詳細リファレンス」分離と `docs/design-notes/README.md` 入口整理 |
| **Stage 2（コードの引き算）** | 削除・隔離の最終承認、差分レビュー | **SIMP-S2C（先行可）**：`src/core/auditory_frontend.rs`・`src/runtime/worker.rs` 等の `#[cfg(test)]` 本番侵食掃除<br>**SIMP-S2A / S2B**：S1 確定後の廃止コード削除・研究隔離・`just gen_rhai_defs` |
| **Stage 3（God Struct 分解）** | 分解後の型境界レビュー、不変条件確認 | **SIMP-S3A / S3B / S3C**：`Landscape` 3層分離、`Voice`/`Flora`/`Community` サブ構造体化＆`RefCell`解消、`WorkerState` 整理（bit 一致検証込み） |
| **Stage 4（分割・身体境界）** | 身体モジュール境界の設計承認、最終レビュー | **SIMP-S4A**：`pitch_core.rs` / `voice.rs` / `flora.rs` / `docs.rs` の機械的分割<br>**SIMP-S4B**：既存身体の新境界移行＋適合テスト |
| **並行（マニフェスト M1〜M5）** | **全工程を主導**（論点整理・執筆・推敲・作者対話） | **M4 補助のみ**：英語版対訳チェック、`technote-ledger.ja.md` §9.1 公約表との機械照合、`web/` ビルド検証 |

---

## 4. 各 Unit 開始時の運用ルール（統括・エージェント向け）

1. 各 Unit 開始前に、本指示書の該当節と [棚卸し台帳](simplification-inventory-2026-11-21.md) を読み、対象範囲と非対象範囲（やらないこと）を1画面に宣言してから着手する。
2. 1 Unit の中で「仕様変更」と「bit 一致リファクタ」を混在させない。
3. 各 Unit 終了時に、削減行数・削減 API 数・bit 一致照合・`test_status.txt` を記録し、本指示書の該当項に完了日と commit hash を追記する。
