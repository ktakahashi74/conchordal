# Python DSL (Monty 1.7.0) 試作の知見と再実装レシピ

**状態**: 2026-12-03 時点で実験完了・実装破棄（Rhai を主言語として継続）。
将来 Python DSL や別言語フロントエンドを再検討・再実装する際に、検証済みの設計・罠・実装手順を即座に引き出せるよう記録する。

---

## 1. 試作の目的と結論（なぜ Rhai を継続したか）

### 検証したこと
1. **Monty 1.7.0 による完全な Python 楽譜エンジン**をネイティブおよび Web WASM の両方で実装し、`samples/demo/` の3曲（`Colony`, `Line`, `Rain`）および無限曲（`endless_breath.py`）で Rhai と **PCM `f32::to_bits()` 完全ビット一致**・ブラウザリアルタイム再生（headless Chrome, underrun 0）を確認した。
2. **非命令型パラダイムとの比較**（純粋関数型 `par`/`seq`・FRP・宣言的キューシート）および **Rhai スタイルに寄せた Python** と現行 Rhai を実曲で比較した。

### 得られた設計判断
- **Conchordal の楽譜構造とパラダイム適合性**:
  - Conchordal の楽譜は音符列の代数変換（Tidal/Strudel 型）ではなく、**セクション境界をまたぐ重なり合う生存期間**（例：`Line` の `field`, `second`, `crust`）と**複数種族に同時発火する舞台転換キュー**（例：`12_emergence_and_resolution.rhai` の加熱・移調・冷却の同時切替）を記述する。
  - 純粋関数型の `par([track1, track2, ...])`（パート譜）に割ると、前段セクション長の変更で他パートの絶対時刻が連動崩壊し、同時因果も分断される。
  - 現行 Rhai は実は **「静的な種族・配置設計＝純粋関数型の不変値チェーン」＋「マクロ形式の進行＝命令的タイムライン」** という二層ハイブリッドになっており、Conchordal の構造に最も素直に合っていた。
- **Python (Monty) の書き味上の制約**（API をメソッドチェーン中心に設計し直しても残る Python 文法由来の3点）:
  1. 複数行メソッドチェーンの外側に **`(...)` が必須**（改行が文末になるため）。
  2. 実行時はプリロードで `from conchordal import *` を省略できるが、外部 Python LSP（Pyright / Pylance 等）で未定義エラーを避けるには冒頭1行が必要になり、**見た目とゼロ設定 LSP がトレードオフ**になる。
  3. 制御構文が `for _ in range(16):` / `with section(...):` になり、1行フレーズ `with ...: a; b` も標準フォーマッタ（Ruff / Black）を通すと複数行に展開される。
- **WASM バイナリサイズ**:
  - Rhai + Monty 共存時の `conchordal_web_bg.wasm` は **13.43 MB**（`opt-level = "z"` 適用後でも Rhai 単体の **6.69 MB** から約 **+6.74 MB / 約 2 倍** 増加）。

### Rhai 側へ持ち帰った成果
- **`conchordal-atelier` CLI**（`identity` / `trial` / `audition` / `reveal` / `diff` / `decide`）：言語非依存のためそのまま Rhai 用として維持。
- **`crates/conchordal-web/www/engine-worker.js` の有界リングバッファ**：長時間演奏でホップ計測配列が無限伸長しない固定容量 `Timings` / `windows` を維持。
- **Rhai 語彙の改善**：配列一括解放 `release(handles)` と連続カーブ値 `ramp(from, to, over).exp()` / `.linear()` / `.step(sec)` を Rhai 本体に移植。

---

## 2. 将来 Monty を再実装するための技術レシピ

実際に構築・検証・監査して判明した必須条件と落とし穴を以下にまとめる。

### 2.1 クレート構成と WASM ビルド設定

- **ルート `Cargo.toml`**:
  - 依存: `monty = "1.7.0"`, `monty-types = "1.7.0"`, `ruff_python_ast = "0.0.21"`, `ruff_python_parser = "0.0.21"`
  - **`wasm32` 特有の必須依存**: Monty の推移的依存が `getrandom` の 0.3 と 0.4 の両方を引くため、`[target.'cfg(target_arch = "wasm32")'.dependencies]` に**両方**の `wasm_js` feature を明示する:
    ```toml
    getrandom = { version = "0.4", features = ["wasm_js"] }
    getrandom03 = { package = "getrandom", version = "0.3", features = ["wasm_js"] }
    ```
- **`crates/conchordal-web/Cargo.toml`**:
  - サイズ抑制のため以下を `opt-level = "z"` に指定する:
    `monty`, `monty-types`, `ruff_python_parser`, `ruff_python_ast`, `fancy-regex`, `jiff`

### 2.2 単一スレッド pull 型ドライバ（`PyScoreDriver` + `MontyRepl`）

Rhai の無限曲のような別スレッド＋ロックチャネル方式ではなく、`MontyRepl` の中断・再開（`ReplProgress`）を利用した **単一スレッド pull 型ドライバ** にすると、ネイティブと WASM（Web Worker 内、スレッド不可）を完全同一コードで動かせる。

1. **決定論的 `OsPolicy`**:
   - `MontyRepl::new(name, ResourceTracker::new(limits), CompileOptions::default())` に以下を設定する:
     - `datetime: DateTimeSource::Fixed { unix_seconds: 0, microsecond: 0 }`
     - `process_time: ProcessTime::Zero`
     - `random_start: RandomStart::Seed(RandomSeed::Str(seed.to_string()))`
     - `sleep: SleepMode::CallHost`
   - `repl.set_cwd("/")`
   - `PyScoreDriver` は `Send` 制約を静的アサートしておく（`fn assert_send<T: Send>() {}`）。
2. **WASM 側のシード必須化**:
   - `#[cfg(not(feature = "native"))]` では `seed.is_none()` を即エラーにし、固定シードへの無言フォールバックを防ぐ（`BrowserPlayer` 側で `crypto.getRandomValues` からシードを渡す）。
3. **ホスト呼び出しとサスペンド**:
   - 内部モジュール `_conchordal_host` を介して `place`, `wait`, `release`, `patch`, `ramp`, `section_enter`, `section_exit`, `world` 等を Rust 側の既存 `ScriptContext` へ橋渡しする（Rhai と同じ `Scenario` / `Action` IR へ落とすことで、下流 DSP・生態系とのビット一致を保証できる）。
   - `endless=True` の場合、`wait()` 呼び出し時に `ReplProgress` を保持したまま中断し、DSP ホップごとに `advance_to(now, timebase)` で必要な時刻分だけ再開する。
4. **予算とメモリ上限**:
   - 有限曲ロード時: `FINITE_BUDGET = 5s`、`max_recursion_depth(256)`、`MAX_SOURCE_BYTES = 2 MiB`。
   - 無限曲ヘッダ後: `progress.tracker_mut().set_max_feed_duration(Duration::MAX)` に切り替え（累積時間切れ防止）、ホップごとの再開は `HOP_BUDGET = 4ms`・`MAX_HOP_WAITS = 64` で打ち切る。
   - `ScriptContext` の出力イベントは `SCORE_CAPACITY` のアクション数・バイト数クレジットで上限管理し、ディスパッチ消費時にクレジットを返却する。

### 2.3 セキュリティ上の重大な落とし穴（事前 AST 検査が必須）

- **Monty は組み込み標準モジュールをホストの import フックより先に解決する**。
- そのためランタイムで未処理の `OsFunctionCall` を拒否するだけでは不十分で、`repl.feed_start_checked` の**前**に `ruff_python_parser::parse_module` で AST 走査（`SourceCheck`）を行い、以下を拒否する:
  - 禁止モジュール import: `os`, `posixpath`, `subprocess`, `pathlib`, `_conchordal_host`
  - 禁止呼び出し識別子: `exec`, `eval`, `__import__`
  - トップレベル以外での `endless=True` 宣言（関数・クラス・ラムダ内での宣言を構文段階で拒否）
- パース失敗時は `SourceCheck` を素通りさせ、Monty 本体の構文エラー報告（行・列付き）をそのまま返す。

### 2.4 API 設計・型スタブ（`.pyi`）の教訓

将来もし Python フロントエンドを再び作る場合、今回の試作で判明した **避けるべき設計** と **採るべき設計**:

- **避けるべき設計**:
  - 単位オブジェクト（`4 * s`, `-3 * dB`, `237 * Hz`）：全 API の単位系を秒・dB・Hz・cent に統一すれば不要で、ノイズだけ増える。
  - キーワード引数だけの設定辞書スタイル（`harmonic(amp=..., brightness=...)` + `.with_(rate=0.5)`）：楽譜としての美しさが落ち、`with_` 等の予約語衝突も生じる。
- **採るべき設計**:
  - **メソッドチェーン中心**（`harmonic().amp(0.035).fade(6)`）＋素の数値＋デフォルト `True` のフラグメソッド（`.leave_self_out()`）。
  - 実行前プリロード（`PRELUDE = "from conchordal import *"`）で実行時の import 記述を任意化しつつ、外部 LSP 向けに PEP 561 スタブ（`py-defs/conchordal/*.pyi`）を `src/scripting/docs` から自動生成し、同期テストでドリフトを禁止する。
- **実測パフォーマンス（参考値・headless Chrome 6 秒スモーク）**:
  - `Colony`: hop mean `2.07 ms` (p99 `4.2 ms`), underrun `0`
  - `Line`: hop mean `2.93 ms` (p99 `5.6 ms`), underrun `0`
  - `Rain`: hop mean `2.74 ms` (p99 `5.2 ms`), underrun `0`
  - `conchordal_web_bg.wasm`: `13.43 MB`（Rhai＋Monty 両載せ時）
