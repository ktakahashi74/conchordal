# 音楽記憶と形式

この章で扱う記憶、和声評価と和声関係、終結の表情、聴き手プロファイルの指定には、`--features research` でのビルドが必要である。和声支持の表示と `harmonic_rhythm()` は既定ビルドで使える。

瞬間ごとの粗さ・調和性・拍観測に加えて、Conchordal には旋律記憶、局所フレーズ境界、聴いた調的・和声的文脈、共有和声リズム、終結の表情という高次の任意層がある。これらはいずれも**既定値 `0`（中立）**で始まるため、単純な場面は感覚地形だけで動く。作品が必要とするときに個別の動詞を有効にするか、聴き手プロファイルでまとめて切り替える。

## 旋律記憶と局所フレーズ境界

持続しつつ段階的に動く Voice には、自分自身が鳴らした旋律履歴へ応答する三つの初期設定修飾子がある。いずれも自由 `seek_consonance()`、`sustain()`、離散音高適用（`reattack_above(0)` または `gate_snap()`）を前提とする。

- **`follow_own_sequence(w)`**（既定 `0`、例 `0.05`） — 各 Voice が自分が実際に発音した音程列（学習用に半音丸めするが実際の音高は連続のまま保つ）を PPM-Decay モデルで学習し、予測確率の対数差を音高候補へ加える。再生成された交代 Voice は重みだけを引き継ぎ、記憶は空から始まる。
- **`melodic_continuity(w)`**（既定 `0`、例 `0.0008`〜`0.1`） — 4音以上の確定発音で正の分散が得られると、von Hippel の AR(1) 音域・移動度予測器が既定の移動費用と音域引力を置き換える。`follow_own_sequence()` と独立に併用できる。
- **`phrase_boundary(w)`**（既定 `0`、`sine()` のみ） — 自身の直近6発音に対してオンライン LBDM で局所境界強度 `B` を検出し、境界確定後の次の発音機会の振幅へ `1 / (1 + w * B)` を掛ける。

```rhai,research
let voice = sine()
    .sustain()
    .entrained()
    .seek_consonance()
    .reattack_above(0)
    .follow_own_sequence(0.05)
    .melodic_continuity(0.001)
    .phrase_boundary(1.0);

let p = place(voice, consonance(220.0, 880.0));
wait(12.0);
release(p);
```

## 聴いた調的・和声的文脈

解析バス全体の響きから高次の和声文脈を読み取る制御には次の四系統がある。

### 調的文脈（`follow_tonal_context`）

`follow_tonal_context(w)`（初期設定専用、既定 `0`、48 kHz）は、解析バスで直前に聴いた周期性の短期記憶に対して音高候補の適合度を採点し（`leave_self_out()` に従う）、同じ適合度を `dwell()` へも渡す。自由持続の `seek_consonance()` と `reattack_above(0)`（滑走と `articulation_persistence()` なし）に対応する。有効化時は起動時に共有参照表（約 1 GB・構築約 80 秒）を作成する。終わりを定めない演奏では最初の `wait()` より前に `observe_tonal_context()` を宣言しておく。

```rhai,research
let voice = modal()
    .sustain()
    .metric()
    .seek_consonance()
    .reattack_above(0)
    .dwell(0.6)
    .follow_tonal_context(0.25);

let p = place(voice, consonance(196.0, 784.0));
wait(12.0);
release(p);
```

場面全体を通じた長期の周期性記憶については [Consonance Field](consonance.md#場面で聴いた周期性の記憶) の `remember_pitch_set(weight)` を参照。

### 共有の背景変化ペース（`harmonic_rhythm`）

`harmonic_rhythm(N)`（場面全体の初期設定、既定 `0`）は、共有の拍節推定器の `N` 拍ごとの機会に背景変化をまとめる（`1` で毎拍、`4` で4拍ごと）。すべての Flora と、出生時に `reattack_above(0)` を持つ持続自由 Voice が参加し、和音表や進行規則を導入せずに緩やかな和声交代を揃えやすくする。再生成の交代個体は共有機会ごとに一体ずつ入り、解放は遅らせない。

### 縦の和声支持への選好

三つのカーソルイベントが、`leave_self_out(true)` を持つ Voice と `residual(false)` の Flora において、複数部分音にわたる和声支持の選好を現在のスクリプト時刻から変化させる（いずれも既定 `0`）。

- `set_support_focus_preference(weight)` — 支持の集中に対する符号付き選好（正で集中、負で拡散を好む）。
- `set_support_conflict_preference(weight)` — 競合する倍音テンプレート支持に対する符号付き選好（正で競合・多義性、負で単一支持への一致を好む）。
- `set_related_novelty_preference(weight)` — 既存の音と和声支持を共有しつつ、すでに密集した帯域とは重ならない新しい成分への非負の選好。

### 学習された和声関係と継続

二つのカーソルイベント（`-1..1`、既定 `0`）は、固定の調プロファイルや和音表を持たずに、演奏中の複数音源間の和声遷移をオンライン学習する。

- `follow_harmonic_relations(weight)` — 動く候補のあいだで、正なら学んだ和声関係に沿う行き先を、負なら離脱を好む。
- `follow_harmonic_continuation(weight)` — 学んだ継続が支持するとき、現在音高の維持・機会での待機・Flora レーンの保持・再生成の見送りを好む（負なら離脱を好む）。

終わりを定めない演奏でこれらを非ゼロにする場合は、最初の `wait()` より前に `observe_harmonic_relations(max_sources)` を宣言する。

## 終結の表情（`expressive_section`）

`expressive_section(name, arch_weight, ritard_weight, callback)` は、有限作品の最終区間に音量アーチと共通の減速時計を与える（重みはいずれも `0..1`、`0` で中立）。区間の管理と自動解放は `section()` と同じである。

```rhai,research
temporal_basin(1.6, 2.4);
meter_stability(0.55);

let pluck = modal()
    .metric()
    .cycles(1)
    .modes(stiff_string_modes(0.004).count(12))
    .brightness(0.42)
    .adsr(0.004, 0.18, 0.0, 0.35)
    .amp(0.04);

let pulse = place(pluck, line(196.0, 392.0).count(3));
section("opening", || {
    wait(4.0);
});
expressive_section("ending", 1.0, 1.0, || {
    wait(8.0);
    release(pulse);
});
```

対象となるのは非再発音の持続 Voice と有限長 `metric()` の Voice であり、区間終了までに全 Population が解放されること、および非ゼロ区間は作品中一つ以下であることが条件になる。Flora、`entrained()`、`flow()`、持続 `metric()`、`rest()` を含む場面では警告を出して効果全体を無効にする。

## 聴き手プロファイル（`listener_profile`）

スクリプト冒頭（最初の配置や区間より前）で `listener_profile("sensory")`（既定）または `listener_profile("tonal")` を宣言できる。

- `"sensory"` — すべての任意認知軸を `0` に保つ。
- `"tonal"` — 対応する構成員へ試聴用の重み一式をまとめて継承する（`follow_own_sequence(0.05)`、`melodic_continuity(0.00076066292)`、`phrase_boundary(1.0)`、および条件を満たす最終 `section()` への `1.0 / 1.0` アーチ・減速）。`follow_tonal_context()` は参照表の構築費用が大きいため含まれない。

個別の `PopulationSpec` や `expressive_section()` に明示した重み（`0` を含む）は常にプロファイルより優先され、非対応の Voice や区間は静かに飛ばされる。各機構の分類は [機構の根拠と作曲者の選択](evidence.md) を参照。
