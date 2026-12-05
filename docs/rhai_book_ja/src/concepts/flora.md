# FloraとRain

個別の Voice から成る Population に加えて、Conchordal には同じ音響環境の中で生き、音だけを通じて Voice と結びつく二種類の構成員がある。周波数帯域にスペクトルを育てる **Flora** と、確率的な打音と共鳴体から成る **Rain** である。いずれも現在は **Experimental** 層に属し、聴覚認知のモデルではなく作曲上の生態・テクスチャ規則として設計されている。

## Flora — スペクトル成長

`flora()` が作る `FloraSpec` は、指定した周波数範囲に連続的なスペクトル質量（バイオマス）を育てる。解析バスで聴こえる調和性が高く帯域資源が潤沢な場所に成長が生じ、鳴っているあいだ局所資源を消費し、支持が薄れると退出する。支持がなければ静寂へ戻るのも自然な振る舞いである。

```rhai
temporal_basin(2.0, 4.0);

let sun = place(harmonic().sustain().anchor().amp(0.04), at(110.0));
let moss = flora()
    .amp(0.03)
    .fade(1.5)
    .tone("sine")
    .residual(false)
    .pace(1.0);

let growth = place(moss, consonance(110.0, 1760.0));
wait(8.0);
growth.amp(0.015);
growth.pace(2.0);
wait(4.0);
release([growth, sun]);
wait(2.0);
```

### 配置と自己除外

`FloraSpec` は `consonance(lo, hi)`（または `consonance(root).range(a, b)`）で慣れ前の基本協和密度から初期種まきするか、`random(lo, hi)` で一様に配置する。

Flora は Voice（既定 `false`）と異なり、既定で `leave_self_out(true)` が有効になっている。一つの Flora は多数の部分音を同時に鳴らすため、自分の音を場へ含めたままにすると自身の倍音格子だけで永続的に自己支持しやすい。あえて自己持続を許したい場合だけ配置前に `.leave_self_out(false)` を指定する。

### 拍・生態速度・音高追従

すべての Flora は `metric()` の Voice と同一の単一音響フラックス拍節推定器を参照し、場面の `temporal_basin()` 中心（既定 `2` Hz）から始まる専用拍時計（結合 `0.95`）で歩調を合わせる。

- 音から拍が確定しているあいだは、新しい部分音レーンの誕生や交代が拍の交差時刻に起きる（`pace()` が `20` を超え細分が確定しているときは細分交差も使う）。拍が未確定のときは `temporal_basin()` の中心速度で連続的に配分する。
- `pace(k)`（下限 `1/64`、既定 `1`、実行中更新可）は、成長・消費・資源回復・退出余韻の生態時間を拍時計に対して伸縮させる（機会あたり1回の完全資源更新で飽和する）。
- `tone("sine" | "resonant")` がレーンの合成単位を選び、`residual(true)` を付けると未配分の広がった質量を帯域制限ノイズとして鳴らす。
- `glide()`（既定）は鳴っているレーンが動く極大を追従し、`reattack()` は各レーンを誕生時の音高に保ったまま、極大が 50 セントを超えて離れたときに交代させる。どちらも配置済みの `Flora` 上で演奏中に切り替えられる。

### 休止区間とアタック応答

- `rest_on_habituation(w)`（初期設定専用、既定 `0`） — 鳴っている部分音帯域のアタック慣れに応じて発音区間と休止を交互に作る。休止中もバイオマスと資源は動き続け、全余韻の終了と私的回復のあとの拍交差で再開する。
- `respond_to_onsets(w)`（初期設定専用、既定 `0`） — 自身のレーンから 1.5 ERB 以上離れた帯域で新しい外部アタックが聴こえると、Flora の生態時計を最大 `1 + w` 倍まで速める。

| メソッド | 値の範囲 | 既定値 | 実行中更新 |
|---|---|---|---|
| `amp` | `0.0..=1.0` の名目上限 | `0.03` | 可（`Ramp` 対応） |
| `pace` | `1/64` 以上の倍率 | `1.0` | 可（`Ramp` 対応） |
| `fade` | `0..=60` 秒 | `2.0` | 初期設定専用 |
| `tone` | `"sine"`、`"resonant"` | `"sine"` | 初期設定専用 |
| `residual` | 真偽値 | `false` | 初期設定専用 |
| `leave_self_out` | 真偽値 | `true` | 初期設定専用 |
| `glide` / `reattack` | 音高追従方針 | `glide()` | 可 |
| `rest_on_habituation` | 非負の重み | `0` | 初期設定専用 |
| `respond_to_onsets` | 非負の重み | `0` | 初期設定専用 |
| `send` | `Bus` または `BusSet` | 両バス | 初期設定専用 |

## Rain — 打音テクスチャと共鳴体

`rain()` が作る `RainSpec` は、周波数範囲にポアソン過程で短いモーダル打音を降らせ、その一部が当たると響く共鳴体群を組み合わせる。

```rhai
let field = place(
    harmonic().send(habitat_bus).amp(0.05).sustain().anchor(),
    at(146.83)
);

let shower = rain()
    .amp(0.03)
    .rate(45.0)
    .sway(1.0)
    .hit(0.08)
    .objects(4)
    .ring(1.5)
    .fade(2.0);

let r = place(shower, gap(150.0, 4000.0));
wait(8.0);
r.rate(ramp(45.0, 15.0, 4.0));
wait(4.0);
release([r, field]);
wait(2.0);
```

### 配置と振る舞い

`RainSpec` は `random(lo, hi)`（対数一様分布）または `consonance()`、`dissonance()`、`edge()`、`gap()`（各ホップで更新される場の分布）へ配置する。

- **打音ストリーム** — `rate(impacts_per_sec)`（`0..=2000`、既定 `40`）、`sway(octaves)`（1/f の密度揺らぎ、`0..4` オクターブ、既定 `0`）、`impact_modes(pattern)`（既定 `modal_table("wine_glass")`）、`width(octaves)`（打音ごとの部分音ばらつき、既定 `0.05` オクターブ）。
- **場と拍への結合**:
  - `ring(octaves)`（`0..4`、既定 `0`） — 協和度の高い場所へ落ちた打音ほど減衰時間を最大 `2^octaves` 倍まで伸ばす。
  - `follow_meter(focus)`（非負、既定 `0`） — 総発生率を増やさずに、共有の拍節推定器が期待する拍・細分・小節位相へ打音のタイミングを集める。
  - `leave_drops_out(true)` — Rain 自身の打音だけを解析場から差し引き、共鳴体の音は場に残す。
- **共鳴体** — `objects(count)`（`0..=16`、既定 `3`）、`hit(probability)`（`0..1`、既定 `0.06`）、`object_modes(pattern)`（既定 `modal_table("vibraphone_1")`）、`object_decay(seconds)`（`0.01..=30`、既定 `2.0`）。共鳴体は 1 ERB 以上離れた協和の山から始まり、打たれるたびに最大半音までより協和する位置へ寄る（`anchor()` で固定可能）。`objects_follow_drops()` を付けると、鳴り終えて無音になった共鳴体が次に自分を打った打音の中心周波数へ調律し直す。

実例は `samples/17_flora.rhai`、`samples/18_rain_on_glass.rhai`、および `samples/demo/` を参照。
