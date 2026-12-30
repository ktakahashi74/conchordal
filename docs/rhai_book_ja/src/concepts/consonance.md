# Consonance Field — 音高を評価する地形

Conchordal の知覚中枢（**Landscape**）は解析バスに流れる音を対数周波数空間へ写し、二つの感覚ポテンシャルを算出する。臨界帯域内の振幅変調から生じる**粗さ**と、周期性および仮想基音の支持から生じる**調和性**である。両者を統合した場が **Consonance Field** であり、配置・音高移動・生存可能性・地形連動の音色のすべてがここから読み取る。

`habitat_bus` へ音を送るすべての構成員がこの地形を変形させる一方、`presentation_bus` のみに送る音は地形へ影響しない。和声は和音進行表ではなく、この物理的な相互作用から立ち上がる。ポテンシャル・評価値・水準・重み・密度の関係については [VoiceとLandscape — 音と環境のフィードバック](ecological_loop.md) を参照。

## Consonance Field への配置：`consonance`、`dissonance`、`edge`、`gap`

場に連動する Placement は地形の領域を指定し、既定の確率的な**密度分布**か、`.peak()` による確定的な極値として具現化される。

- `consonance` — 協和度の高い領域（調和的な中心と融合）。
- `dissonance` — 協和度の低い領域（うなり、密集、緊張）。
- `edge` — 協和と不協和の境界（準安定な中間帯）。
- `gap` — 占有密度の低い空いた音域（空間の空白を埋める）。

`consonance(root_hz)` は基準音の周囲に倍率窓を取り（`.range(lo, hi)` で指定、既定 `1.0`〜`4.0`）、四つすべてが絶対周波数範囲 `(min_hz, max_hz)` も受け取る。個体数は `.count(n)`、Voice 間の最小距離は ERB 単位の `.spacing(min_erb)`（`consonance` の既定は `1.0` ERB）で指定する。

`consonance` で置いた Voice は、自分の倍音をすでに鳴っている倍音に合わせる。そのあと `seek_consonance()` で動くたびに、着いた先でも同じように合わせる。重なる倍音は、ほとんどうならない。うなりを意図して作るときは、`at(hz)` で音高を指定するか、`unison()` と `spread()` で Voice を重ねる。

```rhai
let anchor = harmonic()
    .amp(0.06)
    .sustain()
    .anchor();

let voice = harmonic()
    .amp(0.04)
    .sustain();

section("field placement", || {
    place(anchor, at(110.0));
    wait(1.0);

    place(voice, consonance(110.0).peak().range(1.0, 4.0).count(6).spacing(0.9));
    wait(6.0);
});
```

`.peak()` を外すと、同じ領域指定から支持領域へ広がる分散配置になる。

```rhai
let cloud = harmonic().amp(0.035).sustain();

place(cloud, consonance(90.0, 1200.0).count(10).spacing(0.8));
wait(8.0);
```

場に依存しない Placement としては、`random(min_hz, max_hz)`（対数一様乱数）、`at(hz)`（単一周波数）、`line(start_hz, end_hz)`（両端間の線形分割）がある。

## 配置の緊張度：`tension(τ)`

`consonance()` に `.tension(degree)`（`0..1`）を付けると、範囲内で最も強い協和の山から一定段階だけ**下**の準安定な位置を狙える。`0` では通常の協和配置と変わらず、値が大きいほど場の評価値が低い緊張段階へ向かう。`.peak()` と組み合わせれば鋭い準安定点を取り、既定の分散配置のまま使えばその緊張帯の周囲へ集まる。

```rhai
let tense = harmonic().amp(0.035).sustain();

// A metastable step below the strongest peak -- placed, not resolved.
place(tense, consonance(110.0, 1200.0).peak().tension(0.4).count(6).spacing(0.8));
wait(6.0);
```

## 周波数を基準音の比で書く

`at()` や `line()` で明示的な周波数を書くときは、実際に鳴っている基準音 `root_hz` を一つ置き、他の音高を `root_hz * 1.5` や `root_hz * 4.0 / 3.0`、`root_hz * 2.0` のように周波数比で記述するのが基本である。聴覚の場が直接読み取るのは周波数比であり、平均律の小数値を並べずに物理的な関係のまま発想できる。

```rhai
let root_hz = 110.0;
let voice = harmonic().amp(0.04).sustain();

place(voice, at(root_hz * 1.5));
wait(2.0);
```

## Consonance Field に沿った移動：`seek_consonance`

配置後に Voice 自身がより適合する位置へ移動するようにするには `seek_consonance()` を付ける。動き方は次の語彙で形づくる。

- `glide(tau_sec)` — 音高滑走の時定数（秒、既定 `0.30` 秒）。
- `temperature(value)` — 探索温度（`0` で貪欲に改善方向だけを選び、上げるほど探索的で落ち着かない動きになる。配置の `tension()` に対応する移動側の調整つまみ）。
- `avoid_neighbors(strength)` — 近傍の Voice との密集を避ける反発力（第2引数で幅をセント単位で指定可能）。
- `proposal_interval(seconds)` — 新しい行き先を提案する間隔。
- `move_on(rate)` — 落ち着いた Voice が、自分の評価の別の峰へ移る割合（毎秒の回数、既定 `0`）。これを使わなければ、落ち着いた Voice は `temperature()` が今より悪い音高を受け入れたときにしか動かない。使うと、動く頻度を `rate` が、峰どうしの選び方の自由さを `temperature()` が決める。行き先は必ず、50 セント以上離れた峰になる。

```rhai
let mover = harmonic()
    .amp(0.045)
    .sustain()
    .seek_consonance()
    .glide(0.35)
    .avoid_neighbors(0.6)
    .temperature(0.15);

place(mover, consonance(80.0, 900.0).count(8));
wait(12.0);
```

移動の対極にあるのが `anchor()` である。固定された Voice は自らは動かず、放射音によって他者のための地形だけを形づくる。なお `at(hz)` は次の規則で解釈される。

- `seek_consonance()` がなければ `at(hz)` は固定音高になる。
- `seek_consonance()` が有効であれば `at(hz)` は出発点のみを与え、その後は場に沿って移動する。あとから `anchor()` や `freq(hz)` を呼べば再び固定される。

### 音高変化をどう音にするか

採用された音高を実際の鳴っている音へ反映する方式は、配置前の `PopulationSpec` でも配置済みの `Population` でも同じ三つの動詞で指定する。

| 動詞 | 挙動 |
|---|---|
| `glide()` / `glide(tau)` | 採用された音高へ滑らかに滑走する（`sustain().seek_consonance()` の既定）。 |
| `reattack_above(cents)` | 前回発音からの正味移動量が `cents` を超えたとき新しくアタックし、それ以下の移動は `glide(tau)` で滑走する。`reattack_above(0)` はあらゆる採用変化で再発音する。 |
| `gate_snap()` | 最新の採用音高を保留し、次の発音機会で切り替える（有限長 `cycles()` の既定）。 |

`PopulationSpec` では `reattack_above(cents)` と `glide(tau)` を任意の順序で併用できる（`reattack_above(50).glide(0.03)` と `glide(0.03).reattack_above(50)` は同値）。同一軸上で矛盾する指定（`gate_snap()` と `glide()` または `reattack_above()` の併用など）は `place()` で明確なエラーになる。

```rhai
let moving = harmonic()
    .sustain()
    .seek_consonance()
    .reattack_above(50)
    .glide(0.03);

let voices = place(moving, consonance(220.0, 660.0).count(2));
wait(4.0);
voices.reattack_above(100);
wait(4.0);
voices.glide();
wait(4.0);
release(voices);
```

演奏中に `glide()`・`reattack_above()`・`gate_snap()` を切り替えても、鳴っている音は途切れず、余分なアタックも発生しない。発音機会・タイ・方策の慣性・休止との組み合わせは [リズム — 発音機会・行為・休止](rhythm.md) を参照。

## 場面全体から地形の評価を変える

全体制御の動詞を使うと、生の粗さや調和性の感覚を変えずに、現在のスクリプト時刻以降の評価重みを動かせる。

- `set_roughness_aversion(weight)` — 粗さへの忌避度（既定 `1.0`、`0` で粗さを評価から外す）。
- `set_harmonicity_preference(weight)` — 調和性支持の重視度（既定 `1.0`、`0` で調和性を評価から外す）。
- `set_pitch_objective("consonance" | "dissonance")` — 評価の符号を反転し、協和ではなく不協和側へ向かわせる。

## Landscape に連動する音色

`modal()` 発音体では、配置時の地形そのものから部分音比を選ぶこともできる。

- `landscape_density_modes()` — 実行中の協和密度の重みが大きい位置から互いに離れた部分音比を決定論的に選ぶ（`.gamma(g)` で鋭さを調整）。
- `landscape_peaks_modes()` — Consonance Field 水準の局所極大から互いに離れた部分音比を選ぶ。

```rhai
let shimmer_modes = landscape_density_modes()
    .count(10)
    .range(1.0, 5.5)
    .gamma(1.6)
    .spacing(0.7);

let shimmer = modal()
    .amp(0.025)
    .sustain()
    .seek_consonance()
    .modes(shimmer_modes)
    .brightness(0.7);

place(shimmer, consonance(200.0, 1600.0).count(4));
wait(8.0);
```

このほか `harmonic_modes()`、`odd_modes()`、`power_modes(beta)`、`stiff_string_modes(stiffness)`、`custom_modes([ratios])`、`modal_table(name)` が使える。

## 場面で聴いた周期性の記憶

場面の動作より前に `remember_pitch_set(weight)`（研究ビルド専用、既定 `0`）を宣言すると、48 kHz の解析バスから聴いた周期性の分布を累積記憶する。自由移動する `seek_consonance()` の Voice が記憶内の強い山と最寄りの山を候補へ加えるため、固定の音階や音名格子を導入せずに、場面で繰り返し現れた音域が有機的に戻ってくる。その他の高次記憶や和声文脈の仕組みは [音楽記憶と形式](memory_and_form.md) を参照。

この章に対応するサンプルは、`samples/02_constellation.rhai`（配置）と `samples/06_tension.rhai`（`temperature()`）である。
