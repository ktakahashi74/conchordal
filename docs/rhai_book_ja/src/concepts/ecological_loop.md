# VoiceとLandscape — 音と環境のフィードバック

解析バスへ音を送るすべての住人 — **Voice**、**Flora**、**Rain** — は **Landscape** を変形させる。変形した Landscape は、それを聴いているすべての住人の配置・音高移動・成長・減衰・生存可能性を変化させる。本章ではこの共有された音と環境の循環と、Voice のエネルギー・死亡・再生成の力学を追う。

```text
Voice / Flora / Rain
    |-- 提示バス --> 聴き手 / ListenerTwin
    |
    `-- 解析バス --> Landscape --> 配置・移動・生存可能性・拍節推定器
                              ^                         |
                              `------- 新しい音 <-------'
```

既定ではすべての構成員が両方のバスへ音を送るため、聴き手が耳にする音と生態系が知覚する音は同一の物理現象になる。二つのバスを切り分ける設計については [出力経路とListenerTwin](routing.md) を参照。

## 音から地形へ

Landscape は解析バスの音声を対数周波数空間で解析し、次を算出する。

- **粗さポテンシャル** — 臨界帯域内の振幅変調・うなりから生じる感覚的不協和。
- **調和性ポテンシャル** — 周期性と倍音列による仮想基音の支持。
- **Consonance Field** — 両者を統合した音高評価の場。配置・移動・生存可能性のすべてがここから読み取る。

これらの走査は記号的な和音表ではなく鳴っている実際の音から計算されるため、`consonance(...).peak()` に固定の音階はない。鳴っている音が変われば山の位置も動く。

## 評価値・水準・重み・密度の違い

同じ地形から用途に応じて数種類の量が導出される。これらは密接に関係するが、互換ではない。

| 表現 | 範囲 | 主な用途 |
|---|---:|---|
| ポテンシャル | カーネル依存 | 粗さ・調和性の生出力。 |
| 場の評価値 | 無界の実数 | 候補位置の比較、山登り探索、配置の `tension()`。 |
| 場の水準 | `0..1` | 生存可能性や受入閾値に使う有界シグモイド値。 |
| 正規化前の重み | 非負 | 確率的配置で正規化する前の重み。 |
| 密度（確率分布） | 範囲内の総和が 1 | 分布から分散配置を引くサンプリング。 |

`.peak()` は確定的な極値を選ぶのに対し、既定の分散配置は正規化済みの密度から引くため、複数の Voice が一点へ潰れずに支持領域へ広がる。レポートの項目名でも評価値（`mean_c_field_score`）と水準（`mean_c_field_level`）は区別される。

## 配置と移動は別である

Placement は初代 Voice が**どこへ入るか**を決め、音高方策は入ったあとに**どう振る舞うか**を決める。

```rhai
let fixed_strain = harmonic()
    .amp(0.035)
    .sustain()
    .anchor();

let resolving_strain = harmonic()
    .amp(0.035)
    .sustain()
    .seek_consonance()
    .glide(0.4);

section("two responses to dissonance", || {
    place(fixed_strain, dissonance(140.0, 900.0).count(3));
    place(resolving_strain, dissonance(140.0, 900.0).count(3));
    wait(6.0);
});
```

二つの Population はどちらも不協和領域へ入るが、一方はその緊張を保ち、もう一方は協和へ向けて解決を始める起点として使う。

## 自分ではなく環境を評価する

解析バスへ音を送る Voice は、自分が放射した音によって地形自身を押し上げる。対策なしでは、強い Voice ほど自分の倍音を聴いて「協和している」と誤認しかねない。そこで Conchordal は、各 Voice が解析バスへ実際に放射した PCM を差し引いた残りの音を聴覚解析へ通すことで、**環境評価**と**全体場評価**を分けている。

- **生存可能性（`consonance_viability()`）** — 既定で環境評価を使い、Voice が**他者を含む周囲の音**に適合しているかで回復量を決める。自己寄与を含めたい場合だけ `viability_scope("total")` を指定する。
- **音高移動（`leave_self_out()`）** — Voice の既定は `false`、Flora の既定は `true` である（Flora は多数の部分音が自己支持の格子を作りやすいため）。移動する Voice に `.leave_self_out()` を付けると、外部の音だけに対して次の音高を選ぶ。
- **自分の余韻との粗さ回避（`tail_roughness_aversion(w)`）**（研究ビルド専用） — `leave_self_out(true)` を有効にした再発音 Voice において、`w`（`0..1`、既定 `0`）の割合で自分の減衰中余韻との粗さだけを候補評価へ戻す（調和性は自己除外のまま保つ）。ペダル的な重なりを許すなら `0`、新しいアタックが直前の余韻と濁らないようにするなら `1` 側へ上げる。

## エネルギー・死亡・再生成

各 Voice は `0..1` に正規化されたエネルギーを持つ。`PopulationSpec` に生存過程パラメータを指定すると代謝と寿命が有効になる。

1. `endurance(seconds)` が、適合度ゼロのときの名目寿命（リリース余韻を除く）を定める。
2. `recovery(seconds)` が、`consonance_viability(low, high)`（無界の場の評価値で指定）に応じた連続回復を有効にする。
3. `attack_cost_fraction()` と `attack_recharge_fraction()` を加えると、発音ごとの消費と協和度に応じた回復が働く。
4. `dissonance_penalty()` は、適合度が高いときにゼロ適合寿命からどれだけ延命するかを調整する。
5. エネルギーがゼロになると Voice はリリースフェードへ入って死亡する。
6. 再生成方策があれば、Population が新しい交代 Voice を生成する。

```rhai
let settlement = consonance(70.0, 1100.0).spacing(0.8);

let ecology = harmonic()
    .entrained()
    .cycles(2)
    .seek_consonance()
    .endurance(8.0)
    .recovery(4.0)
    .attack_cost_fraction(0.017)
    .attack_recharge_fraction(0.70)
    .consonance_viability(0.32, 0.82)
    .respawn_consonance()
    .respawn_capacity(8)
    .respawn_settle(settlement);

place(ecology, consonance(70.0, 1100.0).count(8));
wait(20.0);
```

再生成方策は音楽的な系譜の違いに対応する。

- `respawn_random()` — 親の系譜を持たず、元の Placement から引いた候補を現在の場の評価値で重み付けして選ぶ（一様乱数ではない）。
- `respawn_hereditary(sigma_oct)` — エネルギーに応じた確率で生存中の親を選び、その近傍（オクターブ単位のガウス幅）から最も場の水準が高い候補を採る。
- `respawn_consonance()` — 生存中の親の周囲へ偏らせながら、現在の Consonance Field の高い山から選ぶ。`respawn_spacing(cents)` を加えると解析バスに送る生存中の Voice から離れた音高を優先する。近くに空きがないときは元の候補で生まれる。このとき `respawn` の `spacing_met` は `false` になる。`consonance()` で配置した Voice と同じく、新しい Voice は自分の倍音を、すでに鳴っている倍音に合わせて生まれる。
- `respawn_capacity(n)` は同時生存の上限（初代数以上）、`respawn_settle(placement)` は再生成の探索範囲、`respawn_min_consonance(level)` は受入の下限水準（届かなければ空席のまま約 2 秒ごとに候補を引き直す）、`respawn_background_death_rate(rate)` は背景の世代交代率を定める。

世代交代が起きても `Population` と `population_id` は維持され、個々の `voice_id` と `generation` だけが進む。

## 実行時フィードバックと人による改訂

一つの作品を形づくる循環は二層に分かれる。

- **実行時フィードバック** — 放射された音が Landscape を変え、その場が Voice の動きと生存を自律的に変える。
- **人による改訂** — 実行して聴き、必要なら JSONL レポートを読み、シナリオを修正して再び演奏する（手順は [演奏](../tutorial/observing.md) を参照）。

この章に対応するサンプルは `samples/05_generations.rhai`（エネルギー、死亡、世代交代）である。
