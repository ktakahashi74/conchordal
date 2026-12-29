# Population — 同一性を持つVoice群

Conchordal の基本像は、音符が一つずつ順番に並ぶ構造ではない。再利用可能な設計から、生きている Voice の持続単位が生まれる構造である。

```text
PopulationSpec + Placement --place()--> Population --> Voice(s)
                                                |
                                                `-- 後の世代

Community = 実行時の地形を共有するすべての Population・Flora・Rain
```

`harmonic()`・`sine()`・`modal()` のような発音体ビルダーは、その発音体を持つ Voice 群の設計（**PopulationSpec**）を作り、生存過程・生存可能性・再生成といった Population 全体の方針をまとめる。**Placement** は初代として生成される Voice が周波数空間のどこにいくつ入るかを定める。`place()` が両者を結びつけ、配置済み対象を束ねる単一の安定した参照 **Population** を返す。実行時に Landscape を共有するすべての Population、Flora、Rain を合わせた全体が **Community** である。

```rhai
let population_spec = harmonic()
    .amp(0.035)
    .sustain();

let population = place(
    population_spec,
    consonance(90.0, 900.0).count(6)
);
wait(3.0);
release(population);
```

ここで `population` は六つの初代 Voice をまとめて指す。レポートでは共通の `population_id` と個別の `voice_id` が区別される。ある Voice が死亡して再生成されると `voice_id` と `generation` は更新されるが、Population とその `population_id` は変わらない。

## 配置の境界

`place()` は設計と演奏実行を分ける唯一の境界である。初期設定専用の特性は `place()` より前に `PopulationSpec` へ指定する。配置後に返される `Population` は実行中の更新と `release()` だけを受け付け、初代の方針へ戻して書き換えることはできない。

```rhai
let spec = harmonic()
    .brightness(0.4)
    .endurance(8.0);

let population = place(spec, consonance(220.0).count(3));
population.amp(0.03); // Live update at the current script time.
flush();              // Emit pending live updates without advancing time.
wait(2.0);
release(population);
```

`wait(seconds)` も時刻を進める前に保留中の更新を発行する。初代 Voice は `place()` の時点で即座に予約されており、`wait()` や `flush()` が生成を遅らせるわけではない。

## 四つの独立した問い

`PopulationSpec` は四つの直交する音楽的軸を分離している。異なる軸の設定は**どの順序で連結しても同じ意味**に解決され、同一軸上で互いに矛盾する指定（たとえば `.metric().flow()` や `.gate_snap().glide()`）は `place()` の時点で明確なエラーとなる。

| 問い | 主な操作 | 意味 |
|---|---|---|
| 何が鳴るか | `sine()`、`harmonic()`、`modal()`、`brightness()`、`modes()`、`adsr()`、`attack_noise()`、`motion()`、`unison()`、`spread()` | 初代 Voice の発音体、スペクトル、包絡線。 |
| いつ・どのくらい鳴るか | `sustain()`、`metric()`、`entrained()`、`flow()`、`cycles()`、`rest()`、`tie()`、`tie_repeats()`、`listen_first()`、`follow_rhythm()`、`move_along()`、`gather_moves()` | 聴こえた拍や身体の動きに合わせた入り方、発音機会、持続か有限長か、休止。 |
| 音高はどこへ動くか | Placement、`anchor()`、`seek_consonance()`、`glide()`、`reattack_above()`、`gate_snap()`、`temperature()`、`move_on()` | 初期位置、場に沿った移動、音高変化の発音法。 |
| どう生き残るか | `endurance()`、`recovery()`、`consonance_viability()`、`attack_cost_fraction()`、`respawn_*()` | エネルギー収支、寿命、世代交代。 |

既定では Voice は `release()` または区間終了まで枯渇せずに生き続ける。`endurance()` や `consonance_viability()` などの生存過程パラメータを加えると、別のモード切替語を書くことなく代謝と寿命が有効になる。

```rhai
let colony = harmonic()
    .entrained()
    .cycles(2)
    .seek_consonance()
    .endurance(8.0)
    .recovery(4.0)
    .consonance_viability(0.30, 0.80);

place(colony, consonance(90.0, 900.0).count(5));
wait(8.0);
```

### 発音体の調整

- `sine()`、`harmonic()`、`modal()` が合成方式を選び、`saw()`、`square()`、`noise()` は `harmonic()` 上の音色プリセットである。
- `adsr(attack, decay, sustain, release)` は秒単位の包絡線と持続水準（`0..1`）を設定する。包絡線だけを指定しても寿命による枯渇は加わらない。
- `attack_noise(db)` は倍音発音体の各アタックに短い帯域制限ノイズを加える（たとえば `-18` dB で音符振幅に対する初期水準を決め、時定数 15 ms で減衰する）。
- `unison(count)` と `spread(amount)` は平均電力を保ったまま最大 ±24 セント幅で複写音を重ねる。

## 発音と持続の見取り図

タイミングと持続は呼び出し順によらず合成される。

- `sustain()` 単独 — 解放まで切れ目なく一つの音を保つ。
- `metric()`、`entrained()`、`flow()` に `cycles(n)` を併用 — 発音機会ごとに有限長の音を鳴らす。
- `sustain()` に `metric()`、`entrained()`、`flow()` を併用（順序不問） — 発音機会の間も音を保ち続け、音高変化や `tie()` に応じて再発音または延長する。
- さらに `cycles(n)` と `rest(periods)` を加える — 有限長の持続区間のあとに余韻の完了を待ち、休止を挟んで再開する。

詳細は [リズム — 発音機会・行為・休止](rhythm.md) を参照。

## 解放と死亡は別である

`release(population)` はスクリプトからの終端指示である。以後の更新は無視され、稼働中の Voice はリリース包絡線へ入って Population は閉じる。一方、生態学的な死亡は実行時の結果であり、個々の Voice のエネルギーがゼロになって消えたあと、再生成方策が設定されていれば新しい世代の Voice が交代で生まれる。`section()` や `play()` の区間を抜けると、その内部で配置された対象は自動的に解放される。

次章は [Flora — 帯域上の成長](flora.md) である（住人ごとの持続する状態の比較は [Habitatと住人たち](inhabitants.md) を参照）。
