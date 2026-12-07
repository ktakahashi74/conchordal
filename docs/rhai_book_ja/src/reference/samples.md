# サンプル集

`samples/` には 17 本のサンプルがあり、本書の章の順に番号を付けてある。章を読んだら、その章名の下に挙げたサンプルをリアルタイム楽器で実行する。

```bash
cargo run --release -- samples/01_a_single_voice.rhai
```

サンプルは機能と振る舞いを示すもので、音楽作品として位置づけてはいない。12 本は一つの機能を示し、5 本（Flora、Rain on Glass、Three Windows、Stone and Wire、Folded Air）は複数の機能を組み合わせた場面である。

## クイックスタート

対応する章は[クイックスタート](../tutorial/quick_start.md)である。

1. **A Single Voice**（`01_a_single_voice.rhai`） — 一つの Voice が現れ、音高を保って去る。
2. **Constellation**（`02_constellation.rhai`） — 線配置、極値、密度分布、不協和、空白域、無作為の六つの配置。

[演奏](../tutorial/observing.md)の章は 7 番を通しの例として使う。

## Habitatと住人たち

対応する章は[Habitatと住人たち](../concepts/inhabitants.md)、[Population](../concepts/voice_life.md)、[Flora](../concepts/flora.md)、[Rain](../concepts/rain.md)である。

どのサンプルも Voice からなる Population を配置する。7 番は、Voice が入れ替わっても Population が同一性を保つことを示す。残る二つの住人は次の 2 本で導入する。

3. **Flora**（`03_flora.rhai`） — 鳴っている Population が地形を作り、`flora()` が音だけを介して成長と転調追従を行う。
4. **Rain on Glass**（`04_rain_on_glass.rhai`） — 1/f で揺らぐ `rain()` の打音と共鳴バーが、聴こえない解析バス上の地形を浮かび上がらせる。

## VoiceとLandscape

対応する章は[VoiceとLandscape](../concepts/ecological_loop.md)である。

5. **Gravity**（`05_gravity.rhai`） — 二つの基準音の下で同じ根音から配置すると、山が固定音階ではなく実音へ応答して移る。
6. **Settling**（`06_settling.rhai`） — 無作為に散らばった Voice 群が、場が支える位置へ滑走して落ち着く。配置と移動は別の段階である。
7. **Generations**（`07_generations.rhai`） — Voice が生き、枯渇し、協和の山へ再生成されて世代交代する。

## Consonance Field

対応する章は[Consonance Field](../concepts/consonance.md)である。場への配置は 2 番が扱う。

8. **Tension**（`08_tension.rhai`） — 協和へ落ち着いた Voice 群が `temperature()` で揺らぎ、冷却とともに再び収束する。
9. **Three Windows**（`09_three_windows.rhai`） — 提案間隔の異なる三つの持続線が、音高採用ごとの再発音（`reattack_above(0)`）で交差する。
10. **Bells**（`10_bells.rhai`） — モーダル打撃音。最後の鐘は実行中の地形から自身の部分音比を選ぶ。

## リズム

対応する章は[リズム](../concepts/rhythm.md)である。11〜13 番は三つのタイミング語を並べて比べ、14・15 番は発音機会を有限の音、持続線、休止へ変える。

11. **Heartbeat**（`11_heartbeat.rhai`） — `metric()`。専用の強拍 Voice を用いた明示的な拍同期の実演。
12. **Murmuration**（`12_murmuration.rhai`） — `entrained()`。指揮者のない群れ。各 Voice が自分の歩調を保ち、聴こえる反復へ寄る。
13. **Flow**（`13_flow.rhai`） — `flow()`。拍を持たない不規則な更新が場に沿って降り注ぐ。
14. **Stone and Wire**（`14_stone_and_wire.rhai`） — 二つの `metric()` な Population が回る中を、独立した持続線が横切る。
15. **Folded Air**（`15_folded_air.rhai`） — 伴走する Voice が休止と復帰を挟みながら、演奏中に `reattack_above()`・`glide()`・`gate_snap()` を切り替える。

## 時間進行と構成

対応する章は[時間進行と構成](../concepts/timeline.md)である。

16. **Autumn Cycle**（`16_autumn_cycle.rhai`） — 方向づけられた和声の弧が移ろい、元の領域へ戻る。`play()` が一つの身振りを八つの根音で繰り返す。根音はスクリプトに書かれており、各段の上の Voice は場が配置する。
17. **Emergence and Resolution**（`17_emergence_and_resolution.rhai`） — 専用の拍担い手なしで、Voice 群自身の発音から拍と解決が立ち上がる。

## 番号付きのサンプルがない章

- [出力経路とListenerTwin](../concepts/routing.md)：4 番、6〜13 番、17 番は `send(habitat_bus)` で地形の基準音を置く。5 番は、鳴っている基準音そのものが主題である。
- [音楽記憶と形式](../concepts/memory_and_form.md)：`harmonic_rhythm()` は `samples/demo/colony.rhai` に現れる。
- [時間進行と構成](../concepts/timeline.md)：`room()` と `ramp()` は `samples/demo/` の曲に現れる。`parallel()`、`site()`、`endless()` を使うスクリプトは `samples/` になく、その章のコード例はテストがコンパイルする。

## デモの曲と比較検証用スクリプト

`samples/demo/` には、ウェブサイトのデモページで演奏される 4 曲（`colony.rhai`、`line-moss-response.rhai`、`rain-moss.rhai`、`weave.rhai`）がある。これらは楽曲であり、番号付きのサンプルが使わない制御を使う。実測した部屋の響き、休止し発音へ応答する Flora、聴こえる拍へ寄る Rain、`harmonic_rhythm()` で歩調を揃えた世代交代である。`samples/research/` には、比較検証用のシード固定スクリプトがある。

番号付きの 17 本とデモの曲は意図的に `seed(...)` を書かず、毎回新しい乱数から演奏が始まる（残したい演奏は `--seed` で再現する）。専用の拍担い手を持つ番号付きのサンプルは 11 番だけで、同期そのものが主題だからである。

## オフライン書き出し

リアルタイム楽器 `conchordal` は音声をディスクへ保存しない。WAV 書き出しには同じコアエンジンを共有する別バイナリ `conchordal-render` を使う。
