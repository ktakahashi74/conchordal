# サンプル集

`samples/` には 18 本のサンプルが二組に分けて収められている。1〜12 番は楽器の機能を一つずつ示す実演、13〜18 番はそれらを組み合わせた長めの場面である。いずれもリアルタイム楽器でそのまま実行できる。

```bash
cargo run --release -- samples/01_a_single_voice.rhai
```

## 機能別の実演（1〜12）

1. **A Single Voice**（`01_a_single_voice.rhai`） — 一つの Voice が現れ、音高を保って去る。
2. **Constellation**（`02_constellation.rhai`） — 線配置、極値、密度分布、不協和、空白域、無作為の六つの配置。
3. **Gravity**（`03_gravity.rhai`） — 二つの基準音の下で同じ根音から配置すると、山が固定音階ではなく実音へ応答して移る。
4. **Tension**（`04_tension.rhai`） — 協和へ落ち着いた Voice 群が `temperature()` で揺らぎ、冷却とともに再び収束する。
5. **Settling**（`05_settling.rhai`） — 無作為に散らばった Voice 群が、場が支える位置へ滑走して落ち着く。
6. **Bells**（`06_bells.rhai`） — モーダル打撃音。最後の鐘は実行中の地形から自身の部分音比を選ぶ。
7. **Heartbeat**（`07_heartbeat.rhai`） — 専用の強拍 Voice を用いた明示的な拍同期の実演。
8. **Murmuration**（`08_murmuration.rhai`） — 指揮者のない群れ。各 Voice が独自の `intrinsic_rate()` を持ち、`entrained()` で聴こえる反復へ寄る。
9. **Rain**（`09_rain.rhai`） — 拍を持たない `flow()` の不規則な更新が場に沿って降り注ぐ。
10. **Generations**（`10_generations.rhai`） — Voice が生き、枯渇し、協和の山へ再生成されて世代交代する。
11. **Autumn Cycle**（`11_autumn_cycle.rhai`） — 方向づけられた和声の弧が移ろい、元の領域へ戻る。
12. **Emergence and Resolution**（`12_emergence_and_resolution.rhai`） — 専用の拍担い手なしで、Voice 群自身の発音から拍と解決が立ち上がる。

## 複合場面（13〜18）

13. **Three Windows**（`13_three_windows.rhai`） — 提案間隔の異なる三つの持続線が、音高採用ごとの再発音（`reattack_above(0)`）で交差する。
14. **Stone and Wire**（`14_stone_and_wire.rhai`） — 二つの `metric()` な Population が回る中を、独立した持続線が横切る。
15. **Folded Air**（`15_folded_air.rhai`） — 伴走する Voice が休止と復帰を挟みながら、演奏中に `reattack_above()`・`glide()`・`gate_snap()` を切り替える。
16. **Open Court**（`16_open_court.rhai`） — 拍に乗る厚みのある層が、二つの独立した持続線の周囲を満たす。
17. **Flora**（`17_flora.rhai`） — 鳴っている Population が地形を作り、`flora()` が音だけを介して成長と転調追従を行う。
18. **Rain on Glass**（`18_rain_on_glass.rhai`） — 1/f で揺らぐ `rain()` の打音と共鳴バーが、聴こえない解析バス上の地形を浮かび上がらせる。

## 聴き進め方

1〜6 番で Consonance Field の配置・引力・緊張・移動・モーダル音色をたどり、7〜9 番で三つのタイミング語（`metric()`、`entrained()`、`flow()`）を比べ、10〜12 番で生存・再生成と複合動作へ進む。13〜18 番では持続発音、休止、Flora、Rain を組み合わせた構成を確認できる。

最上位の 18 本は意図的に `seed(...)` を書かず、毎回新しい乱数から演奏が始まる（残したい演奏は `--seed` で再現する）。より長い構成例は `samples/demo/` に、比較検証用のシード固定スクリプトは `samples/research/` にある。

## オフライン書き出し

リアルタイム楽器 `conchordal` は音声をディスクへ保存しない。WAV 書き出しには同じコアエンジンを共有する別バイナリ `conchordal-render` を使う。
