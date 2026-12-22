# クイックスタート

リアルタイム楽器でシナリオを実行するには、音声処理を十分な速度で動かすためリリースビルドを使う。

```bash
cargo run --release -- samples/01_a_single_voice.rhai
```

## 最小の音

```rhai
place(sine().amp(0.08).sustain(), at(440.0));
wait(2.0);
```

`place(population_spec, placement)` は現在のスクリプト時刻に即座に `Population` を生成する。返された参照を通じて、演奏中の更新や解放を行える。

## 基本となる要素

- **PopulationSpec** — 初代として生成される Voice の特性と、Population 全体の方針をまとめた再利用可能な設計。`sine()`、`harmonic()`、`modal()`、`saw()`、`square()`、`noise()` から組み立てる。
- **Placement** — 構成員を周波数空間のどこへ置くかを定める。Consonance Field に応じて位置を決める `consonance()`、`dissonance()`、`edge()`、`gap()`（既定は確率分布からの分散配置、`.peak()` で極値の確定配置）のほか、`random()`、`at()`、`line()` がある。
- **Population** — `place()` が返す安定した参照。初代 Voice は配置と同時に生成され、実行中の更新メソッドが稼働中の Voice へ適用される。
- **Flora** と **Rain**（`flora()`、`rain()`） — 同じ音響環境を共有するスペクトル成長と打音テクスチャ。
- **区間**（`section()`、`play()`） — 内部で配置した対象の範囲をまとめ、終了時に自動で解放する。

`Population` は複数の Voice を一つに束ねる参照である。`.count(6)` を付けて配置すると六つの初代 Voice が生まれ、その後いずれかが死亡して再生成されても、`Population` 自体は同一性を保ったまま世代交代する。詳しくは [Population — 同一性を持つVoice群](../concepts/voice_life.md) を参照。

```rhai
let population_spec = harmonic()
    .amp(0.08)
    .sustain()
    .brightness(0.35);

section("plain entry", || {
    place(population_spec, line(220.0, 440.0).count(3));
    wait(4.0);
});
```

## Consonance Field へ配置する

`consonance(root_hz).peak()` は基準音まわりの協和度が高い位置へ Voice を置く。Consonance Field は解析バスに鳴っている実際の音から計算されるため、基準となる固定音を入れると山の位置そのものが変化する。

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

場への配置、音高移動、生存、再生成の仕組みは [Consonance Field — 音高を評価する地形](../concepts/consonance.md) で詳述する。

## 実行中の更新

発音体、リズム、生存過程、再生成といった初期設定専用の項目は、`place()` を呼ぶ前に `PopulationSpec` へ指定する。配置後に返される `Population` は、音量（`amp()`）、探索温度（`temperature()`）、音高適用（`glide()`、`reattack_above()`、`gate_snap()`）などの実行中更新と `release()` だけを受け付ける。初期設定専用と実行中更新の区別は [APIリファレンス](../reference/api.md) に明記されている。

```rhai
let spec = harmonic().amp(0.04).sustain().seek_consonance();
let population = place(
    spec,
    consonance(220.0).peak().count(3)
);
population.amp(0.02); // live update at the current script time
population.glide(0.8);
wait(3.0);
release(population);
```

## 小品全体を書く

```rhai
seed(7);

let anchor = harmonic()
    .amp(0.05)
    .sustain();

let colony = harmonic()
    .amp(0.035)
    .sustain()
    .seek_consonance()
    .glide(0.4)
    .avoid_neighbors(0.6);

section("emergence", || {
    place(anchor, at(110.0));
    wait(2.0);

    place(colony, consonance(90.0, 900.0).count(8).spacing(0.8));
    wait(8.0);
});
```

## 演奏前にシナリオを検査する

```bash
cargo run --release -- samples/01_a_single_voice.rhai --compile-only
```

`--compile-only` を付けると、音声出力や GUI を起動せずにスクリプトを評価し、配置や指定の整合性を検証する。無視された設定にはソース位置付きの警告が出力される。範囲外の数値は範囲内の値に置き換えられ、警告が実際に使う値を示す。不正な選択肢名、同一軸上の競合指定、`NaN` や無限大の数値はエラーで停止する。有効な有限台本が `site()` を使う場合は検査に成功し、その位置と実行先の `conchordal-render` を表示する。

## 次に読む章

- [エディタ設定（LSP）](editor_setup.md) — 入力補完、ホバー説明、静的診断の設定。
- [演奏](observing.md) — GUI 付き／なしでの実行、`--seed` による再現、JSONL レポート、複数案の比較。
- [Habitatと住人たち — 音で結びつく生態系](../concepts/inhabitants.md) — 住人の定義と、状態の同一性で分かれる三つの住人：
  - [Population — 同一性を持つVoice群](../concepts/voice_life.md) — 識別子・音高・エネルギー・世代を持つ個別の Voice 群。
  - [Flora — 帯域上の成長](../concepts/flora.md) — 周波数帯域に広がる連続スペクトル密度。
  - [Rain — 打撃と共鳴体](../concepts/rain.md) — 確率的な打撃と、叩かれて響く共鳴体群。
- [VoiceとLandscape — 音と環境のフィードバック](../concepts/ecological_loop.md) — 音と地形の循環。
- [Consonance Field — 音高を評価する地形](../concepts/consonance.md) — 場への配置、音高移動、モーダル音色。
- [リズム — 発音機会・行為・休止](../concepts/rhythm.md) — 発音機会、音高適用、休止、単一の拍節推定器。
- [音楽記憶と形式](../concepts/memory_and_form.md) — 旋律記憶、調的文脈、和声リズム、終結の表情、聴き手プロファイル。
- [出力経路とListenerTwin](../concepts/routing.md) — 解析バスと提示バス、DCC フィードバック。
- [時間進行と構成](../concepts/timeline.md) — 区間、ランプ、部屋、空間配置、終わりを定めない演奏。
- [サンプル集](../reference/samples.md) — 章の順に並べたサンプルの案内。
