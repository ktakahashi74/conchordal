# Rain — 打撃と共鳴体

**Rain** は、共有の **Habitat** において発生率と分布として持続する住人である（全体像は [Habitatと住人たち](inhabitants.md) を参照）。`rain()` が作る `RainSpec` は、占有した周波数帯域にポアソン過程で短いモーダル打音を降らせ、その一部が当たると響く共鳴体群を組み合わせる。独立した住人どうしは放射された音だけで結合するため、同一サンプルでの物理的な打撃は住人間では受け渡せない。そのため叩かれる共鳴体は `Rain` の内側に置かれている（滴だけを使いたいときは `objects(0)` を指定する）。Rain は現在 **Experimental** 層に属し、聴覚認知のモデルではなく作曲上のテクスチャ規則として設計されている。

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

## 配置と打音ストリーム

`RainSpec` は `random(lo, hi)`（対数一様分布）または `consonance()`、`dissonance()`、`edge()`、`gap()`（各ホップで更新される場の分布。重みがゼロのときは対数一様へ戻る）へ配置する。

- `rate(impacts_per_second)`（`0..=2000`、既定 `40`）はポアソン過程の平均打音率を定める。`0` で新しい打音を止める。
- `sway(octaves)`（`0..=4`、既定 `0`）は周期おおよそ 2.5 秒〜100 秒の 1/f 揺らぎで打音率を伸縮する（`rate * 2^(depth * g)`）。
- `impact_modes(pattern)`（既定 `modal_table("wine_glass")`）が打音の材質を定め、`width(octaves)`（`0..=5`、既定 `0.05`）が打音ごとの部分音ばらつきを決める。

## 場と拍への結合

- `ring(octaves)`（`0..=4`、既定 `0`） — 範囲内で協和度の高い場所へ落ちた打音ほど、減衰時間を最大 `2^octaves` 倍まで伸ばす。
- `follow_meter(focus)`（非負、既定 `0`） — Voice や Flora と同じ共有の拍節推定器を参照し、総発生率を増やさずに期待される拍・細分・小節位相へ打音の時刻を集める。
- `leave_drops_out(true)`（初期設定専用、既定 `false`） — Rain 自身の打音 PCM だけを解析場から差し引き、共鳴体の音は場に残す（`gap` は引き続き混合占有を読む）。

## 共鳴体

- `objects(count)`（`0..=16`、既定 `3`）、`hit(probability)`（`0..=1`、既定 `0.06`）、`object_modes(pattern)`（既定 `modal_table("vibraphone_1")`）、`object_decay(seconds)`（`0.01..=30`、既定 `2.0`）。
- 共鳴体は 1 ERB 以上離れた協和の山から始まり、打たれるたびに最大半音までより協和する位置へ寄る（`anchor()` で固定可能）。
- `objects_follow_drops(true)`（初期設定専用、既定 `false`） — 鳴り終えて無音になった共鳴体が、次に自分を打った打音の中心周波数へ（他の共鳴体と 1 ERB 以上離れる範囲で）調律し直す。

## 主な設定一覧

| メソッド | 値の範囲 | 既定値 | 実行中更新 |
|---|---|---|---|
| `amp` | `0.0..=1.0` の出力倍率 | `0.02` | 可（`Ramp` 対応） |
| `rate` | `0..=2000` 回/秒 | `40` | 可（`Ramp` 対応） |
| `sway` | `0..=4` オクターブ | `0` | 可（`Ramp` 対応） |
| `hit` | `0..=1` の確率 | `0.06` | 可（`Ramp` 対応） |
| `width` | `0..=5` オクターブ | `0.05` | 可（`Ramp` 対応） |
| `ring` | `0..=4` オクターブ | `0` | 可（`Ramp` 対応） |
| `follow_meter` | 非負の集中度 | `0` | 可（`Ramp` 対応） |
| `fade` | `0..=60` 秒 | `2.0` | 初期設定専用 |
| `objects` | `0..=16` 個 | `3` | 初期設定専用 |
| `object_modes` | `ModePattern` | `modal_table("vibraphone_1")` | 初期設定専用 |
| `impact_modes` | `ModePattern` | `modal_table("wine_glass")` | 初期設定専用 |
| `object_decay` | `0.01..=30` 秒 | `2.0` | 初期設定専用 |
| `anchor` | 共鳴体の音高を固定 | 無効 | 初期設定専用 |
| `leave_drops_out` | 真偽値 | `false` | 初期設定専用 |
| `objects_follow_drops` | 真偽値 | `false` | 初期設定専用 |
| `send` | `Bus` または `BusSet` | 両バス | 初期設定専用 |

実例は `samples/18_rain_on_glass.rhai` および `samples/demo/` を参照。次章は [VoiceとLandscape — 音と環境のフィードバック](ecological_loop.md) である。
