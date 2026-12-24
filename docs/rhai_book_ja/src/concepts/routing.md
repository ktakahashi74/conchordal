# 出力経路とListenerTwin

## 二つのバス

すべての Voice、Flora、Rain は独立した二つのモノラルバスへ音を送る。

- **提示バス**（`presentation_bus`） → 音声出力、オフライン WAV 書き出し、画面のレベル計（聴き手に届く音）。
- **解析バス**（`habitat_bus`） → 聴覚解析 → Landscape および共有の拍節推定器（生態系が知覚する音）。

既定では両方のバスへ送る。片方だけへ送りたいとき、または両方を明示したいときは `send()` と `|` を使う。

```rhai
// Reference anchor: sensed by the ecology, absent from the presented sound.
let anchor = harmonic().send(habitat_bus);

// Presented decor that does not influence the ecology.
let decor = sine().send(presentation_bus);

// Explicitly both (the default).
let normal = harmonic().send(habitat_bus | presentation_bus);

place(anchor, at(110.0));
place(decor, at(880.0));
place(normal, consonance(110.0).peak().count(3));
wait(4.0);
```

両バスへの送出が既定である理由は、聴き手が聴く音と生態系が知覚する音が同一の物理現象であること（直接認知結合）を基本とするためである。片方だけへ分けるのは意図的な作曲手法であり、`send(habitat_bus)` は聴こえない基準地形を、`send(presentation_bus)` は解析バスに送らない装飾音を作る。

場から初期音高を選ぶとき、`spacing` は解析バスに送る既存の Voice の基音と、同じ配置で確保済みの音高を調べる。演奏中に音高を離すための作者規則 `avoid_neighbors` と `respawn_spacing` は、解析バスに送る生存中の Voice の基音を、無音の間も直接参照する。提示専用の Voice は対象外となる。ListenerTwin は提示音を聴くので、DCC の還流を有効にした場合は提示音が探索にも影響しうる。

## ListenerTwin

Conchordal 内部には、**提示バスだけ**を聴く聴き手側モデル **ListenerTwin** が動いている。解析バスは一切読まないため、聴こえない基準音が偽の聴取緊張を生むことはない。`listener_state` レポートには四つの知覚水準が記録される。

- `stability_level` — いま聴こえている音の安定度・協和度。
- `nearby_improvement_level` — 近くの到達できる状態へ移ると、どれだけ安定するか。
- `static_pull_level` — `(1 - stability_level) * nearby_improvement_level`。いまは不安定で、より安定した状態が近くにあるほど大きい。
- `attention_level` — 提示音の大きさのうち、新しく加わった割合（平滑化したもの）。

あわせて聴き手側の拍・細分・小節推定（`beat_hz`、`beat_phase`、`beat_confidence`、`subdivision_ratio`、`subdivision_confidence`、`measure_hz`、`measure_ratio`、`measure_confidence`）と解析遅延フレーム数も出力される。

ListenerTwin をスクリプトから直接操作する動詞はない。GUI とレポートを通じて観察するためのモデルである。

## DCC：ListenerTwin からの弱い帰還

ListenerTwin の緊張水準を生成側へ弱く戻す **DCC** は、Rhai ではなく `config.toml`（または `--config` で指定した設定ファイル）で制御する。

```toml
[dcc]
# Listener pressure is report/UI-only by default.
# coupling_strength = 0.0
# max_temperature_bonus = 0.10
```

- `coupling_strength`（`0.0`〜`1.0`、既定 `0.0`） — `0.0` では観測専用。正の値にすると `tension_pressure = static_pull_level * coupling_strength` が一時的な探索温度の上乗せとしてだけ加わる。目標音高を直接指定したり、リズム同期を書き換えたりはしない。
- `max_temperature_bonus`（既定 `0.10`） — その温度上乗せの上限。

まずは `listener_state` の推移が自分の耳の印象と一致するか確かめたうえで、`coupling_strength` を少しずつ上げるとよい。帰還が有効なときは `dcc_pressure` レコードに圧力と温度上乗せが記録される。
