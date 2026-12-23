# Habitatと住人たち — 音で結びつく生態系

Conchordal における **住人** とは、共有された音響空間 **Habitat** へ音を放ち、Habitat から聴き取ったもの（**Landscape** と共有の拍節）だけによって振る舞いが決まる存在を指す。部屋（`room()`）は自ら音を起こさず放射音を変換するだけなので住人ではなく媒質である。一方、**Rain** は Landscape と拍節を読んで打撃と共鳴体を駆動するため住人に当たる。

```text
spec + placement --place()--> Community の住人
                                  |
                                  v
                  habitat_bus / presentation_bus
                                  |
                                  v
            Landscape（粗さ・調和性・協和度）と共有の拍節
                ^                                 |
                `---------- 放射された音 ----------'
```

配置されたすべての住人を合わせた全体が実行時の **Community** であり、GUI の **Habitat** パネルは稼働中の住人たちを同じ周波数軸上で Landscape と並べて描画する。

## 何が同一性を持って持続するか

エンジンの心理音響境界は住人の種類を列挙せず、三つで閉じていない（現在の Rhai スクリプトから新しい住人種を定義する機能は無いが、エンジン側の境界は開いている）。現在の版が備える住人は三つであり、**状態のなかで何が同一性を持って持続するか** で区別される。

- **[Population — 同一性を持つVoice群](voice_life.md)** — 個体。個々の **Voice** が識別子・音高・包絡線・エネルギー・世代を持つ。
- **[Flora — 帯域上の成長](flora.md)** — 帯域上の密度。調波レーンはバイオマスの変化に応じて生まれて消えるが、個体としての同一性を持たない。
- **[Rain — 打撃と共鳴体](rain.md)** — 発生率と分布。個々の滴は持続しない。叩かれる共鳴体は持続するが、自発的には鳴らない。

GUI 上では Flora のレーンや Rain の共鳴体も離散的な点として現れるため、三者はきれいな「点と面」の分割ではなく、点と連続分布を組み合わせる三つの具体例である。

**Habitat との境界契約**（`place()`、`send()`、`Ramp` を含む実行中更新、`release()`、共有のバスを介した聴取）は三者で共通である。一方、**API 層と根拠区分**は異なる。**Population（Voice）** は楽器の Core 基盤であり本書の後半章（フィードバック・音高・リズム・記憶）の主軸を成すのに対し、**Flora** と **Rain** は Experimental の作者規則として位置づけられる。ただしこの差は根拠と API の段の違いであって音楽上の軽重ではない。Flora や Rain を単なる背景伴奏とは見なさない。

## 共通の契約と配置の読み方

どの住人を配置する場合も、シナリオ上の手順は共通である。

1. **配置前に設計を組み立てる。** `send()`、`fade()`、発音体の構造、自己除外の有無といった初期設定専用の特性は、`place()` の前に `PopulationSpec`、`FloraSpec`、`RainSpec` へ指定する。
2. **`place(spec, placement)` で Habitat へ入る。** `consonance(lo, hi)` や `random(lo, hi)` のような範囲配置は、住人の状態の形に応じて読み分けられる。**Population** では範囲内から初代 Voice の音高位置を選び、**Flora** と **Rain** では住人が占める周波数帯域そのものを定める。
3. **作り直さずに連続的に導く。** 各参照（`Population`、`Flora`、`Rain`）の実行中数値メソッドは単独の数値だけでなく `Ramp`（`ramp(from, to, sec)`）も受け付ける。例外は Population の `glide()` の時間と、`unison()` などの個数である。変更は `wait()`、`flush()`、区間終了の時点で発行され、解放時に残りの変化は取り消される。
4. **既定で二つのバスへ送る。** `send()` で切り分けない限り、すべての住人が `habitat_bus`（生態系が聴く音）と `presentation_bus`（聴き手と ListenerTwin が聴く音）の双方へ放射する。
5. **`release()` または区間終了で退く。** `release(handle)`、あるいは複数種の参照を混ぜた `release([a, b, c])` で退出フェードへ入る。`section()` や `play()` を抜けると、その中で配置されたすべての住人が自動で解放される。

## 音を通じた共存

Voice・Flora・Rain は `habitat_bus` に届く音を聴く。Voice の音高間隔には、解析バスに送る生存中の Voice の基音を直接使う作者規則もある。「Entrances」の `avoid_neighbors` は近くの Voice と音高が重なる候補の評価を下げる。「Colony」の `respawn_spacing` は Voice が再生成されるとき、生きている Voice から離れた音高を優先する。どちらも既定では無効である。

次の台本では、三者が同じバスに送った音に応答する。

```rhai
temporal_basin(1.8, 2.6);

let line = harmonic()
    .amp(0.035)
    .metric()
    .cycles(2)
    .seek_consonance()
    .leave_self_out();

let moss = flora()
    .amp(0.03)
    .fade(4.0)
    .reattack()
    .respond_to_onsets(4.0);

let shower = rain()
    .amp(0.015)
    .rate(8.0)
    .sway(1.5)
    .objects(3)
    .ring(1.5)
    .follow_meter(1.5)
    .fade(3.0);

section("shared habitat", || {
    let voices = place(line, consonance(147.0, 587.0).count(2));
    let growth = place(moss, consonance(110.0, 1760.0));
    let drops = place(shower, consonance(220.0, 3520.0));
    wait(6.0);
    drops.rate(ramp(8.0, 2.0, 4.0));
    growth.amp(0.04);
    wait(4.0);
    release([voices, growth, drops]);
    wait(2.0);
});
```

ここで `voices`、`growth`、`drops` は互いの変数を一切参照していない。それぞれが `habitat_bus` へ音を送り、Consonance Field と共有の拍節を変形させ、他の住人が作った音響風景に応答する。

## 参照比較表

| 住人 | 同一性を持って持続するもの | 設計ビルダー | Habitat から読む情報 | 自己除外の既定 | 実行中更新 | 層・根拠区分 |
|---|---|---|---|---|---|---|
| **Population** | 個別の **Voice**（識別子・音高・エネルギー・世代） | `sine()`、`harmonic()`、`modal()`、`saw()`、`square()`、`noise()` | Consonance Field、共有の拍節、任意の外部アタック・記憶文脈 | 音高探索は `leave_self_out(false)`、生存可能性は既定で環境相対 | `amp`、`temperature`、`avoid_neighbors`、`reattack_above` 等（`Ramp` 対応）、`glide` | Core API（Author rule / Principle） |
| **Flora** | 帯域上の連続密度（レーンは個体同一性を持たない） | `flora()` | 環境の調和性、聴覚帯域の資源パワー、共有の拍節、外部アタック | `leave_self_out(true)` | `amp`、`pace`（`Ramp` 対応）、`glide()` / `reattack()` | Experimental / Author rule |
| **Rain** | 発生率と分布（自発的には鳴らない共鳴体を含む） | `rain()` | 場の密度（`consonance`、`dissonance`、`edge`、`gap`）、`ring` と共鳴体移動用の協和度、共有の拍節 | `leave_drops_out(false)`（有効時も共鳴体は場に残る） | `amp`、`rate`、`sway`、`hit`、`width`、`ring`、`follow_meter`（`Ramp` 対応） | Experimental / Author rule |
