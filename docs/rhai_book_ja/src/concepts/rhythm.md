# リズム — 発音機会・行為・休止

Conchordal のリズムは、あらかじめ並べた発音時刻表ではない。単一の共有拍節推定器が `habitat_bus` に放射された音だけを聴き、各 Voice は自分の時計が**発音機会**に達したとき、その場の状況に応じて行動を選ぶ。リズムの語彙は「発音機会」「行為」「休止と応答」「全体の事前条件」の四つにきれいに分離されており、異なる軸の修飾子はどの順序で連結しても同じ意味になる。

## 1. 発音機会：`metric`、`entrained`、`flow`

`PopulationSpec` にはタイミング語を最大一つだけ選ぶ（二つ以上を同時に指定すると `place()` でエラーになる）。

| 動詞 | 聴いた音との関係 | 既定の `entrainment()` | 基準テンポ |
|---|---|---|---|
| `metric()` | 音から確定した共有拍へ速度と位相を引き寄せる。未確定の間は独立した初期位相で自走する。 | `0.95` | 場面の `temporal_basin()` 中心（既定 `2` Hz）。 |
| `entrained()` | 自身の身体周期の近くで聴こえる反復へ参加周期を適応させ、音の重なり費用に応じて発音・待機・見送りを選ぶ。 | `0.5` | Voice ごとの `intrinsic_rate()`（既定 `2` Hz）。 |
| `flow()` | 共有拍へ周期を合わせず、自身の身体尺度で有界な不規則間隔を引く。音響文脈による発音・待機・見送りの判断は働く。 | `0.05` | Voice ごとの `intrinsic_rate()`（既定 `2` Hz）。 |

以下の修飾子はタイミング語と任意の順序で組み合わせられる（`metric().entrainment(0.8)` と `entrainment(0.8).metric()` は同値）。

- `entrainment(strength)` — `0..1` の重み。`metric()` では拍への速度・位相引力を、`entrained()` と `flow()` では音響参加費用の強さを調整する。`0` にすると音響によるタイミング影響が外れる（`flow()` の不規則間隔は残る）。
- `intrinsic_rate(hz)` — `entrained()` と `flow()` の身体尺度（`0.01..=200` Hz、既定 `2` Hz）。この身体周期（`1/hz`）が有限音長（`cycles()`）と `rest(periods)` を連動して伸縮させる（ADSR のリリース時間は物理秒のまま保つ）。
- `rhythm_role("beat" | "subdivision" | "accent" | "texture")` — `metric()` における拍上の役割。`accent` はより強い音を放射することで、実際の音圧を通じて共有の拍節推定器に小節の芽生えを促す。
- `listen_first(w)` — `metric()` の Voice が、初めに自分から動く分をどれだけ減らすかを、配置前に決める（`0..1`、既定 `0`）。たとえば、先に鳴る Voice はそのままにして、後から入る方に `.metric().cycles(2).listen_first(1)` と書く。打音が聴こえるまで待ち、そこから拍の位相を取る。初めの速さは `temporal_basin()` の中心で決まる。全員が待てば無音のままで、音が鳴っても打音として聴き取れなければ入り始めない。`sustain()` で初めに鳴らす持続音は拍を待たない。
  `entrained()` では `follow_rhythm()` と `move_along()` を併用し、`0` か `1` を指定する。`0` なら従来どおり。`1` なら、`sustain()` の保持音も、発音に使う部位が初めて着くまで待つ。
- `microtiming(offset)` — `metric()` の符号付き拍位相ずれ（`-0.5..0.5`、`0.5` で裏拍を狙う）。
- `measure_accent(amount)` — 拍節推定器が小節構造を検出したときだけ働く弱い強弱（`0..1`、既定 `0`）。均一な入力に対して勝手に拍子を作り出すことはない。
- `follow_rhythm(weight)` — `entrained()` と `flow()` に使う（`0..1`、既定 `0`）。`habitat_bus` のすべての音から聴こえるリズムに合う時刻へ、発音を寄せる。[速さの違う Voice を一つの時間に置く](#速さの違う-voice-を一つの時間に置く)を参照。
- `move_along(amount)` — `follow_rhythm()` を使う `entrained()` に使う（`0..1`、既定は身体なし）。聴こえるリズムの遅い層を取る、動く身体を Voice に持たせる。`gather_moves(weight)`（`0..1`、既定 `0`）は、その身体の多くが着く時に発音を集める。[動く身体が作る遅いまとまり](#動く身体が作る遅いまとまり)を参照。
- `sway(octaves)` — Population 全体で共有する 1/f 揺らぎ（`0..4` オクターブ、既定 `0`）により発音機会を確率的に間引き、密度をゆっくり呼吸させる。

```rhai
meter_stability(0.85);
temporal_basin(1.8, 2.2);

let pulse = harmonic().metric().rhythm_role("accent").cycles(2);
let flock = harmonic().entrained().intrinsic_rate(1.6).cycles(2);
let drift = harmonic().flow().intrinsic_rate(1.2).cycles(1);
let offbeat = harmonic().metric().microtiming(0.5).cycles(2);

place(pulse, at(110.0));
place(flock, consonance(110.0).peak().count(3));
place(drift, consonance(300.0, 1200.0).count(4));
place(offbeat, at(220.0));
wait(12.0);
```

### 速さの違う Voice を一つの時間に置く

それぞれの時計で鳴る Voice は、発音の時刻が互いにばらばらになる。`follow_rhythm()` は、共通の拍を決めずに、時間を共有させる。0.5〜8 Hz の共鳴が `habitat_bus` に聴こえる打音をすべて追い、これからの各時刻がどれだけ合うかを見込む。Consonance Field が各音高の合い方を示すのと同じように、時刻の合い方を示す。Voice は、発音を自分の周期の半分まで動かせる。自分の時計と `intrinsic_rate()` は変わらない。

```rhai
let voice = harmonic()
    .amp(0.045).sustain().entrained()
    .reattack_above(50).glide(0.03).tie_repeats(1.0)
    .seek_consonance().leave_self_out().temperature(0.05).move_on(1.3)
    .proposal_interval(0.12).follow_rhythm(1.0);

place(voice.intrinsic_rate(0.6), consonance(110.0, 220.0));
place(voice.intrinsic_rate(1.1), consonance(220.0, 440.0).peak());
place(voice.intrinsic_rate(1.9), consonance(440.0, 880.0).peak());
wait(24.0);
```

速さは Voice ごとに変える。同じ速さの Voice は、同時に鳴って和音にまとまりやすい。後から入る Voice が合うまでには数秒かかる。`habitat_bus` に雨を送ると打音が増え、共有した時間が緩む。聴衆だけに聴かせる雨は `presentation_bus` へ送る。

### 動く身体が作る遅いまとまり

共有された拍は、どの発音が組の頭かを言わない。`move_along()` は、Voice ごとに五つの部位からなる身体を持たせる。0.4 Hz 前後の全身から 6.4 Hz 前後の指まで、部位は順に 2 倍速く、ずっと軽い。聴こえた打音は、それに合う部位を動かす。重い部位は、軽い部位を二つか三つずつ括る。Voice の `intrinsic_rate()` に最も近い部位が動いている間、Voice はその部位が着く時に発音する。値は身体が自分でも動き続ける量で、`0` では音を待ち、`1` では動いている最も重い部位が音の合間も揺れ続ける。同じ値の Voice は、いつ入っても同じように動く。後から入る Voice は、それまで聴いていた人のように加わり、ほかの Voice と同じところを組の頭にする。

ほかより多くの新しい音を足す打音が、周期の同じ位置に来続けると、そこが組の頭になる。弱い打音の中に強い頭の音があれば、それを聴くどの身体も、そこから組を始める。強弱が決めるのは組の頭で、長さではない。等間隔の拍は、三つに一つの音が強くても二つ組で括る。

後から加わる Voice に、まず周りの音を聴かせるには、配置前に `.entrained().follow_rhythm(1).move_along(1).listen_first(1)` と書く。発音に使う部位が初めて着くときに入る。その部位が一度も着かなければ、その Voice は最後まで鳴らない。少なくとも一つの Voice は自分から始められるようにしておく。

`gather_moves()` を使うと、最初の番で鳴らずに初音を持ち越すことがある。部位が動いている間は、次もその部位が着いたときに入る。いったん番を得た後で部位が止まれば、自分の時計で次の番を取って入る。それより先に部位が動き出すと、また到着を待つ。一度鳴れば、あとは通常どおり。`listen_first()` は入り方を決め、`move_along()` は音の合間に身体がどれだけ動き続けるかを決める。

`gather_moves()` は、この遅い層を聴こえるようにする。Voice は、番が来ても鳴らずに見送ることがある。着く身体が少ない番ほど見送りやすい。新しい音程だけでなく、同じ音程の打ち直しも見送る。新しい音程は後の番まで持つ。Voice たちの発音は、全身が着く数秒おきの時刻に集まる。保持音にも、`cycles(1)` のような長さの決まった音にも効く。Voice ごとの発音は減る。密度を保つときは `move_on()` を上げる。

```rhai
let voice = harmonic()
    .amp(0.045).sustain().entrained()
    .reattack_above(50).glide(0.03).tie_repeats(1.0)
    .seek_consonance().leave_self_out().temperature(0.05).move_on(5.2)
    .proposal_interval(0.12)
    .follow_rhythm(1.0).move_along(1.0).gather_moves(1.0);

place(voice.intrinsic_rate(0.6), consonance(110.0, 220.0));
place(voice.intrinsic_rate(1.1), consonance(220.0, 440.0).peak());
place(voice.intrinsic_rate(1.9), consonance(440.0, 880.0).peak());
place(voice.intrinsic_rate(2.4), consonance(440.0, 880.0).peak());
wait(24.0);
```

まとまりができるには、いくつかの Voice と数秒が要る。演奏によってはできない。二つの語は候補で、身体の速さと重さは暫定の値である。

## 2. 行為：発音機会を音にする

発音機会が訪れたからといって、必ず新しいアタックが起きるわけではない。持続・有限長・音高適用・タイ・方策慣性の組み合わせが、新しい音を立てるか、鳴っている音を伸ばすか、滑走させるかを決める。

- **連続持続（`sustain()` 単独）** — 配置時に一つの音を始め、解放まで保ち続ける。
- **有限長の反復（`metric()`・`entrained()`・`flow()` に `cycles(n)` を併用）** — 発音を選んだ機会ごとに `n` 周期の有限音を鳴らす（`flow()` では有限長が3倍になる）。音高は既定で発音時に切り替わる（`gate_snap()`）。
- **持続と発音機会の併用（`sustain()` + `metric()` / `entrained()` / `flow()`、順序不問）** — 機会の間も音を鳴らし続ける。ある機会で発音を選べば前の音をリリースして新しい音を立て、待機や見送りを選べば鳴っている音を途切れさせず保つ。

持続タイミングと音高適用語を組み合わせると、音高提案と発音機会の関係を明確に書き分けられる。

| 組み合わせ | 振る舞い |
|---|---|
| `sustain().glide(tau)` | 連続音のまま、時定数 `tau` で滑らかに音高を移す。 |
| `sustain().reattack_above(0)` | 時計を使わず、新しい音高を採用するたびに即座に再発音する。 |
| `sustain().reattack_above(50).glide(0.03)` | 時計なし。50 セント以下の移動は滑走し、超える移動は採用時に再発音する。 |
| `sustain().entrained().glide(0.03)` | 音高は滑走し続け、発音機会ではその時点の現在音高で再発音する。 |
| `sustain().flow().gate_snap()` | 採用音高を保留し、次の発音機会で切り替えて鳴らす。 |
| `sustain().metric().reattack_above(50).glide(0.03)` | 50 セント以下は即座に滑走し、大きな跳躍だけ次の発音拍まで保留する。 |

自由音高の `gate_snap()` / `reattack_above()` に持続タイミングを併用する場合、さらに二つの修飾子が使える。

- **`tie(p)`**（`0..1`） — 保留中の新音高がない発音機会で、再発音せず現在の音を延長する確率。`sustain().metric()` では既定 `1`（音高が変わった拍だけ鳴らす。毎拍鳴らしたいときは `tie(0)`）、`sustain().entrained()` と `sustain().flow()` では既定 `0` である。
- **`tie_repeats(p)`**（`0..1`） — `tie(p)` とどちらか一つを使う。次の発音が鳴っている音高の繰り返しになるとき、確率 `p` で現在の音を延長する。目標が離れて戻った場合も繰り返しとみなす。`1` では、`reattack_above()` の境界を越えて動いたときだけ鳴らす。
- **`articulation_persistence(p)`**（`0..1`、既定 `0`、正の `reattack_above(cents)` が必要） — 音高適用方策に慣性を与え、一音ごとに切り替わらず、滑らかな連結区間と区切りのある発音区間がそれぞれ数イベントずつ続きやすくする。

```rhai
let strand = harmonic()
    .sustain()
    .entrained()
    .seek_consonance()
    .reattack_above(50)
    .glide(0.03)
    .tie(0.5)
    .articulation_persistence(0.75);

let voices = place(strand, consonance(220.0, 660.0).count(2));
wait(8.0);
voices.glide();
wait(4.0);
release(voices);
```

配置済みの `Population` で演奏中に `glide()`・`reattack_above()`・`gate_snap()` を切り替えても、鳴っている音は維持され、未発音の保留要求だけが取り消される。

## 3. 休止と応答

音と音の間に呼吸を開けたり、周囲の音響に応じて音高の選び直し頻度を動かしたりするために四つの制御がある。

- **`cycles(n)` + `rest(periods)`**（`sustain()` とタイミング語の併用） — 各持続区間を `n` 周期で区切り、リリース余韻が完全に消え切った時点から身体周期の `periods` 倍（既定 `1`）だけ休止してから、次の合法な機会で再開する。タイミング語を省略した `sustain().cycles(n).rest(p)` は `entrained()` として解決される。
- **`rest_on_habituation(w)`**（既定 `0`、`sustain()` とタイミング語の併用） — 解析バスで現在音高付近のアタックへの慣れが進むにつれて確率的に持続区間を終了し、全余韻の終了と私的な回復のあとに次の機会で復帰する。
- **`dwell(w)`**（研究ビルド専用、既定 `0`、自由 `seek_consonance()`） — 慣れを含めた現在音高の場の水準が高いあいだ音高提案時計を遅くし、支持が薄れると速める（`w > 1` では強い支持のもとで一時停止し、慣れや場面変化で水準が下がると再び動き出す）。
- **`respond_to_onsets(w)`**（既定 `0`、`sustain()`・`seek_consonance()`・`reattack_above(0)`・`leave_self_out(true)` が必要） — 自分の音以外から新しい未馴化のアタックが聴こえたとき次の音高提案を前倒しする。音高変化の直後は少なくとも通常の一提案周期を保つ。

```rhai
let breathing = harmonic()
    .sustain()
    .entrained()
    .cycles(1)
    .rest(1.5)
    .seek_consonance()
    .reattack_above(50)
    .glide(0.03);

let voices = place(breathing, consonance(220.0, 660.0).count(2));
wait(8.0);
release(voices);
```

## 4. 全体の事前条件と単一の拍節推定器

Voice・Flora・Rain のすべてが一つの共有拍節推定器を参照する。この推定器は `habitat_bus` に合成された音から聴こえた打音だけを入力とし、音の裏付けが得られたときに拍・細分・小節の三層を立ち上げる。

場面全体にかかる二つの初期設定がこの拍節の地形を整える。いずれも発音を直接予約するものではない。

- `temporal_basin(min_hz, max_hz)` — 好まれるテンポ帯を Hz で指定する。その中心（既定 `2` Hz）が `metric()` の Voice と Flora の初期速度になり、`meter_stability()` に応じて創発する拍を引き寄せる。`entrained()` と `flow()` はそれぞれの `intrinsic_rate()` を保つ。
- `meter_stability(value)` — 引き込みの深さ（`0..1`、既定 `0`）。値を上げるほど実際の周期性が拍として定着しやすくなり、曖昧なテンポが `temporal_basin()` の中心へ寄りやすくなる。無音や非周期ノイズから架空の拍を作り出すことはない。

GUI には、モデル化した聴き手が提示音から読んだ、もう一つの拍が出る。聴き手も同じ二つの設定を使う。打音が偶然に並んだときの確信度を超えるまで、拍は表示しない。

### 研究用制御

- **`temporal_meter_t2 = true`**（研究ビルド専用、`config.toml` 最上位キー、既定 `false`。通常のビルドはこのキーがあると設定を読み込めない） — オンセットピークではなく、解析バスの連続フィルタバンク出力から直接反復を推定する。
- **`scaffold_off()`、`scaffold_shared(hz)`、`scaffold_scrambled(hz, seed)`** — 比較実験のために外部基準パルスを与える足場であり、通常の作曲では用いない。
- **`syncopate(w)`**（研究ビルド専用、終わりを定めない演奏では `observe_felt_beat()` を併用） — `metric()` の Voice で拍の確信度に応じた半拍送り・省略を検証するための制御。

旋律記憶、局所フレーズ境界、和声リズム、終結の表情については [音楽記憶と形式](memory_and_form.md) を参照。

この章に対応するサンプルは、`samples/07_heartbeat.rhai`（`metric()`）、`samples/08_murmuration.rhai`（`entrained()`）、`samples/09_flow.rhai`（`flow()`）である。
