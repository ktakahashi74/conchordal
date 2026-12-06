# 演奏

[クイックスタート](quick_start.md) では最小のシナリオを実行した。本章では、リアルタイム楽器で演奏を開始・終了する操作、GUI なしでの実行、同じ演奏の再現、JSONL レポートの読み方、複数案の比較手順をまとめる。

## GUIで演奏する

リアルタイム楽器でシナリオを起動する。

```bash
cargo run --release -- samples/10_generations.rhai
```

シナリオがコンパイルされると GUI が開き、既定では自動的に演奏が始まる。スクリプトは大まかな時間構造を指示するだけである。`place()` が Population・Flora・Rain を導入し、`wait()` が時刻を進め、`section()` と `play()` が区間終了時に内部のすべての住人を解放する。その間、GUI の **Habitat** 表示が稼働中の住人たちと Landscape・ListenerTwin の循環をリアルタイムに映し出す。

進行バーはシナリオ上の現在時刻を示す。演奏中に右端の終了ボタンを押すか、ウィンドウを閉じるか、`Ctrl-C` を押すと停止する。このボタンは一時停止ではなく、GUI 上でスクリプトを書き換えることもできない。修正するときは一度終了し、Rhai ファイルを編集してから再起動する。

GUI を先に立ち上げて合図で開始したいときは `--wait-user-start` を付ける。準備ができたらスペースキーを押すか開始ボタンをクリックする。

```bash
cargo run --release -- samples/10_generations.rhai --wait-user-start
```

既定では演奏終了後も最終状態を確認できるよう GUI が残る。終了と同時にウィンドウを閉じたい場合は `--wait-user-exit=false` を指定する。

## GUIなしで演奏する

`--nogui` を付けると画面を出さずにすぐ演奏を始め、終了時にプロセスも終了する。既定の音声出力デバイスから音はそのまま鳴る。

```bash
cargo run --release -- samples/10_generations.rhai --nogui
```

音を出さずにシミュレーションやレポート生成だけを行いたいときに限り、`--play=false` を併用する。

```bash
cargo run --release -- samples/10_generations.rhai --nogui --play=false --report run.jsonl
```

`--nogui` では開始待ち・終了待ちがいずれも無効になる。オフラインでの WAV 書き出しは別バイナリ `conchordal-render` が担い、リアルタイム楽器である `conchordal` 自体は音声を記録しない。

## 聴く・確かめる・修正する

シナリオはどの Population をいつ配置し、どんな方針で振る舞わせるかを定めるが、実際の音高、拍同期、生存、再生成の細部までは固定しない。それらは変化し続ける Landscape との相互作用から生まれる。したがって制作は「実行して聴く → 必要ならレポートで確かめる → スクリプトを直す → 再実行する」という反復で進める。

楽器である `conchordal` は、どのビルド設定でも音声をディスクへ書き出さない。演奏は鳴り終えると楽器内に残らない一過的な出来事（ephemeral）として設計されている。

## 演奏を再現する

実行ごとに乱数シードが標準出力へ表示される。

```text
scenario seed: 3821650944810716341 (replay with --seed 3821650944810716341)
```

最上位のサンプルは毎回異なるシードで起動し、生態系の揺らぎそのものを示す。気に入った演奏をもう一度再現したいときは、表示された値を `--seed` に渡す。

```bash
cargo run --release -- samples/10_generations.rhai --seed 3821650944810716341
```

`conchordal-render` でも同じ `--seed` を使えば、その演奏を WAV として書き出せる。なおスクリプト内に `seed(...)` を書くと常にコマンドライン引数より優先されるため、実行方法によらず結果を固定したい研究用スクリプトに限って使う。

## レポート

`--report` に出力先を指定すると、演奏中の出来事を JSONL 形式で記録できる。

```bash
cargo run --release -- samples/10_generations.rhai --report run.jsonl
```

`--report` は `conchordal`（`--nogui` を含む）と `conchordal-render` の両方に対応する。1行が1件の記録であり、`type` 項目で種別を区別する。

- `meta` — 先頭に書かれる有効なシード値。
- `scene_marker` — 各 `section("name", || { ... })` の開始時刻。後続の記録を区間ごとにまとめる基準になる。
- `spawn` / `respawn` / `death` — Voice の出生・再生成・死亡。出現周波数、親 Voice、設定寿命、エネルギー枯渇時刻、余韻を含む観測寿命、初期協和度、死亡時の位相同期度を含む。
- `onset` — Voice ごとの発音時刻、強度、周波数、位相同期、足場の状態。
- `population_step` — 再生成待ちの `alive_count: 0` を含む生存数、平均周波数、Consonance Field の評価値と水準、周波数エントロピー。
- `listener_state` — ListenerTwin の四つの知覚水準（安定性・解決可能性・緊張・注意）、拍・細分・小節の推定、解析遅延。
- `rhythm_observation` / `rhythm_summary` — 拍位相の秩序度、発音密度、発音間隔の規則性、バースト性。
- `listener_confidence_summary` — 拍確信度の最大値と終盤の集計。
- `dcc_pressure` — ListenerTwin 由来の緊張圧力と DCC が加えた探索温度の上乗せ。
- `phonation_gate_open` — `phonate_when_viable()` の発音門が開いた時刻とその時点の協和度。

## レポートを読む

単純な JSONL なので、`jq` などの汎用ツールで問いに合わせた抽出ができる。たとえば全死亡記録から寿命と初期協和度を取り出す例は次のとおりである。

```bash
jq -c 'select(.type == "death")
       | {time_sec, population_id, configured_endurance_sec,
          energy_depletion_sec, lifetime_sec, first_k_mean}' run.jsonl
```

これを `scene_marker` の時刻で区切れば、「第4区間で枯渇したか、そのときの協和度はいくつか」を直接確認できる。

## `conchordal-atelier` で改訂を比較する

複数シードをまたいでシナリオ改訂を比較するときは、オフライン専用ツール `conchordal-atelier` を使う（リアルタイム楽器の無記録原則には触れない）。

- `identity` — 二つのスクリプトを指定シードで書き出し、全 PCM 標本がビット一致するかを検証する。
- `trial` — 複数の変種を指定シード群で書き出し、ピーク音量・世代交代・区間別指標を集計する。
- `audition --blind` — `mpv` で順序を無作為化してブラインド試聴し、`reveal` で対応を開示、`diff` で差分を比較、`decide` でハッシュ付き記録を残す。

```bash
cargo run --release --bin conchordal-atelier -- \
    identity --seeds 1,2 before.rhai after.rhai
```

## GUI

GUI は実行中の Landscape と ListenerTwin の状態をリアルタイムに可視化する。レポートは聴取中に気になった変化を演奏後に数値で振り返るための記録である。
