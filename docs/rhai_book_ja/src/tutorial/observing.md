# 演奏

[クイックスタート](quick_start.md) では最小のシナリオを実行した。本章では、リアルタイム楽器で演奏を開始・終了する操作、GUI なしでの実行、条件をそろえた再演、JSONL レポートの読み方、複数案の比較手順をまとめる。

## GUIで演奏する

リアルタイム楽器でシナリオを起動する。

```bash
cargo run --release -- samples/05_generations.rhai
```

シナリオがコンパイルされると GUI が開き、既定では自動的に演奏が始まる。スクリプトは大まかな時間構造を指示するだけである。`place()` が Population・Flora・Rain を導入し、`wait()` が時刻を進め、`section()` と `play()` が区間終了時に内部のすべての住人を解放する。その間、GUI の **Habitat** 表示が稼働中の住人たちと Landscape・ListenerTwin の循環をリアルタイムに映し出す。

進行バーはシナリオ上の現在時刻を示す。演奏中に右端の終了ボタンを押すか、ウィンドウを閉じるか、`Ctrl-C` を押すと停止する。このボタンは一時停止ではなく、GUI 上でスクリプトを書き換えることもできない。修正するときは一度終了し、Rhai ファイルを編集してから再起動する。

GUI を先に立ち上げて合図で開始したいときは `--wait-user-start` を付ける。準備ができたらスペースキーを押すか開始ボタンをクリックする。

```bash
cargo run --release -- samples/05_generations.rhai --wait-user-start
```

既定では演奏終了後も最終状態を確認できるよう GUI が残る。終了と同時にウィンドウを閉じたい場合は `--wait-user-exit=false` を指定する。

## GUIなしで演奏する

`--nogui` を付けると画面を出さずにすぐ演奏を始め、終了時にプロセスも終了する。既定の音声出力デバイスから音はそのまま鳴る。

```bash
cargo run --release -- samples/05_generations.rhai --nogui
```

音を出さずにシミュレーションやレポート生成だけを行いたいときに限り、`--play=false` を併用する。

```bash
cargo run --release -- samples/05_generations.rhai --nogui --play=false --report run.jsonl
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

最上位のサンプルは毎回異なるシードで起動する。同じ台本で乱数の初期条件をそろえるには、表示された値を `--seed` に渡す。

```bash
cargo run --release -- samples/05_generations.rhai --seed 3821650944810716341
```

オフラインで聴き比べるときは、レンダラーのビルド、台本、設定、シードをそろえる。楽器のサンプルレートは出力機器で決まり、部屋の指定を省くと48 kHzでは聴衆側の部屋が有効になり、ほかのレートでは直接音になる。`conchordal-render` はその条件でもう一度演奏してWAVを作る。なおスクリプト内に `seed(...)` を書くと常にコマンドライン引数より優先されるため、実行方法によらず結果を固定したい研究用スクリプトに限って使う。

## レポート

`--report` に出力先を指定すると、演奏中の出来事を JSONL 形式で記録できる。新規レポートには演奏中から書き込み、既存のレポート・プロファイル・オフラインWAVは成功時に置き換える。エラー時は元のファイルを保ち、途中までの出力を別に保存した場合はその場所を表示する。各出力には台本・設定とも別のファイルを指定する。置き換え時に新しいファイルを作るため、共有先では所有者やアクセス権が変わることがある。自分だけが使うディレクトリを選ぶ。

```bash
cargo run --release -- samples/05_generations.rhai --report run.jsonl
```

`--report` は `conchordal`（`--nogui` を含む）と `conchordal-render` の両方に対応する。レポートには演奏の解析値が入る。楽器は演奏の音声を保存しない。

`--report-spectral-history` を加えると、解析バスと提示バスの直近のスペクトルを0.1秒ごとに `spectral_history` として記録する。ファイルが数倍の大きさになることがあるため、この記録を読む解析をするときだけ指定する。

ファイルは1行が1件の記録であり、`type` 項目で種別を区別する。

- `meta` — 先頭に実効シード、エンジン版、サンプルレート、1回の解析で進むサンプル数（`hop_size`）、部屋モードと部屋名（無効時は `null`）を記録する。
- `scene_marker` — 演奏が実際に到達した `section("name", || { ... })` の開始時刻。途中で止めると、それより先の区間は記録に残らない。
- `performance_end` — 台本の演奏が終わった時刻を秒で示す `score_end_sec` と、台本の実行に失敗したかを示す `script_failed`。終了処理で加わる音の減衰や部屋の余韻は演奏時間に含めない。台本が表示した文字列は成否に影響しない。
- `spawn` / `respawn` / `death` — Voice の出生・再生成・死亡。出現周波数、親 Voice、設定寿命、エネルギー枯渇時刻、余韻を含む観測寿命、初期協和度、死亡時の位相同期度を含む。
- `onset` — Voice ごとの発音時刻、強度、周波数、位相同期、足場の状態。
- `population_step` — 再生成待ちの `alive_count: 0` を含む生存数、平均周波数、Consonance Field の評価値と水準、周波数エントロピー。
- `listener_state` — ListenerTwin の四つの知覚水準（`stability_level`、`nearby_improvement_level`、`static_pull_level`、`attention_level`）、拍・細分・小節の推定、解析遅延。
- `rhythm_observation` / `rhythm_summary` — 拍位相の秩序度、発音密度、発音間隔の規則性、バースト性。発音数と発音区間は Voice が対象で、区間や密度を定められないときは `null` となる。全体の集計には、観測期間（`observation_start_sec` から `observation_end_sec`）、Rain の打音数（`rain_impact_count`）、Flora の報告数（`flora_samples`）も記録する。
- `listener_confidence_summary` — 拍確信度の最大値と終盤の集計。
- `dcc_pressure` — ListenerTwin 由来の緊張圧力と DCC が加えた探索温度の上乗せ。
- `phonation_gate_open` — `phonate_when_viable()` の発音門が開いた時刻とその時点の協和度。
- `flora` — Flora の音域全体のバイオマスと資源、潜在的なピーク、レーンの誕生と退場。
- `rain_impact` — Rain の一滴ごとの標本位置、周波数、強さと、物体に当たった場合はその物体。`rain_field` には、各 Rain が音域内で読む場と物体の音高を1秒ごとに記録する。

以下は楽器内部のモデルを追うための記録で、ふだんの制作で読む必要はほとんどない。

- `habitat_sensation` — 解析バスの混合音の調和性と粗さ。鳴っている成分で平均し、聴こえる音がないときは `null` となる。
- `habituation` — 慣れの平均と最大値、慣れによる Consonance Field の評価値の低下量。`habituation_scan` には全帯域の値を1秒ごとに記録する。`rest_on_habituation()` か `respond_to_onsets()` を使う住人がいれば、`onset_habituation_scan` も加わる。
- `respond` — `respond_to_onsets()` が早めた Voice の音高提案。`span_gap` は `rest_on_habituation()` による休みと復帰を示す。
- `harmonic_rhythm` / `harmonic_voice` — `harmonic_rhythm(N)` が定める共通の機会と、対象の Voice がそこで取った動作。
- `participation_context` / `participation_outcome` — `entrained()` と `flow()` の Voice が発音前後に予測した帯域エネルギーと、実際の観測値。`local_prediction_match` と `local_prediction_error` はその予測の採点、`estimator_status` は数値計算の失敗で止まった予測器の数を示す。
- `listener_contour` — 提示音から聴き取った音高のまとまりと途切れ、音高の動きがどれほど予期されていたか。
- `spectral_history` — 各バスの直近のスペクトルを八つの時間差で示した値。`--report-spectral-history` を指定したときだけ記録する。
- `hop_timing` — 解析の1区切り（`hop_size` 標本）ごとの処理時間と、その制限時間。

研究ビルドでは、有効にした機能の記録がさらに加わる。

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

`trial` は実行に使う台本を `scores/` に保存する。一部の演奏が失敗しても記録は残る。すべて失敗したときは異常終了する。一度も成功しなかった案は選べない。実名で選ぶには `decide DIR --variant NAME --note TEXT` を使う。匿名で選ぶには、試聴時に表示された識別子を使い、`decide DIR --audition ID --pick A --note TEXT` とする。

`trial` は演奏を一つ書き出すたびに、結果を1行で表示して記録に加える。`Ctrl-C` で中断しても、書き出し済みの演奏は残り、そのまま試聴できる。同じコマンドをもう一度実行すると、残りを書き出して集計を作る。台本、設定、レンダラー、演奏の一覧のどれかが変わっていれば、続行せずにエラーで終わる。再開すると記録が変わるため、中断中に作った匿名試聴から採択するには、試聴をやり直す。

試行記録の第2版では、WAV とレポートの `SHA-256` を保存し、試聴の準備時と採択時に両方を照合する。匿名試聴には独立したコピーを使い、その内容も照合する。採択時には保存した台本と設定も確認する。旧形式の試行を聴き直したり新たに採択したりするには、別のディレクトリで試行をやり直す。

試聴では絞り込んだ後、各案で同じ実効シードの演奏を一度だけ流す。`diff` は共通の実効シード数を表示し、比較するシードがそろわない場合はその旨を示す。各列は案ごとに成功した実効シードの重複を除いて集計する。`identity` は台本内のシード指定と同じ組の繰り返しを示す。

### 「Line」の苔を聴き比べる

`samples/demo/line-moss-response.rhai` を `line-off.rhai` にコピーし、苔の `respond_to_onsets(16)` だけを `respond_to_onsets(0)` に変える。リポジトリのルートで、同じ48 kHzの設定を使って両方を演奏する。冒頭の Voice が18秒で退き、別の Voice が30秒で入る。その前後で苔の鳴り方を聴き比べる。61 秒から 73 秒にも同じ長さの空白がある。比較用の演奏を書き出した後、`audition DIR --section absence --occurrence 2` で二度目の空白だけを聴ける。試聴は次の目印か台本の演奏終了のうち早い方で止まる。`--len` で短くできる。余韻を聴くには、WAV の範囲内で開始時刻を秒で `--from` に指定する。

```bash
cargo run --release --bin conchordal-render -- samples/demo/line-moss-response.rhai --seed 21 -o line-on.wav
cargo run --release --bin conchordal-render -- line-off.rhai --seed 21 -o line-off.wav
```

## GUI

GUI は実行中の Landscape と ListenerTwin の状態をリアルタイムに可視化する。レポートは聴取中に気になった変化を演奏後に数値で振り返るための記録である。
