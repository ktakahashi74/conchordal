# 時間進行と構成

シナリオは音声標本を一つずつ並べるものではない。スクリプト上の現在時刻を進め、その時刻に構成員を配置し、いつ更新し、いつ解放するかを記述する。

## `place`、`wait`、`flush`

`place()` は現在のスクリプト時刻に `Population`、`Flora`、`Rain` を即座に配置し、操作用の参照を返す。`wait(seconds)` は保留中の実行中更新を発行してから時刻を進める。`flush()` は時刻を進めずに保留中の更新だけを発行する。

同じ時刻でも、評価の設定と配置の順序で結果が変わる。たとえば、`set_harmonicity_preference(0)` の後に置く音は新しい評価を使い、その前に置いた音は変更前の評価を使う。

```rhai
let spec = harmonic()
    .amp(0.04)
    .brightness(0.35)
    .sustain();

let population = place(spec, consonance(220.0).count(3));
population.amp(0.025); // Live update at the current script time.
flush();               // Emit it without moving time.
wait(2.0);             // Advance two seconds.
release(population);
```

## `release`、`section`、`play`

`release(handle)` は `Population`、`Flora`、`Rain` を閉じ、リリース包絡線またはフェードへ移す。配列を渡す `release([a, b])` は列挙順にすべてを解放する。

`section(name, callback)` と `play(callback, ...)` は区間を作り、コールバック終了時に保留中の更新を発行したうえで、その内部で配置されたすべての対象を自動解放する。形式の区切り（レポートに `scene_marker` として記録される）には `section()` を、引数を取って再利用したい身振りには `play()` を使う。

```rhai
let gesture = |root_hz, duration_sec| {
    place(
        harmonic().amp(0.035).sustain(),
        consonance(root_hz).peak().count(3)
    );
    wait(duration_sec);
};

section("two gestures", || {
    play(gesture, 110.0, 2.0);
    play(gesture, 165.0, 2.0);
});
```

## 段階的な数値変化（ランプ）

`ramp(from, to, over)` は `over` 秒かけて `from` から `to` へ段階的に変化する `Ramp` を作る（既定は線形補間・`1.0` 秒刻み。`.exp()`、`.linear()`、`.step(seconds)` を連結できる）。配置済みの `Population`、`Flora`、`Rain` の実行中数値メソッドへ渡せる。ただし Population の `glide()` の時間と、`unison()` などの個数は単独の数値だけを受け付ける。

```rhai
let field = place(
    flora().amp(0.03).fade(4.0),
    random(110.0, 880.0)
);
let shower = place(
    rain().amp(0.015).rate(0.5).fade(2.0),
    consonance(150.0, 2000.0)
);
shower.rate(ramp(0.5, 4.0, 8.0).exp());
field.amp(ramp(0.03, 0.05, 8.0).step(2.0));
wait(8.0);
release([field, shower]);
wait(2.0);
```

各段階は有限・無限いずれのシナリオでも `wait()` の進行に合わせて展開される。同じ項目への後続の数値更新、`release()`、区間終了のいずれかが起きると残りの段階は取り消される。`parallel()` の分岐で上書きしても、その時刻より前の変化は残る。指定時間が刻み幅で割り切れないときは最後の間隔が短くなる。たとえば、既定の刻み幅で 0.25 秒の変化を指定すると、0.25 秒後に一度だけ更新される。

## 並列な時間軸

`parallel([callbacks])` は現在時刻から複数の時間軸を分岐させ、最も長い分岐が終わった時刻へ本線の現在時刻を進める。各分岐も独立した区間であり、終了時に内部で配置した対象を自動解放する。

複数の分岐から同じ対象を操作すると、時刻順に反映される。たとえば、一方が 0.30 秒に解放し、他方が 0.10 秒に更新する場合、分岐をどちらから書いても 0.10 秒の更新は残る。最初の解放より後の操作は破棄される。

```rhai
section("overlap", || {
    parallel([
        || {
            place(sine().amp(0.05).sustain(), at(220.0));
            wait(3.0);
        },
        || {
            wait(1.0);
            place(harmonic().amp(0.03).sustain(), at(330.0));
            wait(1.0);
        }
    ]);
});
```

## 場面全体の設定と時刻付きの変更

グローバル関数は命名で適用タイミングが分かれる。

`listener_profile()`、`remember_pitch_set()`、三つの和声支持選好、調的文脈と時間的和声関係の指定・観測宣言には、`--features research` でのビルドが必要である。

- **場面全体の初期設定**（接頭辞なし） — `seed()`、`output_gain()`、`room()`、`meter_stability()`、`temporal_basin()`、`harmonic_rhythm()`、`listener_profile()`、`remember_pitch_set()`、`control_update_mode()`、`temporal_mode()`、`scaffold_*()`。有限シナリオでは最後の宣言が曲全体に効き、終わりを定めないシナリオでは最初の `wait()` より前に書く。
- **現在時刻から効く変更**（`set_*` と `follow_harmonic_*`） — `set_roughness_aversion()`、`set_harmonicity_preference()`、`set_pitch_objective()`、`set_global_coupling()`、`set_support_focus_preference()`、`set_support_conflict_preference()`、`set_related_novelty_preference()`、`follow_harmonic_relations()`、`follow_harmonic_continuation()`。

## 部屋の響きと空間座標

`room(mode)` または `room(mode, kind)` で曲全体の音響空間を選ぶ。

- `"off"` — 残響なしのモノラル直接音。
- `"presentation"`（48 kHz での既定） — 聴き手側へステレオ反射音を加え、生態系は直接音のまま聴く。
- `"both"`（48 kHz の有限作品） — 解析バス側にも反射音を含め、生態系自身が響きの中で応答する。

選べる測定済みの部屋（`kind`）は `"maes_howe"`（石室、残響約 0.5 秒）、`"st_andrews_lyddington"`（村の教会、約 1.3 秒）、`"r1_reactor_hall"`（コンクリートホール、約 5 秒）、`"york_minster"`（大聖堂、約 7 秒、既定）の四つである。

### 空間座標（`site`）

有限作品のオフライン書き出し（`conchordal-render`）では、Placement にメートル単位の座標 `.site(x, y)` を付けられる。聴き手と共有観測点は `(0, 0)` にあり、座標を省略した配置は `(0, 12)` になる。直接音は距離に反比例して減衰する（下限 1 m）ため、配置位置を変えることで `"both"` における直接音と残響の比率や、どの構成員どうしが強く聴き合うかを設計できる。

```rhai
room("both");
let moss = place(flora().respond_to_onsets(2), random(200, 1000).site(12, 0));
let line = place(sine().sustain(), at(500).site(-12, 0));
wait(4);
```

## 場面全体の再生音量

`output_gain(db)` は作品全体へ dB 単位の再生利得（既定 `0`、`[audio].output_gain_db` に加算）を出力リミッター直前で掛ける。影響するのはスピーカーと WAV 出力だけであり、聴覚解析・生態系・ListenerTwin・レポートは利得前の音を読む。生態系への影響を変えたいときは各構成員の `amp()` を使う。

```rhai
output_gain(3.0);
play(|| {
    place(sine().amp(0.04).sustain(), at(220.0));
    wait(2.0);
});
```

## 終わりを定めない演奏（`endless`）

最初の配置や `wait()` より前の最上位で `endless()` を一度だけ呼ぶと、終了時刻を定めない演奏になる。スクリプトが末尾まで走り終えても Community は鳴り続け、GUI の終了ボタン、`Ctrl-C`（緩やかな解放）、または `--duration <sec>`（`conchordal-render`・`--compile-only`・`--report`・`--profile` では必須）で終了する。

```rhai
endless();
loop {
    section("breath", || {
        let p = place(sine().sustain(), at(220));
        wait(4);
    });
    wait(2);
}
```

`endless()` のないスクリプトは、末尾まで評価してから鳴り始める。終わらないループがあると、その位置を示すエラーになる。`--duration` を付けた場合はその時刻までを演奏し、ループは警告として示す。

`endless()` を使うときは次の四点を守る。

1. 場面全体の初期設定（`seed`、`output_gain`、`room`、`meter_stability`、`temporal_basin`、`harmonic_rhythm`、`listener_profile` など）は、時刻を進める最初の `wait()` より前に宣言する。
2. 無限ループ内では必ず `wait()` で時刻を進め、繰り返し配置する対象は明示的に `release()` するか `section()` / `play()` で囲んで解放する。Voice がすべて死亡した Population も、解放するまでは残る。
3. `parallel()` は使えない。また実行中に自己除外を使う可能性がある Population は、配置前の `PopulationSpec` で `leave_self_out(true)` を有効にしておく。
4. 長期観測器を使う場合は、最初の `wait()` より前に予約宣言（`observe_tonal_context()`、`observe_harmonic_relations(max_sources)`、研究用の `observe_felt_beat()`）を置く。

演奏が始まったあとでスクリプトがエラーになると、`パス:行:列: メッセージ` の形で端末と GUI に表示する。楽器はスクリプトなしで演奏を続け、終了時にエラーの終了コードを返す。`conchordal-render` はその時点で止まって失敗し、既存の WAV は元のまま残る。レンダリング中に `Ctrl-C` を一度押すと、曲を早めに解放して書き終える。もう一度押すとレンダリングを中止し、この場合も既存の WAV は残る。

## 決定性とサンドボックス

すべてのシナリオではファイル読み込み、`eval`、`sleep`、実時計の取得が無効化されており、演奏結果はスクリプト・設定ファイル・シードだけで定まる。標準の `print` と `debug` は診断出力としてそのまま使える。

この章に対応するサンプルは、`samples/10_autumn_cycle.rhai`（`play()`）と `samples/11_emergence_and_resolution.rhai`（実行中の更新で形を作る一つの区間）である。`room()` と `ramp()` は `samples/demo/` の曲が使う。
