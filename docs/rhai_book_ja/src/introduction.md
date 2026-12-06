# はじめに

[English](/docs/rhai/)

Conchordal は生成作曲のための音響心理楽器である。Rhai はそのためのシナリオ言語であり、個々の音符を時刻表のように並べるのではなく、楽器の生態系を方向づける役割を担う。中心にある考え方は、知覚的な協和の場と共有された拍節から成る **Habitat** を整え、その中へ住人たちを配置して、放射される音と聴き取った音だけから振る舞いを立ち上げることにある。

心理音響コアは住人の種類を閉じた集合として数えない。どの住人も共通の `place()`・出力経路・実行中更新・`release()` の契約で Habitat に参加する。現在の版では、生きた **Voice** を束ねる **Population** を楽器の Core 基盤として備え、さらに Experimental の作者規則として **Flora** と **Rain** を備える。配置されたすべての住人が実行時の **Community** を成す。和声は音響心理的な粗さと調和性から生まれ、リズムは Community 自身が放射する音だけから駆動される単一の拍節推定器によって立ち上がる。シナリオはシーケンサーではなく指揮の指示書である。

Conchordal 0.6.0 は、このモデルを直接試すためのアルファ版である。一般的な音楽制作ソフトウェアの用語に言い換えず、楽器自身の概念体系をそのまま記述している。

## 本書の構成

- **チュートリアル** — 最初の音を鳴らし、エディタ補完を整え、演奏・再現・分析までの一連の手順をたどる。
  [クイックスタート](tutorial/quick_start.md)、
  [エディタ設定（LSP）](tutorial/editor_setup.md)、
  [演奏](tutorial/observing.md)。
- **概念** — 共有の **Habitat** と現在実装されている住人たちを定義したうえで、生態学的フィードバック、音高評価、リズム、高次記憶と形式までを順に解説する。
  [Habitatと住人たち — 音で結びつく生態系](concepts/inhabitants.md)（
  [Population — 同一性を持つVoice群](concepts/voice_life.md)、
  [Flora — 帯域上の成長](concepts/flora.md)、
  [Rain — 打撃と共鳴体](concepts/rain.md)）、
  [VoiceとLandscape — 音と環境のフィードバック](concepts/ecological_loop.md)、
  [Consonance Field — 音高を評価する地形](concepts/consonance.md)、
  [リズム — 発音機会・行為・休止](concepts/rhythm.md)、
  [音楽記憶と形式](concepts/memory_and_form.md)、
  [出力経路とListenerTwin](concepts/routing.md)、
  [時間進行と構成](concepts/timeline.md)、
  [機構の根拠と作曲者の選択](concepts/evidence.md)。
- **リファレンス** — 自動生成される [APIリファレンス](reference/api.md) と、18本の [サンプル集](reference/samples.md) を収める。API は **Core API**、**Experimental**、**Mechanism Tuning**、**Research Controls** の四層に分かれている。まずは基本語彙と試聴中候補だけを使い、下位の層は作品が特定の調整を求めるときだけ参照すればよい。

本書に載せたすべての `rhai` コード例は、テストスイートで実際のスクリプトエンジンに対してコンパイル検証されており、現行の API と常に一致する。
