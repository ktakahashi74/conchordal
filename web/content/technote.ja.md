+++
title = "Technical Note: Conchordal の物理"
description = "Conchordal 生態系を駆動する心理音響アルゴリズム、対数周波数信号処理、および人工生命力学の数理的解説。"
template = "page.html"
[extra]
author = "Koichi Takahashi"
last_updated = "2026-12-22"
source_version = "0.6.0"
revision_scope = "聴こえた打音で動く単一の拍節推定器、直接 MeterState、VoiceLife・TonePool・Voice 実行部の構成、Rain および音響空間モデル、NSGT に代わるフィルタバンクのパワー、分割畳み込みの部屋への同期と現在形記述への再構成"
+++

# 1. 導入：バイオアコースティック・パラダイム

Conchordal は、記号操作を前提とする従来の生成音楽や計算機音響とは異なる立場に立つ。量子化された音高格子（MIDI や平均律）や離散化された時間格子（BPM や小節線）の代わりに、人間の聴覚知覚に根ざした連続シミュレーションとして動作する。音楽構造は抽象的な記号配列の産物ではなく、音響環境における生存と適応から創発する現象として扱われる。

本テクニカルノートは、現在のシステムで実際に稼働している仕組みを、数理・信号処理・生態系力学の筋道に沿って記述する。心理音響学の原理——臨界帯域干渉、仮想ピッチ融合、神経振動による拍知覚——を、自律的な音響住人たちの生態系へどのように統合しているかを詳述する。この環境では、Voice・Flora・Rain のすべてが放射音とそこから導かれる共有知覚地形のみを通じて相互作用する。

本文は Manifesto の二つの知覚軸に対応する四つの柱に沿って構成する。

1. **心理音響座標系**（§2）：線形 Hz や離散音高番号に代わる `Log2Space` と ERB 尺度。
2. **周波数軸——聴覚ランドスケープ**（§3）：実音から粗さ（$R$）、調波性（$H$）、協和性（$C$）、順応減衰、調波支持を導く因果 DSP パイプライン。
3. **時間軸——創発する拍節**（§4）：生息環境で聴こえた打音のみから拍と階層的な拍節構造を推定する単一の拍節推定器（`MeterNetwork`）と `MeterState`。
4. **ライフエンジン**（§5）：Voice・Flora・Rain の挙動と合成、および任意有効化できる認知記憶・形式層。

各機構はその根拠に応じて**原理**（既定で働く聴覚・心理音響モデル）、**候補**（公開済みの形式仮説を任意軸として採用したもの）、**作者規則**（楽器のために設計した作曲・生態規則）に区分する。設計判断の経緯、数値登録、検証記録はリポジトリの設計台帳（[`docs/design-notes/technote-ledger.ja.md`](https://github.com/ktakahashi74/conchordal/blob/main/docs/design-notes/technote-ledger.ja.md)）に集約する。

# 2. 心理音響座標系

人間の音高知覚は対数的であり、音程は周波数の差ではなく比によって決まる。Conchordal はすべてのスペクトル解析、カーネル投影、生態系内の移動を、蝸牛のトノトピーに対応した対数座標系 `Log2Space` 上で統一的に扱う。

## 2.1 `Log2Space` の定義

`Log2Space` は物理周波数 $f$（Hz）を対数音高座標 $l$（オクターブ単位）へ写像し、逆変換で合成周波数へ戻す。

$$ l(f) = \log_2(f), \qquad f(l) = 2^l $$

座標の増分 $1.0$ が厳密に 1 オクターブに対応する。空間は分解能パラメータ `bins_per_oct`（$B$、標準は $48$ または $96$）によって等間隔 $\Delta l = 1/B$ に離散化される。周波数範囲 $[f_{\min}, f_{\max}]$ に対するビン数 $N$ は次式で決まる。

$$ N = \left\lfloor \frac{\log_2(f_{\max}) - \log_2(f_{\min})}{\Delta l} \right\rfloor + 1 $$

各ビンの中心座標 `centers_log2`（$l_i = \log_2(f_{\min}) + i\,\Delta l$）と中心周波数 `centers_hz`（$f_i = 2^{l_i}$）を事前計算し、内側ループでの対数・冪乗演算を排する。外部へ公開されるすべての地形配列（`_scan`）は `Log2Space` のビン数に厳密整合し、対数座標からの補間で参照する。

## 2.2 定 $Q$ 帯域特性

`Log2Space` 上では第 $i$ ビンの帯域幅 $\Delta f_i$ が中心周波数 $f_i$ に比例し、全帯域で定 $Q$（$Q = f/\Delta f$ 一定）となる。この幾何は調波テンプレートのオクターブ不変性に適する。一方、因果聴覚フロントエンド（§3.1）の周波数選択性は出力ビン幅ではなく ERB 帯域幅によって決まる。

## 2.3 等価矩形帯域幅（ERB）尺度

基底膜の臨界帯域は低域において純粋な対数尺度より広い。感覚的粗さの評価には Glasberg & Moore (1990) による ERB 尺度（`core/erb.rs`）を用いる。

$$ E(f) = 21.4 \log_{10}(0.00437 f + 1), \qquad \mathrm{BW}_{\mathrm{ERB}}(f) = 24.7(0.00437 f + 1) $$

システムは音高と調波テンプレートを担う `Log2Space` と、臨界帯域干渉を担う ERB 領域という二重表現を並行して保持する。

# 3. 周波数軸：聴覚ランドスケープ

協和性は二つの独立した聴覚知覚の統合として生じる。**感覚的不協和（粗さ）**はボトムアップ感覚であり、同一臨界帯域内に近接した部分音同士が基底膜上で干渉し、約 $1/4$ 臨界帯域付近で極大となるうなり・ざらつきを生む（Plomp & Levelt）。**音調融合（調波性）**は構造知覚であり、聴覚脳幹の位相同期テンプレートが倍音関係にある部分音群を単一の実基音または仮想基音へと束ねる（Stumpf、Terhardt）。

Conchordal はこれら両者を自身の放射音から連続的に計算し、共有スカラー場である **Landscape** へ格納する。各住人は他個体と直接対話せず共有場のみを参照するため、計算量は個体数 $N$ に対し $O(N^2)$ ではなく $O(N)$ で推移する。

## 3.1 因果聴覚解析

`AuditoryFrontEnd`（`core/auditory_frontend.rs`）は実 PCM を `Log2Space` 整合の主観強度密度へ変換する。生息環境バスの生態解析、提示バスの `ListenerTwin` 解析、さらに自己除外時の `mix − own` 差分 PCM のいずれも同一の因果フロントエンドを通る。

### 3.1.1 フィルタバンクとホップ統計量

各チャンネルは正の極角と中心周波数 $f_c$ における単位利得を持つ複素 1 次極フィルタの 4 段縦続で構成し、帯域幅を次式で与える。

$$ b_c = \frac{1}{4}\cdot 1.0186\left(24.7 + \frac{f_c}{9.265}\right)\,\mathrm{Hz} $$

中心周波数は $1000\,\mathrm{Hz}$ を基準とする LTFAT ERB 番号尺度 $e(f) = 9.2645\ln(1 + 0.00437f)$ 上に $0.1875$ 間隔で配置する。$48\,\mathrm{kHz}$ 動作時の解析格子は約 $20.0\,\mathrm{Hz}$ から $12.45\,\mathrm{kHz}$（ISO 226 等ラウドネス基準が定義される上限）までを覆い、両端の $0.375$ ERB 余白を含めて計 $198$ チャンネル（$14.57\,\mathrm{Hz}\text{–}12.89\,\mathrm{kHz}$）を構成する。自律移動する Voice の音高探索範囲は $30.0\,\mathrm{Hz}\text{–}8000\,\mathrm{Hz}$ である。

長さ $N$ サンプルの各ホップで、チャンネル $c$ はエネルギー $E_h = \sum |z[n]|^2$ と 1 サンプル遅延複素相関 $S_h = \sum z[n]\overline{z[n-1]}$ を集計し、帯域幅に応じた長さ $n_c = \max\!\big(1, \lceil f_s / (N\cdot 0.75\,\mathrm{ERB}(f_c))\rceil\big)$ ホップの移動平均窓に保持する。再割当周波数 $\hat f_c$ と実平均二乗パワー $d_c$ は同一の複素相関から算出する。

$$ \hat f_c = \frac{f_s}{2\pi}\arg\sum_h S_h, \qquad d_c = \frac{2\left|\sum_h S_h\right|}{n_c N\,G(\hat f_c)}, \qquad G(f) = \sum_j |H_j(f)|^2 $$

ここで $G(f)$ は事前計算したフィルタバンク被覆関数である。非干渉雑音では $\sum S_h \to 0$ となるため、偽の調波ピークが抑えられる。

### 3.1.2 臨界帯域重み付けと主観強度密度

再割当パワーは 4 乗 ERB カーネルにより局所臨界帯域文脈 $P_{\mathrm{cb}}(x)$ を形成する（実装では $\pm 4$ ERB 内の $1/32$ ERB バケット上で 6 次モーメント展開を行う）。

$$ P_{\mathrm{cb}}(x) = \sum_j d_j \left[1 + \left(\frac{x_j - x}{1.0186\,\mathrm{ERB}(x)}\right)^2\right]^{-4} $$

文脈パワー $P = \max(P_{\mathrm{cb}}, d)$ と補間 ERB セル幅 $du$ から、連続無音ゲート $\gamma = \max(0, 1 - 10^{-6}/(P/du))$ および A 特性利得 $A_w(x)$ を用いて圧縮質量を求める。

$$ m = \gamma\,\frac{d}{P}\left(\frac{A_w(x)\,P}{P_{\mathrm{ref}}}\right)^{\texttt{loudness\_exp}} $$

既定の指数は `loudness_exp = 0.23` である。質量は隣接する `Log2Space` ビンへ線形配分したのちセル幅で正規化し、時定数 `analysis.tau_ms`（既定 $10\,\mathrm{ms}$）のリーク平滑を通して `subjective_intensity` 密度を得る。この密度が粗さと調波性の共通入力となり、その全積分が `loudness_mass` である。

### 3.1.3 条件付きスペクトルパワーと `ListenerTwin`

物理パワーは同じ因果フィルタバンクから求め、レポート出力、Flora 資源解析、任意の時間観測タップなど、実際に参照する消費者がある場合にだけ射影する。スペクトル履歴はこれをレポート用に要約したものである。各チャネルの hop のエネルギーをそのチャネルの瞬時周波数 $f$ に置き、隣り合う二つの `Log2Space` ビンへ線形に配分して、そこでのバンクの二乗応答の和 $C(f)$ で割る。このため振幅 $A$ の正弦波は $A^2/2$ を与える。Voice と Flora の自己除外 H/R 観測器はこの射影を行わない。誕生から自身の PCM が無音の自己除外観測器はストリームの入力と同じ音を聴いているので、入力が初めて食い違う hop まではストリームの解析結果を読み、その後はストリームの状態の写しから単独で続ける。

ホップ $K$ のシミュレーションはホップ $K-1$ 終端で確定した解析結果を読む。入力途絶が生じるとフィルタ状態と移動窓を初期化し、既定解析窓（`window_samples`、$48\,\mathrm{kHz}$ で $16{,}384$ サンプル・$341.3\,\mathrm{ms}$）が再び満たされるまで公開を保留する。

提示バス側では並列スレッドが **`ListenerTwin`** を走らせ、聴衆が実際に聞く音から順応安定度、到達可能改善量、静的引力、聴覚顕著性を評価する。隣接ビンへ跨がる単一成分を二重計上しないよう、正の質量ビンは局所極大への登坂で連結成分にまとめ、各成分の総質量を極大ビンの場水準で重み付ける。あわせて提示混合音から 1 拍以内の優勢支持変化（不変・出現・下降・上昇・無音）を予測する受動的な到着スコア・条件付きエントロピー指標を可視化と記録に提供するが、この予測値が音生成を駆動することはない。直接認知結合（`[dcc]`）を有効にした場合に Voice の探索温度へ還流するのは提示由来の `static_pull_level` のみである（§6.2）。

## 3.2 粗さ（$R$）：Plomp–Levelt モデル

### 3.2.1 干渉カーネル

`core/roughness_kernel.rs` は ERB 距離 $\Delta z$ だけ離れた 2 部分音間の干渉カーネル $K_{\mathrm{rough}}(\Delta z)$ を定義する。正規化距離 $u = |\Delta z|/\kappa$ に対する Sethares 型指数差核、方向性マスキング非対称項 $A(\Delta z)$、中心抑制くぼみ $M(\Delta z)$、および任意の神経ガウス項 $N(\Delta z)$ を組み合わせる。

$$ S(\Delta z) = G\,\max\!\big(0,\, e^{-bu} - e^{-cu}\big)\,A(\Delta z) $$

$$ M(\Delta z) = \left(1 - e^{-\Delta z^2 / (2\sigma_{\mathrm{sup}}^2)}\right)^p, \qquad N(\Delta z) = e^{-\Delta z^2 / (2\sigma_n^2)} $$

$$ K_{\mathrm{rough}}(\Delta z) = (1 - w_n)\,S(\Delta z)M(\Delta z) + w_n N(\Delta z) $$

既定の $w_n = 0$ は $0.25\,\mathrm{ERB}$ 付近に極大を持つ蝸牛 Sethares 経路を選び、$M(0) = 0$ により孤立純音の自己粗さを消去する。

### 3.2.2 ERB 領域畳み込み

全ビン対の $O(N^2)$ 計算を避けるため、`Log2Space` 上の主観強度密度を等間隔 ERB 格子 $A(z)$ へ写像し、事前計算したカーネルとの 1 次元畳み込みとして $O(N)$ で粗さ形状を得る。

$$ R_{\mathrm{shape}}(z) = (A * K_{\mathrm{rough}})(z) = \int A(z - \tau)\,K_{\mathrm{rough}}(\tau)\,d\tau $$

### 3.2.3 生理的飽和写像

生の畳み込み結果 $R_{\mathrm{shape}}$ を基準粗さ $r_{\mathrm{ref,peak}}$・$r_{\mathrm{ref,total}}$ で無次元比 $x$ に正規化し、飽和肩パラメータ `roughness_k`（$k > 0$、既定 $(1/0.7) - 1 \approx 0.4286$）による区分連続写像で $R_{01} \in [0, 1]$ へ圧縮する。

$$
R_{01}(x; k) = \begin{cases}
0 & \text{if } x \le 0 \\
\dfrac{x}{1 + k} & \text{if } 0 < x < 1 \\
1 - \dfrac{k}{x + k} & \text{if } x \ge 1
\end{cases}
$$

$x < 1$ では線形感度を保ち、$x = 1$ で値 $1/(1+k)$ に連続接続し、$x \to \infty$ で滑らかに $1$ へ漸近する。`roughness_k` は感覚モデル側の定数であり、粗さをどれほど嫌うかという評価重みは §3.4 の作曲者制御で独立に設定する。

## 3.3 調波性（$H$）：兄弟投影（Sibling Projection）アルゴリズム

粗さが不協和な衝突を避けさせるのに対し、**調波性（$H$）**は対数周波数空間での仮想基音検出を近似して音調融合を促す。

周波数 $f$ のスペクトル成分は、その下倍音 $f/k$（$k = 1, 2, \dots, K$）に潜在的な基音の存在を示唆する。`Log2Space` 上では整数比が定数ビン差 $\log_2(k)$ となるため、2 段の投影で効率よく計算できる。

1. **下方投影（基音探索）**：各ビンが自身の上方倍音位置から減衰重み $k^{-\rho}$ で根拠を収集し、指数 $\gamma$ で圧縮する。

   $$ \mathrm{Roots}[i] = \left(\sum_{k=1}^{K} k^{-\rho}\,A\!\left[i + \log_2(k)\right]\right)^{\gamma} $$

2. **上方投影（調波共鳴）**：強い仮想基音が立つ位置からその自然倍音列へ安定性を射影し、係数 $w_{\mathrm{diag}}$ に応じて自己対角成分を差し引く。

   $$ H[i] = \max\!\left(0,\; \sum_{m=1}^{K} m^{-\rho}\,\mathrm{Roots}\!\left[i - \log_2(m)\right] - (1 - w_{\mathrm{diag}})\left(\sum_{k=1}^{K} k^{-2\rho}\right) A[i]\right) $$

必要に応じて時間微細構造（TFS）の絶対周波数上限ゲートを掛け、最大値正規化して $H_{01} \in [0, 1]$ を得る。

コード内に音程名は一切登場しないが、整数比テンプレート自体が重力井戸を彫り出す。たとえば $200\,\mathrm{Hz}$ に単音が鳴ると $100\,\mathrm{Hz}$（$f/2$）に強い仮想基音が立ち、そこから $300\,\mathrm{Hz}$（$3{:}2$、完全五度）と $500\,\mathrm{Hz}$（$5{:}2$、長十度）へ極大が投影されるため、他個体はスペクトル重なりのみから自然に開離長三和音へ収束する。

## 3.4 協和性の統合と調波支持

$H_{01}$ と $R_{01}$ は二層構造で協和性へ統合される。

**第 1 層——双線形協和カーネル：**

$$ C_{\mathrm{score}} = a\,H_{01} + b\,R_{01} + c\,H_{01}R_{01} + d $$

既定係数は $a = 1.0, b = -1.35, c = 1.0, d = 0.0$ である。$b < 0$ が粗さへの罰則を与え、$c > 0$ により高い調波融合が粗さの罰則を部分的に和らげる。感覚量 $H_{01}, R_{01}$ を変えずに評価だけを動かす作曲者制御が二つ用意されている。

- `set_roughness_aversion(w)`（既定 $1$、範囲 $[0, 100]$）：$b, c$ および密度係数 $\rho$ を $w$ 倍する（$\rho_{\mathrm{eff}} = \rho w$）。$w = 0$ では評価が粗さを無視する。
- `set_harmonicity_preference(w_H)`（既定 $1$、範囲 $[0, 100]$）：$a$ を $w_H$ 倍し、密度質量の調波項を $H_{01}^{w_H}$ とする（$0^0 = 1$）。

**第 2 層——各種表現（基底値と順応減衰後の実効値）：**

| 量 | 数式 | 値域 | 用途 |
| :--- | :--- | :--- | :--- |
| $C_{\mathrm{score}}$ | $aH_{01} + bR_{01} + cH_{01}R_{01} + d$ | $(-\infty, +\infty)$ | 基底双線形スコア |
| $C_{\mathrm{level01}}$ | $\sigma(\beta(C_{\mathrm{score}} - \theta))$ | $[0, 1]$ | 減衰前シグモイド水準（$\beta=2, \theta=0$） |
| $C_{\mathrm{density\_mass}}$ | $\max\!\big(0,\; H_{01}^{w_H}(1 - \rho_{\mathrm{eff}} R_{01})\big)$ | $[0, +\infty)$ | 減衰前の配置密度質量 |
| $C_{\mathrm{score}}^{\mathrm{eff}}$ | $\theta + (C_{\mathrm{score}} - \theta)(1 - h)$ | $(-\infty, +\infty)$ | 移動と予測が参照する実効スコア |
| $C_{\mathrm{level01}}^{\mathrm{eff}}$ | $\sigma(\beta(C_{\mathrm{score}}^{\mathrm{eff}} - \theta))$ | $[0, 1]$ | 代謝と聴取モデルが参照する実効水準 |
| $C_{\mathrm{density\_mass}}^{\mathrm{eff}}$ | $(1 - h)\,C_{\mathrm{density\_mass}}$ | $[0, +\infty)$ | 局所配置が参照する実効質量 |

ここで $\sigma(x) = 1/(1 + e^{-x})$、$h \in [0, 1]$ は §3.5 の順応状態である。場配置（`SpawnStrategy::Field`）は指定周波数帯域を切り出し、占有済みビンを遮蔽したうえで局所正規化する（全質量ゼロ時は非占有域一様、さらに全占有時は帯域一様へフォールバックする）。研究ビルドでは、設定で `birth_surrogate = true` を選ぶと、対応する `Sine`・`Harmonic` レシピの誕生評価において単一点参照の代わりに単体身体密度モデルの ERB 重み付き積分を用いる。

### 参照依存の調波支持と時間的調波関係

点ごとの $C_{\mathrm{score}}$ に加え、候補身体が集合的な仮想基音支持分布 $r = A e$（$A$ は下方調波演算子、$e$ は聴取主観密度）をどう変形させるかを評価する二つの任意作者規則群がある。これらの生成規則は `--features research` でのみ使え、重みの既定値はいずれも $0$ である。ネイティブ版とブラウザー版の Harmony 表示は既定ビルドでも観測層を使う。

1. **瞬間支持評価**（`set_support_focus_preference`・`set_support_conflict_preference`・`set_related_novelty_preference`）：対数格子上の勾配 $g_C = \partial C/\partial e$（支持集中度）、$g_D = \partial D/\partial e$（テンプレート競合度）、および関連度 $k = Ke$ を公開し、身体の部分音 $(y_k, q_k)$ に対し次式を加える。

   $$ V_{\mathrm{body}}(f) = \sum_k q_k\big[w_C\,g_C(y_k) + w_D\,g_D(y_k)\big] + w_N\,\frac{4\sum_k k(y_k)\max(0,\,q_k - e(y_k))}{\left(\sum e + \sum q\right)^2} $$

   集中度と関連新規性については、発音・待機・維持・解放といった合法な行動選択肢も次回の意思決定窓にわたる局所軌道平均で比較する。
2. **時間的調波関係**（`follow_harmonic_relations`・`follow_harmonic_continuation`、符号付き重み $[-1, 1]$）：終わりを定めない楽曲では `observe_harmonic_relations(max_sources)` で観測を予約する。進行中の演奏からサンプル時刻付きで観測された音響支持と実際の描画イベントのみから反復遷移を学習する（固定調プロファイル、コード記号、外部コーパスは一切用いない）。候補予測は加法支持分布 $r' = r + \sum_k q_k a_{y_k}, p' = r'/\sum r'$ を組み、平方根支持埋め込み上で最大 $16$ 件の対応仮説を検索する。`relations` は移動先候補の相対評価を、`continuation` は現状維持・待機・誕生見送りの評価を担う。

## 3.5 ランドスケープ順応と個体適応

協和な場所は無尽蔵ではない。既定で有効な `[psychoacoustics.habituation]` により、`HabituationField` は生息環境と提示側の双方にビンごとの減衰状態 $h_i \in [0, 1]$ を維持する。既定の `channel_p` 駆動では、実際に音が存在する場所ほど駆動が強まる。

$$ d_i^{\mathrm{raw}} = \frac{s_i}{\max_j s_j}, \qquad d_i = \frac{d_i^{\mathrm{raw}}}{d_i^{\mathrm{raw}} + r_{\mathrm{ref}}} $$

無音時は駆動ゼロである。設定により `root_projection`（$L_i P_i$、無音の調波関連帯域にも減衰を波及）や `channel_q`（候補部分音位置のチャンネル平均）へ切り替えることもできる。状態は上昇と回復で異なる時定数に従って緩和する。

$$ h_i(t + \Delta t) = a\,h_i(t) + (1 - a)\,d_i, \qquad a = e^{-\Delta t/\tau} $$

上昇時は $\tau_e = T_s/\ln 10$（`satiation_sec = 5.0`）、回復時は $\tau_r = T_r/\ln 10$（`recovery_sec = 8.0`）、半飽和定数は `ref_drive = 0.25` である。$h_i$ が高まるにつれ $C_{\mathrm{score}}^{\mathrm{eff}}$ は中立閾値 $\theta$ へ引き戻され、配置密度は $(1 - h_i)$ 倍に減衰する。Voice と `ListenerTwin` は実効場を読み、Flora の生長は固有の帯域資源消費と役割分担するため減衰前の基底場を読む（ただし Flora の放射音自体は共有順応を駆動する）。

共有順応とは別に、各 Voice の `AdaptationContext` は他個体の基音占有場に対する短期飽きと長期親近感を追跡し、音高探索スコアへ局所補正を加える。

# 4. 時間軸：創発する拍節

音楽時間は三つの知覚層に分かれる。**リズム**は実際に鳴るオンセット列の表層であり、**パルス（拍・タクトゥス）**は聴取者が足踏みを合わせる規則的脈動の推論であり、**拍節**はその拍を分割と小節へ入れ子に構造化した知覚であって、楽譜上の命令である拍子記号とは異なる。Conchordal は中央メトロノームを置かず、生態系自身の放射音から拍節を知覚し、その知覚が生態系の時間行動を引き込む閉ループを構成する。

## 4.1 単一の `MeterNetwork`

生息環境には**単一**の生成側拍節推定器 `MeterNetwork`（`core/meter.rs`）のみが存在し、生息環境バスの音から聴き取った打音のみを入力とする。内部コマンド由来のオンセット駆動や Flora 専用の二重の拍節推定器は存在しない。Voice・Flora・Rain のすべてがこの一つの `MeterNetwork` を共有し、`rhythm_role` は放射音の振幅強弱のみを通じて拍形成に寄与する。提示バス側には `ListenerTwin` 用の独立した別インスタンスが走り、作曲者が決めたテンポの範囲と安定度を同じように使う。

**打音の聴き取り。** `core/attack_listener.rs` は、30 Hz〜8 kHz に 1 ERB 間隔で並べた 1 ERB 幅の臨界帯域 32 本を、毎秒 200 回読む。帯域のパワー $P_b$ を Stevens のべき法則で大きさ $L_b$ に直し、聴こえていた大きさの跡 $M_b$ を、継時マスキングのように $\tau = 0.4\,\mathrm{s}$ で薄れさせる。

$$ L_b = \left(\frac{P_b}{P_0} + 1\right)^{0.3} - 1, \qquad s = \frac{\sum_{40\,\mathrm{ms}} \sum_b \left[L_b - M_b\right]_+}{\max\!\left(\sum_b M_b,\,1\right)}. $$

顕著性 $s$ は、聴こえている大きさのうち新しく加わった割合である。直前の打音から $60\,\mathrm{ms}$ 以上たち、$s$ が一度閾値の半分を下回ったあとで $0.15$ に達すると、打音とする。時刻は、大きさが増え始めた所に置く。これらの定数は工学的な値である。持続音とその揺れは大きさを増やさないので、打音に数えない。

**拍に合わせて動く。** Voice の音は指令より遅れて聴こえ、雨粒の群れは最初の粒から聴こえる。聴こえた拍そのものに合わせて動くと、拍と演奏が互いを追い、テンポが範囲の端まで流れる。そこで、生息環境の拍を読むものは全て、学習した先行量 $\lambda$ だけ進めた拍に合わせて動く。$\lambda$ は打音ごとに $0.3\,c\,e$ だけ直す。$c$ は拍の確信度、$e$ は拍から打音までの時間である（$|\lambda|, |e| \le 60\,\mathrm{ms}$）。

`MeterNetwork` は自律振動する強制 Hopf リミットサイクル振動子と音響反復照合を組み合わせる。オンセット検出の間、半径 $r$ と位相 $\varphi$ は次式で進む。

$$ \dot r = \alpha r + \beta r^3 + F_a\,g\,s(t)\cos\varphi, \qquad \dot\varphi = \omega $$

係数は $\alpha = 1, \beta = -1, F_a = 1, g = 1 + \mathrm{stability}$ であり、無入力時の極限軌道半径が $1$ となるため休符やシンコペーションを越えて脈動が持続する。

音響オンセット $j$ を検出すると、補正前の位相誤差 $\epsilon_j$ を計測し、直前誤差で周期 $T$ を、現在誤差で位相 $\varphi$ を更新する（Large & Jones 1999 の利得 $\eta_\varphi = 0.6, \eta_p = 0.1$）。

$$ T^+ = T^-\left(1 + \eta_p\,g\,\frac{\sin\epsilon_{j-1}}{2\pi}\right), \qquad \varphi^+ = \varphi^- - \eta_\varphi\,g\,\sin\epsilon_j $$

偶発的な過渡音に惑わされないよう、拍節推定器は $4.06\,\mathrm{s}$（$2 \times 2\,\mathrm{s} + 60\,\mathrm{ms}$）の検出オンセット履歴を保持する。許容窓 $w(p) = \min(0.2p, 60\,\mathrm{ms})$ 内の 1 対 1 三角一致質量比 $R(p) = M(p)/N$ で遅延仮説 $p$ を裏付け、基本周波数 $f_o = 1/p$ の整数比候補 $f_r = r f_o$（$r \in \{1, \tfrac12, \tfrac13, \tfrac14, 2, 3, 4\}$、既定拍帯域 $0.5\text{–}4\,\mathrm{Hz}$）を $S_r\,W(f_r)$ で順位付けする。ここで $S_r = \min(r, 1/r)$ が過剰な細分化を抑え、$W(f) = (1 - s) + s\,P(f)$ が作曲者のテンポ事前分布（§4.4）を反映する。

初回の確証ではそのオンセットへ $\varphi = 0$ を固定し、それ自身を確信度証拠には数えない。確立済みの拍は 2〜4 拍分の欠落を跨いでも維持される。分割位相は $2\varphi, 3\varphi, 4\varphi$ を追い、小節群（2・3・4 拍）は累積拍数上の強拍反復から検出する。

研究ビルド専用の連続入力経路（`temporal_meter_t2 = true`、既定 false）を有効にすると、AMT 1.6 による $30 \times 4$ 変調帯域（§5.4）の正の立ち上がり重なりがこの同一の `MeterNetwork` へ周期候補を供給する。この場合も位相・強度更新は聴こえた打音が担う。

## 4.2 拍確信度：位相同期とパターン反復

遅延仮説が最初に確証されるまで、拍・分割・小節の確信度はいずれもゼロである。確証後、後続の検出オンセットは補正前位相の単位フェーザを加え、リーク合成長とリーク件数の比が位相同期値（PLV、減衰時定数 $2.5\,\mathrm{s}$、小節強拍は $6.0\,\mathrm{s}$）を与える。

同時に、確証後の各オンセットは時刻 $t_i + p$ への予測標的を発行する。窓 $w(p)$ 内での後続オンセットとの 1 対 1 一致からリーク質量 $(N_p, N_o, M)$ とパターン Jaccard 指数 $J = M/(N_p + N_o - M)$ を得る。単一位相の列では $\mathrm{PLV}\times\mathrm{presence}$、複数位相を含むリズムパターンでは $\max(\mathrm{PLV}, J S_r)\times\mathrm{presence}$ を拍確信度とするため、シンコペーションを含む反復パターンでも確信度が維持される。分割確信度は調波整合度に $\tfrac12(1 - \mathrm{beat\ PLV})$ を掛け、単純な等間隔拍列が偽の分割を確証しないようにする。連続 T2 経路では将来成分一致比 $S_R = \rho M/(Q + O - M)$（$\rho = \min(r, 1/r)$）を用いる。無音が続くと振動子は回転を保ったまま証拠のみが滑らかにゼロへ減衰する。

## 4.3 直接 `MeterState` の参照

`MeterNetwork` は中間的な神経帯域ラッパーを介さず、`MeterState` を直接公開する。`MeterState` は三つの `MeterBand`（`beat`, `subdivision`, `measure`、各々 `phase`, `freq_hz`, `confidence` を保持）、打音の顕著性を確信度と切り分けて表す `attention_level`、および検出された整数比 `subdivision_ratio`・`measure_ratio`（各 $0, 2, 3, 4$）から成る。

すべての時間消費者はこの `MeterState` を直接読む。

- `metric()` の Voice は `beat` の周波数・位相・確信度へ自身の `CouplingClock` を引き寄せ、任意で `measure` に応じて強拍振幅を変える。
- Flora は `beat` から私的拍時計を進め、`pace()` が $20$ を超えるときは `subdivision` による細分機会を解禁する。
- Rain は `follow_meter()` 指定時に `beat`・`subdivision`・`measure` の各位相から瞬間衝突確率を重み付ける。

## 4.4 作曲者の時間事前分布

二つの全体指定が、拍格子を敷くことなく時間地形の傾きだけを整える。

- `meter_stability(v)`（$v \in [0, 1]$、既定 $0$）：振動子強制利得 $g = 1 + v$ を強め、確信度上限 $1$ を保ったまま存在閾値を下げ、盆地中心（未指定時は $2\,\mathrm{Hz}$）に近い整数比候補を優先する。
- `temporal_basin(min_hz, max_hz)`：帯域の算術中心で拍振動子を初期化し、候補採択とテンポ適応を `[min_hz, max_hz]` 内に限定し、`meter_stability` に比例する緩やかな中心復元力を加える。

`temporal_basin` はまた、`metric()` の Voice と Flora の私的拍時計の初期速度をその算術中心（既定 $2\,\mathrm{Hz}$）へ揃える。各個体の初期位相は独立であり、音響が拍を確証するまで共有拍への結合はゼロのままである。一方 `entrained()` と `flow()` の Voice は独自の身体尺度 `intrinsic_rate(hz)`（既定 $2\,\mathrm{Hz}$）を保持する。

# 5. ライフエンジン：音響住人と自律性

ライフエンジンは同一の生息環境内に三種類の音響住人——**Voice**（Population 単位で管理）、**Flora**（生長するスペクトル質量）、**Rain**（確率的衝突群と共鳴物体）——を走らせる。三者は放射音のみを通じて結び付き、`life::time/` の共通時間部品（`BeatClock`, `Span`, `Sway`, `OnsetResponseCore`）を共有する。

## 5.1 Voice の内部構成と合成パイプライン

### 5.1.1 `SoundBody` と合成バックエンド

各 Voice は三種の `BodyMethod` のいずれかを通じてスペクトルを放射する。

- **`Sine`**：単一正弦発振器。最小のスペクトル広がりを持つ。
- **`Harmonic`**：`TimbreGenotype` に従う加算部分音列。`stiffness`（非調和伸張）、`brightness`（高次減衰傾き）、`comb`（偶数倍音抑圧）、`damping`（約 $0.5\,\mathrm{s}$ の緩やかなエネルギー包絡に伴う高次減衰）、`jitter`（`motion(cents)` で指定する 1/f の音高揺らぎ、セント RMS）、`unison`/`spread`（$\pm 24\cdot\mathrm{spread}$ セント範囲に正規化重み $\mathrm{spread}^{|u|}$ で配置したデチューン層）、および調和／金属部分音列を備える。
- **`Modal`**：減衰結合共振器バンク（`ModalEngine`）。`harmonic`, `odd`, `power`, `stiff_string`, `custom`, `modal_table` および場由来モード配列に対応する。

`AnyBackend` は `Sine`・`Harmonic` を構造体配列型 `OscillatorBank`（音高と 1/f 揺らぎの更新 64 サンプル周期）へ、`Modal` を減衰変形結合型 `ModalEngine` へ振り分ける。

既定レンダラは身体出力へ直接 ADSR を掛ける。研究ビルドの設定 `render_prototype = true` で選べる励起レンダラでは ADSR が身体への入力励起のみを整形し、`Sine`・`Harmonic` は実効 Off で直ちに無音になる一方、`Modal` はモード固有の自由減衰を保ち続け、実効 Off と Tone 破棄が分離される。

### 5.1.2 四つの直交コンポーネント

`Voice`（`life/voice.rs`）は機能を密結合させず、四つの責務へ分割する。

- **`PitchController`**（`life/pitch_core.rs`）：`Log2Space` 上で次の音高目標を提案する。局所勾配・メトロポリス探索の `PitchHillClimbPitchCore` と、極大ソフトマックス抽出の `PitchPeakSamplerCore` の二種を備え、共通の探索温度 `temperature` を持つ。
- **`PhonationEngine`**（`life/phonation_engine.rs`）：タイミング時計（`CouplingClock` または音響参加）、音長規則、`ShapePolicy`（Base/Connect 発音慣性）、`TiePolicy`（同音高延長）を統括する。
- **`VoiceLife`**（`life/voice_life.rs`）：正規化エネルギー、基礎消費・連続回復・発音収支、活力スケーリング、生存適格ゲートを保持する。
- **Voice 実行部**（`life/voice_actuator.rs`、`Voice` に実装）：1 ホップ内の連続滑走、遅延・閾値再アタック、`ShapePolicy`、`TiePolicy`、順応スパン、実行順音高記憶を単一の時系列パスで統合実行する。

生息環境へ送出される Voice には、作者規則の緩やかな呼吸揺らぎ `DroneSway`（$0.05\,\mathrm{Hz}$ LFO と確信度依存の深さ）が掛かり、提示専用 Voice は無変調で鳴る。意図と結果は制御信号 **Planned**（提案目標・跳躍幅・顕著性）と **Error**（現在身体音高と目標の差）に分かれ、`PitchController` は `Error` を読まない。

### 5.1.3 描画、`TonePool`、`ExecutionLog`、音響空間モデル

`ScheduleRenderer`（`life/schedule_renderer.rs`）は `PhonationBatch` の発音指令を受け、**生息環境バス**と**提示バス**へ加算出力する。発音ごとの動的マップ確保を廃するため、活性 Tone は決定的な合成順（`ToneKey` 昇順）を保つ再利用テーブル `TonePool` で管理し、置換された旧 Tone のリリース余韻も重ねて保持する。合成はフレーズ境界対象ソースを含めすべてブロック単位で統一処理し、確定した実行記録を事前確保済みの有界 `ExecutionLog` へ書き出す。

任意の音響空間モデル（`room()` / `site()`, `core/room.rs`）は、実測された 10 オクターブ $T_{30}$ 減衰特性と直接・反射エネルギー比から合成した有限インパルス応答をバスへ畳み込む。空間は *Maes Howe*、*St Andrew's Lyddington*、*R1 Reactor Hall*、*York Minster* の 4 種を備え、モノラル生息環境解析を保ったまま提示出力へ空間的無相関ステレオ反射を付与する。畳み込みは遅延のない非一様分割の畳み込みである。1・4・16・64 hop のブロックを持つ段が応答の順に後ろの部分を受け持ち、それぞれ実数 FFT と SIMD の複素積和で計算する。応答の有限な台の外では、出力は厳密に 0 になる。地点の無い `room("both")` では、二つの乾音のバスがビットで初めて食い違うまで、生息環境側の反射に提示側の結果を使う。

## 5.2 ライフサイクル、代謝、および再生産

`VoiceLife` は正規化エネルギー $E \in [0, 1]$ 上で音響的生存を表現する（単発減衰の `Decay` とは別に持続生命 `Sustain` を定義する）。

$$ b = \frac{1}{T_e(1 + p_d)}, \qquad \Delta E_{\mathrm{basal}} = -b\big[1 + p_d(1 - C_{\mathrm{level01}}^{\mathrm{eff}})\big]\,\Delta t $$

$$ \Delta E_{\mathrm{recovery}} = \frac{V(C^{\mathrm{eff}})}{T_r}\,\Delta t, \qquad \Delta E_{\mathrm{attack}} = -f_c + f_r\,C_{\mathrm{level01}}^{\mathrm{eff}} $$

ここで $T_e$ は `endurance_sec`（回復・発音なしで適合度ゼロ時の枯渇時間）、$p_d$ は `dissonance_penalty`（ゼロ適合時の寿命を保ったまま高協和域での延命を与える）、$T_r$ は任意の `recovery_sec`、$V(C^{\mathrm{eff}})$ は協和生存窓信号、$f_c, f_r$ は発音消費比・回復比である。発音収支が有効な個体では活力 $E^{0.5}$ が振幅をスケーリングし、エネルギー枯渇で再発音を止めてフェードアウトする。`phonate_when_viable()` は生存窓が開くまで初回発音を待機させる。

既定の代謝は基音位置の $C_{\mathrm{level01}}^{\mathrm{eff}}$ を読む。研究ビルドで `[body_metabolism]` を有効にすると、対応 Voice をラウンドロビン（ホップあたり上限 `updates_per_hop`、既定 2）で選び、自己 PCM を差し引いた環境場に対して代表身体密度の ERB 重み付き平均を評価する。

Population 単位の**再生産**（`respawn_random`, `respawn_hereditary`, `respawn_consonance`）は枯渇個体を `respawn_capacity` まで補充し、適合したニッチが生き残り不協和・順応帯域が入れ替わるダーウィン的閉ループを完成させる。

## 5.3 音高追従、過密回避、および自己除外

### 5.3.1 音高適用方針

採択された音高目標をどう音へ反映するかは、順序非依存の三つの平坦な指定で決まる。

- **`glide()` / `glide(tau)`**：指数時定数 $\tau$ で目標音高へ滑らかに移行する（時計なし持続音と持続参加の既定）。
- **`gate_snap()`**：最新の採択目標を保持し、次の発音機会で一挙に跳躍・発音する（ゲート発音の既定）。
- **`reattack_above(cents)`**：直近の実発音音高からの移動距離（`Log2Space` 中心同士は厳密ビン距離、その他は連続対数距離）を閾値 `cents` と比較する。閾値を厳密に超えれば新音高で再アタックし（時計なし持続音は即時、持続参加では次の発音機会に遅延）、閾値以下なら滑らかにグライドする。`reattack_above(0)` はあらゆる音高変化で再アタックする。

持続拍系・参加系の細かな振る舞いは二つの初期修飾子で調整できる。

- **`articulation_persistence(p)`**（正の `reattack_above` と併用）：私的な `Base`/`Connect` 状態（`ShapePolicy`）を持つ。小さな移動や自発スキップは `Connect`（滑走し再発音を抑止）を、大きな移動や発音機会は `Base` を提案し、相反する提案では確率 $p$ で現在状態を維持する。
- **`tie(p)`**（`gate_snap()` または `reattack_above()` と併用）：待機中の音高変化がない合法機会において、確率 $p$ で鳴っている Tone を延長する（持続 `metric()` は既定 $1$、持続 `entrained()`/`flow()` は既定 $0$）。
- **`tie_repeats(p)`**（`tie` の代わりに使う）：次の発音が鳴っている周波数の繰り返しになるとき、確率 $p$ で Tone を延長する。目標が離れて戻った場合も繰り返しとみなす。

協和の峰に落ち着いた Voice には、より良い音高がない。動くきっかけは、`temperature` が今より悪い音高を受け入れることだけである。**`move_on(rate)`**（作者規則、既定 $0$）は、離れることと行き先を選ぶことを分ける。落ち着いた Voice は、前の提案からの時間 $\Delta t$ の間に確率 $1 - e^{-\mathrm{rate}\,\Delta t}$ で離れる。この割合は提案の間隔によらない。行き先は、自分の評価の極大のうち $50\,\mathrm{cents}$ 以上離れたものから、$e^{\mathrm{score}/T}$ の重みで選ぶ。$T = 0$ では最も高い峰を採る。

### 5.3.2 過密回避、自己除外、および余韻粗さ

相互反発（`avoid_neighbors`）と個体適応は、生基音 $f_0$ に対する共通占有場（ガウス幅 `crowding_sigma_cents` 既定 $60\,\mathrm{cents}$、強度 `crowding_strength`、および同値縮退を防ぐ分割バイアス）を参照する。

`leave_self_out(true)` は生息環境混合 PCM から自身の実際の生息環境 PCM を差し引いた残差に、因果聴覚フロントエンド・H/R カーネル・順応減衰を一貫適用する。`viability_scope("environment")` も連続代謝回復に同一の自己除外場を読む。

研究ビルド専用の `tail_roughness_aversion(w)`（$w \in [0, 1]$、既定 $0$、作者規則）は `leave_self_out(true)` 有効時に持続 Tone を Off/On で置き換える候補のみに作用し、調波性は外部値を保ったまま粗さを $R_w = (1 - w)R_{\mathrm{external}} + w R_{\mathrm{mixed}}$ として評価することで、直前まで鳴っていた自身のリリース余韻との衝突を避けられる。

## 5.4 発音タイミング：同期、参加、休止、応答

Voice は三つの時間関係から一つを選び、いずれも `PhonationEngine` を通じて発音する。

| 意図 | 時間機構 | `entrainment(x)` の役割 |
| :--- | :--- | :--- |
| **`metric()`** | 私的 `CouplingClock` を確証済み生息環境拍と任意の `microtiming` 位相差へ引き込む。未確証時は盆地中心速度で自律走行する | 拍速度と位相の引力（既定 $0.95$） |
| **`entrained()`** | 音響参加：固定の身体尺度 `intrinsic_rate(hz)` 付近の音響反復へ周期を適応させ、音響文脈コストから発音時刻・待機・見送りを選ぶ | 文脈コストと周期適応の強さ（既定 $0.5$） |
| **`flow()`** | 周期適応を行わず、共通 1/f `Sway` で揺らぐ有界更新間隔を刻みつつ、待機・見送りのみ音響文脈で重み付ける | 音響タイミングコストの強さ（既定 $0.05$） |

### 同期タイミング（`metric()`）

`CouplingClock` は位相の整数跨ぎごとに発音機会を出す。実効周波数は固有速度 $f_{\mathrm{int}}$ と確証済み拍周波数 $f_{\mathrm{beat}}$ を $\ell = \kappa\,c$（結合強度 $\kappa$ と拍確信度 $c$ の積）で内分し、位相を $\varphi_{\mathrm{beat}}$（および任意の `microtiming`）へ引き寄せる。

$$ f_{\mathrm{eff}} = (1 - \ell)\,f_{\mathrm{int}} + \ell\,f_{\mathrm{beat}}, \qquad \dot\varphi = f_{\mathrm{eff}}\big(1 + \ell K\,\mathrm{err}(\varphi_{\mathrm{beat}} - \varphi)\big) $$

ここで $\mathrm{err}(\cdot) \in [-0.5, 0.5]$ は周期折り返し位相誤差、$K$ は $\dot\varphi > 0$ を保つ固定利得である。各 Voice の `rhythm_role` は放射オンセット振幅を倍率調整する（`beat` $1.0$、`subdivision` $0.7$、`accent` $2.5$、`texture` $0.85$）ため、内部通信なしに強拍の反復が聴こえた打音を通じて小節を創発させる。任意の `measure_accent(amount)` は観測強拍の円平均位相に対し倍率 $1 + 0.35\cdot\mathrm{amount}\cdot c_{\mathrm{meas}}\cos\varphi_{\mathrm{meas}}$ を掛ける。

### 音響参加（`entrained()` と `flow()`）

音響参加は因果観測と身体的予定時刻を分離する。混合音から自己 PCM を除いた外部履歴をもとに、反復周期投影と 57 特徴リッジ回帰エネルギー予測（§6.5）で約 $4\,\mathrm{s}$ 先まで $20\,\mathrm{ms}$ 刻みの見通しを立てる。候補コストは参加周期単位の時刻ずれ二乗、発音後 2 窓×3 帯域の既経験外部エネルギー文脈との距離、および自身の音長・ADSR 包絡（または 16 ビン身体フットプリント）との 3 帯域重なり積分の和で決まる。自発見送りにはコスト $1 + n_{\mathrm{skips}}$ を課し、恒久的な沈黙への陥没を防ぐ。

`entrained()` は `intrinsic_rate(hz)`（既定 $2\,\mathrm{Hz}$）周りの半オクターブ・ガウス親和度で重み付けた反復周期へ適応し、根拠が途絶えると固有速度へ戻る。`flow()` は周期適応せず、共通 1/f `Sway` の下で不規則な更新間隔を保つ。間隔の散らばりの幅は、指定した速さに対する比で決まる。

研究ビルド専用の **T2 前処理経路**は AMT 1.6 聴覚変調連鎖——`erbspacebw(80, 8000, 1, 1000)` 上の 30 帯域ガンマトーンフィルタバンク、半波整流と $1\,\mathrm{kHz}$ 内有毛細胞低域通過、5 段順応ループ（`limit = 10`）、および 4 変調出力（LP $2.5\,\mathrm{Hz}$、符号付き BP $5, 10\,\mathrm{Hz}$、絶対値 BP $50/3\,\mathrm{Hz}$）——を実装する。単一の生成側拍節推定器の連続反復入力（`temporal_meter_t2 = true`）に加え、明示設定 `[temporal_t2]`・`[temporal_onset_comparison]` により群帰属アクセントおよび周期的次回到着コスト $\kappa\,w_{\mathrm{arr}}(1 - P)$ を有効化できる。

### 共有されるリズム（`follow_rhythm()`）

音響参加は、一つの Voice の発音を周囲と比べて評価する。これからのどの時刻どうしが結び付くかは、Voice に伝えない。`follow_rhythm(w)`（作者規則、既定 $0$）は、それを時間の地形として加える。これを使う最初の Voice が入ったときから、聴覚フィルタバンクを通して生息環境の混合音を $200\,\mathrm{Hz}$ で追い、音源を区別せずに打音を確定する。打音のたびに、$0.5$〜$8\,\mathrm{Hz}$ に 1 オクターブあたり 24 ずつ並べた 97 の線形共鳴を更新する。各共鳴は、自分の 8 周期分で忘れる。

ある速さの支持 $s_k$ は、異なる打音の対の位相の一致で、新しい打音ほど重くする。これからの時刻の値は、共鳴を支持で平均し、最大の支持を掛けたものである。$\theta_k(t)$ は共鳴 $k$ が時刻 $t$ に見込む位相、$\tau_k(t)$ は直近の打音からの時間をその周期で数えたものである。

$$ L(t) = \max_k s_k \cdot \frac{\sum_k s_k\,e^{-\tau_k(t)/8}\cos\theta_k(t)}{\sum_k s_k} $$

一つの拍や拍子は選ばない。速さの順に並べた共鳴でリズムを読む考え方は Large・Herrera・Velasco（2015）による。原著の非線形振動子と層の結合は実装していない。$L$ は全 Voice で一つを共有する。Voice は発音時刻の費用から $w\,L$ を引き、予定時刻から自分の周期の半分までの時刻を、$L$ の峰も含めて比べる。予定時刻は身体の周期で進むので、$L$ は発音を動かすが、速さは変えない。Voice は自分の打音が聴こえるまでの遅れを学び、鳴らす $60\,\mathrm{ms}$ 前まで、新しい打音に応じて予定を改める。

### 音長、休止、滞留、およびオンセット応答

音長はタイミングと独立に指定する（`sustain()`, `cycles(n)`）。`sustain()` と `entrained()`/`flow()`、有限音長、さらに `rest(periods)` を組み合わせると、各音のリリース余韻が完全に消えた時点から固有周期の `periods` 倍だけ休止したのち参加を再開する。

局所環境と時間を結ぶ三つの初期作者規則（いずれも既定 $0$）がある。

- **`rest_on_habituation(w)`**（持続拍系・参加系 Voice）：聴取済みアタックの共有音声履歴を参照し、自身の音高帯域が順応するほど合法機会で発音スパンを確率的に終了する。全余韻の終了と私的回復の完了後に再開する。
- **`dwell(w)`**（研究ビルド専用、自由探索 `seek_consonance()` Voice）：順応後の環境水準 $L$ に応じて音高提案時計の進行速度を変える。

  $$ \Delta\varphi = \Delta t\,\max\!\big\{0,\; 1 + w(1 - 2L)\big\} $$

  高い協和域では探索を緩め、不適合域では離脱を早める。
- **`respond_to_onsets(w)`**（`life/time/onset_response.rs` の共通 `OnsetResponseCore`）：外部オンセット履歴の立ち上がり $\rho$ ごとに $w\,\tau_{\mathrm{sat}}\,\rho$ 秒（$\tau_{\mathrm{sat}} = T_s/\ln 10$）の追加思考時間を計上し、1 ステップあたり最大 $w\,\Delta t$ ずつ消費して外部の新たなアタックへの応答を速める。

## 5.5 認知記憶、フレーズ、および形式の層

以下の認知層と楽曲形式の指定は `--features research` で使え、重みの既定値は $0$ である。既定ビルドでも `harmonic_rhythm()` を使え、聴き手には中立の感覚設定が適用される。

- **`follow_own_sequence(w)`**：自身の実行済み半音間隔 $\mathrm{round}(12\log_2(f/f_{\mathrm{prev}}))$（出力音高自体は量子化しない）で **PPM-Decay**（Harrison, Bianco, Chait & Pearce 2020：次数 $4$、記憶長 $15$、長期重み $0.6$、半減期 $3.5\,\mathrm{s}$、検索雑音 $0.8$）を学習し、段階持続音高候補へ $w\big(\log_2 p(\mathrm{cand}) - \log_2 p(\mathrm{curr})\big)$ を加える。
- **`melodic_continuity(w)`**：確定した自己オンセット統計から von Hippel (2000) の AR(1) 音高近接分布（$\mu = m + r(x_{\mathrm{last}} - m), v = s^2(1 - r^2)$）を推定する。4 発音以上で正の分散が得られると、固定中心の音域重力と移動コストをこの連続対数密度へ置き換える。
- **`follow_tonal_context(w)`**：$48\,\mathrm{kHz}$ 動作時に **IPEM** 感覚短期記憶モデル（Leman 2000、Bigand et al. 2014：40 チャンネル聴神経像、周期性ピッチ、局所 $0.1\,\mathrm{s}$／大域 $1.5\,\mathrm{s}$ 半減期）を生息環境 PCM（または `mix − own`）へ適用し、相関 $wq$ を候補評価と滞留評価へ加える。終わりを定めない楽曲では時刻を進める前に `observe_tonal_context()` を宣言する。
- **`remember_pitch_set(w)`**：シーン全体の初期指定として可聴な生息環境時間から IPEM 周期性根拠を累積し、自由 HillClimb 探索へ最大 2 個の連続記憶極大候補と親和重みを供給する。
- **`harmonic_rhythm(N)`**：生息環境音に追従する単一時計の $N$ 拍ごとの跨ぎを、Flora と対象の持続再アタック Voice へ一斉に提示する初期作者規則。
- **`phrase_boundary(w)`**：`ExecutionLog` の確定発音記録を Cambouropoulos (2001) の **LBDM**（音高 $0.25$・IOI $0.50$・休止 $0.25$、6 発音オンライン正規化）へ通し、確定した局所境界の直後に生じる合法 Tone の利得を $1/(1 + wB)$ で抑える。
- **`expressive_section(name, arch, ritard, callback)`**：作曲者が宣言した最終区間にわたり、Todd (1992) の強度アーチと Friberg–Sundberg (1999) の $q=3$ リタルダンド曲線を与える。DSP・代謝・知覚・記憶・リリース余韻は物理時間を保つ。
- **`listener_profile("sensory" | "tonal")`**：初期全体プリセット。既定の `"sensory"` は全認知層を中立に保ち、`"tonal"` は系列・旋律連続性・フレーズ境界・最終区間表現の試聴重みを一括設定する（個別の明示指定が常に優先し、各機構の根拠区分も保たれる）。

## 5.6 Flora：生長するスペクトル質量としての音

Flora（`life/flora.rs`）は有界な `Log2Space` 帯域上に分布する連続非負のスペクトル生物量として音を表現する。離散個体である Voice とは異なり、順応減衰前の基底協和・調波性が高い帯域で生長し、発音に伴って局所帯域資源を消費し、拡散によって隣接帯域へ広がり、支持が消えると退縮する。Voice との相互作用は放射音のみを経由する。

生長・拡散・消費・資源回復は局所消費者–資源方程式に従い、Allee 半飽和密度はオクターブあたり $0.144$ 質量である。既定（`leave_self_out(true)`）では生息環境送出の Flora が自身の PCM を差し引いて外部資源消費（自身のフィルタバンクのパワー射影）と生長用基底 C/H の双方を算出する。`leave_self_out(false)` を選ぶと自身の倍音格子による自己維持が可能となる。ERB セルごとに生物量を追跡調波レーン（`sine()` / `resonant()`）と任意の拡散雑音（`residual(true)`）へ分解して合成する。

すべての Flora は生息環境の単一の拍節推定器を私的 `BeatClock`（結合強度 $0.95$、初期速度は `temporal_basin` 中心）経由で参照する。拍が確証されている間は拍跨ぎで新レーン誕生と離散置換を許可し、未確証時は連続配分へ移る。`pace(k)`（既定 $1$、下限 $1/64$、ライブ変更可）は時計速度 $f$（Hz）と機会比 $r$（$k > 20$ かつ分割確証時は $r \in \{2, 3, 4\}$）に対し次式で生態時間を駆動する。

$$ p = \frac{f}{2}\min\{k,\, 20r\}, \qquad \Delta t_{\mathrm{eco}} = p\,\Delta t $$

これにより公称機会あたり最大 1 資源更新周期（$10$ 生態秒）で飽和する。音高追従は `glide()`（既定、極大を連続追従）と `reattack()`（誕生音高を余韻まで保持し、極大が $50\,\mathrm{cents}$ 超ずれると置換）をライブ切替できる。初期指定の `rest_on_habituation(w)` と `respond_to_onsets(w)` は Voice と同一のスパン／応答部品を共有する。

## 5.7 Rain：確率的衝突テクスチャと共鳴物体

Rain（`life/rain.rs`）は微細な過渡衝突のポアソン列と、その衝撃で鳴り響く少数の共鳴物体群を組み合わせる。

- **時間再尺度化ポアソン衝突列**：最大 $256$ スロットを再利用して短命なモード衝突（1 衝突あたり最大 $8$ 部分音、立ち上がり $0.5\text{–}1.5\,\mathrm{ms}$ の余弦窓、周波数依存の一次減衰 $\tau_0(f) = 0.025(3200/f)^{0.5}\,\mathrm{s}$ と対数正規揺らぎ）を合成する。単位指数予算から各サンプルの瞬間発生率を差し引くことで、速度変化下でも厳密な非一様ポアソン過程を保つ。
- **1/f `Sway` 変調**：`sway(octaves)` は `life/time/sway.rs` の共通単位分散 1/f 過程 $g(t)$（$0.4\,\mathrm{s}$ から $102\,\mathrm{s}$ までオクターブ間隔の 9 個の AR(1) 極、帯域約 $0.0016\text{–}0.4\,\mathrm{Hz}$）により発生率を $2^{\mathrm{sway}\cdot g(t)}$ 倍する。最速極を拍帯域未満に抑えることで、拍を作らずに粗密のうねりだけを生む。
- **場および拍節結合**：ホップごとに配置帯域上の `Log2Space` 累積分布（`random`, `consonance`, `dissonance`, `edge`, `gap`）を再構築する。`ring(octaves)` は協和度の高いビンに落ちた衝突の減衰を最大 $2^{\mathrm{ring}}$ 倍に延ばし、`leave_drops_out(true)` は自身の雨粒成分のみを場観測から除外して共鳴物体は残す。`follow_meter(focus)` は有効な `MeterState` 階層 $m$（`beat`, `subdivision`, `measure`）の正規化 von Mises 密度で瞬間発生率を重み付ける。

  $$ w(\boldsymbol{\varphi}) = \frac{1}{Z}\exp\!\left(\sum_m \kappa_m (\cos\varphi_m - 1)\right) $$

  集中度 $\kappa_m$ は Fisher の逆 $A_1$ 近似に `focus` と各階層の確信度を掛けて定め、1 周期にわたる数値正規化によって平均衝突率を不変に保つ。
- **共鳴物体**：最大 $16$ 個の `ResonatorBank`（`objects(n)`、衝突命中確率 `hit(p)`、減衰 `object_decay(sec)`）を $1\,\mathrm{ERB}$ 以上離れた協和極大へ初期配置する。`anchor()` で固定しない限り、各物体は叩かれるたびに移動コストを超える利得があれば最大 1 半音ずつ高協和側へ漂移する。`objects_follow_drops()` を付けると、完全に鳴り止んだ物体（$-60\,\mathrm{dB}$ 到達後）は次の命中衝突の中心周波数へ即座に再調律される。

# 6. システムアーキテクチャと実装詳細

Conchordal はリアルタイム音声合成と数値聴覚解析を両立するため Rust で実装している。楽器バイナリ `conchordal` は Manifesto の一期一会原則（エアギャップ）を守り、どのビルド構成でも音声ファイルをディスクへ書き出さない。オフライン WAV 出力は別バイナリ `conchordal-render` が担う。

## 6.1 スレッド構成

実行時は最大六つのスレッド文脈を協調動作させる。

1. **オーディオスレッド（実時間優先）**：`cpal`（`audio/output.rs`）が管理し、ロックとヒープ確保を完全に禁じる。ロックフリー・リングバッファからサンプルを取り出し、出力ゲイン（`[audio].output_gain_db` と場面の `output_gain()` の和。前者の既定は部屋ごとに決まり、既定の提示用の部屋で $-5.0\,\mathrm{dB}$、部屋なしで $+4.0\,\mathrm{dB}$）と出力保護（`peak-limiter`, `soft-clip`, `none`）をインプレース適用して出力機器へ渡す。
2. **解析スレッド**：`AnalysisStream`（`core/analysis_worker.rs`）が生息環境バスを受信し、主観強度・粗さ・調波性・条件付きの物理パワーを計算して生 `Landscape` を有界チャネルで返す。
3. **聴取解析スレッド**：提示バス上で `ListenerTwin` を実行し、UI 計測・レポート・任意の DCC 還流を供給する。
4. **ワーカースレッド**：主シミュレーションループ（`runtime/worker.rs`）。解析結果の統合、順応更新、Conductor 指令の適用、Voice・Flora・Rain の前進、単一生息環境 `MeterNetwork` の更新、`ScheduleRenderer` と `RoomBuses` による合成、リングバッファ投入を担う。
5. **GUI スレッド（メイン）**：有界 `UiFrame` スナップショットから `eframe`/`egui` 可視化を描画する。
6. **スクリプトスレッド（終端なし演奏）**：Rhai エンジンを専有し、事前確保済みの有界アウトボックスへ歩調を合わせてスコア項目を送出する（§6.4）。

## 6.2 データフロー

各ホップは一貫した知覚–行動サイクルを 1 回進める。

1. 合成済みの生息環境音は**解析スレッド**へ、提示音は（有効時は `RoomBuses` を経て）**聴取解析スレッド**へ送られる。
2. **解析スレッド**が最新の生 `Landscape`（$R_{01}, H_{01}$、主観強度、必要時のパワー・支持場）を返す。
3. **ワーカースレッド**がスナップショットを取り込み、基底協和表現と `HabituationField` を更新して実効場を公開する。
4. **ワーカースレッド**が生息環境バスで聴こえた打音（`AttackListener`）のみから単一の `MeterNetwork` を進め、`MeterState` を直接公開する。
5. `Community` が Voice（音高探索・`VoiceLife`・`PhonationEngine`・実行部・再生産）、Flora（生物量・資源・レーン）、Rain（ポアソン衝突・`Sway`・共鳴物体）を前進させる。
6. `[dcc]` 結合が非ゼロのとき、`ListenerTwin` の `static_pull_level * coupling_strength` が有界な探索温度加算として Voice へ還流する。
7. `ScheduleRenderer` が `PhonationBatch` を `TonePool` へ適用し、生息環境・提示両バスをブロック単位で合成しつつ確定記録を `ExecutionLog` へ蓄える。
8. 提示サンプルをロックフリー・リングバッファ経由で**オーディオスレッド**へ渡す。

## 6.3 Conductor：Rhai スクリプティング

Conductor は [Rhai](https://rhai.rs/) を組み込み、作曲者がマクロ構造・初期条件・聴取者文化事前分布を記述し、ミクロな音高とリズムを生態系へ委ねる境界を提供する。作曲・記述法の全容は Rhai ガイド（`docs/rhai_book_ja`、公開パス `/ja/docs/rhai/`）に譲り、ここでは設計上の二つの軸だけをまとめる。

- **明示的な寿命区分**：再利用可能な設計図（`PopulationSpec`, `FloraSpec`, `RainSpec`）は `place(spec, placement)` を境に生きたハンドル（`Population`, `Flora`, `Rain`）へ転じ、`release()` またはスコープ終了（`section`, `play`）で閉じる。実行ハンドルは時間変化 `ramp(from, to, sec)` を含むライブ更新のみを受け付け、初期化契約とライブ制御を明確に分離する。
- **軸別排他の型付き中間表現**：`PopulationSpec` のビルダーは、タイミング（`metric`/`entrained`/`flow`）、音長（`sustain`/`cycles`/`rest`）、音高行動（`anchor`/`seek_consonance`）、音高適用（`glide`/`gate_snap`/`reattack_above`）、代謝、再生産の各軸を呼び出し順に依存せず記録し、`place()` で一度に解決・検証する。

全体操作としては、聴覚地形・時間地形の調整（`set_roughness_aversion`, `set_harmonicity_preference`, `set_pitch_objective`, `set_global_coupling`, `meter_stability`, `temporal_basin`, `harmonic_rhythm`, `room`, `site`）と時間進行（`wait`, `flush`, `seed`, `section`, `play`, `parallel`, `endless`）を備える。

<a id="open-ended-performance"></a>

## 6.4 開いた終端の演奏

### 6.4.1 宣言と終了

先頭で `endless()` を宣言するとシナリオ終端が開いた状態になる。スクリプト関数が終了しても保留指令を掃き出すだけで演奏は終わらず、無音や空キューでも停止しない。GUI の **End** または最初の **Ctrl-C** でスコアを閉じ、すべての Population・Flora・Rain を解放して進行中のフェードと残響余韻の完了を待ってから終了する。ヘッドレス実行・オフライン描画・検証のみの実行では `--duration <sec>` が厳密なサンプル刻み境界で終了を切る。

### 6.4.2 逐次スコア配送

終端なしスクリプトは専用スレッドで $64$ ホップ先行（$48\,\mathrm{kHz}$・ホップ $512$ で約 $0.68\,\mathrm{s}$）の歩調を保ちながら進行する。ワーカーは確定水位が $\mathrm{round}(\mathrm{watermark\_sec}\cdot f_s) > a$ を満たすかアウトボックスが閉じた時点でホップ刻み $a$ の指令を適用する。事前確保されたアウトボックスは上限 $C = 131{,}072$ 指令・$B = C \cdot \mathrm{size\_of}\langle\mathrm{Action}\rangle$ バイトで容量を管理し、取り出し済み項目も適用完了まで課金を維持することで、ワーカー側の動的確保なしに $O(1)$ で枠を返却する。ヘッダ宣言（`seed`, `meter_stability`, `temporal_basin`, `observe_tonal_context`, `observe_harmonic_relations` 等）は最初の時間進行前に置き、無限ループ内の配置は明示解放またはスコープ終了で必ず回収する。

### 6.4.3 時刻表現とオーディオ監視

絶対時刻比較は `u64` サンプル刻みで行い、スクリプト位置・IR 時刻・UI／レポート秒は `f64`（$\mathrm{round}(\mathrm{sec}\cdot f_s)$ で一度だけ変換）、局所間隔や位相は `f32` を用いる。拍節の拍周期は $12$ を法として折り返し、反復時刻は浮動小数の累積加算ではなくホップ刻みから直接導出する。

オーディオ監視は `Running`・`Recovering`・`Failed` の三状態を追跡し、ストリーム喪失やコールバック停滞を検出すると最大 $1\,\mathrm{s}$ までの指数バックオフで同一フォーマットのまま自動再構築する。`--telemetry` は RSS・ホップ処理時間・xrun・生存個体数・水位余裕をホップ履歴を溜めずに定期出力する。

<a id="cumulative-estimator-numerics"></a>

## 6.5 累積推定器の数値安定化

長時間演奏での数値劣化を防ぐため、57 特徴・正則化 $0.01$ の累積エネルギー回帰推定器はグラム行列を補償付き `f64` 和で蓄積し、10 回ごとの分散再分解とランク 1 更新でコレスキー因子を維持する。射影解法では最大 12 回の倍々精度反復改良を行い、応答和は `TwoSum` で畳み込む。予測学習のスカラー統計量は `f32` 被演算子から直接倍々精度で積和を蓄積し、`(square - cross) / square` の桁落ちを防ぐ。因子更新に失敗した場合は直前の確定状態へ安全に凍結する。イベント反復計算も保持中の最古オンセットの整数サンプル刻みを原点とした相対 `f64` 時刻で組み、数時間経過後も精度を失わない。

# 7. ケーススタディ：同梱サンプルにおける創発挙動

同梱の `samples/` は、簡潔な局所規則から対照的な音楽生態が立ち上がる様子を示している。

1. **三つの時間意図（`07_heartbeat.rhai`, `08_murmuration.rhai`, `09_flow.rhai`）**：`07_heartbeat` は同期そのものを主題とするため専用の拍担い手 Voice を置いて `metric()` の引き込みを示す。`08_murmuration` は拍担い手なしで `entrained()` の音響参加のみから群れの凝集と周期適応を生み、`09_flow` は `flow()` の不規則な群発更新と協和探索を組み合わせる。
2. **創発と解決（`11_emergence_and_resolution.rhai`）**：生息環境専用の調波基音、`metric()` 群、一時的な `flow()` 群を組み合わせる。拍担い手は存在せず、群れ自身の放射オンセットが拍節を立ち上げ、探索温度と基音移動がマクロな緊張と緩和を導く。
3. **Flora と音響結合（`03_flora.rhai`）**：$110\,\mathrm{Hz}$ の持続調波 Population と $110\text{–}1760\,\mathrm{Hz}$ の Flora を並置する。Population だけを $146.83\,\mathrm{Hz}$ へ移調すると、Flora の生物量と調波レーンは変化した放射音のみを手掛かりに新たな倍音格子へ移動する。
4. **Rain on Glass と不可視の生息環境場（`04_rain_on_glass.rhai`）**：`gap(150, 5000)` 上へ 1/f 揺らぎのガラス衝突を降らせつつ、聴衆には聞こえない生息環境専用の調波ドローンで背後の協和地形を彫る。衝突に叩かれた 4 本の共鳴バーは不可視の場へ引き寄せられ、場が完全四度上がるとそれに追随して転調する。

# 8. 結論

Conchordal は音符や拍格子といった記号的抽象を、連続的な生理モデル——`Log2Space` と ERB 臨界帯域、因果フィルタバンク粗さと兄弟投影調波性、聴こえた打音による創発的拍節、そして放射音のみで結ばれた Voice・Flora・Rain の生態系——へ置き換える。論文 *"Conchordal: Emergent Harmony via Direct Cognitive Coupling in a Psychoacoustic Landscape"*（arXiv:2603.25637）の統制実験は、この知覚地形上での自己組織化、淘汰、同期、および遺伝的蓄積を実証した。

現在の v0.6.0 構成は、時間軸を、聴こえた打音で動く単一の `MeterNetwork` と直接 `MeterState` へ統一し、Voice 実行を `VoiceLife`・Voice 実行部・再利用 `TonePool`・ブロック合成へ整理したうえで、確率的 `Rain`・実測音響空間・根拠区分を明示した任意認知記憶層を統合している。

# 9. Manifesto との対応および未解決課題

本章は Manifesto が掲げた公約のうち、現在の楽器が実現した項目と今後の課題を整理する。各項目に付随する設計判断、実験登録、改訂履歴は [`docs/design-notes/technote-ledger.ja.md`](https://github.com/ktakahashi74/conchordal/blob/main/docs/design-notes/technote-ledger.ja.md) に記録する。

## 9.1 対応一覧

| Manifesto の公約 | 現在の機構 | 該当節 | 状態 |
| :--- | :--- | :--- | :--- |
| 記号中間表現を排した生成 | `Log2Space` と Landscape。エンジン内に音名・音階・拍子記号を持たない | §2–4 | 実装済み |
| 周波数軸の地形（蝸牛・脳幹モデル） | 因果フィルタバンク、粗さ畳み込み、兄弟投影調波性、双線形協和カーネル | §3 | 実装済み |
| 時間軸の地形（神経振動） | 聴こえた打音で動く単一の `MeterNetwork`（強制 Hopf ＋ オンセット反復、T2 反復は研究ビルド）と直接 `MeterState`、`metric()`/`entrained()`/`flow()` | §4, §5.4 | 部分的（多様な条件での時間関係持続と小節強拍は継続課題） |
| 地形の可変性（文化・順応） | 協和カーネル、`set_roughness_aversion`、`set_harmonicity_preference`、既定有効の `HabituationField` | §3.4–3.5 | 部分的（文化固有の音律体系は未統合） |
| 順応と予測 | `AdaptationContext`、`HabituationField`、反復・エネルギー予測、PPM-Decay / AR(1) / IPEM / LBDM / 時間的調波関係 | §3.4–3.5, §5.5 | 部分的（任意認知層は実装済み、統合的長期フレーズ計画は未解決） |
| 音響的生命：知覚・代謝・自律 | `VoiceLife`, `PitchController`, `PhonationEngine`, Voice 実行部, 生存適格と再生産 | §5.1–5.3 | 実装済み |
| Voice 以外の音響住人 | `Flora`（消費者–資源スペクトル生物量）と `Rain`（ポアソン衝突＋共鳴物体） | §5.6–5.7 | 実装済み（作者規則・Experimental API） |
| 中央指揮者の不在 | 局所知覚のみ。全住人が単一の生息環境拍節推定器を共有 | §4–5 | 実装済み |
| マクロ演出としてのシナリオ | 軸別排他 IR と全体事前分布を備えた Rhai Conductor | §6.3 | 実装済み |
| 空間と身体の物理 | 実測有限室応答（`room`/`site`）と任意励起レンダラ（`render_prototype`、研究ビルド） | §5.1, §5.1.3 | 実装済み（励起レンダラは任意選択） |
| DCC 第 2 段階：生体信号閉ループ | `ListenerTwin` 静的引力から音高探索温度への還流（`[dcc]`） | §3.1.3, §6.2 | 模擬ループ実装済み（既定オフ）、実生体信号ループは未解決 |
| 録音なき生演奏 | バイナリ境界エアギャップ（`conchordal` は書込経路なし、オフライン描画は `conchordal-render`） | §6 | 実装済み |
| 予定終端のない演奏 | `endless()`、歩調制御アウトボックス、刻み／`f64` 時計、音声復旧、安定化累積数値演算 | §6.4–6.5 | 実装済み（長時間機器復旧・過負荷特性の完全検証は継続課題） |
| 空間配置、音色遺伝、役割解体 | 遺伝的音高再生産の試験実装 | — | 将来展望 |

## 9.2 未解決課題

- 文化的音律体系および個人聴覚特性の連続地形パラメータとしての取り込み。
- `entrained()`・`flow()` における多様なテクスチャ下での創発時間関係の持続性。
- 局所予測器を超えた、知覚に基づく統一的なフレーズ構造・終止感・長期記憶。
- 密に重なり合う音響内での聴覚ストリーム分離と保持。
- 実生体信号による直接認知結合（第 2 段階）の閉ループ化。
- 励起レンダラにおけるネイティブ `Modal` 身体の身体認識誕生・代謝・代表フットプリント対応。
- 機器過負荷および大規模個体群下での無期限実時間保証。

# 付録 A：主要システムパラメータ

| パラメータ | モジュール | 単位 | 説明 |
| :--- | :--- | :--- | :--- |
| `bins_per_oct` | `Log2Space` | 整数 | 対数周波数格子の分解能（標準 $48$ または $96$）。 |
| `loudness_exp` | `LandscapeParams` | 浮動小数 | 聴覚フロントエンドのラウドネス圧縮指数（既定 $0.23$）。 |
| `tau_ms` | `LandscapeParams` | ms | 主観強度密度のリーク平滑時定数（既定 $10$）。 |
| `roughness_k` | `LandscapeParams` | 浮動小数 | $R_{01}$ 飽和写像の肩パラメータ（既定 $(1/0.7)-1 \approx 0.4286$）。 |
| `kernel.a, b, c, d` | `ConsonanceKernel` | 浮動小数 | 双線形協和カーネル係数（既定 $1.0, -1.35, 1.0, 0.0$）。 |
| `beta`, `theta` | `ConsonanceRepresentationParams` | 浮動小数 | $C_{\mathrm{level01}}$ シグモイド傾き（$2.0$）と中立閾値（$0.0$）。 |
| `roughness_aversion` | `LandscapeParams` | 浮動小数 | $b, c, \rho$ に掛かる作曲者評価重み（既定 $1.0$）。 |
| `harmonicity_preference` | `LandscapeParams` | 浮動小数 | $a$ および密度 $H_{01}$ 指数に掛かる作曲者評価重み（既定 $1.0$）。 |
| `habituation.satiation_sec` | `HabituationParams` | s | 持続駆動下の 90% 飽和時間（既定 $5.0$）。 |
| `habituation.recovery_sec` | `HabituationParams` | s | 駆動停止後の 90% 回復時間（既定 $8.0$）。 |
| `habituation.ref_drive` | `HabituationParams` | 浮動小数 | 順応伝達関数の半飽和駆動定数（既定 $0.25$）。 |
| `stability` | `MeterShaping` | $[0, 1]$ | 拍アトラクタ深度（`meter_stability`、既定 $0$）。 |
| `basin_hz` | `MeterShaping` | Hz 対 | テンポ事前帯域（`temporal_basin`）。拍および `metric()`・Flora 時計を初期化。 |
| `entrainment` | `CoupledTimingSpec` | $[0, 1]$ | 共有拍引力（`metric` $0.95$）または音響文脈結合（`entrained` $0.5$, `flow` $0.05$）。 |
| `microtiming` | `CoupledTimingSpec` | 周期 | `metric()` Voice の符号付き拍位相オフセット。 |
| `intrinsic_rate` | `CoupledTimingSpec` | Hz | `entrained()`/`flow()` の固定身体速度（既定 $2.0$）。 |
| `follow_rhythm` | `PhonationControl` | $[0, 1]$ | `entrained()`/`flow()` の Voice の発音時刻における、共有リズムの重み（既定 $0$）。 |
| `temperature` | `PitchCore` | 浮動小数 $\ge 0$ | 音高探索の確率性（$0$ で貪欲収束、大きいほど探索的）。 |
| `move_on` | `PitchCore` | $\mathrm{s}^{-1} \ge 0$ | 落ち着いた音高を離れて、評価の別の峰へ移る割合（既定 $0$）。 |
| `crowding_strength` / `sigma` | `PitchCore` | 浮動小数 / cents | 基音占有反発の強度とガウス幅（既定 $60\,\mathrm{cents}$）。 |
| `endurance_sec` / `recovery_sec` | `LifecycleConfig` | s | `VoiceLife` のゼロ適合枯渇時間および最大適合回復時間。 |
| `dissonance_penalty` | `LifecycleConfig` | 浮動小数 $\ge 0$ | ゼロ適合寿命を保ったまま高協和域での延命度合いを決める係数。 |
| `dcc.coupling_strength` | `DccConfig` | $[0, 1]$ | `ListenerTwin` 静的引力フィードバック強度（既定 $0.0$）。 |

# 付録 B：数理要約

**協和カーネル、シグモイド水準、配置密度質量：**

$$ C_{\mathrm{score}} = a\,H_{01} + b\,R_{01} + c\,H_{01}R_{01} + d $$

$$ C_{\mathrm{level01}} = \frac{1}{1 + e^{-\beta(C_{\mathrm{score}} - \theta)}}, \qquad C_{\mathrm{density\_mass}} = \max\!\big(0,\; H_{01}^{w_H}(1 - \rho_{\mathrm{eff}} R_{01})\big) $$

**ランドスケープ順応と実効表現：**

$$ d_i^{\mathrm{raw}} = \frac{s_i}{\max_j s_j}, \qquad d_i = \frac{d_i^{\mathrm{raw}}}{d_i^{\mathrm{raw}} + r_{\mathrm{ref}}}, \qquad h_i(t + \Delta t) = a\,h_i(t) + (1 - a)\,d_i, \quad a = e^{-\Delta t/\tau} $$

$$ C_{\mathrm{score},i}^{\mathrm{eff}} = \theta + (C_{\mathrm{score},i} - \theta)(1 - h_i), \qquad C_{\mathrm{density\_mass},i}^{\mathrm{eff}} = (1 - h_i)\,C_{\mathrm{density\_mass},i} $$

**粗さ畳み込みと生理的飽和：**

$$ R_{\mathrm{shape}}(z) = \int A(\tau)\,K_{\mathrm{rough}}(z - \tau)\,d\tau, \qquad R_{01}(x; k) = \begin{cases} 0 & x \le 0 \\ \frac{x}{1+k} & 0 < x < 1 \\ 1 - \frac{k}{x+k} & x \ge 1 \end{cases} $$

**調波性（兄弟投影アルゴリズム）：**

$$ \mathrm{Roots}[i] = \left(\sum_{k=1}^{K} k^{-\rho}\,A[i + \log_2(k)]\right)^{\gamma} $$

$$ H[i] = \max\!\left(0,\; \sum_{m=1}^{K} m^{-\rho}\,\mathrm{Roots}[i - \log_2(m)] - (1 - w_{\mathrm{diag}})\left(\sum_{k=1}^{K} k^{-2\rho}\right) A[i]\right) $$

**創発する拍節（Hopf 振動子とオンセット補正）：**

$$ \dot r = \alpha r + \beta r^3 + F_a\,g\,s(t)\cos\varphi, \qquad T^+ = T^-\!\left(1 + \eta_p g\frac{\sin\epsilon_{j-1}}{2\pi}\right), \qquad \varphi^+ = \varphi^- - \eta_\varphi g\sin\epsilon_j $$

**Voice 代謝（`VoiceLife`, $E \in [0, 1]$）：**

$$ b = \frac{1}{T_e(1 + p_d)}, \qquad \Delta E_{\mathrm{basal}} = -b\big[1 + p_d(1 - C_{\mathrm{level01}}^{\mathrm{eff}})\big]\,\Delta t, \qquad \Delta E_{\mathrm{recovery}} = \frac{V(C^{\mathrm{eff}})}{T_r}\,\Delta t, \qquad \Delta E_{\mathrm{attack}} = -f_c + f_r\,C_{\mathrm{level01}}^{\mathrm{eff}} $$

**Voice `CouplingClock`、Flora 生態速度、Rain の拍節重み：**

$$ f_{\mathrm{eff}} = (1 - \ell)f_{\mathrm{int}} + \ell f_{\mathrm{beat}}, \qquad \dot\varphi = f_{\mathrm{eff}}\big(1 + \ell K\,\mathrm{err}(\varphi_{\mathrm{beat}} - \varphi)\big), \qquad \ell = \kappa\,c $$

$$ p_{\mathrm{flora}} = \frac{f}{2}\min\{k, 20r\}, \qquad w_{\mathrm{rain}}(\boldsymbol{\varphi}) = \frac{1}{Z}\exp\!\left(\sum_m \kappa_m(\cos\varphi_m - 1)\right) $$
