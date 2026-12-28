# 次のセッションの始め方

1. 現在の依頼と対象ブランチを確認する。`git status --short --branch`、
   `git worktree list`、対象の履歴で、共有 checkout の差分と自分の作業を区別する。
   旧ブランチの再利用時は、作業手順を現在の [AGENTS.md](../../AGENTS.md) と照合する。
   実験の条件と取得物は、その版の登録に従う。
2. 続きの作業では、[現行計画](plan-current.md)と、共有 checkout の
   `.orchestration/status.md` で該当する単位を探す。同じ単位の最新の
   `report.md` または `HANDOFF.md` で、完了、保留、次の作業を確かめる。
   終了した計画の途中の指示を再実行しない。
3. 長い取得を再開する前に、対応するソース、実行ファイル、稼働状態、既存出力、
   終了記録を確認する。[運用手順](../operations/orchestration.md)に従い、
   既存の取得を自動で再起動しない。実機の PipeWire を停止・再起動する V5 は別途承認が要る。

## 再開点（2026年12月29日）

- 公開版は v0.6.8（2026年12月29日）。デモは Rain、Line、Colony、Entrances の四曲。
  拍は打音から読む（台帳 §9.3.159）。公開後の作者の試聴と、iPhone・iPad での
  Entrances の通し再生は、記録がまだない。
- Entrances の計算を軽くした（台帳 §9.3.160）。
  次に軽くする候補は `.orchestration/units/ENTRANCES-COST-20261226/report.md` にある。
  v0.6.7 に入り、公開デモもこの版を使う。
- 一度示した拍は、聴き手が保つ間、薄く残す（台帳 §9.3.161）。v0.6.8 に入った。
- Voice に動く身体を持たせる語 `move_along` と `gather_moves` を足した（台帳 §9.3.162）。
  Entrances が使い、演奏が v0.6.7 から変わる。v0.6.8 に入り、公開デモもこの版を使う。
  実機では未確認。
- 発音時刻の共通の地形（`follow_rhythm`）と `move_on`、`tie_repeats` は `main` にある。
  それより前の時間の DCC の試作は、通常版に入れず、それぞれの研究ブランチに残している。
  単位ごとの結果と作者の返答は `status.md` の DCC の行から探す。
- Trace（`V070-PLAN-20261213`）の試聴と作品への採用は、研究の完了と分けて扱う。
  試聴前に順序の鍵や比較画面を開かない。
- [旧再開手順](next-session-history-20261207.md)には当時の判断と証拠の所在を残した。
  [過去の取得物の扱い](../operations/evidence-locations.md)も必要な箇所だけ参照する。
