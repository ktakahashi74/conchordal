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

## 研究の再開点（2026年12月14日）

- 時間の DCC は `work/temporal-dcc-20261214` の `79683867` まで。
  `.orchestration/units/DCC-FORM-20261214/report.md` に実装と検査の記録がある。
  この時点で試聴準備まで完了。作者の回答があるかは最新の記録を確認する。
- `V070-PLAN-20261213` は終了。Trace の試聴と作品への採用は研究の完了と分けて扱う。
  試聴前に順序の鍵や比較画面を開かない。
- [旧再開手順](next-session-history-20261207.md)には当時の判断と証拠の所在を残した。
  [過去の取得物の扱い](../operations/evidence-locations.md)も必要な箇所だけ参照する。
