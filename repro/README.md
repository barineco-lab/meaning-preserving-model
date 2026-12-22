# 再現環境と評価要約 JSON

このディレクトリには、文書群 [docs/README.md](../docs/README.md) および `docs/experiments/` 配下の全実験ページの数値を裏付ける評価要約 JSON と再現コード一式を収めています。用語の定義は [docs/terminology.md](../docs/terminology.md) にまとめています。

## 構成

- 要約 JSON 群 ( `summaries/` ) :
  - 対照実験 ( `summaries/controls/` ) : プローブ対照 ( 表層ベースラインと交差検証選層 ) と書式・上限検証
  - 介入学習 IIT ( `summaries/iit/` ) : 全 8 条件 27 実行の要約 JSON
  - 役割合成 v2 ( `summaries/role-v2/` ) : 4 系列モデルの全シード評価と activation patching 4 条件
  - 根拠依拠と 3 部品合成 ( `summaries/anchor-and-composition/` ) : 層帯対照 ( 5 シード ) と全 13 セル合成マトリクスの集計
  - ローカル実用化 ( `summaries/practicality/` ) : 実機 MPS ( Apple Silicon の GPU バックエンド ) での遅延・量子化計測と、実務 24 文比較・変換マニフェスト
  - 参照マイクロワールド ( `summaries/microworld/` ) : 論理判断の相転移・排他枠同定と文字単位モデルの評価 JSON
  - 参照マイクロワールド同値性比較 ( `summaries/microworld-equivalence/` ) : 連続モデルの同値性比較 ( 下方不変性・因果局在化 ) と、明示商 `neco-morph` 照合・相互検証証明書
  - 統合評価 ( v2・v2.1 系列、`summaries/track2b/` ) : 単体シード評価と、3 部品同時合成・実務日本語 24 文の要約 JSON
  - 現行規則の判定一覧 ( `summaries/current_rule_judgments.json` ) : 元の計測 JSON 群をそのまま保存した上で、全 672 件の残余記録に現行規則 ( `residual-ledger-v2` ) を適用して導いた判定と元ファイルの SHA-256 を対応付けた一覧
- 加算的意味編集の再現スクリプト ( `logical_learning/` ) :
  - 役割合成と根拠依拠のデータ生成: `prepare_v2.py` と `prepare_s3.py`
  - 出力言語 v2 のデータ生成と学習: `prepare_output_language_v2.py` と `train_output_language_v2.py`
  - 役割合成と根拠依拠のアダプタ学習: `train_role_v2.py` と `train_anchor_s3.py`
  - 自然日本語と因果介入の評価: `eval_natural_ja.py` と `eval_causal_patching.py`
  - 全スイート合成評価: `eval_suite_all.py`
  - 実機 MPS 計測および量子化耐性検証: `benchmark_apple_silicon.py` と `eval_quantization.py`
- 参照マイクロワールド ( `microworld/` ) :
  - 論理判断モデルと文字単位モデルの再現コード: `src/` 配下
  - 因果局在化実験の実行: `src/localization/experiment.py`
  - 分割の重複を排除した `v2` テストベッド生成: `src/localization/distributions.py`
  - マイクロワールドの観測特徴抽出: `src/localization/microworld_features.py`
  - `neco-morph` ( `quotient-space-solver` ) との比較照合: `src/localization/compare_pathways.py`

## 参照マイクロワールドの単体試験と比較照合

```bash
cd repro/microworld && python3 -m pytest tests -q
python3 -m src.localization.experiment --mode h2 --seeds 101 202 303 404 505 --device cpu --workers 12
python3 -m src.localization.compare_pathways --solver-bin /path/to/quotient-space-solver
```
