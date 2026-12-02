# 再現環境と検証済み要約 JSON

このディレクトリには、文書群 [docs/README.md](../docs/README.md) および `docs/experiments/` 配下の全実験ページの数値を裏付ける検証済み要約 JSON、再現スクリプトおよび参照マイクロワールドの実装を収めています。用語の定義は [docs/terminology.md](../docs/terminology.md) にまとめています。

## 構成

- 要約 JSON 群 ( `summaries/` ) :
  - 対照実験 ( `summaries/controls/` ) : 表層ベースライン・nested layer selection・2×2 書式統一・最大トークン数の打ち切り検証
  - 介入学習 IIT ( `summaries/iit/` ) : 全 8 条件 27 実行の要約 JSON
  - 役割合成 v2 ( `summaries/role-v2/` ) : 4 系列モデルの全シード評価と activation patching 4 条件
  - 根拠依拠と 3 部品合成 ( `summaries/anchor-and-composition/` ) : 5 シード・層帯対照・全 13 セル合成マトリクスおよび正規 3 言語切替再集計
  - ローカル実用化 ( `summaries/practicality/` ) : 実機 MPS ( Apple Silicon の GPU バックエンド ) 計測 5 条件、5 方式の 4 ビット・8 ビット量子化耐性 4 構成、実務 24 文比較、および無損失変換マニフェスト 4 件
  - 参照マイクロワールド ( `summaries/microworld/` ) : 線形プローブ・勾配診断・単一要因比較・5 シード再現・均一深さ掃引・排他枠同定・文字単位モデルの結果 JSON
  - 参照マイクロワールド同値性比較 ( `summaries/microworld-equivalence/` ) : 下方不変性 5 シード比較、因果局在化 3 群 5 シード比較、明示商 `neco-morph` の探索結果、経路間照合要約および Rust・Python 双方向検証済みの正規 JSON 証明書
  - 再学習・交絡解消系列 ( `summaries/track2b/` ) : 役割合成 v2.1 ( 5 シード ) 、出力言語切り替え v2 ( 3 シード ) 、根拠依拠 v2 ( 分散帯・非重複帯各 3 シード ) 、3 部品同時合成 ( v1・v2 評価 ) および実務日本語 24 文の集計要約 JSON
- 加算的意味編集の再現スクリプト ( `logical_learning/` ) :
  - 役割合成と根拠依拠のデータ生成: `prepare_v2.py` と `prepare_s3.py`
  - 出力言語 v2 のデータ生成と学習: `prepare_output_language_v2.py` と `train_output_language_v2.py`
  - 役割合成と根拠依拠のアダプタ学習: `train_role_v2.py` と `train_anchor_s3.py`
  - 自然日本語と因果介入の評価: `eval_natural_ja.py` と `eval_causal_patching.py`
  - 全スイート合成評価: `eval_suite_all.py`
  - 実機 MPS 計測および量子化耐性検証: `benchmark_apple_silicon.py` と `eval_quantization.py`
- 参照マイクロワールド ( `microworld/` ) : ゼロから学習する 3 判断および文字単位モデルの再現コード、下方不変性と因果局在化および明示商との経路間照合モジュール、単体試験 217 件

## 参照マイクロワールドの単体試験と経路間照合

```bash
cd repro/microworld && python3 -m pytest tests -q
python3 -m src.localization.experiment --mode h2 --seeds 101 202 303 404 505 --device cpu --workers 12
python3 -m src.localization.compare_pathways --solver-bin /path/to/microworld-quotient-solver
```
