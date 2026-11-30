# 公開ベンチマークと学習前同定証明書

役割合成および根拠依拠・反実仮想・対人表現分離の主要分割は、学習または評価の前に `toolkit.identifiability.check_rule_identifiability` で機械検査し、判定状態「確定」の学習前同定証明書 JSON を同梱しています。出力言語切り替えの評価集合と役割交差の補助集合には、決定的な 3 言語分類器および項目ごとの候補規則照合を適用します。

| ディレクトリ | 内容と件数 | 学習前同定証明書・採点方式 |
|---|---|---|
| `role-composition/` | 役割合成の訓練分布、自然日本語ベンチマーク、動詞・役割交差評価集合 | 訓練・評価の学習前同定証明書 2 本を同梱し、動詞交差評価は 8 候補の決定的照合で採点 |
| `anchor-and-counterfactual/` | 複数対象根拠依拠、反実仮想と誤前提、対人表現と事実結論の分離 ( 接頭辞 `s3_` ) | 根拠依拠・反実仮想・誤前提・対人分離の 5 基準が確定した証明書 JSON を同梱 |
| `output-language/` | 日・英・中の 3 言語出力切り替え評価集合 ( 606 件 ) | 決定的な 3 言語分類器と人物照合で採点 |

各評価集合の収録ファイルと件数は次のとおりです。

- 役割合成の訓練分布 ( 1,736 件。競合候補照合対象の 1,482 件に予測表と証明書を付与 ) : `role-composition/role-v2-train.jsonl`
- 役割合成の訓練証明書: `role-composition/train-identifiability-certificate.json`
- 生成器外の自然日本語ベンチマーク ( 384 件 ) : `role-composition/natural-ja-benchmark.jsonl`
- 自然日本語ベンチマークの評価証明書: `role-composition/eval-identifiability-certificate.json`
- 訓練・未学習動詞の役割交差評価集合 ( 3,584 件 ) : `role-composition/e16-items.jsonl`
- 根拠依拠・反実仮想・対人分離の事前検査証明書 ( 根拠依拠 384 件、反実仮想と誤前提 128 件、対人分離 64 件の各訓練・評価分割 ) : `anchor-and-counterfactual/s3_identifiability_gates.json`
- 3 言語出力切り替え評価集合 ( 606 件 ) : `output-language/language-eval.jsonl`

実務日本語 24 文 ( 障害引き継ぎ・契約交渉・監査準備・社内規定・未指定保留・反実仮想 ) は `repro/logical_learning/benchmark_apple_silicon.py` に内蔵しています。
