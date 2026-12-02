# 公開ベンチマークと学習前同定証明書

役割合成および根拠依拠・反実仮想・対人表現分離の主要分割は、学習または評価の前に `toolkit.identifiability.check_rule_identifiability` で機械検査し、判定状態「確定」の学習前同定証明書 JSON を同梱しています。出力言語切り替えの評価集合と役割交差の補助集合には、決定的な 3 言語分類器および項目ごとの候補規則照合を適用します。

| ディレクトリ | 内容と件数 | 学習前同定証明書・採点方式 |
|---|---|---|
| `role-composition/` | 役割合成の訓練分布 ( v2 初版および現行採用の v2.1 ) 、自然日本語ベンチマーク、動詞・役割交差評価集合 | 訓練・評価の学習前同定証明書 ( 評価側には主語競合候補を追加検証 ) を同梱し、動詞交差評価は 8 候補の決定的照合で採点 |
| `anchor-and-counterfactual/` | 複数対象根拠依拠、反実仮想と誤前提、対人表現と事実結論の分離 ( v1 初版および全 4 不等号・否定誘導拡張の現行採用 v2 ) | v1 の 5 基準および v2 の 8 検査すべてが単一同値類で確定した証明書を同梱 |
| `output-language/` | 日・英・中の 3 言語出力切り替え評価集合 ( 606 件 ) および二名併記除去・保留追加の現行採用 v2 訓練分布 ( 1,764 件 ) | 決定的な 3 言語分類器・人物照合、および v2 訓練分布の学習前同定証明書を同梱 |
| `microworld-equivalence/` | 下方不変性・因果局在化・明示商比較の共有テストベッド ( 訓練 1,200 件、検証 360 件、評価 6 分割 1,800 件、反実仮想 360 対 ) | 学習前同定証明書 ( 状態確定 ) および双方向検証対象のダイジェストを同梱 |

各評価集合の収録ファイルと件数は次のとおりです。

- 役割合成 v2 初版の訓練分布 ( 1,736 件 ) : `role-composition/role-v2-train.jsonl`
- 役割合成 v2.1 の訓練分布 ( 2,648 件、現行採用 ) : `role-composition/v2.1/role-v2-train.jsonl`
- 役割合成 v2 初版の訓練証明書: `role-composition/train-identifiability-certificate.json`
- 役割合成 v2.1 の訓練証明書 ( 現行採用 ) : `role-composition/v2.1/train-identifiability-certificate.json`
- 生成器外の自然日本語ベンチマーク ( 384 件 ) : `role-composition/natural-ja-benchmark.jsonl`
- 自然日本語ベンチマークの評価証明書: `role-composition/eval-identifiability-certificate.json`
- 訓練・未学習動詞の役割交差評価集合 ( 3,584 件 ) : `role-composition/e16-items.jsonl`
- 根拠依拠・反実仮想・対人分離の事前検査証明書 ( v1 初版・5 基準 ) : `anchor-and-counterfactual/s3_identifiability_gates.json`
- 根拠依拠・反実仮想・対人分離の事前検査証明書 ( v2 現行採用・8 検査 ) : `anchor-and-counterfactual/v2/s3_identifiability_gates.json`
- 3 言語出力切り替え評価集合 ( 606 件 ) : `output-language/language-eval.jsonl`
- 3 言語出力切り替え v2 の訓練証明書 ( 1,764 件、現行採用 ) : `output-language/language-v2-train-identifiability-certificate.json`
- 参照マイクロワールド共有テストベッド: `microworld-equivalence/shared_testbed_v1.json`

実務日本語 24 文 ( 障害引き継ぎ・契約交渉・監査準備・社内規定・未指定保留・反実仮想 ) は `repro/logical_learning/benchmark_apple_silicon.py` に内蔵しています。
