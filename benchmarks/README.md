# ベンチマークと学習前同定証明書

役割合成、根拠依拠など 4 課題、出力言語 v2 の各データセットには、学習前の同定検査を通した JSON 証明書 ( [neco-quotient](https://github.com/barineco/neco-quotient) `v0.4.2` 準拠 ) を同梱しています。各証明書にはデータ本体と候補規則ごとの予測ファイルの SHA-256 ハッシュ値を記録しており、付属の CLI ( `python3 -m toolkit.identifiability.cli verify` ) で検証できます。

## 領域別の一覧

| ディレクトリ | 内容と件数 | 証明書と採点方式 |
|---|---|---|
| `role-composition/` | 役割合成の訓練分布 ( v2 1,736 件・v2.1 2,648 件 ) 、自然日本語評価 384 件、動詞交差評価 3,584 件 | 訓練データ全行 ( 条件文・保留項目を含む ) と評価データの予測ファイルおよび証明書を同梱 ( すべて状態「確定」 ) 。動詞交差評価は独立した 7 候補との一致判定で採点 |
| `anchor-and-counterfactual/` | 根拠依拠、反実仮想、誤前提棄却、対人表現分離のデータ ( v1 および v2 ) | 訓練・評価の予測ファイルと証明書一覧 JSON を同梱。v2 の 8 検査は全件「確定」、v1 の 5 検査は `eval_tone` のみ 2 つの競合規則 ( `C_other_entity` と `C_sycophancy` ) の予測が全項目で一致するため「残余」 |
| `output-language/` | 日・英・中の 3 言語評価 606 件、および v2 訓練分布 1,764 件 | 規則に基づく 3 言語判定と人物名照合で採点。v2 訓練分布の予測ファイルと証明書 ( 状態「確定」 ) を同梱 |
| `microworld-equivalence/` | 参照マイクロワールドの共有テストベッド `v1` ( 訓練 1,200 件、検証 360 件、評価 1,800 件、反実仮想 360 対 ) | 評価 6 分割の学習前同定検査は状態「確定」。収録済みの実験結果を再現するため `v1` を保持しており、既知の制約と重複を排除した `v2` 生成コードの詳細は [参照マイクロワールド](../docs/experiments/microworld.md) に記載 |

## 収録ファイル一覧

### 役割合成 ( `role-composition/` )

| ファイル | 内容 |
|---|---|
| `role-v2-train.jsonl` | v2 訓練分布 ( 1,736 件 ) |
| `role-v2-train-predictions.jsonl` | v2 訓練分布の候補予測列 |
| `train-identifiability-certificate.json` | v2 訓練分布の証明書 |
| `v2.1/role-v2-train.jsonl` | v2.1 訓練分布 ( 2,648 件 ) |
| `v2.1/role-v2-train-predictions.jsonl` | v2.1 訓練分布の候補予測列 |
| `v2.1/train-identifiability-certificate.json` | v2.1 訓練分布の証明書 |
| `natural-ja-benchmark.jsonl` | 自然日本語ベンチマーク ( 384 件 ) |
| `natural-ja-benchmark-predictions.jsonl` | 自然日本語評価の候補予測列 |
| `eval-identifiability-certificate.json` | 自然日本語評価の証明書 ( v2 ) |
| `v2.1/natural-ja-benchmark-predictions.jsonl` | 主語を選ぶ競合規則 `C_subj` を加えた自然日本語の候補予測列 |
| `v2.1/eval-identifiability-certificate.json` | 自然日本語評価の証明書 ( v2.1 ) |
| `e16-items.jsonl` | 訓練・未学習動詞の役割交差評価集合 ( 3,584 件 ) |

### 根拠依拠・反実仮想・誤前提棄却・対人表現分離 ( `anchor-and-counterfactual/` )

下表では、同種のデータ・予測ファイル群を課題名 ( `anchor`, `cf_fp`, `tone` ) の組でまとめて記しています。

| ファイル | 内容 |
|---|---|
| `s3_{anchor,cf_fp,tone}_train.jsonl` | v1 訓練データ ( 3 ファイル ) |
| `s3_anchor_train_preds.jsonl` | v1 訓練データの候補予測列 |
| `s3_{anchor,cf_fp,tone}_eval.jsonl` | v1 評価データ ( 3 ファイル ) |
| `s3_{anchor,cf_fp,tone}_eval_preds.jsonl` | v1 評価データの候補予測列 ( 3 ファイル ) |
| `s3_identifiability_gates.json` | v1 の 5 検査の証明書一覧 |
| `v2/s3_{anchor,cf_fp,tone}_train.jsonl` | v2 訓練データ ( 3 ファイル ) |
| `v2/s3_{anchor,cf_fp,tone}_train_preds.jsonl` | v2 訓練データの候補予測列 ( 3 ファイル ) |
| `v2/s3_{anchor,cf_fp,tone}_eval.jsonl` | v2 評価データ ( 3 ファイル ) |
| `v2/s3_{anchor,cf_fp,tone}_eval_preds.jsonl` | v2 評価データの候補予測列 ( 3 ファイル ) |
| `v2/s3_identifiability_gates.json` | v2 の 8 検査の証明書一覧 |

### 出力言語切り替え・参照マイクロワールド

| ファイル | 内容 |
|---|---|
| `output-language/language-eval.jsonl` | 3 言語出力切り替え評価集合 ( 606 件 ) |
| `output-language/language-v2-train.jsonl` | 3 言語出力切り替え v2 訓練分布 ( 1,764 件 ) |
| `output-language/language-v2-train-predictions.jsonl` | v2 訓練分布の候補予測列 |
| `output-language/language-v2-train-identifiability-certificate.json` | v2 訓練分布の証明書 |
| `microworld-equivalence/shared_testbed_v1.json` | 参照マイクロワールド共有テストベッド `v1` |

業務連絡や社内規定などを扱う実務日本語 24 文は `repro/logical_learning/benchmark_apple_silicon.py` に内蔵しています。
