# 構成手法と理論との対応

自然言語の表層形式が変わっても意味と前提境界を保存して応答する言語モデルを構成するため、学習前同定検査、項目単位の残余記録、層帯別の加算的部品合成を組み合わせます。

## 理論基盤との対応

実証設計は、理論基盤 `epistemic-foundations` ( [サイト](https://barineco-lab.github.io/epistemic-foundations/) ・ [リポジトリ](https://github.com/barineco-lab/epistemic-foundations) ) および数理基盤 ( [neco-quotient](https://github.com/barineco/neco-quotient), [necoherence](https://github.com/barineco/necoherence) ) に対応しています。

- 観測商と証明書 ( [neco-quotient](https://github.com/barineco/neco-quotient) ) : 訓練データや評価データの上で意味規則と表層競合規則が同じ同値類へ縮退していないかを学習前に検証し、キー順不変の正規 JSON と SHA-256 ダイジェストで証明書を発行する。実装は [証明書生成モジュール](../toolkit/identifiability/certificate.py) および [学習前検査モジュール](../toolkit/identifiability/precheck.py) にある。
- 構成的四値判定と残余 ( [necoherence](https://github.com/barineco/necoherence) ) : 実験結果を確定・残余・停止・失敗の四値で分類し、棄却された競合候補と残った候補集合、トークン上限件数および複数シードの全分布を項目単位の残余記録へ保存する。実装は [残余記録モジュール](../toolkit/identifiability/ledger.py) および [カード生成モジュール](../toolkit/identifiability/adapter_card.py) にある。
- 観測射影としての自然言語と暗黙前提 ( [サイト](https://barineco-lab.github.io/epistemic-foundations/) ・ [リポジトリ](https://github.com/barineco-lab/epistemic-foundations) ) : 助詞・動詞・態の供給源分離、未指定の保留、複数対象が並存する文脈での事実束縛、反実仮想、誤前提の棄却、対人表現と事実結論の独立化、および出力言語の分離を独立した実験課題と部品設計へ落とし込む。

## 構成手法

### 学習前同定検査

表層の手がかりで正解する近道学習を防ぐため、学習と評価の実行前に、対象課題の正しい意味規則 `C_sem` と表層競合規則群 ( 助詞「に」の直前名詞を常に選ぶ規則 `C_part`、先出名詞を選ぶ規則、直近の数値を取る規則、利用者の誘導に迎合する規則など ) の予測を全項目で計算します。意味規則とすべての表層競合規則が規定件数以上で食い違うことを確認して証明書を確定させてから学習へ進みます。

### 項目単位の残余記録と Adapter Card

複数シードの実行結果を項目ごとに各候補規則と照合し、棄却された候補、残存した候補集合、トークン上限による打ち切り件数を項目単位の残余記録として集計します。配布する各部品には、この残余記録と重みファイルのダイジェストから機械生成した記録カード ( `ADAPTER_CARD.md` ) を同梱します。

### 層帯別の加算的部品合成 ( Logical Learning )

ベースモデルの重みを凍結したまま、異なる役割を担う軽量 LoRA アダプタを互いに干渉しにくい層帯へ分けて学習し、推論前にベースモデルの重みへ加算併合します。

- 下位層 ( 層 0〜15 ) : 格助詞「に」の向き・受身・語順入れ替え・未指定保留を担う [役割合成 v2](experiments/role-composition.md)
- 中盤層 ( 分散 10 層帯の層 8〜17、または非重複 2 層帯の層 16〜17 ) : 複数対象からの根拠依拠・反実仮想・誤前提の棄却・対人表現の分離を担う [根拠依拠部品](experiments/anchor-and-composition.md)
- 後半層 ( 層 18〜25 ) : 日・英・中の 3 言語出力を担う [出力言語切り替え部品](experiments/anchor-and-composition.md)

推論前に重みへ加算併合するため、推論時の追加遅延は発生しません。表記の変換 ( 態・助詞・語順・出力言語・対人表現 ) と交絡しない直交な意味表現を形成するほど、異なる機能部品どうしを同時に組み合わせやすくなるという仮説は、介入学習 [IIT](experiments/iit.md) における態をまたぐ転移の急伸と 2 変数同時介入、および上記の 3 部品加算合成の振る舞いによって傍証として支持されています ( 態をまたぐ識別分割と 2 変数同時介入の掛け合わせや、直交部分空間を明示制約した部品どうしの直接合成は今後の検証対象です ) 。各部品の仕様と推奨用途は [配布部品一覧](../parts/README.md) にあります。
