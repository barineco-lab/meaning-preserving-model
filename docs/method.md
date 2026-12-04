# 実験の構成手法とツール対応

本リポジトリで用いる実験手順と、関連基盤への対応をまとめています。理論的な意味と設計原理の解説は `epistemic-foundations` の [意味保存モデル構成への接続](https://barineco-lab.github.io/epistemic-foundations/bridges/meaning-preserving-model) にあります。

## 関連基盤と実装の対応

- 観測商と証明書 ( [neco-quotient](https://github.com/barineco/neco-quotient) ) : 学習前のデータ検査と正規 JSON 証明書の発行 ( [証明書生成](../toolkit/identifiability/certificate.py) と [学習前検査](../toolkit/identifiability/precheck.py) )
- 構成的四値判定と残余 ( [necoherence](https://github.com/barineco/necoherence) ) : 項目単位の残余集計と Adapter Card 生成 ( [残余記録](../toolkit/identifiability/ledger.py) と [カード生成](../toolkit/identifiability/adapter_card.py) )
- 言語と認識論の理論 ( `epistemic-foundations` の [サイト](https://barineco-lab.github.io/epistemic-foundations/) と [リポジトリ](https://github.com/barineco-lab/epistemic-foundations) ) : 評価課題の分割と直交合成の原理

## 実験の三工程

### 1. 学習前同定検査

学習と評価の前に、課題の正しい意味規則 `C_sem` と、次のような表層の競合規則群の予測を全項目で計算します。

- 助詞「に」の直前の名詞を選ぶ規則 ( `C_part` )
- 最初に現れる名詞や直近の数値を選ぶ規則
- 誘導文に迎合する規則

意味規則とすべての競合規則の予測が規定件数以上の項目で食い違うことを確かめ、SHA-256 ダイジェスト付きの正規 JSON 証明書を発行してから学習に進みます。

### 2. 項目単位の残余記録と Adapter Card

複数シードでのモデルの出力を、項目ごとに各候補規則の予測と照合します。候補規則ごとの棄却・残存の判定結果と、トークン上限による打ち切り件数を項目単位の残余記録として保存します。

各 LoRA アダプタには、この残余記録と重みファイルのダイジェストをまとめた Adapter Card ( `ADAPTER_CARD.md` ) を同梱しています。

### 3. 層帯別の加算的アダプタ合成

ベースモデルの重みを凍結したまま、機能の異なる軽量 LoRA アダプタを互いに干渉しにくい層帯に分けて独立に学習します。推論前にベースモデルの重みに加算して統合するため、推論時の追加遅延は生じません。

- 下位層 ( 層 0〜15 ) : 格助詞「に」の向きや受身による役割理解と未指定の保留 ( [役割合成](experiments/role-composition.md) )
- 中盤層 ( 層 8〜17 の 10 層分散、または層 16〜17 の非重複 2 層 ) : 複数対象からの根拠の特定と、反実仮想や誤前提への応答 ( [根拠依拠と 3 部品合成](experiments/anchor-and-composition.md) )
- 後半層 ( 層 18〜25 ) : 日英中の 3 言語での出力切り替え ( [根拠依拠と 3 部品合成](experiments/anchor-and-composition.md) )

本構成では層帯の分離によって干渉を抑えており、重み更新を互いに直交する部分空間に明示的に制約したアダプタどうしの直接合成は今後の検証課題です。

各アダプタの仕様と推奨用途は [学習済み LoRA アダプタ一覧](../parts/README.md) にあります。
