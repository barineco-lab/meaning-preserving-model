# meaning-preserving-model

このリポジトリでは、文の意味と前提を保って応答する言語モデルの構成手法と、その実証記録を公開しています。自然言語のシグナルをそのまま扱うと、モデルは代理指標に流れてしまうため、文章や表記から推論を切り離す必要があります。この原理の理論的な説明は `epistemic-foundations` ( [サイト](https://barineco-lab.github.io/epistemic-foundations/bridges/meaning-preserving-model) と [リポジトリ](https://github.com/barineco-lab/epistemic-foundations) ) に記載しており、本リポジトリでは具体的な実験条件と検証結果をまとめています。

## 関連リポジトリ

- 理論と方法論: `epistemic-foundations` ( [サイト](https://barineco-lab.github.io/epistemic-foundations/) と [リポジトリ](https://github.com/barineco-lab/epistemic-foundations) )
- 観測商と証明書: [neco-quotient](https://github.com/barineco/neco-quotient)
- 構成的四値判定と残余: [necoherence](https://github.com/barineco/necoherence)
- 離散の明示商探索: [neco-morph](https://github.com/barineco-lab/neco-morph)

## 実証結果の概要

### 1. 学習前のデータ検査と未学習の態への転移

訓練データと評価データに対し、正しい意味規則と表層の競合規則の予測を学習前に比較し、両者が十分に分離していることを確かめたうえで [neco-quotient](https://github.com/barineco/neco-quotient) `v0.4.2` 準拠の JSON 証明書を発行しています。証明書にはデータ本体と各規則の予測ファイルの SHA-256 ハッシュ値を記録しており、コマンドライン ( `python3 -m toolkit.identifiability.cli verify` ) から実ファイルと照合して検証できます。

識別性を備えた訓練分布では最終応答の正答率が向上します。中間層の介入学習 ( IIT ) でも、訓練側に受身文を加えて態をまたぐ識別性を与えた条件では、未学習クラス ( 「教える」と使役 ) への介入転移におけるランダム対照との差が、能動動詞のみで訓練した基本条件の 3〜4 倍に伸びました ( [役割合成](docs/experiments/role-composition.md) と [介入学習 IIT](docs/experiments/iit.md) ) 。

### 2. オープンウェイト 4 系列での局所編集

オープンウェイトの言語モデルでは、線形プローブで中間層から格助詞「に」の役割を読み取れる一方で、最終応答では表層の偏りに引きずられる、という断絶が観測されました。識別性を備えたデータを用いて下位層だけを軽量な LoRA アダプタで調整したところ、Qwen3 や日本語特化モデルを含む 4 つのモデル系列すべてで、一般常識評価 ( `JCommonsenseQA` 200 件 ) の水準を保ったまま自然日本語 384 件の正答率が大きく改善しました。さらに `Qwen3-4B` での介入実験 ( activation patching ) でも、因果的な読み出し経路の回復を確認しています ( [機構解析と対照実験](docs/experiments/mechanism-and-controls.md) と [役割合成](docs/experiments/role-composition.md) ) 。

### 3. 層帯別の LoRA アダプタ合成と実用境界

ベースモデル `Qwen3-4B` の重みを凍結したまま、機能ごとに対応する層帯で 3 つの軽量 LoRA アダプタを独立に学習しました。

- 下位層 ( 層 0〜15 ) : 格助詞や態による役割理解
- 中盤層 ( 層 8〜17 の 10 層分散、または層 16〜17 の非重複 2 層 ) : 記述の事実への依拠と前提条件の保持
- 後半層 ( 層 18〜25 ) : 出力言語の切り替え

各アダプタは推論前にベースモデルの重みに加算して統合するため、推論時の追加遅延は生じません。訓練データの交絡を取り除いた分散 10 層帯の構成では、3 つを同時に統合しても互いの働きを壊さず動作し、実務日本語 24 文で 21 件に正答しました。4 ビットおよび 8 ビット量子化での耐性や、非重複 2 層帯と実務日本語に残る適用境界の詳細は各実験記録にあります ( [根拠依拠と 3 部品合成](docs/experiments/anchor-and-composition.md) と [ローカル実行・量子化・実務日本語](docs/experiments/practicality.md) ) 。

### 4. 合成世界での因果局在化と明示商との照合

訓練分布を完全に制御できる小さな合成世界で、事前学習なしの文字単位モデルでも論理判断と複数文参照を獲得できることを確かめました。

さらに同じ合成世界の共有テストベッド上で、最小対の交換介入によって意味変数を指定の部分空間に局在化させた連続モデルは、線形プローブの補助損失だけを加えた対照モデルと介入一致率で明確に分離しました。離散の明示商探索 ( [neco-morph](https://github.com/barineco-lab/neco-morph) ) が得た 18 ブロックの不変商と各群の最良シードを比較したところ、反実仮想介入で高い一致を示したのはこの連続モデルだけです。両者が書き出す `neco-quotient` 証明書は、Rust 実装と Python 実装の双方で実ファイルから再計算した基準値と照合して検証できます。

収録済みの共有テストベッド `v1` の制約、長文の複雑課題で全 3 群とも収束基準に届かなかった点、および明示商との比較に残る 2 件の残余の詳細は [参照マイクロワールド](docs/experiments/microworld.md) に記載しています。

## 3 つのアダプタを統合する最短手順

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base_id = "Qwen/Qwen3-4B"
rev = "1cfa9a7208912126459214e8b04321603b3df60c"
model = AutoModelForCausalLM.from_pretrained(base_id, revision=rev, dtype="bfloat16")
for path in (
    "parts/qwen3-4b-role-v2",
    "parts/qwen3-4b-output-language",
    "parts/qwen3-4b-anchor-fact",
):
    model = PeftModel.from_pretrained(model, path).merge_and_unload()
```

## 構成

- 文書 ( [文書一覧](docs/README.md) ) : 構成手法および各実験の記録
- 共通ツールキット ( [ツールキット案内](toolkit/README.md) ) : 学習前同定検査および残余記録の検証ツール群
- ベンチマーク ( [ベンチマーク一覧](benchmarks/README.md) ) : 学習前同定証明書つきのデータセット一式
- 学習済み LoRA アダプタ ( [アダプタ一覧](parts/README.md) ) : 4 つのアダプタと Adapter Card ( `ADAPTER_CARD.md` )
- 再現環境 ( [再現環境案内](repro/README.md) ) : 実験結果の要約 JSON と再現スクリプト

## ライセンスと外部資産

本リポジトリで作成した成果物と学習済み LoRA アダプタは、[非営利ライセンス](LICENSE) ( PolyForm Noncommercial License 1.0.0 ) の下で提供します。外部モデルと評価データセットの権利帰属は [外部資産一覧](NOTICE.md) にあります。
