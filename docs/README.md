# meaning-preserving-model 文書

## 概要と手法

- [成立事項と残余](overview.md): 成立した範囲と、対照実験で切り分けた未解決の残余
- [実験の構成手法とツール対応](method.md): 学習前同定検査や層帯別 LoRA 加算合成の手順と、理論基盤の [サイト](https://barineco-lab.github.io/epistemic-foundations/) および [リポジトリ](https://github.com/barineco-lab/epistemic-foundations) との対応

## 言語モデルの機構解析と部品合成

- [機構解析と対照実験](experiments/mechanism-and-controls.md): 線形プローブや書式統一対照による「読めるが使えない」という断絶と、表層助詞に起因する残余の切り分け
- [介入学習 IIT](experiments/iit.md): 直交回転による意味変数の部分空間割り当てと、2 変数同時介入および態をまたぐ汎化
- [役割合成](experiments/role-composition.md): 同定条件を満たす訓練分布による 4 系列再現と、activation patching による因果的な読み出し経路の回復
- [根拠依拠と 3 部品合成](experiments/anchor-and-composition.md): 根拠依拠や出力言語切り替えの層帯対照と、13 セル合成マトリクスによる干渉の分解

## 参照マイクロワールドと実用化検証

- [参照マイクロワールド](experiments/microworld.md): ゼロから学習する合成世界での 5 層相転移や文字単位モデルと、明示商 `neco-morph` との経路間同値性
- [ローカル実行・量子化・実務日本語](experiments/practicality.md): 手元環境での実行性能と、実務日本語 24 文での適用境界

## リファレンス

- [用語索引](terminology.md): 入力形式 ( `plain` と `chat` ) および評価・手法に関する用語の定義
- [共通ツールキット](../toolkit/README.md): 学習前同定検査と残余管理に用いる証明書・変換ツール群
- [ベンチマーク](../benchmarks/README.md): 同定証明書つきのデータセット一覧
- [学習済み LoRA アダプタ](../parts/README.md): 4 つのアダプタと Adapter Card
- [再現環境と評価要約 JSON](../repro/README.md): 評価結果の要約 JSON と参照マイクロワールド実装を含む再現コード
