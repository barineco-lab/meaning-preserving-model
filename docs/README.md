# meaning-preserving-model 文書

## 概要と手法

- [成立事項と残余](overview.md): 成立事項、対照実験による範囲限定、開いている残余
- [構成手法と理論との対応](method.md): 学習前同定検査、項目単位の残余記録、層帯別 LoRA 加算合成、および理論基盤の [サイト](https://barineco-lab.github.io/epistemic-foundations/) と [リポジトリ](https://github.com/barineco-lab/epistemic-foundations) との対応

## 言語モデルの機構解析と部品合成

- [先行の機構解析と対照実験](experiments/mechanism-and-controls.md): 線形プローブ・表層ベースライン・nested layer selection・2×2 書式統一対照および打ち切り検証による「読めるが使えない断絶」と v1 表層助詞残余の切り分け
- [介入学習 IIT](experiments/iit.md): 直交回転による低次元部分空間への意味変数割り当て、安定化条件、2 変数同時介入および態をまたぐ識別分割
- [役割合成 v2](experiments/role-composition.md): 学習前同定証明書を満たす訓練分布、格助詞「に」の向き・受身・語順入替・未指定保留の 4 系列再現、および activation patching による因果読み出し回復
- [根拠依拠・反実仮想・対人表現分離と 3 部品合成](experiments/anchor-and-composition.md): 複数対象根拠依拠・反実仮想・誤前提棄却・対人表現分離・出力言語切り替え、層帯対照、13 セル合成マトリクスおよび干渉の分解

## 参照マイクロワールドと実用化検証

- [参照マイクロワールド](experiments/microworld.md): ゼロから学習する合成世界での全域・排他・複数文参照、5 層相転移、枠保持同定、文字単位モデル、下方不変性の回復、因果局在化 3 群比較および明示商 `neco-morph` との経路間同値性
- [ローカル実行・量子化・実務日本語](experiments/practicality.md): 手元の計算機環境での遅延計測・無損失の形式変換・4 ビットおよび 8 ビット量子化耐性・実務日本語 24 文の適用境界

## リファレンス

- [用語索引](terminology.md): `plain` / `chat` 形式、意味規則と表層競合候補、評価指標および手法名の定義
- [共通ツールキット](../toolkit/README.md): 学習前検査・残余記録・正規 JSON 証明書・Adapter Card 生成および形式変換
- [ベンチマーク](../benchmarks/README.md): 同定証明書つきのデータセット一覧
- [配布部品](../parts/README.md): 現行推奨の 4 部品と Adapter Card
- [再現環境と要約 JSON](../repro/README.md): 実測要約 JSON、再現スクリプトおよび参照マイクロワールド実装
