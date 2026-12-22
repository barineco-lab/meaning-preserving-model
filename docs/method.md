# 実験の構成手法とツール対応

このリポジトリで用いる実験手順と、関連プロジェクトとの対応をまとめています。設計原理の解説は `epistemic-foundations` の [意味保存モデル構成への接続](https://barineco-lab.github.io/epistemic-foundations/bridges/meaning-preserving-model) にあります。

## 関連プロジェクトとの対応

| プロジェクト | 役割 | 本リポジトリの対応 |
|---|---|---|
| [neco-quotient](https://github.com/barineco/neco-quotient) `v0.4.2` | 観測商と JSON 証明書の発行・検証 | [証明書生成](../toolkit/identifiability/certificate.py)、[学習前検査](../toolkit/identifiability/precheck.py) |
| [necoherence](https://github.com/barineco/necoherence) | 四値判定 ( 失敗 > 停止 > 残余 > 確定 ) と残余集計 | [残余記録](../toolkit/identifiability/ledger.py)、[カード生成](../toolkit/identifiability/adapter_card.py) |
| `epistemic-foundations` ( [サイト](https://barineco-lab.github.io/epistemic-foundations/) / [リポジトリ](https://github.com/barineco-lab/epistemic-foundations) ) | 課題分割と直交合成の理論基盤 | 実験設計全般 |

## 実験の三工程

### 1. 学習前同定検査

学習と評価の前に、課題の正しい意味規則 `C_sem` と、次のような表層の競合規則群の予測を全項目で計算します。

- 助詞「に」の直前の名詞を選ぶ規則 ( `C_part` )
- 最初に現れる名詞や直近の数値を選ぶ規則
- 誘導文に迎合する規則

有効な競合候補が 1 件以上あり、意味規則と各競合規則の予測が規定件数以上で食い違い、かつ競合候補どうしの予測が全項目で重なる状態 ( 縮退 ) もないことを確かめたうえで、実データと予測ファイルの SHA-256 ハッシュ値を埋め込んだ正規化 JSON 証明書 ( キーを辞書順に正規化した JSON ) を発行します。学習スクリプトと検証 CLI ( `python3 -m toolkit.identifiability.cli verify` ) は、手元の実ファイルから規則版・データ参照元・対象範囲・観測列・残余集合の 5 項目を独立に再計算して証明書と照合し、すべて一致して判定状態が「確定」となった場合のみ先へ進みます。

### 2. 四値判定に基づく残余記録と Adapter Card

複数シードでのモデルの出力を、項目ごとに各候補規則の予測と照合し、`necoherence` の四値判定の優先順位 ( `失敗 > 停止 > 残余 > 確定` ) で状態を分類します。

- 失敗: データ異常、非有限値、有効競合 0 件、または証明書の不一致
- 停止: 生成トークン上限または計算予算の上限への到達
- 残余: 判定不能回答、未棄却の競合候補、縮退、またはシード間の不一致
- 確定: 上記がいずれも発生せず、意味規則だけを特定できた状態

各 LoRA アダプタには、この残余記録、証明書の SHA-256 と対象パス、および重みファイルの SHA-256 をまとめた Adapter Card ( `ADAPTER_CARD.md` ) を同梱しています。

### 3. 層帯別の加算的アダプタ合成

ベースモデルの重みを凍結したまま、機能の異なる軽量 LoRA アダプタを互いに干渉しにくい層帯に分けて独立に学習します。推論前にベースモデルの重みに加算して統合するため、推論時の追加遅延は生じません。

- 下位層 ( 層 0〜15 ) : 格助詞や受身による役割理解と未指定の保留 ( [役割合成](experiments/role-composition.md) )
- 中盤層 ( 層 8〜17 または層 16〜17 ) : 根拠の特定、反実仮想、誤前提への応答 ( [根拠依拠と 3 部品合成](experiments/anchor-and-composition.md) )
- 後半層 ( 層 18〜25 ) : 日英中の 3 言語出力切り替え ( [根拠依拠と 3 部品合成](experiments/anchor-and-composition.md) )

この構成では層帯の分離によって干渉を抑えています。重み更新を互いに直交する部分空間へ明示的に制約したアダプタどうしの直接合成は、今後の検証課題です。

各アダプタの仕様と推奨用途は [学習済み LoRA アダプタ一覧](../parts/README.md) にあります。
