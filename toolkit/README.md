# 学習前識別チェッカー・残余記録・変換ツールキット

公開済みの [neco-quotient](https://github.com/barineco/neco-quotient) の証明書規約および [necoherence](https://github.com/barineco/necoherence) の四値判定規約 ( 確定・残余・停止・失敗 ) に沿う補助ツール群です。学習前の規則同定検査、複数シードの残余記録、公開記録カードの機械生成、および無損失の形式変換を提供します。

## モジュール構成

- 証明書 ( `identifiability/certificate.py` ) : キー順不変の正規 JSON 生成、SHA-256 ダイジェスト算出、および 6 条件の証明書受理検証 ( `admit` )
- 学習前検査 ( `identifiability/precheck.py` ) : 訓練分布および評価分布において意味規則とすべての表層競合候補が規定件数以上で分離されるかを学習前に機械検査し、四値判定つき証明書を構築
- 残余記録 ( `identifiability/ledger.py` ) : 単一実行および複数シードの候補棄却・残存候補集合・トークン上限件数・四値判定と認識状態更新の自動計算
- 記録生成 ( `identifiability/adapter_card.py` ) : 残余記録 JSON と重み SHA-256 からの公開記録カード機械生成
- 形式変換 ( `identifiability/convert_adapters.py` ) : PEFT 形式から MLX 形式への無損失変換 ( 往復最大誤差 `0.0` でない場合は例外を送出 ) と GGUF 変換マニフェスト出力
- コマンドライン実行 ( `identifiability/cli.py` ) : 学習前検査と残余記録照合の CLI

## 検証コマンド

```bash
PYTHONPATH=. python3 -m pytest toolkit/tests -q
```
