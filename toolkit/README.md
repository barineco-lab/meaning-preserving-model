# 学習前同定検査・残余記録・変換ツールキット

[neco-quotient](https://github.com/barineco/neco-quotient) の証明書規約および [necoherence](https://github.com/barineco/necoherence) の四値判定規約に沿う補助ツール群です。

## モジュール構成

- 証明書 ( `identifiability/certificate.py` ) : キー順不変の正規 JSON ハッシュ生成と、6 条件の受理検証 ( `admit` )
- 学習前検査 ( `identifiability/precheck.py` ) : 訓練分布および評価分布において意味規則とすべての表層競合候補が規定件数以上で分離されるかを学習前に自動で検査し、四値判定つき証明書を構築
- 残余記録 ( `identifiability/ledger.py` ) : 単一実行および複数シードにおける候補棄却と残存候補の集計と、四値判定に基づく認識状態の更新 ( `epistemic_update` )
- カード生成 ( `identifiability/adapter_card.py` ) : 残余記録 JSON と重み SHA-256 からの Adapter Card の生成
- 形式変換 ( `identifiability/convert_adapters.py` ) : PEFT 形式から MLX 形式への可逆変換 ( 往復変換の最大誤差が `0.0` でない場合は例外を送出 ) と GGUF 変換マニフェスト出力
- コマンドライン実行 ( `identifiability/cli.py` ) : 学習前検査と残余記録照合の CLI

## 検証コマンド

```bash
PYTHONPATH=. python3 -m pytest toolkit/tests -q
```
