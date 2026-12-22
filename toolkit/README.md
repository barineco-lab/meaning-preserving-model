# 学習前同定検査・残余記録・変換ツールキット

学習前のデータ検査、評価結果の集計、Adapter Card の生成、および重み形式の変換を行う Python ツールキットです。証明書の形式は [neco-quotient](https://github.com/barineco/neco-quotient) `v0.4.2` に、四値判定 ( 失敗・停止・残余・確定 ) は [necoherence](https://github.com/barineco/necoherence) に準拠しています。

## 依存関係のインストール

依存パッケージは [pyproject.toml](../pyproject.toml) と [requirements.txt](requirements.txt) に記載しています。

```bash
python3 -m pip install -r toolkit/requirements.txt
```

## モジュール構成

| モジュール | 役割 |
|---|---|
| `identifiability/certificate.py` | JSON 証明書の発行と、実ファイル SHA-256・再計算基準値との照合 |
| `identifiability/precheck.py` | 学習・評価前の意味規則と表層競合の分離検査、四値判定付き証明書出力 |
| `identifiability/ledger.py` | 単一・複数シード結果からの棄却候補、判定不能、上限到達の四値集計 |
| `identifiability/adapter_card.py` | 残余記録 JSON と重み・証明書の SHA-256 からの Adapter Card 生成 |
| `identifiability/convert_adapters.py` | PEFT・MLX 形式間の可逆変換 ( 誤差 0.0 を検査 ) と GGUF マニフェスト出力 |
| `identifiability/cli.py` | `precheck`・`ledger`・`verify` の各コマンドを提供する CLI |

CLI は判定状態が「確定」または検証合格でない場合、非ゼロの終了コードを返します。

## 検証コマンド

```bash
PYTHONPATH=. python3 -m pytest toolkit/tests -q
PYTHONPATH=. python3 -m toolkit.identifiability.cli verify \
  --certificate benchmarks/role-composition/v2.1/train-identifiability-certificate.json \
  --predictions benchmarks/role-composition/v2.1/role-v2-train-predictions.jsonl \
  --data benchmarks/role-composition/v2.1/role-v2-train.jsonl \
  --source-id role-v2.1-train --source-rev v2.1 --coordinate train_all \
  --mode train --min-diff 64
```
