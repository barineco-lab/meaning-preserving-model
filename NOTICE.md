# 外部資産の権利帰属とライセンス境界

本リポジトリで作成した成果物と学習済み LoRA アダプタは [非営利ライセンス](LICENSE) ( PolyForm Noncommercial License 1.0.0 ) の下で提供します。外部の基盤モデルおよび評価データセットについては、再現スクリプトから固定リビジョンハッシュで参照して利用します。

## 外部資産の一覧

| 外部資産 | ライセンス | 本リポジトリでの扱い |
|---|---|---|
| `Qwen/Qwen3-0.6B` ( `c1899de289a04d12100db370d81485cdf75e47ca` ) | Apache 2.0 | 基盤重みはリビジョン参照のみ。対照実験の評価要約を収録 |
| `Qwen/Qwen3-1.7B` ( `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` ) | Apache 2.0 | 基盤重みはリビジョン参照のみ。対照実験の評価要約を収録 |
| `Qwen/Qwen3-4B-Base` ( `906bfd4b4dc7f14ee4320094d8b41684abff8539` ) | Apache 2.0 | 基盤重みはリビジョン参照のみ。対照実験の評価要約を収録 |
| `Qwen/Qwen3-4B` ( `1cfa9a7208912126459214e8b04321603b3df60c` ) | Apache 2.0 | 基盤重みはリビジョン参照のみ。派生差分重みを `parts/` 配下に収録 ( [学習済み LoRA アダプタ一覧](parts/README.md) ) |
| `Qwen/Qwen3-8B` ( `b968826d9c46dd6066d109eabc6255188de91218` ) | Apache 2.0 | 基盤重みはリビジョン参照のみ。評価要約と再現スクリプトを収録 |
| `sbintuitions/sarashina2.2-3b-instruct-v0.1` ( `4f3626fb1b64b3e97c908e67f27b2d627ba2a999` ) | MIT | 基盤重みはリビジョン参照のみ。評価要約と再現スクリプトを収録 |
| `tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5` ( `b1f8317099a97e790ec872c1225ca155979b4816` ) | Llama 3.1 Community | 基盤重みはリビジョン参照のみ。評価要約と再現スクリプトを収録 |
| `sbintuitions/JCommonsenseQA` ( `b72d3115609bed00c386701fcb40234a1fd08c7a` ) | CC BY-SA 4.0 | 訓練時の KL 正則化 ( 訓練分割 ) と評価時の常識保持確認 ( 検証分割 ) で固定リビジョン参照 |
| [neco-quotient](https://github.com/barineco/neco-quotient) | MIT | 依存する外部基盤として参照 |
| [necoherence](https://github.com/barineco/necoherence) | MIT / AGPL-3.0-only | 依存する外部基盤として参照 |
