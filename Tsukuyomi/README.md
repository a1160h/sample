# 極小つくよみちゃん / Tiny Tsukuyomi-chan

ufiesiaによる日本語会話AIの教育・研究用サンプル（非公式）です。事前学習済みモデルを使用せず、改行区切りの小規模な会話データから学習したTransformerです。

| 設定 | 値 |
|---|---|
| Transformer layers | 2 |
| Embedding | 256 |
| Attention heads | 4 |
| Vocabulary | 1026 |
| Block size | 200 |
| Parameters | 2,679,042 (FP32) |

学習データは約65 KiB、553往復（1,106発話）です。話者の特殊トークンを使わず、改行のみで発話を区切っています。

## 実行 / Run

対応する[ufiesia](https://github.com/a1160h/ufiesia)（2026年12月の改修版）と依存ライブラリが必要です。Python 3.12.8で元の教材版を確認済みです。

配布ファイルには学習済みパラメータ `params/GPTつくよみちゃん会話` とTokenizer辞書 `params/tokenizerつくよみちゃん会話` が含まれています。Tsukuyomiディレクトリから次を実行します。

```sh
python ufiesia/generate_GPT.py
```

CPU/NumPyで動作する構成です。空入力で終了します。各入力は独立して処理し、会話履歴は保持しません。小規模モデルのため、不自然・不正確な出力や学習文の再現があり得ます。重要な判断には使用しないでください。pickle形式の資産は信頼できる配布元のものだけを読み込んでください。

## 学習 / Training

学習データは同梱しません。公式配布元から取得し、発話を交互に改行区切りで並べたUTF-8テキストを `data/つくよみちゃん会話.txt` に用意します。元の学習条件は31 epochs、batch size 100、dropout 0.5です。元データの版・抽出順の一致は保証していません。再学習時の保存は既存の配布重みを上書きするため、必要なら事前に退避してください。

```sh
python ufiesia/train_GPT.py
```

## English
A tiny Japanese character-level Transformer trained from scratch on a small newline-separated dialogue dataset. This educational example runs on CPU with NumPy, using ufiesia. The training corpus is not redistributed. The model may reproduce training responses and does not maintain conversation history. 

## Credit and terms
学習データ: つくよみちゃん会話AI育成計画 / Tsukuyomi-chan dialogue dataset
https://tyc.rei-yumesaki.net/material/kaiwa-ai/ — © Rei Yumesaki

公式サイト: https://tyc.rei-yumesaki.net/

モデルの利用条件は [MODEL_LICENSE.md](MODEL_LICENSE.md) を参照してください。自作コードのMITライセンスとは別です。
