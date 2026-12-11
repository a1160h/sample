# 極小つくよみちゃん / Tiny Tsukuyomi-chan

ufiesiaおよびpyainoによる日本語会話AIの教育・研究用サンプル（非公式）です。事前学習済みモデルを使用せず、改行区切りの小規模な会話データから学習したTransformerです。
## Windows用実行ファイル / Standalone Windows Executable

PythonやGPUを必要とせず、Windows PC上で手軽に極小つくよみちゃんを動かすことができます。

**[Tsukuyomi.exe をダウンロード / Download (24.3 MB)](https://github.com/a1160h/sample/raw/main/Tsukuyomi/Tsukuyomi.exe)**

ダウンロードした実行ファイルをダブルクリックするだけで起動します。

- Pythonのインストール不要
- GPU不要（CPUのみで動作）
- インターネット接続不要（完全オフライン動作）
- モデルパラメータ・Tokenizer・実行環境を単一ファイルに内包
- 保存パラメータはfloat16、演算はfloat32
- パラメータ数は約268万（Qwen3-0.6Bの約200分の1）

事前学習済みモデルの蒸留や縮小ではなく、小規模な会話データからゼロから学習した極小言語モデルです。
この規模のニューラルネットワークでどのような会話が可能なのかを、手軽に体験していただけます。

本モデルは教育・研究用サンプルであり、応答内容の正確性や会話の整合性を保証するものではありません。

利用条件については [MODEL_LICENSE.md](MODEL_LICENSE.md) をご覧ください。

### English

A standalone Japanese conversational language model for Windows.
Simply download and run the executable.

- File size: 24.3 MB
- No Python installation required
- No GPU required
- Fully offline operation
- Model weights, tokenizer, and runtime included
- FP16 weight storage with FP32 computation
- Approximately 2.68 million parameters

This tiny language model was trained from scratch on a small conversational dataset, without using a pretrained model or knowledge distillation.

Provided for educational and research purposes.

See [MODEL_LICENSE.md](MODEL_LICENSE.md) for terms of use.

## モデル仕様 / Model Specifications

pyaino版、ufiesia版、Windows用実行ファイルは、いずれも同一のモデル構造とTokenizerを使用しています。
Windows用実行ファイルでは、配布容量を削減するためにモデルパラメータをfloat16で保存し、実行時にfloat32へ変換しています。

| 設定 | 値 |
|---|---:|
| Transformer layers | 2 |
| Embedding | 256 |
| Attention heads | 4 |
| Vocabulary | 1026 |
| Block size | 200 |
| Parameters | 2,679,042 |
| Weight storage (pyaino / ufiesia) | float32 |
| Weight storage (.exe) | float16 |
| Computation dtype | float32 |
| Executable size | 24.3 MB |


学習データは約65 KiB、553往復（1,106発話）です。話者の特殊トークンを使わず、改行のみで発話を区切っています。

## 実行 / Run

対応する[ufiesia](https://github.com/a1160h/ufiesia) または [pyaino](https://github.com/a1160h/pyaino)（2026年12月の改修版）と、それぞれの依存ライブラリが必要です。ufiesia版はPython 3.12.8で動作確認済みです。

配布ファイルには学習済みパラメータ `params/GPTつくよみちゃん会話` とTokenizer辞書 `params/tokenizerつくよみちゃん会話` が含まれています。Tsukuyomiディレクトリから次を実行します。

```sh
python ufiesia/generate_GPT.py
```

pyaino版の場合は次を実行します。

```sh
python pyaino/generate_GPT.py
```

両版のプログラムの違いはライブラリのimport文だけです。学習済みパラメータとTokenizer辞書は共通の `params/` を参照します。

CPU/NumPyで動作する構成です。ニューラルネットワークの演算にPyTorch、TensorFlow、Transformers、CuPy、CUDAは必要ありません。空入力で終了します。各入力は独立して処理し、会話履歴は保持しません。小規模モデルのため、不自然・不正確な出力や学習文の再現があり得ます。重要な判断には使用しないでください。pickle形式の資産は信頼できる配布元のものだけを読み込んでください。

## 学習 / Training

学習データは同梱しません。公式配布元から取得し、発話を交互に改行区切りで並べたUTF-8テキストを `data/つくよみちゃん会話.txt` に用意します。元の学習条件は31 epochs、batch size 100、dropout 0.5です。元データの版・抽出順の一致は保証していません。再学習時の保存は既存の配布重みを上書きするため、必要なら事前に退避してください。

```sh
python ufiesia/train_GPT.py
```

pyaino版の場合は次を実行します。

```sh
python pyaino/train_GPT.py
```

## English
A tiny Japanese character-level Transformer trained from scratch on a small newline-separated dialogue dataset. This educational example runs on CPU with NumPy, using ufiesia or pyaino. Both examples reference the same model weights and tokenizer; their source code differs only in library imports. The training corpus is not redistributed. The model may reproduce training responses and does not maintain conversation history. 

## Credit and terms
学習データ: つくよみちゃん会話AI育成計画 / Tsukuyomi-chan dialogue dataset
https://tyc.rei-yumesaki.net/material/kaiwa-ai/ — © Rei Yumesaki

公式サイト: https://tyc.rei-yumesaki.net/

モデルの利用条件は [MODEL_LICENSE.md](MODEL_LICENSE.md) を参照してください。自作コードのMITライセンスとは別です。
