# Qwen3-4B for pyaino and ufiesia

## Overview

This project provides Qwen3-4B conversation programs implemented with pyaino and ufiesia.

### Features

- Thinking and Non-thinking modes
- Optional display of Thinking content
- Multi-turn conversation memory
- KV cache
- Shared model parameters for pyaino and ufiesia
- NumPy / CuPy-based model implementation

The model inference is performed by pyaino or ufiesia. Hugging Face Transformers is used for tokenization.

## Parameter file

The model parameters are stored in bfloat16 format and distributed through Hugging Face because of the large file size (approximately 8 GB).

**Download:**

[Qwen3-4B_pyaino_bf16.pkl — Hugging Face](https://huggingface.co/a1160h/Qwen3-4B-pyaino)

Open the **Files and versions** tab, download the parameter file, and place it in the same directory as the conversation programs.

The parameter file is shared by both implementations. There is no need to download it twice.

## File configuration

```text
Qwen3-4B/
├── README.md
├── LICENSE-Qwen3.txt
├── chat_Qwen3_4B_pyaino_thinking.py
├── chat_Qwen3_4B_ufiesia_thinking.py
└── Qwen3-4B_pyaino_bf16.pkl
```

## Usage

Prepare the corresponding Python environment and run either the pyaino or ufiesia conversation program.

The parameters are stored in bfloat16 format and converted to the configured data type when loaded.

Note that sufficient memory is required to run the 4B model.

### Conversation commands

| Input | Function |
|---|---|
| /think | Switch to Thinking mode and reset conversation memory |
| /no_think | Switch to Non-thinking mode and reset conversation memory |
| Empty input | Reset conversation memory |
| Two consecutive empty inputs | Exit |

Set `print_thinking = True` in the program to display the Thinking content.

Thinking content is excluded from conversation memory.

## Related repositories

- [pyaino](https://github.com/a1160h/pyaino)
- [ufiesia](https://github.com/a1160h/ufiesia)
- [Model parameters on Hugging Face](https://huggingface.co/a1160h/Qwen3-4B-pyaino)

## Original model and license

- Original model: [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)
- Original model license: Apache License 2.0

The model parameters have been converted into a format compatible with pyaino and ufiesia.

---

# 日本語

## 概要

Qwen3-4Bをpyainoおよびufiesiaで実装した会話プログラムです。

### 主な機能

- Thinking / Non-thinkingモード
- Thinking内容の表示・非表示
- 複数往復の会話記憶
- KVキャッシュ
- pyaino版とufiesia版のパラメータ共用
- NumPy / CuPyによるモデル実装

モデルの推論処理はpyainoまたはufiesiaで行います。Hugging Face TransformersはTokenizerとして使用しています。

## パラメータファイル

パラメータはbfloat16形式で保存しています。

ファイル容量が約8GBと大きいため、GitHubではなくHugging Faceで配布しています。

**ダウンロード先：**

[Qwen3-4B_pyaino_bf16.pkl — Hugging Face](https://huggingface.co/a1160h/Qwen3-4B-pyaino)

「Files and versions」からパラメータファイルをダウンロードし、会話プログラムと同じフォルダに配置してください。

パラメータはpyaino版とufiesia版で共通です。

## 実行方法

対応するPython実行環境を用意し、pyaino版またはufiesia版の会話プログラムを実行してください。

bfloat16形式で保存されたパラメータは、読み込み時に設定されたデータ型に変換されます。

なお、4Bモデルの実行には十分なメモリ容量が必要です。

### 会話時の操作

| 入力 | 動作 |
|---|---|
| /think | Thinkingモードに切り替え、会話記憶を初期化 |
| /no_think | Non-thinkingモードに切り替え、会話記憶を初期化 |
| 空打ち | 会話記憶を初期化 |
| 続けて空打ち | プログラム終了 |

Thinkingの内容を表示する場合は、プログラム内の `print_thinking = True` を設定してください。

Thinkingの内容は会話記憶には残しません。

## 関連リポジトリ

- [pyaino](https://github.com/a1160h/pyaino)
- [ufiesia](https://github.com/a1160h/ufiesia)
- [パラメータ配布先（Hugging Face）](https://huggingface.co/a1160h/Qwen3-4B-pyaino)

## 原典とライセンス

- 原典：[Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)
- 原典のライセンス：Apache License 2.0

原典のモデルパラメータをpyainoおよびufiesiaで利用できる形式に変換しています。
