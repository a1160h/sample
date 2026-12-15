# つくよみ NISSHIN / Tsukuyomi-NISSHIN

ufiesiaおよびpyainoによる日本語受付会話AIの教育・研究用モデル（非公式）です。
事前学習済みモデルを使用せず、会話データから学習した小規模なTransformerです。

従来の[極小つくよみちゃん / Tiny Tsukuyomi-chan](../Tsukuyomi)に対し、本モデルは日新ネットワークス株式会社（NISSHIN）の公開情報と、同社の受付を想定した会話を学習している点が特徴です。
自然な会話の中で相手の発言の意味を捉え、文脈に沿った応答を生成することを研究の目的としています。

A small Japanese conversational Transformer for education and research, implemented with ufiesia and pyaino and trained from scratch. Tsukuyomi-NISSHIN learns publicly available information about Nisshin Networks Co., Ltd. and fictional conversations set at its reception desk. The research focuses on understanding the meaning of utterances and responding appropriately in context.

## Windows用実行ファイル / Standalone Windows Executable

**[Tsukuyomi-NISSHIN.exe をダウンロード / Download](https://github.com/a1160h/sample/raw/main/Tsukuyomi-NISSHIN/Tsukuyomi-NISSHIN.exe)**

ダウンロードした実行ファイルをダブルクリックするだけで起動します。

- Pythonのインストール不要
- GPU不要（CPU / NumPyで動作）
- インターネット接続不要（オフライン動作）
- モデルパラメータ、Tokenizer、実行環境を単一ファイルに内包
- AttentionのKVキャッシュによる生成の効率化
- 会話履歴の保持、Thinking / Non-thinkingモードに対応

Simply download and run the executable. No Python installation, GPU or internet connection is required. The model weights, tokenizer and runtime are bundled in a single file. It supports conversation history, Thinking / Non-thinking modes and attention KV caching.

## モデル仕様 / Model Specifications

| 設定 / Setting | 値 / Value |
|---|---:|
| Model checkpoint | 20261213s epoch040 |
| Model class | BigramLanguageModel2a |
| Transformer layers | 4 |
| Embedding | 240 |
| Attention heads | 8 |
| Vocabulary | 4028 |
| Block size | 256 |
| Conversation memory (tokens) | 1024 |
| Parameters (approx.) | 4.16 million |
| Stem | NormCCFF |
| Feed Forward | CCFF (kernel size 2, expansion 1.5) |
| Normalization | RMSNorm |
| Position encoding | RoPE |
| Tokenizer | Character-based |
| Conversation format | ChatML |
| Attention KV cache | Enabled |
| Weight storage | float16 |
| Computation dtype | float32 |
| Executable size | 27.01 MiB |

Windows EXE版、pyaino版、ufiesia版は同じ学習済みパラメータとTokenizerを使用します。

All three versions use the same trained model weights and tokenizer.

## Python版 / Python Versions

対応する[pyaino](https://github.com/a1160h/pyaino)または[ufiesia](https://github.com/a1160h/ufiesia)（2026年12月の改修版）と、それぞれの依存ライブラリが必要です。
両版ともPython 3.12.8で基本動作を確認しています。

`Tsukuyomi-NISSHIN` ディレクトリから次のいずれかを実行します。

pyaino版:

```sh
python pyaino/chat.py
```

ufiesia版:

```sh
python ufiesia/chat.py
```

両版の処理は共通で、使用するライブラリが異なります。学習済みパラメータ `params/model.pkl` とTokenizer辞書 `params/tokenizer.pkl` は共用します。
CPU / NumPyで動作する構成であり、ニューラルネットワークの演算にPyTorch、TensorFlow、Transformers、CuPy、CUDAは必要ありません。

Install a compatible December 2026 revision of pyaino or ufiesia and its dependencies, then run the corresponding command above from the `Tsukuyomi-NISSHIN` directory. Both versions were tested with Python 3.12.8. They share the same inference procedure, model weights and tokenizer. Neural network computation runs on CPU with NumPy and does not require PyTorch, TensorFlow, Transformers, CuPy or CUDA.

## 会話方法 / Usage

- 起動時はNon-thinkingモード / Starts in Non-thinking mode
- `/think` : Thinkingモードに切替 / Switch to Thinking mode
- `/no_think` : Non-thinkingモードに切替 / Switch to Non-thinking mode
- モード切替時には会話履歴を初期化 / Switching modes clears conversation history
- 空入力1回：会話履歴を初期化 / Empty input clears conversation history
- 続けて空入力：終了 / Another empty input exits the program

Thinkingモードでは、モデルが生成した思考文と最終回答を分けて表示します。思考文は、その内容の正しさを保証するものではありません。

In Thinking mode, the generated thinking text and final answer are displayed separately. The generated thinking text is not guaranteed to be correct.

## 会社情報と会話の設定 / Company Information and Fictional Dialogues

学習に用いた日新ネットワークス株式会社の会社情報は、同社の公式Webサイトなどの公開情報に基づいています。

- 公式Webサイト / Official website: https://www.nisshin-networks.co.jp/
- 会社概要 / Company outline: https://www.nisshin-networks.co.jp/company/outline/
- 事業案内 / Business overview: https://www.nisshin-networks.co.jp/company/profile/

登場人物には、2026年時点の社長をはじめ、氏名が公開されている実在の人物については実名を使用しています。その他の登場人物は架空の設定です。実在人物を含め、学習用の受付会話における発言、行動、出来事は創作であり、実際の会話記録ではありません。

本モデルは同社の公式受付システムではありません。実際の予約、取次ぎ、在席確認などを行う機能はなく、生成された内容は同社や実在人物の公式な発言・見解を示すものではありません。

The company information used in training is based on publicly available sources, including the official company website. Real names are used for individuals whose names are publicly disclosed, including the company president as of 2026. Other characters are fictional. The statements, actions and events in the reception training dialogues, including those involving real individuals, are fictional rather than actual conversation records.

This is not an official reception system of Nisshin Networks. It does not make real appointments, contact employees or check their availability. Its outputs do not represent official statements or views of the company or any real individual.

## モデルの更新 / Model Updates

本モデルは継続的な研究開発の対象であり、より良い学習結果が得られた際には、公開するモデルを更新します。
学習済みパラメータとTokenizerは同じ学習走行に対応する組として更新し、Windows EXE版もこれに合わせて更新します。
モデル構造に変更がある場合は、Python版の設定および上記のモデル仕様も更新します。
学習データと学習プログラムは本ディレクトリには同梱しません。

This model is under ongoing research and development. Improved checkpoints may replace the distributed model. Model weights and tokenizer are updated as a matching pair, and the Windows executable is rebuilt accordingly. Python configurations and model specifications are updated when the architecture changes. Training data and training programs are not included in this directory.

## 注意事項 / Notes

本モデルは教育・研究用の小規模な実験モデルです。相手の発言の意味や文脈を誤って捉え、不自然・不正確な応答や学習文の再現を生じることがあります。重要な判断や実際の受付業務にはそのまま使用しないでください。pickle形式のファイルは信頼できる配布元のものだけを読み込んでください。

This small experimental model is intended for education and research. It may misunderstand utterances or context, produce inaccurate or unnatural responses, or reproduce training text. Do not rely on it for important decisions or use it as-is for actual reception duties. Only load pickle files from trusted sources.

## Credit and terms

学習データの一部 / Part of the training data: つくよみちゃん会話AI育成計画 / Tsukuyomi-chan dialogue dataset  
https://tyc.rei-yumesaki.net/material/kaiwa-ai/ — © Rei Yumesaki

つくよみちゃん公式サイト / Official Tsukuyomi-chan website: https://tyc.rei-yumesaki.net/

モデルの利用条件は [MODEL_LICENSE.md](MODEL_LICENSE.md) を参照してください。自作コードのMITライセンスとは別です。

See [MODEL_LICENSE.md](MODEL_LICENSE.md) for the model terms, which are separate from the MIT license for original code.
