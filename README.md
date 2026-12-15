# sample — pyaino / ufiesia

[pyaino](https://github.com/a1160h/pyaino) および [ufiesia](https://github.com/a1160h/ufiesia) を用いた深層学習の教育・研究用サンプル集です。
NumPy / CuPy をベースとしたニューラルネットワークの実装と応用例を公開しています。

Examples and research projects for deep learning using pyaino and ufiesia, two NumPy / CuPy-based neural network frameworks.

## 公開サンプル / Projects

| Project | 概要 / Description |
|---|---|
| [Tsukuyomi-NISSHIN](./Tsukuyomi-NISSHIN) | 企業の公開情報と受付会話を学習した小規模日本語会話モデル。Thinking対応。 / A small Japanese conversational model trained on public company information and fictional reception dialogues, with Thinking support. |
| [Tsukuyomi](./Tsukuyomi) | 極小つくよみちゃん。日本語会話AIの教育・研究用サンプル。 / Tiny Tsukuyomi-chan: Japanese conversational AI examples for education and research. |
| [Qwen3-0.6B](./Qwen3-0.6B) | Qwen3-0.6Bのpyaino / ufiesia実装。 / Qwen3-0.6B inference with pyaino and ufiesia. |
| [Qwen3-4B](./Qwen3-4B) | Qwen3-4Bのpyaino / ufiesia実装。 / Qwen3-4B inference with pyaino and ufiesia. |

## Windows用実行ファイル / Standalone Windows Executables

以下の会話AIは、ダウンロードしたEXEを実行するだけで利用できます。Pythonのインストール、GPU、インターネット接続は不要です。

The following conversational models run directly on Windows. No Python installation, GPU or internet connection is required after downloading.

- [Tsukuyomi-NISSHIN.exe](https://github.com/a1160h/sample/raw/main/Tsukuyomi-NISSHIN/Tsukuyomi-NISSHIN.exe)
- [Tsukuyomi.exe](https://github.com/a1160h/sample/raw/main/Tsukuyomi/Tsukuyomi.exe)

## 関連フレームワーク / Related Frameworks

- [pyaino](https://github.com/a1160h/pyaino) — 自動微分を備えたdefine-by-run方式の深層学習フレームワーク。 / A define-by-run deep learning framework with automatic differentiation.
- [ufiesia](https://github.com/a1160h/ufiesia) — define-and-run方式の深層学習フレームワーク。 / A define-and-run deep learning framework.

## ライセンス / License

自作コードには [MIT License](./LICENSE) が適用されます。学習済みモデル、Tokenizer、第三者のデータ等には、それぞれの利用条件が適用されます。詳細は各サンプルのREADMEおよびライセンス文書を参照してください。

Original source code is provided under the MIT License. Model weights, tokenizers and third-party materials are subject to their respective terms. See each project's README and license documents for details.
