# Qwen3-0.6B on pyaino / ufiesia

Qwen3-0.6Bを、NumPy / CuPyベースの深層学習フレームワーク [pyaino](https://github.com/a1160h/pyaino) および [ufiesia](https://github.com/a1160h/ufiesia) で実行する会話生成プログラムです。モデルの演算にはPyTorchを使用しません。Hugging Face Transformersは公式Tokenizerの利用に用います。

## 特徴

- 原典と同じBF16精度の重みを保存（約1.19 GB）、既定の演算精度はFP32。
- Thinking / Non-thinkingの切り替えに対応。
- 両フレームワークの共通機構 `ModelBase.generate()`、KVキャッシュ、`model.memory` を使用。
- Qwen3固有の会話形式やThinking部分の処理は会話プログラム側で行います。

pyainoは自動微分を備えたdefine-by-run方式、ufiesiaはdefine-and-run方式の参照実装です。会話プログラムの違いはimport文3か所（およびコメント）のみで、同じQwenModelのインターフェースと同じBF16重みを使用します。2026年12月8日にufiesiaでもNumPy / FP32で重みのロードとNon-thinkingの複数往復の会話生成を確認しました。ufiesiaでのThinking、CuPy、両方式の数値等価性については、この動作確認では検証していません。

## 1. ファイルの配置

このフォルダの6ファイルを取得してください。リポジトリ全体を Code → Download ZIP で取得することもできます。

重みは [GitHub Releases（Qwen3-0.6B-v1.0）](https://github.com/a1160h/sample/releases/tag/Qwen3-0.6B-v1.0) で別途配布します。

**[BF16重みのダウンロード（約1.19 GB）](https://github.com/a1160h/sample/releases/download/Qwen3-0.6B-v1.0/Qwen3-0.6B_pyaino_bf16.pkl)**

取得した重みを両方のPythonプログラムと同じフォルダに置いてください。重みは共通なので、ダウンロードは1回だけで十分です。

```text
Qwen3-0.6B_pyaino/
    chat_Qwen3_pyaino_thinking.py
    chat_Qwen3_pyaino_thinking_ufiesia.py
    Qwen3-0.6B_pyaino_bf16.pkl   (別途ダウンロード)
    requirements.txt
    README.md
    LICENSE.txt
    LICENSE-Qwen3.txt
```

重みファイルのサイズ：1,192,142,354 bytes。

注意：pickle形式はロード時にコードを実行できるため、信頼できる公開元のファイルだけを使用してください。

## 2. 実行環境の準備

Python 3.12（開発時はWindows / Python 3.12.8）を使用します。
このフォルダでコマンドプロンプトを開き、以下を実行します。

```sh
python -m pip install -r requirements.txt
```

**pyaino版を利用する場合**

pyainoが未導入の場合、または古い場合は、GitHubからインストール・更新します（Gitが必要です）。

```sh
python -m pip install --upgrade git+https://github.com/a1160h/pyaino.git
```

本プログラムには2026年12月8日時点の開発版相当（QwenModel、KVキャッシュ、LmHead、top_k / top_p対応のgenerate、BF16パラメータ読み込み）を使用してください。古いpyainoでは動作しません。導入済みの開発環境では再インストールは不要です。

**ufiesia版を利用する場合**

ufiesiaが導入済みであれば、そのまま利用できます。未導入の場合は [ufiesiaのGitHubリポジトリ](https://github.com/a1160h/ufiesia) の Code → Download ZIP で取得・展開し、その中の `ufiesia` パッケージフォルダ（`Config.py`、`BigramLanguageModel.py` 等を含むフォルダ）を、この会話プログラムと同じフォルダに置くか、Pythonのモジュール検索パスに配置してください。2026年12月8日時点の開発版相当（QwenModel、KVキャッシュ、LmHead、top_k / top_p、BF16読み込み対応）が必要です。ufiesia版だけを利用する場合、pyainoのインストールは不要です。

最初の実行では公式TokenizerをHugging Faceから取得するため、インターネット接続が必要です。Tokenizer取得後はキャッシュを利用できます。公式モデルのsafetensorsやPyTorchはこの会話プログラムには不要です。

## 3. 会話する

重みを配置したフォルダで、利用するフレームワークに応じて実行します。

pyaino版：

```sh
python chat_Qwen3_pyaino_thinking.py
```

ufiesia版：

```sh
python chat_Qwen3_pyaino_thinking_ufiesia.py
```

どちらもIDLEから実行することができます。その際も重みをプログラムと同じフォルダに配置してください。

| 入力 | 動作 |
| --- | --- |
| 通常の文章 | 会話を継続 |
| `/think` | Thinkingに切り替え、会話を初期化 |
| `/no_think` | Non-thinkingに切り替え、会話を初期化 |
| 空入力 | 会話を初期化 |
| 初期化後の空入力 | 終了 |

初期設定はNon-thinking、記憶長1024トークン、KVキャッシュ有効です。
最大新規生成長はNon-thinkingで256、Thinkingで512トークンです。記憶長の範囲で古い会話を1往復ずつ削除します。

## 4. 実行条件を変える

プログラム冒頭の設定で実行環境を選択できます。

```python
set_np('numpy'); np = Config.np
```

CUDA対応のCuPyを導入済みの場合は、この行を `set_np('cupy'); np = Config.np` に変更します。GPU環境に合ったCuPyは別途導入してください。

演算精度は既定のFP32を推奨します。pyainoで変更する場合は、モデル初期化・重みロードより前に `Config.dtype = 'float16'` または `Config.dtype = 'bfloat16'` を指定できます。ufiesiaは今回、既定のFP32（`f4`）で確認しています。重みファイルを変更する必要はありません。演算精度の対応・速度は実行環境に依存します。NumPyでのBF16実行はFP32より遅くなる場合があります。

重みのメモリ占有量はFP32で約2.38 GB、BF16/FP16で約1.19 GBです。実行時にはこれに加えて中間演算領域、KVキャッシュ、ロード時の一時領域などが必要です。

## 5. 重みの変換と検証

元モデル：[Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)

公式BF16重みをpyainoの行列配置・パラメータ名に変換しています。Q/K/V行列の連結、Linear重みの転置、正規化重みの形状調整を含みます。共有Embedding / LM Headの重みは重複保存せず、ロード後に `model.tie_weights()` で共有します。追加学習や低ビット量子化は行っていません。

変換済みFP32重みと、公開用BF16重みをFP32に復元した値について、254配列・596,049,920要素の全ビット列をSHA-256で比較し、一致を確認しています。公開用BF16の保存・再ロード・重み共有試験は4/4 PASSでした。会話履歴管理については、公式Chat Templateとのトークン列の一致を含む6/6項目の試験を実施しています。

これは学習済みモデルの再現・学習用途のための実装であり、生成結果の正確性や会話品質を保証するものではありません。

## 6. ライセンス・出典

- 会話生成プログラムおよび本パッケージの文書：MIT License（`LICENSE.txt`）。
- Qwen3-0.6Bの変換済み重み：Apache License 2.0（`LICENSE-Qwen3.txt`）。原典の著作権表示：Copyright 2024 Alibaba Cloud。
- pyaino：[a1160h/pyaino](https://github.com/a1160h/pyaino)（MIT License）。
- ufiesia：[a1160h/ufiesia](https://github.com/a1160h/ufiesia)（MIT License）。
- 原典：[Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)、[原典ライセンス](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/LICENSE)。

本パッケージはQwen公式配布物ではなく、pyaino / ufiesia向けの独立した実装・形式変換です。

---

## English quick start

A Qwen3-0.6B chat example running on the NumPy/CuPy-based [pyaino](https://github.com/a1160h/pyaino) (define-by-run) and [ufiesia](https://github.com/a1160h/ufiesia) (define-and-run) frameworks. Both scripts share the same checkpoint and model interface; only three import statements and comments differ. Multi-turn Non-thinking inference with ufiesia was verified on December 8, 2026, using NumPy and FP32. Thinking, CuPy and numerical equivalence between the two frameworks were not checked in that ufiesia test. PyTorch is not required for model inference. Hugging Face Transformers supplies the original tokenizer.

1. Download the six files in this directory (or download the repository using Code → Download ZIP). Download [Qwen3-0.6B_pyaino_bf16.pkl](https://github.com/a1160h/sample/releases/download/Qwen3-0.6B-v1.0/Qwen3-0.6B_pyaino_bf16.pkl) (1,192,142,354 bytes) from [GitHub Releases](https://github.com/a1160h/sample/releases/tag/Qwen3-0.6B-v1.0) and place it beside the two Python scripts. Download the weights only once; both scripts use the same file. Only load a trusted pickle file.
2. Use Python 3.12 and install the common dependencies:

   ```sh
   python -m pip install -r requirements.txt
   ```

   For the pyaino version, install or update pyaino if needed:

   ```sh
   python -m pip install --upgrade git+https://github.com/a1160h/pyaino.git
   ```

   Git is required for this command. For the ufiesia version, use an existing installation or download the [ufiesia repository](https://github.com/a1160h/ufiesia) using Code → Download ZIP. Extract the inner `ufiesia` package directory (containing `Config.py` and `BigramLanguageModel.py`) beside the chat scripts or put it on the Python module search path. The selected framework must support QwenModel, KV caching, LmHead, top_k/top_p, and BF16 loading (December 8, 2026 development version or compatible). You do not need both frameworks to run one example.
3. Run from the directory containing the script and weights:

   ```sh
   python chat_Qwen3_pyaino_thinking.py
   ```

   Or use ufiesia:

   ```sh
   python chat_Qwen3_pyaino_thinking_ufiesia.py
   ```

Use `/think` or `/no_think` to switch modes and reset the conversation. An empty input resets the conversation; another empty input exits. The initial tokenizer download requires internet access.

Weights use the original BF16 precision and are converted losslessly into pyaino's layout; inference defaults to FP32. The converted checkpoint contains 596,049,920 values in 254 independent arrays, with tied embedding/output weights restored after loading. The complete FP32 bit patterns of the converted weights were checked before and after BF16 serialization. No additional training or low-bit quantization was applied.

Original model and weights: [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), Apache 2.0, Copyright 2024 Alibaba Cloud. Converted weights remain under Apache 2.0; see `LICENSE-Qwen3.txt`. The accompanying chat example and documentation use the MIT License; see `LICENSE.txt`. This is an independent pyaino / ufiesia implementation, not an official Qwen distribution.
