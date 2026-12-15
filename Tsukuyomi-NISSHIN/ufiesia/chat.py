# つくよみちゃん / ChatML / ufiesia
from pathlib import Path
import sys
import os
from contextlib import redirect_stdout, nullcontext

# EXE実行時だけufiesiaの内部表示を抑止する。
IS_EXE = getattr(sys, 'frozen', False)
if IS_EXE:
    _stdout = sys.stdout
    _devnull = open(os.devnull, 'w', encoding='utf-8')
    sys.stdout = _devnull

from ufiesia.Config import *
set_np('numpy'); np = Config.np
from ufiesia import common_function as cf
from ufiesia import BigramLanguageModel as BLM

# -- 各設定値 --
thinking = False
print_thinking = True
memory_size = 1024
block_size = 256
emb_dim = 240
n_head = 8
n_layer = 4
set_seed(1)

BASE_DIR = Path(__file__).resolve().parent
if not IS_EXE:
    BASE_DIR = BASE_DIR.parent
tokenizer_file = 'params/tokenizer.pkl'
model_file = 'params/model.pkl'

# -- Tokenizerの設定 --
# 発話形式: <|im_start|>user\n発話本文<|im_end|>\n（assistantも同様）
# <|im_start|>user と <|im_start|>assistant はそれぞれ一つの特殊トークン。
tokenizer = cf.Tokenizer()
tokenizer.load(str(BASE_DIR / tokenizer_file))
vocab_size = tokenizer.vocab_size()
end_ids = [tokenizer.token2id[t] for t in (
    '<|im_end|>', '<|endoftext|>', '<|im_start|>user', '<|im_start|>assistant')]
think_start = tokenizer.token2id['<think>']
think_end = tokenizer.token2id['</think>']
newline = tokenizer.token2id['\n']
turn_end = tokenizer.encode('<|im_end|>\n').tolist()

# -- モデルの定義と各層の初期化 --
model = BLM.BigramLanguageModel2a(
    vocab_size, block_size, emb_dim, n_layer, n_head,
    unify=True, ffwd='ccff', kernel_size=2, expansion=3/2,
    rms=True, positional_embedding=False, rope=True, kv_cache=True)
cf.load_parameters(str(BASE_DIR / model_file), model)

# -- 会話生成 --
model.reset_memory()
if IS_EXE:
    sys.stdout = _stdout

print('つくよみちゃん（Tsukuyomi-NISSHIN）と会話します。')
print('/think, /no_think でモード切替。空打ちで会話初期化、続けて空打ちで終了。')
while True:
    mode = 'Thinking' if thinking else 'Non-thinking'
    text = input(f'あなた [{mode}] => ')
    if not text: # 1回目でmemory消去、2回目で終了
        if model.memory is None:
            break
        model.reset_memory()
        continue
    if text in ('/think', '/no_think'):
        thinking = text == '/think'
        model.reset_memory()
        continue

    # -- 今回の入力をトークン列に変換 --
    prompt = '<|im_start|>user\n' + text + '<|im_end|>\n<|im_start|>assistant\n'
    if thinking:
        prompt += '<think>\n'
    seed = tokenizer.encode(prompt)

    # -- トークンの生成 --
    max_tokens = len(seed) + (256 if thinking else 100)
    skip_ids = [tokenizer.token2id['<unk>'], think_start]
    if not thinking:
        skip_ids.append(think_end)
    with (redirect_stdout(_devnull) if IS_EXE else nullcontext()):
        gen_data = model.generate(
            seed, max_tokens, stochastic=False, skip_ids=skip_ids,
            end_ids=end_ids, memory_size=memory_size,
            use_cache=True, flush=False).tolist()

    # -- トークン列の構造の識別 --
    memory_end = len(model.memory) - len(gen_data)
    if gen_data[-1] in end_ids:
        gen_data.pop()
    start = gen_data.index(think_start) if think_start in gen_data else None
    end = gen_data.index(think_end) if think_end in gen_data else None

    # -- 思考・回答・会話記憶の分割 --
    if start is None:
        thought_data = []
        answer_data = gen_data[len(seed):]
        memory_data = gen_data
    elif end is None:
        thought_data = gen_data[start+1:]
        answer_data = None
        memory_data = gen_data[:start]
    else:
        thought_data = gen_data[start+1:end]
        end += 1
        if gen_data[end:end+1] == [newline]:
            end += 1
        answer_data = gen_data[end:]
        memory_data = gen_data[:start] + answer_data

    # -- 表示 --
    thought = tokenizer.decode(thought_data).strip()
    if thought and print_thinking:
        print('[Thinking]', thought)
    if answer_data is None:
        print('最終回答に到達していません。')
    else:
        answer = tokenizer.decode(answer_data).strip()
        print('つくよみ =>', answer)

    # -- 会話記憶への割り当て --
    # 今回の生成部分を、Thinkingを除いた発話に置き換える。
    model.memory = np.concatenate((
        model.memory[:max(0, memory_end)],
        np.asarray(memory_data[max(0, -memory_end):] + turn_end, dtype='int32')))

if IS_EXE:
    _devnull.close()
