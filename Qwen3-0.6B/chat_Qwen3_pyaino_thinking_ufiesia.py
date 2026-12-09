# Qwen3-0.6B / ufiesia QwenModel
from ufiesia.Config import *
set_np('numpy'); np = Config.np
from ufiesia import common_function as cf
from ufiesia.BigramLanguageModel import QwenModel
from transformers import AutoTokenizer

# -- 各設定値 --
thinking = False
memory_size = 1024
use_cache = True
set_seed(1)#200)

# -- Tokenizerの設定 --
# 発話形式: <|im_start|>話者名\n発話本文<|im_end|>\n
# 話者名（user, assistant等）は通常トークンで表現される。
tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')
end_ids = [tokenizer.convert_tokens_to_ids(t)
           for t in ('<|im_end|>', '<|endoftext|>')]
think_end = tokenizer.convert_tokens_to_ids('</think>')

# -- モデルの定義と各層の初期化 --
model = QwenModel(unify=False)
cf.load_parameters('Qwen3-0.6B_pyaino_bf16.pkl', model)
model.tie_weights()

# -- 文章生成 --
print('/think, /no_think でモード切替。空打ちで会話初期化、続けて空打ちで終了。')
while True:
    mode = 'Thinking' if thinking else 'Non-thinking'
    text = input(f'あなた [{mode}] => ')
    if not text: # 1回目でmemory消去、2回目で終了
        if model.memory is None:
            break
        model.memory = None
        continue
    if text in ('/think', '/no_think'):
        thinking = text == '/think'
        model.memory = None
        continue

    # -- 今回の入力をトークン列に変換 --
    seed = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': text}],
        tokenize=True, add_generation_prompt=True,
        enable_thinking=thinking, return_dict=True)['input_ids']
    seed = np.asarray(seed, dtype='int32')

    # -- トークンの生成 --
    max_tokens = len(seed) + 512 if thinking else len(seed) + 256
    beta = 1.0 / (0.6 if thinking else 0.7)
    top_p = 0.95 if thinking else 0.8
    generated_turn = model.generate(
        seed, max_tokens,
        stochastic=True, beta=beta, top_k=20, top_p=top_p,
        end_ids=end_ids, memory_size=memory_size,
        use_cache=use_cache, flush=False)

    # -- Thinkingと回答の分離・表示 --
    gen_data = generated_turn[len(seed):].tolist()
    if thinking and think_end not in gen_data:
        print('[Thinking]', tokenizer.decode(gen_data, skip_special_tokens=True))
        print('最終回答に到達していません。')
        answer = ''
    else:
        if thinking:
            think_end_pos = gen_data.index(think_end)
            print('[Thinking]', tokenizer.decode(gen_data[:think_end_pos],
                                                 skip_special_tokens=True))
            gen_data = gen_data[think_end_pos+1:]
        answer = tokenizer.decode(gen_data, skip_special_tokens=True).strip()
        print('Qwen3 =>', answer)

    # -- 会話記憶の更新 --
    model.memory = model.memory[:-len(generated_turn)]
    if model.memory.size == 0:
        model.memory = None
    if answer:
        user_ids = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': text}],
            tokenize=True, add_generation_prompt=False,
            return_dict=True)['input_ids']
        answer = answer.split('</think>')[-1].lstrip('\n')
        assistant_ids = tokenizer.encode(
            '<|im_start|>assistant\n' + answer + '<|im_end|>\n',
            add_special_tokens=False)
        history_turn = np.asarray(user_ids + assistant_ids, dtype='int32')
        if model.memory is None:
            model.memory = history_turn
        else:
            model.memory = np.concatenate((model.memory, history_turn))
