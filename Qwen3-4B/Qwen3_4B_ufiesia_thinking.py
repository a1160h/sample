# Qwen3-4B / ufiesia QwenModel
from ufiesia.Config import *
Config.dtype='bfloat16'
#set_np('numpy'); np = Config.np
from ufiesia import common_function as cf
from ufiesia.BigramLanguageModel import QwenModel
from transformers import AutoTokenizer

"""
Thinkingの場合のseed

'<|im_start|>user\n' + text + '<|im_end|>\n<|im_start|>assistant\n'

生成

'<think>\n' + thought + '\n</think>\n\n' + answer + '<|im_end|>'

Non=Thinkingの場合のseed
(
'<|im_start|>user\n' + text + '<|im_end|>\n<|im_start|>assistant\n'  
'<think>\n\n</think>\n\n'
)

生成

answer + '<|im_end|>'

"""

# -- 各設定値 --
thinking = False
print_thinking = False
memory_size = 1024
use_cache = True
set_seed(1)#200)

# -- Tokenizerの設定 --
# 発話形式: <|im_start|>話者名\n発話本文<|im_end|>\n
# 話者名（user, assistant等）は通常トークンで表現される。
tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B')
end_ids = [tokenizer.convert_tokens_to_ids(t)
           for t in ('<|im_end|>', '<|endoftext|>')]
think_start = tokenizer.convert_tokens_to_ids('<think>')
think_end = tokenizer.convert_tokens_to_ids('</think>')
turn_end = tokenizer.encode('<|im_end|>\n', add_special_tokens=False)

# -- モデルの定義と各層の初期化 --
model = QwenModel(emb_dim=2560, n_layer=36, n_head=(32, 8),
                  intermediate=9728, unify=False)
cf.load_parameters('Qwen3-4B_pyaino_bf16.pkl', model)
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
    gen_data = model.generate(
        seed, max_tokens,
        stochastic=True, beta=beta, top_k=20, top_p=top_p,
        end_ids=end_ids, memory_size=memory_size,
        use_cache=use_cache, flush=False).tolist()

    # -- トークン列の構造の識別 --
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
        answer_data = gen_data[end+2:]
        memory_data = gen_data[:start] + answer_data

    # -- 表示 --
    thought = tokenizer.decode(thought_data, skip_special_tokens=True).strip()
    if thought and print_thinking:
        print('[Thinking]', thought)
    if answer_data is None:
        print('最終回答に到達していません。')
    else:
        answer = tokenizer.decode(answer_data, skip_special_tokens=True).strip()
        print('Qwen3 =>', answer)

    # -- 会話記憶への割り当て --
    memory_end = len(model.memory) - len(gen_data)
    if memory_data and memory_data[-1] in end_ids:
        memory_data.pop()
    model.memory = np.concatenate((model.memory[:max(0, memory_end)],
                                   np.asarray(memory_data + turn_end, dtype='int32')))
