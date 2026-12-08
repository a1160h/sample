# Qwen3-0.6B / ufiesia QwenModel（公開版）
# 会話記憶は model.memory に一元化する。
from ufiesia.Config import *
set_np('numpy'); np = Config.np
from ufiesia import common_function as cf
from ufiesia.BigramLanguageModel import QwenModel
from transformers import AutoTokenizer

# -- 各設定値 --
thinking = False
memory_size = 1024
use_cache = True
set_seed(200)

# -- Tokenizerの設定 --
tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')
im_start = tokenizer.convert_tokens_to_ids('<|im_start|>')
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
    if not text:
        if model.memory is None:
            break
        model.memory = None
        continue
    if text in ('/think', '/no_think'):
        thinking = text == '/think'
        model.memory = None
        continue

    # -- 生成条件 --
    max_new_tokens = 512 if thinking else 256
    beta = 1.0 / (0.6 if thinking else 0.7)
    top_p = 0.95 if thinking else 0.8
    context_size = min(memory_size, model.block_size)

    # -- 今回の入力をトークン列に変換 --
    seed = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': text}],
        tokenize=True, add_generation_prompt=True,
        enable_thinking=thinking, return_dict=True)['input_ids']
    seed = np.asarray(seed, dtype='int32')
    if (seed == im_start).sum() != 2:
        print('会話区切りの特殊トークンを入力には使用できません。')
        continue
    if len(seed) + max_new_tokens > context_size:
        print('入力が長すぎます。')
        continue
    # -- 新しい入力・生成のために古い記憶を1往復単位で削る --
    budget = context_size - len(seed) - max_new_tokens
    if model.memory is not None:
        if len(model.memory) == 0:
            model.memory = None
        elif len(model.memory) > budget:
            # 完了した1往復には im_start が2個（user, assistant）ある。
            for start in (model.memory == im_start).nonzero()[0][::2]:
                if len(model.memory) - start <= budget:
                    model.memory = model.memory[start:]
                    break
            else:
                model.memory = None
    history_len = 0 if model.memory is None else len(model.memory)

    # -- トークンの生成（ufiesiaの共通機構） --
    gen_data = model.generate(seed, len(seed) + max_new_tokens,
                              stochastic=True, beta=beta, top_k=20, top_p=top_p,
                              end_ids=end_ids, memory_size=memory_size,
                              use_cache=use_cache, flush=(model.memory is None))
    gen_data = gen_data[len(seed):].tolist()

    # -- Qwen3のThinkingと最終回答を分離 --
    if thinking:
        if think_end not in gen_data:
            print('[Thinking]', tokenizer.decode(gen_data, skip_special_tokens=True))
            print('最終回答に到達していません。')
            model.memory = model.memory[:history_len] if history_len else None
            continue
        pos = gen_data.index(think_end)
        print('[Thinking]', tokenizer.decode(gen_data[:pos], skip_special_tokens=True))
        gen_data = gen_data[pos+1:]

    # -- 最終回答の表示とmodel.memoryの編集 --
    answer = tokenizer.decode(gen_data, skip_special_tokens=True).strip()
    print('Qwen3 =>', answer)
    if answer:
        # 生成時の1往復を、Thinkingを含まない履歴用の1往復に置換する。
        user_ids = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': text}],
            tokenize=True, add_generation_prompt=False,
            return_dict=True)['input_ids']
        history_answer = answer
        if '</think>' in history_answer:
            history_answer = history_answer.split('</think>')[-1].lstrip('\n')
        assistant_ids = tokenizer.encode(
            '<|im_start|>assistant\n' + history_answer + '<|im_end|>\n',
            add_special_tokens=False)
        turn = np.asarray(user_ids + assistant_ids, dtype='int32')
        if (turn == im_start).sum() == 2:
            model.memory = np.concatenate((model.memory[:history_len], turn))
            continue
        print('会話区切りが不正なため、今回の応答は記憶しません。')
    model.memory = model.memory[:history_len] if history_len else None
