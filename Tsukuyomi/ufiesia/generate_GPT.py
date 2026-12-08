from pathlib import Path
from ufiesia.Config import *
set_np('numpy');np=Config.np
from ufiesia import common_function as cf
from ufiesia import BigramLanguageModel as BLM

BASE = Path(__file__).resolve().parent.parent

# -- 各設定値 --
block_size = 200   # 時系列の長さ 
emb_dim = 256      # 中間層のニューロン数 
n_head  = 4        # 
n_layer = 2        #

# -- Tokenizerの設定 --
tokenizer = cf.Tokenizer()
tokenizer.load(BASE / 'params' / 'tokenizerつくよみちゃん会話')
vocab_size = tokenizer.vocab_size()
print('vocab_size =', vocab_size)

# -- モデルの定義と各層の初期化 --
model = BLM.BigramLanguageModel2(vocab_size, block_size, emb_dim, n_layer, n_head,
                                 kv_cache=True)
cf.get_obj_info(model)

cf.load_parameters(BASE / 'params' / 'GPTつくよみちゃん会話', model)

end_ids = tokenizer.encode('\n'),; print(end_ids) # 改行で生成終了を指定
# -- 文章生成 --
print('学習データ: つくよみちゃん会話AI育成計画 © Rei Yumesaki\nhttps://tyc.rei-yumesaki.net/material/kaiwa-ai/\n利用条件: MODEL_LICENSE.md を参照。')
print('文章の出だしを入力してください。')
while True:
    seed = input('=> ')
    if seed == '': # 空打ちで終了
        break
    seed = tokenizer.encode(seed+'\n') # 会話の切り替え(改行)を追加
    gen_data = model.generate(seed, 200, stochastic=True, end_ids=end_ids, flush=False)
    gen_text = tokenizer.decode(gen_data)
    pos = gen_text.find('\n')          # 会話の切り替え(改行)位置
    text = gen_text[pos+1:]            # 切り替え後の部分を切り出し
    for t in text:
        print(t, end = '')
    print()    
