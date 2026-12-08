from pathlib import Path
from ufiesia.Config import *
#set_np('numpy');np=Config.np
from ufiesia import common_function as cf
from ufiesia import BigramLanguageModel as BLM
from ufiesia import Regularizers as R

BASE = Path(__file__).resolve().parent.parent

# -- 各設定値 --
block_size = 200   # 時系列の長さ 
emb_dim = 256      # 中間層のニューロン数 
n_head  = 4        # 
n_layer = 2        #
batch_size = 100   # バッチサイズ
epoch = 31         # 学習回数
interval = 10      # チェック間隔

# -- 訓練用の文章 --
#f = open('../会話/つくよみちゃん会話AI育成計画＿抜き出し.txt',mode='r',encoding='utf-8')
f = open(BASE / 'data' / 'つくよみちゃん会話.txt',mode='r',encoding='utf-8')
text = f.read()
f.close()

# -- Tokenizerの設定 --
tokenizer = cf.Tokenizer(text)
vocab_size = tokenizer.vocab_size()
print('vocab_size =', vocab_size)
print('最初の200文字を表示します。')
print(text[:200])
data = tokenizer.encode(text) # 文章を数値データに変換

# -- モデルの定義と各層の初期化 --
#attention_regularizer = 'AttentionRegularizer(MeanEntropyDivergence, target=0.35, eta=0.001)'
attention_regularizer = R.AttentionRegularizer()#R.EntropyDivergence(), R.PairwiseGap(gap=0.35), eta1=0.01)
model = BLM.BigramLanguageModel2(vocab_size, block_size, emb_dim, n_layer, n_head,
                                optimize='AdamT', w_decay=0.01,
                                #linear_grow_cos_decay=True, warmup=200,# decay_start=300, decay_end=1000, decay_rate=0.1,
                                #sin_grow_cos_decay=True, initial=0.0, grow_start=0, grow_end=200,
                                regularizer=attention_regularizer,
                                )
cf.get_obj_info(model)
if input('継承しますか？(y/n)=>') in ('y', 'Y'):
    cf.load_parameters(BASE / 'params' / 'GPTつくよみちゃん会話', model)

# -- 学習 -- 
get_batch = cf.CutOutBatch(data, (block_size-10, block_size+10), batch_size)
get_batch.shuffle_ix()
error_record = []
print('学習を開始します')
for i in range(epoch):
    for j in range(get_batch.n_batch): # バッチ数分繰り返す
        batch_data = get_batch() # ミニバッチを取り出す
        x = batch_data[:, :-1]
        t = batch_data[:, 1:]
        y, l = model.forward(x, t, dropout=0.5)
        model.backward()
        model.update(eta=0.0006)#, g_clip=0.25)
        error_record.append(float(l))
        #entropy_record.append(model.get_sa_result1())

    print(f'{i:3d} {l:7.4f}')

    # -- 経過の表示 --
    if i % interval == 0:
        seed = data[:block_size]
        gen_data = model.generate(seed, len(seed)+200)
        gen_text = tokenizer.decode(gen_data)
        print(gen_text)

# -- 学習曲線と最終確認 --
cf.graph_for_error(error_record, axes=('left',), ylabels=('Loss',))

entropy_record = np.concatenate([
    np.stack(bl.sa.attention.regularizer.get_record1())
    for bl in model.blocks.layers
    ], axis=1)

entropy_record = np.array(entropy_record)
labels = [f'L{i}H{j}' for i in range(n_layer) for j in range(n_head)]
cf.graph_for_error(entropy_record.tolist(), axes=('left',), ylabels=labels)

error_record = np.array(error_record)
record = np.concatenate([error_record.reshape(-1,1), entropy_record], axis=1)
cf.graph_for_error(record.tolist(), axes=('left',)+('right',)*len(labels), ylabels=['Loss']+labels)

#model.reset_state()
seed = data[:block_size]
gen_data = model.generate(seed, 1000)
gen_text = tokenizer.decode(gen_data)
print(gen_text)

if input('保存しますか？(y/n)=>') in ('y', 'Y'):
    cf.save_parameters(BASE / 'params' / 'GPTつくよみちゃん会話', model)
    tokenizer.save(BASE / 'params' / 'tokenizerつくよみちゃん会話')
