import jieba
from collections import Counter
from datasets import load_dataset
import torch
from torch.utils.data import DataLoader
from torch.utils.data.dataset import random_split

# 设置多进程分词（根据你的CPU核心数调整，Windows下建议不要过大，如4）
NUM_PROC = 4


def dataprocess(min_freq=5, max_len=100):
    # 1. 加载数据
    dataset = load_dataset("lansinuote/ChnSentiCorp")

    # 2. 文本清洗
    def clean_text(example):
        return {"text": example["text"].strip().replace("\n", " ").replace("\r", " ")}

    # 开启 num_proc 多进程加速清洗
    dataset = dataset.map(clean_text, num_proc=NUM_PROC)

    # 3. 构建词表 (这一步比较难并行，保持原样或优化算法，这里为了清晰保持原样)
    def build_vocab(texts):
        counter = Counter()
        for t in texts:
            counter.update(jieba.lcut(t))
        vocab = {"<pad>": 0, "<unk>": 1}
        for word, freq in counter.items():
            if freq >= min_freq:
                vocab[word] = len(vocab)
        return vocab

    print("正在构建词表...")
    vocab = build_vocab(dataset["train"]["text"])
    print(f"词表构建完成，大小: {len(vocab)}")

    # 4. 编码函数 (包含截断和填充)
    def encode(example):
        tokens = jieba.lcut(example["text"])
        ids = [vocab.get(t, vocab["<unk>"]) for t in tokens]

        # 统一在这里处理长度，后续 Dataset 不需要再处理
        if len(ids) < max_len:
            ids = ids + [vocab["<pad>"]] * (max_len - len(ids))
        else:
            ids = ids[:max_len]

        return {"input_ids": ids, "label": example["label"]}

    print("正在进行分词和编码...")
    # 【关键优化】：使用 num_proc 多进程加速 Jieba 分词
    encoded_dataset = dataset.map(encode, num_proc=NUM_PROC, remove_columns=["text"])

    # 【关键优化】：直接将 dataset 格式设为 PyTorch Tensor
    # 这样读取时直接返回 Tensor，不需要自定义 Dataset 类做转换
    encoded_dataset.set_format(type='torch', columns=['input_ids', 'label'])

    return encoded_dataset, vocab


# --- 主流程 ---

# 设定 max_len
max_len = 100
encoded_dataset, vocab = dataprocess(min_freq=5, max_len=max_len)

# 获取处理好的 train 数据集
full_dataset = encoded_dataset["train"]

# 划分数据集
val_ratio = 0.1
n_total = len(full_dataset)
n_val = int(n_total * val_ratio)
n_train = n_total - n_val
train_dataset, val_dataset = random_split(full_dataset, [n_train, n_val])

# --- DataLoader 配置 (解决 GPU 锯齿的关键) ---
batch_size = 128  # 【建议】NLP任务显存占用较小，建议调大 Batch Size (64, 128, 256)
num_workers = 0  # Windows 下如果报错，请设为 0；Linux 设为 4
pin_memory = True  # 【必须】开启锁页内存

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=pin_memory
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=pin_memory
)

print(f"训练样本数: {len(train_dataset)}, 验证样本数: {len(val_dataset)}")

# ✅ 测试读取速度和格式
import time

t0 = time.time()
for i, batch in enumerate(train_loader):
    # 注意：HuggingFace Dataset 产生的 batch 是一个字典
    x = batch['input_ids']
    y = batch['label']

    if i == 0:
        print(f"Shape check: X={x.shape}, Y={y.shape}")
        print("Data loading works!")

    if i >= 10: break  # 只测前10个batch

print(f"读取 10 个 batch 耗时: {time.time() - t0:.4f}s")