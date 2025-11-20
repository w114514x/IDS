# 🚀 CNN+LSTM 基于 UNSW-NB15 的入侵检测系统（IDS）

本项目构建了一个 **深度学习网络入侵检测系统（IDS）**，使用
**卷积神经网络 CNN** 与 **长短期记忆网络 LSTM** 结合的混合模型，对
UNSW-NB15 数据集中的网络流量进行分类，识别多种攻击类型。

项目目标：

-   构建可复现的网络入侵检测深度学习系统\
-   使用 CNN + LSTM 提取时序与局部特征\
-   对 UNSW-NB15 数据集进行训练、评估\
-   支持二分类（正常 / 攻击）与多分类（具体攻击类型）

------------------------------------------------------------------------

## 📌 目录结构

    ├── data/
    │   ├── UNSW-NB15.csv
    │
    ├── dataset/
    │   ├── preprocess.py
    │   ├── dataloader.py
    │
    ├── model/
    │   ├── cnn_lstm.py
    │
    ├── train.py
    ├── eval.py
    ├── utils.py
    │
    ├── requirements.txt
    └── README.md

------------------------------------------------------------------------

# 📦 1. 环境配置

``` bash
pip install -r requirements.txt
```

主要依赖：

    torch
    numpy
    pandas
    scikit-learn
    matplotlib

------------------------------------------------------------------------

# 📂 2. 数据集说明（UNSW-NB15）

UNSW-NB15 数据集包含 9 种攻击类型 + 正常流量：

-   Fuzzers\
-   Analysis\
-   Backdoor\
-   DoS\
-   Exploits\
-   Generic\
-   Reconnaissance\
-   Shellcode\
-   Worms

下载地址（官方）：\
https://research.unsw.edu.au/projects/unsw-nb15-dataset

------------------------------------------------------------------------

# 🔧 3. 数据预处理流程

-   缺失值处理\
-   标签编码\
-   特征标准化\
-   独热编码\
-   划分训练 / 测试集

运行：

``` bash
python dataset/preprocess.py
```

------------------------------------------------------------------------

# 🧠 4. 模型结构：CNN + LSTM

模型结构：

1.  CNN 提取局部特征\
2.  LSTM 提取时序特征\
3.  全连接层分类

```{=html}
<!-- -->
```
    输入特征 → CNN → LSTM → 全连接层 → 输出类别

------------------------------------------------------------------------

# 🎯 5. 模型训练

``` bash
python train.py
```

默认参数：

  参数               值
  ------------------ ------
  batch_size         128
  learning_rate      1e-3
  epochs             20
  lstm_hidden_size   128
  cnn_channels       64

------------------------------------------------------------------------

# 📊 6. 模型评估

``` bash
python eval.py
```

输出：

-   混淆矩阵\
-   分类报告\
-   ROC 曲线

------------------------------------------------------------------------

# 📈 7. 结果展示

生成：

-   loss.png\
-   acc.png\
-   confusion_matrix.png

------------------------------------------------------------------------

# 📝 8. 使用方式（推理）

``` python
from model.cnn_lstm import CNNLSTM
model = CNNLSTM(...)
model.load_state_dict(torch.load("checkpoints/best_model.pth"))
```

------------------------------------------------------------------------

# 🧩 9. TODO

-   [ ] 加入 Self-Attention\
-   [ ] 使用 BiLSTM\
-   [ ] 加入 Flask 可视化\
-   [ ] 模型蒸馏

------------------------------------------------------------------------

# 📜 10. License

MIT License
