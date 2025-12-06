# 🛡️ 基于深度学习的网络入侵检测系统（IDS）

本项目实现了一个高效的 **深度学习网络入侵检测系统（IDS）**，采用 **CNN+LSTM 混合模型** 对 UNSW-NB15 数据集中的网络流量进行智能分类，能够识别多种攻击类型并提供可视化分析界面。

## ✨ 项目特点

- 🧠 **混合深度学习架构**：结合 CNN 的局部特征提取和 LSTM 的时序建模能力
- 📊 **完整的可视化界面**：基于 Flask 的 Web 仪表板，实时监控和分析网络流量
- 🎯 **多分类支持**：支持 10 类攻击类型的精确识别
- 📈 **训练追踪**：集成 TensorBoard 可视化训练过程
- 🔄 **数据管理**：支持多数据集上传、合并和管理

---

## 📁 项目结构

```
IDS/
├── UNSW-NB15/                # 数据集文件
│   ├── UNSW_NB15_training-set.csv
│   ├── UNSW_NB15_testing-set.csv
│   └── NUSW-NB15_features.csv
├── v1/                       # 核心模型实现
│   ├── module.py            # CNN+LSTM 模型定义
│   ├── dataprocess.py       # 数据预处理
│   ├── train.py             # 训练脚本
│   ├── test.py              # 测试脚本
│   └── logs/                # 训练日志
├── ids_dashboard/           # Web 可视化界面
│   ├── app.py               # Flask 应用
│   ├── templates/           # HTML 模板
│   ├── static/              # 静态资源
│   └── requirements.txt     # 依赖包
└── README.md
```

---

## 🚀 快速开始

### 1. 环境配置

```bash
# 安装核心依赖
pip install torch torchvision torchaudio
pip install pandas numpy scikit-learn matplotlib
pip install tensorboard

# 安装可视化界面依赖
cd ids_dashboard
pip install -r requirements.txt
```

### 2. 数据准备

下载 [UNSW-NB15 数据集](https://research.unsw.edu.au/projects/unsw-nb15-dataset) 并将 CSV 文件放置到 `UNSW-NB15/` 目录。

### 3. 模型训练

```bash
cd v1
python train.py
```

### 4. 启动可视化界面

```bash
cd ids_dashboard
python app.py
```

访问 http://localhost:5000 查看分析仪表板。

---

## 🧠 模型架构

### CNN+LSTM 混合模型

```python
class CNN_LSTM_IDS(nn.Module):
    def __init__(self, seq_len=42, in_channels=1, cnn_out=64, 
                 kernel_sizes=(3,5,7), lstm_hidden=128, num_classes=10):
        # 多尺度 CNN 特征提取
        # 双向 LSTM 时序建模
        # 全连接层分类
```

**核心特性：**
- 🔍 **多尺度卷积**：3、5、7 不同卷积核捕获局部模式
- ⏱️ **双向 LSTM**：捕捉网络流量的前后时序依赖
- 🎯 **10分类输出**：精确识别具体攻击类型
- 📊 **Dropout 正则化**：防止过拟合

---

## 📊 支持的攻击类型

| 攻击类别 | 描述 |
|---------|------|
| Normal | 正常流量 |
| Fuzzers | 模糊测试攻击 |
| Analysis | 分析攻击 |
| Backdoor | 后门攻击 |
| DoS | 拒绝服务攻击 |
| Exploits | 漏洞利用 |
| Generic | 通用攻击 |
| Reconnaissance | 侦察攻击 |
| Shellcode | Shellcode 攻击 |
| Worms | 蠕虫攻击 |

---

## 🎯 模型性能

训练完成的模型在测试集上表现：

- **准确率**: 70%+
- **损失函数**: CrossEntropyLoss
- **优化器**: Adam
- **学习率**: 1e-3
- **批大小**: 128

---

## 📈 可视化功能

Web 仪表板提供以下功能：

- 📊 **攻击类型分布**：实时统计各类攻击数量
- 🌐 **协议分析**：不同协议的流量分布
- ⏱️ **持续时间分析**：连接时长直方图
- 📋 **数据概览**：数据集统计信息
- 📤 **数据管理**：支持 CSV 文件上传和合并

---

## 🔧 技术栈

- **深度学习框架**: PyTorch
- **数据处理**: Pandas, NumPy
- **机器学习**: Scikit-learn
- **可视化**: Matplotlib, TensorBoard
- **Web框架**: Flask
- **前端**: HTML5, JavaScript, Chart.js

---

## 📝 使用示例

### 模型推理

```python
from IDS.v1.module import CNN_LSTM_IDS
from IDS.v1.dataprocess import load_unsw_nb15

# 加载模型
model = CNN_LSTM_IDS(seq_len=42, num_classes=10)
model.load_state_dict(torch.load('v1/net_epoch_100_state_dict.pt'))
model.eval()

# 数据预处理
X, y, scaler, encoders = load_unsw_nb15('UNSW-NB15/UNSW_NB15_testing-set.csv')
```

### API 调用

```python
# 获取攻击统计
import requests
response = requests.get('http://localhost:5000/api/attack_counts')
attack_data = response.json()
```

---

## 🛠️ 自定义训练

```bash
# 自定义参数训练
python train.py --batch_size 256 --learning_rate 0.001 --epochs 100

# 查看 TensorBoard
tensorboard --logdir=v1/logs.txt.txt
```

---

## 🧩 项目亮点

- ✅ **完整的 MLOps 流程**：从数据预处理到模型部署
- ✅ **生产级代码结构**：模块化设计，易于扩展
- ✅ **实时监控能力**：Web 界面支持实时数据上传和分析
- ✅ **实验追踪**：TensorBoard 可视化训练过程
- ✅ **多数据集支持**：灵活的数据管理机制

---

