import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

def load_unsw_nb15(csv_path):
    """
    读取 UNSW-NB15 数据集并返回可供 CNN+LSTM 使用的格式：
    X.shape -> (N, 42, 1)
    y.shape -> (N,)
    """

    # ---------------- 1. 读 CSV ----------------
    df = pd.read_csv(csv_path)

    # ---------------- 2. 取出标签 ----------------
    df["attack_cat"] = df["attack_cat"].fillna("Normal")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["attack_cat"])  # 转 0~9
    print("📌 攻击类型映射：", dict(zip(label_encoder.classes_, range(len(label_encoder.classes_)))))

    # ---------------- 3. 删除不需要的列 ----------------
    drop_cols = ["id", "attack_cat", "label"]
    feat_cols = [c for c in df.columns if c not in drop_cols]

    # ---------------- 4. LabelEncoder（字符串 → 数值）----------------
    cat_cols = df[feat_cols].select_dtypes(include=["object"]).columns
    encoders = {}

    for c in cat_cols:
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c])  # 转换成整数
        encoders[c] = le  # 保存编码器用于测试集使用

    # ---------------- 5. 构造 X ----------------
    X = df[feat_cols].astype(float).values  # 全部转为 float

    # ---------------- 6. 标准化 ----------------
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # ---------------- 7. 调整形状 CNN+LSTM 输入 ----------------
    # (N, 42) → (N, 42, 1)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    return X, y, scaler, encoders



#----------------步骤 3：写一个 Dataset 类--------------------------------------------

class UNSWDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X,dtype=torch.float32)
        self.y = torch.tensor(y,dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx],self.y[idx]

if __name__ == '__main__':
    X, y, scaler, encoders=load_unsw_nb15(r"E:\xxzl\cs\AI\pytorch\IDS\UNSW-NB15\UNSW_NB15_training-set.csv")
    train_dataset = UNSWDataset(X, y)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True,num_workers=2)

    for xb, yb in train_loader:
        print("X batch shape:", xb.shape)  # (batch, 41, 1)
        print("y batch shape:", yb.shape)  # (batch,)




