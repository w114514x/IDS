# test.py
import os
import joblib
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# ---------- 导入你的模型定义（按项目修改导入路径） ----------
# 假设 model/cnn_lstm.py 中有 CNN_LSTM_IDS 定义
from model.cnn_lstm import CNN_LSTM_IDS

# ---------- 简单 Dataset ----------
class UNSWTestDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ---------- 读取并按训练预处理方式转换测试集 ----------
def prepare_test_data(csv_path, scaler_path, encoders_path):
    """
    读取 csv 并使用训练时保存的 encoders 和 scaler 转换为 (N, seq_len, 1), labels (N,)
    返回: X, y, label_names
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Test CSV not found: {csv_path}")

    # 加载 scaler 与 encoders
    if not os.path.exists(scaler_path) or not os.path.exists(encoders_path):
        raise FileNotFoundError(
            "scaler.pkl 或 encoders.pkl 不存在。请在训练时保存它们。示例:\n"
            "joblib.dump(scaler, 'scaler.pkl')\n"
            "joblib.dump(encoders, 'encoders.pkl')\n"
            "joblib.dump(label_encoder, 'label_encoder.pkl')"
        )

    scaler = joblib.load(scaler_path)
    encoders = joblib.load(encoders_path)          # dict: {col_name: LabelEncoder}
    label_encoder = None
    label_encoder_path = os.path.splitext(encoders_path)[0] + "_label_encoder.pkl"
    if os.path.exists(label_encoder_path):
        label_encoder = joblib.load(label_encoder_path)

    df = pd.read_csv(csv_path)

    # attack_cat 作 label（如果数据里没有 attack_cat，尝试从 label 字段转换）
    if "attack_cat" in df.columns:
        raw_y = df["attack_cat"].fillna("Normal").values
    elif "label" in df.columns:
        # 如果只有二分类 label，提醒用户这是二分类数据
        raw_y = df["label"].values
    else:
        raise ValueError("CSV 中找不到 'attack_cat' 或 'label' 字段，无法构造 y。")

    # 如果 attack_cat 是字符串，需要用 label_encoder 转换回索引
    if label_encoder is not None and hasattr(label_encoder, "transform"):
        y = label_encoder.transform(raw_y)
        label_names = list(label_encoder.classes_)
    else:
        # 如果没有 label_encoder，尝试对 raw_y 做 LabelEncoder（不推荐，最好使用训练时的 encoder）
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y = le.fit_transform(raw_y)
        label_names = list(le.classes_)
        print("警告：未找到训练时保存的 label_encoder，测试时临时 fit LabelEncoder（可能与训练时不一致）。")

    # 构造特征列：训练时 drop 的列请与训练脚本保持一致
    drop_cols = ["id", "label", "attack_cat"]
    feat_cols = [c for c in df.columns if c not in drop_cols]

    # 对训练时存在的类别特征使用保存的 encoders 转换
    for c, le in encoders.items():
        if c in df.columns:
            # 如果测试集中出现训练时没有见过的新类别，LabelEncoder.transform 会报错。
            # 为稳健处理，我们 map 未见类别到 -1，再填充为任意数（或 0）
            df[c] = df[c].fillna("NA")
            try:
                df[c] = le.transform(df[c])
            except Exception as e:
                # 处理 unseen category：map unseen -> new index at end (不完美)
                known = set(le.classes_)
                mapped = []
                for v in df[c].astype(str).values:
                    if v in known:
                        mapped.append(le.transform([v])[0])
                    else:
                        mapped.append(len(le.classes_))  # new index
                df[c] = mapped
                print(f"警告：列 {c} 存在训练时未见类别，已用新的索引代替。")

    # 选取特征并转为 float
    X = df[feat_cols].astype(float).values

    # scaler.transform（必须使用训练时的 scaler）
    X = scaler.transform(X)

    # reshape -> (N, seq_len, 1)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    return X, y, label_names

# ---------- 测试主函数 ----------
def test_main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) 准备数据
    X_test, y_test, label_names = prepare_test_data(args.test_csv, args.scaler, args.encoders)
    seq_len = X_test.shape[1]
    num_classes = len(label_names)
    print(f"Test samples: {len(y_test)} | seq_len: {seq_len} | classes: {num_classes}")

    test_ds = UNSWTestDataset(X_test, y_test)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # 2) 构建模型与加载权重
    model = CNN_LSTM_IDS(seq_len=seq_len, in_channels=1, num_classes=num_classes)
    model = model.to(device)

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    # 支持保存state_dict或者整个 dict（训练脚本可能保存了 dict）
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)

    model.eval()

    # 3) 运行测试并收集预测
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            logits = model(xb)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(yb.numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    acc = accuracy_score(all_targets, all_preds)
    print(f"Test Accuracy: {acc:.4f}")

    # 分类报告与混淆矩阵
    report = classification_report(all_targets, all_preds, target_names=label_names, zero_division=0)
    print("Classification Report:\n", report)

    cm = confusion_matrix(all_targets, all_preds)
    print("Confusion Matrix:\n", cm)

    # 4) 保存报告和混淆矩阵图
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    np.save(os.path.join(args.out_dir, "confusion_matrix.npy"), cm)

    # 绘制并保存混淆矩阵图
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_names, yticklabels=label_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "confusion_matrix.png"))
    plt.close()

    print("Saved classification_report.txt and confusion_matrix.png to", args.out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_csv", type=str, required=True, help="测试 CSV 路径（UNSW_NB15 的测试集或自拆测试CSV）")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth", help="模型 checkpoint 路径")
    parser.add_argument("--scaler", type=str, default="scaler.pkl", help="训练时保存的 scaler（joblib）")
    parser.add_argument("--encoders", type=str, default="encoders.pkl", help="训练时保存的 encoders dict（joblib）")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--out_dir", type=str, default="test_results")
    args = parser.parse_args()
    test_main(args)
