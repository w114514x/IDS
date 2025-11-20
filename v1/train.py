import time

import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from IDS.v1.dataprocess import load_unsw_nb15,UNSWDataset
from IDS.v1.module import CNN_LSTM_IDS

def train_epoch(net,train_iter,loss_fn,optimizer,device=None,grad_clip=None):
    net.train()
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

    total_loss = 0.0
    total_correct = 0
    n_samples = 0
    t0 = time.time()

    for x,y in train_iter:

        x = x.to(device)
        y = y.to(device)
        batch_size = x.shape[0]

        optimizer.zero_grad()  # 1) 清零梯度
        logits = net(x)  # 2) 前向
        loss = loss_fn(logits, y)  # 3) 计算损失

        loss.backward()  # 4) 反向传播

        if grad_clip is not None:
            clip_grad_norm_(net.parameters(), grad_clip)  # 5) 梯度裁剪（可选）

        optimizer.step()

        total_loss += loss.item() * batch_size  # 加权求和
        preds = torch.argmax(logits, dim=1)
        total_correct += (preds == y).sum().item()
        n_samples += batch_size

    avg_loss = total_loss / n_samples if n_samples > 0 else 0.0
    accuracy = total_correct / n_samples if n_samples > 0 else 0.0
    elapsed = time.time() - t0
    return avg_loss, accuracy, elapsed

def evaluate(net, data_loader, loss_fn, device=None):
    net.eval()
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    total_loss = 0.0
    total_correct = 0
    n_samples = 0

    with torch.no_grad():
        for x, y in data_loader:  # 关键修改：去掉 lengths，只解析 (x, y)
            x = x.to(device)
            y = y.to(device)
            outputs = net(x)  # 模型只传入 x（无需lengths）
            loss = loss_fn(outputs, y)

            batch_size = x.shape[0]
            total_loss += loss.item() * batch_size
            total_correct += (outputs.argmax(dim=1) == y).sum().item()
            n_samples += batch_size

    avg_loss = total_loss / n_samples if n_samples > 0 else 0.0
    accuracy = total_correct / n_samples if n_samples > 0 else 0.0
    return avg_loss, accuracy


def train(net, train_iter,val_iter,lr, num_epochs,device=None, grad_clip=1.0, print_every=10):
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    loss_fn=nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    net.to(device)

    for epoch in range(1, num_epochs + 1):
        avg_loss,accuracy,elapsed=train_epoch(net,train_iter,loss_fn,optimizer)
        val_loss,val_acc=evaluate(net, val_iter, loss_fn, device=device)


        if epoch % print_every == 0:
            print(f'Epoch {epoch}/{num_epochs} — loss {avg_loss:.4f}, train_acc {accuracy:.4f}, time {elapsed:.2f}s')
            print(f'val_loss {val_loss:.4f}, val_acc {val_acc:.4f}')
            torch.save(net.state_dict(), f"net_epoch_{epoch}_state_dict.pt")

if __name__ == "__main__":

    csv_path = r"/IDS/UNSW-NB15/UNSW_NB15_training-set.csv"
    batch_size = 512
    num_epochs = 50
    lr = 0.01
    grad_clip = 1.0
    num_workers = 2

    # 训练集
    X, y, scaler, encoders = load_unsw_nb15(r"E:\xxzl\cs\AI\pytorch\IDS\UNSW-NB15\UNSW_NB15_training-set.csv")
    seq_len = X.shape[1]
    print("Data shapes:", X.shape, y.shape, "seq_len:", seq_len)

    train_dataset = UNSWDataset(X, y)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    #测试集
    X0, y0, scaler0, encoders0 = load_unsw_nb15(r"E:\xxzl\cs\AI\pytorch\IDS\UNSW-NB15\UNSW_NB15_testing-set.csv")
    val_dataset = UNSWDataset(X0, y0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    net = CNN_LSTM_IDS(seq_len=seq_len, in_channels=1, cnn_out=64, kernel_sizes=(3,5,7),
                       lstm_hidden=128, lstm_layers=1, bidirectional=True, dropout=0.4)
    print(net)

    # train
    train(net, train_loader,val_iter=val_loader,lr=lr, num_epochs=num_epochs, device=None, grad_clip=grad_clip, print_every=10)

