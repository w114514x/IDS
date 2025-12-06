import torch
from IDS.v0.module import CNN_LSTM_IDS
from IDS.v0.dataprocess import load_unsw_nb15, UNSWDataset
from torch.utils.data import DataLoader

def load_model(model_path, seq_len):
    """
    加载训练好的模型
    """
    # 创建与训练时相同结构的模型
    model = CNN_LSTM_IDS(
        seq_len=seq_len,
        in_channels=1,
        cnn_out=64,
        kernel_sizes=(3,5,7),
        lstm_hidden=128,
        lstm_layers=1,
        bidirectional=True,
        dropout=0.4
    )
    
    # 加载训练好的权重
    state_dict = torch.load(model_path, map_location=torch.device('cpu'))
    model.load_state_dict(state_dict)
    model.eval()  # 设置为评估模式
    
    return model

def test_model(model, test_loader):
    """
    测试模型性能
    """
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    print(f'测试准确率: {accuracy:.2f}%')
    return accuracy

if __name__ == "__main__":
    # 加载测试数据
    test_csv_path = r"E:\xxzl\cs\AI\pytorch\IDS\UNSW-NB15\UNSW_NB15_testing-set.csv"
    X_test, y_test, _, _ = load_unsw_nb15(test_csv_path)
    seq_len = X_test.shape[1]
    
    # 创建测试数据集
    test_dataset = UNSWDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)
    
    # 加载训练好的模型（选择你想要的epoch）
    model_path = "net_epoch_100_state_dict.pt"  # 可以修改为其他epoch的模型
    model = load_model(model_path, seq_len)
    
    # 测试模型
    test_model(model, test_loader)
    
    # 单个样本预测示例
    sample_input, sample_label = test_dataset[0]
    sample_input = sample_input.unsqueeze(0)  # 添加batch维度
    
    with torch.no_grad():
        prediction = model(sample_input)
        predicted_class = torch.argmax(prediction, dim=1).item()
        print(f"样本真实标签: {sample_label}, 预测标签: {predicted_class}")