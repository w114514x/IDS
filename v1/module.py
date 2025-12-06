import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN_LSTM_IDS(nn.Module):
    def __init__(
        self,
        seq_len,                # 序列长度 (e.g. 42)
        in_channels=1,          # 输入通道数 (feat_dim) —— 你用的是 1
        cnn_out=64,             # 每个 conv 的输出通道数
        kernel_sizes=(3,5,7),   # 多尺寸卷积核
        lstm_hidden=128,        # LSTM 隐藏单元
        lstm_layers=1,
        bidirectional=True,
        dropout=0.4,
        num_classes=10,          # 输出类别数（2 或 K）
        use_batchnorm=True
    ):
        super().__init__()
        self.seq_len = seq_len
        self.in_channels = in_channels
        self.cnn_out = cnn_out
        self.kernel_sizes = tuple(kernel_sizes)
        self.num_conv = len(self.kernel_sizes)
        self.bidirectional = bidirectional
        self.lstm_hidden = lstm_hidden
        self.lstm_layers = lstm_layers

        # 1D convs: expect input shape (batch, in_channels, seq_len)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=self.in_channels, out_channels=cnn_out, kernel_size=k, padding=k//2)
            for k in self.kernel_sizes
        ])
        # optional batchnorm per conv output
        if use_batchnorm:
            self.bn_convs = nn.ModuleList([
                nn.BatchNorm1d(cnn_out) for _ in self.kernel_sizes
            ])
        else:
            self.bn_convs = None

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        # after concat conv outputs, per time-step feature dim = cnn_out * num_conv
        lstm_input_size = cnn_out * self.num_conv

        # Bi-LSTM
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if lstm_layers > 1 else 0.0
        )

        lstm_out_dim = lstm_hidden * (2 if bidirectional else 1)
        self.attention_score_net = nn.Sequential(
            nn.Linear(lstm_out_dim, lstm_out_dim // 2),  # 可以用 lstm_out_dim // 2
            nn.Tanh(),
            nn.Linear(lstm_out_dim // 2, 1)
        )


        # classifier
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

        # weight initialization
        self._init_weights()

    def _init_weights(self):
        # kaiming for convs, xavier for linear
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        x: shape (batch, seq_len, feat_dim)
        we expect feat_dim == in_channels normally 1
        Steps:
            1) permute -> (batch, in_ch, seq_len)
            2) apply convs -> list of (batch, cnn_out, seq_len)
            3) concat -> (batch, cnn_out * num_conv, seq_len)
            4) permute -> (batch, seq_len, cnn_out * num_conv)
            5) LSTM -> (batch, seq_len, hidden*dir)
            6) take last time step (or use pooling) -> classifier
        """
        # permute to (batch, in_channels, seq_len)
        x = x.permute(0, 2, 1)   # (B, C, L)
        conv_outs = []
        for i, conv in enumerate(self.convs):
            c = conv(x)          # (B, cnn_out, L)
            if self.bn_convs is not None:
                c = self.bn_convs[i](c)
            c = self.relu(c)
            conv_outs.append(c)
        # concat on channel dim -> (B, cnn_out * num_conv, L)
        conc = torch.cat(conv_outs, dim=1)
        conc = self.dropout(conc)
        # to (B, L, feature)
        conc = conc.permute(0, 2, 1)  # (B, L, F)
        # LSTM: input (B, L, F)

        lstm_out, (h_n, c_n) = self.lstm(conc)  # lstm_out 的形状是 (batch, seq_len,lstm_out_dim)

        attention_scores = self.attention_score_net(lstm_out)

            # 2. 将分数转换为概率分布（权重）
         # 使用 softmax 在 seq_len 维度 (dim=1) 上进行归一化
         # attention_weights 形状为 (batch, seq_len, 1)

        attention_weights = F.softmax(attention_scores, dim=1)

        # 3. 计算加权和，得到上下文向量
        # (batch, seq_len, lstm_out_dim) * (batch, seq_len, 1) -> (batch, seq_len,       lstm_out_dim) (逐元素相乘)
        # 然后在 seq_len 维度 (dim=1) 上求和 -> (batch, lstm_out_dim)
        context_vector = torch.sum(lstm_out * attention_weights, dim=1)
        logits = self.classifier(context_vector)  # (B, num_classes)
        return logits
