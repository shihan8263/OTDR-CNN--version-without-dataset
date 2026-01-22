import torch
import torch.nn as nn


class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        # 提取卷积层作为特征提取器
        self.features = nn.Sequential(
            # Layer 1
            nn.Conv2d(1, 5, kernel_size=(200, 3), stride=(50, 1), padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, padding=1),
            # Layer 2
            nn.Conv2d(5, 10, (20, 2), (4, 1), 1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        self.dropout = nn.Dropout(0.2)
        self.out = nn.Linear(10 * 10 * 4, 6)
        # --- 修改部分：增加中间隐藏层 ---
        # self.classifier = nn.Sequential(
        #     nn.Linear(10 * 10 * 4, 128),  # 第一层全连接：400 -> 128
        #     nn.ReLU(),  # 激活函数，必不可少
        #     nn.Dropout(p=0),  # 在隐藏层施加 Dropout
        #     nn.Linear(128, 6)  # 第二层全连接（输出层）：128 -> 6
        # )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  # 展平: (Batch, 400)
        feature = x
        x = self.dropout(x)
        output = self.out(x)
        # output = self.classifier(x)
        return feature, output


class CRNN(nn.Module):
    def __init__(self):
        super(CRNN, self).__init__()
        # 复用你的卷积结构
        self.cnn_part = nn.Sequential(
            nn.Conv2d(1, 5, kernel_size=(200, 3), stride=(50, 1), padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, padding=1),
            nn.Conv2d(5, 10, (20, 2), (4, 1), 1),
            nn.ReLU()
            # 注意：这里去掉了最后的 MaxPool，为了给 LSTM 留出更多时间步
        )

        # 假设 cnn_part 输出维度经过调整后喂给 LSTM
        # 这里的隐藏层维度 128 可以根据需要调整
        self.lstm = nn.LSTM(input_size=10, hidden_size=128, num_layers=2, batch_first=True)
        self.out = nn.Linear(128, 6)

    def forward(self, x):
        # x shape: (Batch, 1, Time, Features)
        x = self.cnn_part(x)

        # 准备进入 LSTM: 需要将 (Batch, C, H, W) 转换为 (Batch, Seq_len, Input_size)
        # 我们把 H (时间维度) 作为序列长度
        x = x.mean(dim=3)  # 压缩 W 维度 (Batch, 10, H)
        x = x.transpose(1, 2)  # 转换为 (Batch, H, 10) -> (Batch, Seq, Feature)

        # LSTM 返回 (output, (h_n, c_n))，我们取最后一个时步的输出
        lstm_out, _ = self.lstm(x)
        last_time_step = lstm_out[:, -1, :]  # 取序列最后一步的特征

        output = self.out(last_time_step)
        return last_time_step, output
