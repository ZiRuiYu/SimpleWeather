import paddle
import paddle.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
import joblib
from matplotlib import pyplot as plt
from paddle.optimizer.lr import OneCycleLR
from time import time
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

paddle.seed(42)

# -------------------- 配置 --------------------
class Config:
    # 数据配置
    time_column = "time"
    features_column = ["temperature", "rainfall", "humidity", "pressure", "wind_speed"]
    num_features = len(features_column)
    train_ratio = 0.89
    val_ratio = 0.1
    test_ratio = 0.01
    one_step = 1

    # 模型配置
    d_model = 128
    nhead = 8
    encoder_num_layers = 2
    decoder_num_layers = 2
    dim_feedforward = 512
    seq_len = 24 * 7
    dropout = 0.3
    step = 24

    # 训练配置
    epochs = 10
    batch_size = 64
    lr_max = 1e-3
    lr_start = 1e-4
    lr_end = 1e-5
    pct_start = 0.4
    weight_decay = 1e-3
    clip_value = 0.1

    # 混合精度配置
    use_amp = True
    amp_level = 'O1'

    # 路径配置
    data_path = "shenzhen_weather.csv"
    parameter_save_path = "model.pdparams"
    scaler_save_path = "scaler.pkl"
    evaluate_photo_path = "evaluate.png"
    onnx_save_path = "model/model"

# -------------------- 数据处理 --------------------
class Processor:
    def __init__(self):
        self.scaler = RobustScaler()
        self.num_features = Config.num_features
    
    def fit_by_features_column(self, data: pd.DataFrame):
        self.scaler.fit(data[Config.features_column])
        return self
    
    def load_scaler(self):
        self.scaler = joblib.load(Config.scaler_save_path)
        return self
    
    def save_scaler(self):
        joblib.dump(self.scaler, Config.scaler_save_path)
        return self
    
    def transform(self, data: pd.DataFrame):
        # 特征提取
        data.sort_values(Config.time_column, inplace=True)
        features = data[Config.features_column].values
        hours = data[Config.time_column].dt.hour.values.reshape(-1, 1)
        days = data[Config.time_column].dt.dayofyear.values.reshape(-1, 1)
        
        # 特征处理
        features = self.scaler.transform(features)
        
        # 特征合并
        data = np.concatenate([features, hours, days], axis=1)
        data.astype('float32')

        return data

    def inverse_transform(self, data: np.ndarray):
        # 特征提取
        features = data[:, :self.num_features]

        # 特征处理
        data = self.scaler.inverse_transform(features)
        data.astype('float32')

        return data
    
# -------------------- 数据集 --------------------
class WeatherDataset(paddle.io.Dataset):
    def __init__(self, data: np.ndarray):
        self.data = data
        self.seq_len = Config.seq_len

    def __len__(self):
        return len(self.data) - self.seq_len - Config.one_step + 1
    
    def __getitem__(self, idx):
        x = self.data[idx: idx + self.seq_len]
        y = self.data[idx + Config.one_step: idx + self.seq_len + Config.one_step, :Config.num_features]
        return (paddle.to_tensor(x, dtype="float32"), paddle.to_tensor(y, dtype="float32"))

# -------------------- Transformer模型 --------------------
class TransformerEncoder(nn.Layer):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
        # 卷积特征提取层
        self.conv_block = nn.Sequential(
            nn.Conv1D(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1D(d_model, d_model, kernel_size=3, padding=1),
            nn.Dropout(dropout)
        )
    
        # 注意力
        self.attention = nn.MultiHeadAttention(d_model, nhead, dropout=dropout)
        
        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )
        
        # 归一化层
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # 正则化
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 卷积特征提取
        residual = x
        x = self.norm1(x)  # [B, C, L]
        x = self.conv_block(x.transpose([0, 2, 1])).transpose([0, 2, 1])  # [B, L, C]
        x = residual + self.dropout(x)
        
        # 注意力
        residual = x
        x = self.norm2(x)
        x = self.attention(x, x, x)
        x = residual + self.dropout(x)
        
        # 前馈网络
        residual = x
        x = self.norm3(x)
        x = self.ffn(x)
        x = residual + self.dropout(x)
        return x
    
class TransformerDecoder(nn.Layer):
    def __init__(self, d_model, nhead, dim_feedforward, dropout):
        super().__init__()
         # 注意力
        self.attention1 = nn.MultiHeadAttention(d_model, nhead, dropout=dropout)
        self.attention2 = nn.MultiHeadAttention(d_model, nhead, dropout=dropout)

        # 前馈网络
        self.feedforward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout)
        )

        # 归一化
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        # 正则化
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, mask):
        # 自注意力
        residual = x
        x = self.norm1(x)
        attn_output = self.attention1(x, x, x, attn_mask=mask)
        attn_output = self.dropout(attn_output)
        x = residual + attn_output

        # 交叉注意力
        residual = x
        attn_input = self.norm2(x)
        attn_output = self.attention2(attn_input, memory, memory)
        attn_output = self.dropout(attn_output)
        x = residual + attn_output

        # 前馈网络
        residual = x
        ffn_input = self.norm3(x)
        ffn_output = self.feedforward(ffn_input)
        ffn_output = self.dropout(ffn_output)
        x = residual + ffn_output

        return x
    
class InputLayer(nn.Layer):
    def __init__(self):
        super().__init__()
        self.num_features = Config.num_features
        self.d_model = Config.d_model
        self.fc = nn.Linear(self.num_features + 4, self.d_model)#, bias_attr=False)
        
        # 初始化
        nn.initializer.XavierNormal(self.fc.weight)
        self.fc.bias.set_value(paddle.zeros([self.d_model]))

    def time_embedding(self, hour, day):
        # 转换类型
        hour = paddle.cast(hour, 'float32')
        day = paddle.cast(day, 'float32')

        # 特征工程
        time = [
            paddle.sin(hour / 24 * 2 * np.pi), 
            paddle.cos(hour / 24 * 2 * np.pi),
            paddle.sin(day / 366 * 2 * np.pi), 
            paddle.cos(day / 366 * 2 * np.pi)
        ]

        # 特征合并
        time = paddle.concat(time, axis=-1)

        return time

    def forward(self, x):
        # 分离特征
        features, hours, days = paddle.split(x, [self.num_features, 1, 1], axis=-1)

        # 时间编码
        time = self.time_embedding(hours, days)

        # 特征合并
        x = paddle.concat([features, time], axis=-1)

        # 特征映射
        x = self.fc(x)

        return x
    
class TransformerModel(nn.Layer):
    def __init__(self):
        super().__init__()
        # 输入层
        self.input_layer = InputLayer()

        # 编码器
        self.encoder_layer = TransformerEncoder(Config.d_model, Config.nhead, Config.dim_feedforward, Config.dropout)
        self.encoder = nn.LayerList([self.encoder_layer for _ in range(Config.encoder_num_layers)])

        # 解码器
        self.decoder_layer = TransformerDecoder(Config.d_model, Config.nhead, Config.dim_feedforward, Config.dropout)
        self.decoder = nn.LayerList([self.decoder_layer for _ in range(Config.decoder_num_layers)])

        # 输出层
        self.fc = nn.Linear(Config.d_model, Config.num_features)#, bias_attr=False)
        
        # 掩码
        self.x_mask = paddle.triu(paddle.ones((Config.seq_len, Config.seq_len), dtype='float32') * -1e9, diagonal=1)

    def forward(self, x):
        # 输入层
        x = self.input_layer(x)

        # 编码器
        memory = x
        for layer in self.encoder:
            memory = layer(memory)

        # 解码器
        x_mask = self.x_mask
        output = x
        for layer in self.decoder:
            output = layer(output, memory, x_mask)

        # 输出层
        output = self.fc(output)

        return output

    def forecast(self, x):
        predictions = []
        current_input = x
        total_steps = Config.step
        num_loops = total_steps // Config.one_step
        remainder = total_steps % Config.one_step

        for _ in range(num_loops):
            output = self.forward(current_input)
            next_pred = output[:, -Config.one_step:, :]  # [batch_size, one_step, num_features]
            predictions.append(next_pred)

            # 时间特征
            batch_size = current_input.shape[0]
            
            # 最后时间步的原始时间特征
            last_hours = current_input[:, -1, Config.num_features]  # [batch_size]
            last_days = current_input[:, -1, Config.num_features+1]  # [batch_size]

            # 生成未来的时间特征
            deltas = paddle.arange(1, Config.one_step+1, dtype='float32')  # [one_step]
            deltas = deltas.unsqueeze(0).expand([batch_size, Config.one_step])  # [batch_size, one_step]

            # 新小时
            new_hours = (last_hours.unsqueeze(-1) + deltas) % 24  # [batch_size, one_step]
            
            # 新天数
            new_days = (last_days.unsqueeze(-1) + (last_hours.unsqueeze(-1) + deltas) // 24) % 366  # [batch_size, one_step]

            # 调整形状
            new_hours = new_hours.unsqueeze(-1)
            new_days = new_days.unsqueeze(-1)

            # 构造新输入
            new_data = paddle.concat([
                next_pred,          # 天气特征 [batch_size, one_step, num_features]
                new_hours,         # 小时特征 [batch_size, one_step, 1]
                new_days           # 天数特征 [batch_size, one_step, 1]
            ], axis=-1)

            # 更新输入序列
            current_input = paddle.concat([current_input, new_data], axis=1)[:, -Config.seq_len:, :]

        # 处理余数步数
        if remainder > 0:
            output = self.forward(current_input)
            next_pred = output[:, -remainder:, :]
            predictions.append(next_pred)

        return paddle.concat(predictions, axis=1)[:, :total_steps, :]

class ForecastDataset(paddle.io.Dataset):
    def __init__(self, data: np.ndarray):
        self.data = data
        self.seq_len = Config.seq_len
        self.step = Config.step

    def __len__(self):
        # 计算可用的样本数，确保每个样本的起始点满足条件
        available = len(self.data) - self.seq_len - self.step
        if available < 0:
            return 0
        return available // self.step + 1

    def __getitem__(self, idx):
        original_idx = idx * self.step
        x = self.data[original_idx: original_idx + self.seq_len]
        y = self.data[original_idx + self.seq_len: original_idx + self.seq_len + self.step, :Config.num_features]
        return (paddle.to_tensor(x, dtype="float32"), paddle.to_tensor(y, dtype="float32"))

class Trainer:
    def __init__(self):
        self.model = TransformerModel()
        self.processor = Processor()

    def prepare_data(self, train_new_processor = True):
        data = pd.read_csv(Config.data_path, parse_dates=[Config.time_column])
        data_length = len(data)
        sections = [int(data_length * Config.train_ratio), int(data_length*(Config.train_ratio+Config.val_ratio))]
        train_data_raw, val_data_raw, test_data_raw = np.split(data, sections)
    
        # 仅用训练数据拟合处理器
        if train_new_processor:
            self.processor.fit_by_features_column(train_data_raw)
            self.processor.save_scaler()
    
        # 转换各数据集
        train_data = self.processor.transform(train_data_raw)
        val_data = self.processor.transform(val_data_raw)
        test_data = self.processor.transform(test_data_raw)
        self.test_data = test_data  # 保存处理后的测试数据
        
        # 构建
        self.train_dataset = WeatherDataset(train_data)
        self.val_dataset = WeatherDataset(val_data)
        self.test_dataset = WeatherDataset(test_data)

        # 装载
        self.train_loader = paddle.io.DataLoader(self.train_dataset, batch_size=Config.batch_size, shuffle=True)
        self.val_loader = paddle.io.DataLoader(self.val_dataset, batch_size=Config.batch_size, shuffle=False)
        self.test_loader = paddle.io.DataLoader(self.test_dataset, batch_size=Config.batch_size, shuffle=False)

        return self
    
    def load_model(self):
        # 加载
        self.model.set_state_dict(paddle.load(Config.parameter_save_path))
        self.processor.load_scaler()
        return self
    
    def verify(self, criterion):
        # 验证
        self.model.eval()
        total_loss = 0

        with paddle.no_grad():
            for x, y in self.val_loader:
                output = self.model(x)
                loss = criterion(output[:,-1,:], y[:,-1,:])
                total_loss += loss.item()
        
        return total_loss / len(self.val_loader)
    
    def evaluate(self):
        self.load_model()
        self.model.eval()
        self.prepare_data(train_new_processor=False)

        test_data = self.test_data

        # 创建数据集
        forecast_dataset = ForecastDataset(test_data)
        forecast_loader = paddle.io.DataLoader(forecast_dataset, batch_size=Config.batch_size, shuffle=False)

        true_values = []
        pred_values = []

        with paddle.no_grad():
            for x, y in forecast_loader:
                pred = self.model.forecast(x)
                pred_values.append(pred.numpy())
                true_values.append(y.numpy())

        # 合并结果
        true_values = np.concatenate(true_values, axis=0).reshape(-1, Config.num_features)
        pred_values = np.concatenate(pred_values, axis=0).reshape(-1, Config.num_features)

        # 反归一化
        true_values = self.processor.inverse_transform(true_values)
        pred_values = self.processor.inverse_transform(pred_values)

        # 计算指标
        metrics = []
        for i in range(Config.num_features):
            mae = mean_absolute_error(true_values[:, i], pred_values[:, i])
            rmse = np.sqrt(mean_squared_error(true_values[:, i], pred_values[:, i]))
            r2 = r2_score(true_values[:, i], pred_values[:, i])
            metrics.append((mae, rmse, r2))

        # 可视化
        total_points = len(true_values)
        plt.figure(figsize=(total_points // 20, 3 * Config.num_features))
    
        # 生成分界线位置（每个预测区间的起点）
        split_positions = np.arange(0, total_points, Config.step)

        score = []
        for i, (feature, (mae, rmse, r2)) in enumerate(zip(Config.features_column, metrics)):
            ax = plt.subplot(Config.num_features, 1, i+1)

            # 值曲线
            ax.plot(true_values[:, i], label="True", linewidth=1.0)
            ax.plot(pred_values[:, i], label="Predicted", linewidth=1.0, alpha=0.8)

            # 分界线
            for pos in split_positions:
                ax.axvline(x=pos, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)

            # 指标文本
            ax.set_title(f"{feature} | MAE: {mae:.2f} | RMSE: {rmse:.2f} | R²: {r2:.4f}", fontsize=12)
            ax.set_xlim(0, total_points)
            ax.legend(loc='upper left', fontsize=9)
            ax.grid(alpha=0.5)
            
            score.append((mae, rmse, r2, feature))

        plt.tight_layout()
        plt.savefig(Config.evaluate_photo_path, dpi=100, bbox_inches='tight')
        plt.close()

        # 返回指标
        return score

    def train(self):
        # 数据准备
        self.prepare_data()
        train_loader = self.train_loader
        val_loader = self.val_loader

        # 损失函数
        criterion = nn.SmoothL1Loss()

        # 学习率调度
        scheduler = OneCycleLR(
            max_learning_rate=Config.lr_max,
            total_steps=Config.epochs * len(train_loader),
            divide_factor=Config.lr_max / Config.lr_start,
            end_learning_rate=Config.lr_end,
            phase_pct=Config.pct_start,
            anneal_strategy='cos'
        )

        # 优化器
        optimizer = paddle.optimizer.AdamW(
            parameters=self.model.parameters(),
            learning_rate=scheduler,
            weight_decay=Config.weight_decay,
            grad_clip=nn.ClipGradByGlobalNorm(clip_norm=Config.clip_value)
        )

        # 混合精度
        scaler = paddle.amp.GradScaler(enable=Config.use_amp)
        self.model = paddle.amp.decorate(models=self.model, level=Config.amp_level, save_dtype='float32')

        # 摘要
        print(f"训练集大小: {len(self.train_dataset) / 1000} K | 验证集大小: {len(self.val_dataset) / 1000} K")
        print(f"训练装载大小: {len(train_loader)} 批 | 验证装载大小: {len(val_loader)} 批")
        print(f"模型参数数: {sum(p.numel().item() for p in self.model.parameters()) / 1e6:.4f}M")

        # 训练循环
        best_val_loss = float("inf")

        for epoch in range(Config.epochs):
            start_time = time()
            total_loss = 0
            self.model.train()

            for x, y in train_loader:
                # 正向传播
                with paddle.amp.auto_cast(enable=Config.use_amp):
                    output = self.model(x)
                    raw_loss = criterion(output[:,-1,:], y[:,-1,:])
                
                # 反向传播
                loss = scaler.scale(raw_loss)
                loss.backward()

                # 梯度更新
                scaler.minimize(optimizer, loss)
                optimizer.clear_grad()

                # 学习率调度
                scheduler.step()

                # 损失统计
                total_loss += raw_loss.item()
            
            # 验证
            val_loss = self.verify(criterion)
            train_loss = total_loss / len(train_loader)

            # 打印
            print(f"第 {epoch + 1:02d} 轮 | 训练均损失: {train_loss:.4f} | 验证均损失: {val_loss:.4f} | 耗时: {time() - start_time:.2f} 秒")

            # 保存
            if val_loss <= best_val_loss:
                best_val_loss = val_loss
                paddle.save(self.model.state_dict(), Config.parameter_save_path)

        return self
    
    def save_onnx(self):
        self.load_model()
        self.model.eval()
        x_spec = paddle.static.InputSpec([1, Config.seq_len, Config.num_features + 2], 'float32', 'x')
        paddle.onnx.export(self.model, Config.onnx_save_path, input_spec=[x_spec], opset_version=11)

if __name__ == "__main__":
    trainer = Trainer()

    # 训练
    trainer.train()

    # 评估
    score = trainer.evaluate()
    
    # ONNX保存
    trainer.save_onnx()

    # 打印
    for (mae, rmse, r2, feature) in score:
        print(f"{feature} | MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}")
