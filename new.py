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
import math

paddle.seed(42)

# -------------------- 配置 --------------------
class Config:
    time_column: str = "time"
    features_column: list = ["temperature", "rainfall", "humidity", "pressure", "wind_speed"]
    num_features: int = len(features_column)
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1

    d_model: int = 128
    nhead: int = 8
    ffn_dim: int = 512
    num_layers: int = 5
    seq_len: int = 128

    lr_max: float = 1e-2
    lr_start: float = 1e-3
    lr_end: float = 1e-4
    pct_start: float = 0.05
    c: float = 2.0

    epochs: int = 10
    batch_size: int = 128
    use_amp: bool = True
    amp_level: str = 'O2'
    amp_dtype: str = 'bfloat16'

    data_path: str = "weather.csv"
    parameter_save_path: str = "model.pdparams"
    scaler_save_path: str = "scaler.pkl"
    evaluate_photo_path: str = "evaluate.png"
    onnx_save_path: str = "model/model"

# -------------------- 优化器 --------------------
class MuonSphere:
    def __init__(self, params, lr=0.01, momentum=0.95, c=2.0, ns_steps=5, pi_steps=3):
        self.params = [p for p in params if len(p.shape) == 2]
        self.lr = lr
        self.momentum = momentum
        self.c = c
        self.ns_steps = ns_steps
        self.pi_steps = pi_steps
        
        self.momentums = [paddle.zeros_like(p, dtype='float32') for p in self.params]
        self.cached_u = [None for _ in self.params]
        self.cached_v = [None for _ in self.params]
        
    def _newton_schulz_msign(self, X):
        m, n = X.shape
        X = X / (paddle.linalg.norm(X, p='fro') + 1e-7)
        a, b, c = 3.4445, -4.7750, 2.0315
        for _ in range(self.ns_steps):
            if m >= n:
                XtX = X.transpose([1, 0]) @ X
                X = a * X + X @ (b * XtX + c * (XtX @ XtX))
            else:
                XXt = X @ X.transpose([1, 0])
                X = a * X + (b * XXt + c * (XXt @ XXt)) @ X
        return X
    
    def _power_iteration(self, W, u_prev=None, v_prev=None):
        din, dout = W.shape
        
        if u_prev is not None and v_prev is not None:
            u, v = u_prev, v_prev
        else:
            u = paddle.randn([din, 1], dtype='float32')
            v = paddle.randn([dout, 1], dtype='float32')
            u = u / (paddle.linalg.norm(u) + 1e-8)
            v = v / (paddle.linalg.norm(v) + 1e-8)
        
        for _ in range(self.pi_steps):
            v = W.transpose([1, 0]) @ u
            v = v / (paddle.linalg.norm(v) + 1e-8)

            u = W @ v
            u = u / (paddle.linalg.norm(u) + 1e-8)

        sigma = (u.transpose([1, 0]) @ W @ v).squeeze()
        return sigma, u, v
        
    @paddle.no_grad()
    def step(self):
        for idx, (p, m) in enumerate(zip(self.params, self.momentums)):
            if p.grad is None: continue
            
            g = p.grad.astype('float32')
            p_fp32 = p.astype('float32')
            
            m.set_value(self.momentum * m + (1 - self.momentum) * g)
            m_normalized = m / (paddle.linalg.norm(m, p='fro') + 1e-7)
            phi = self._newton_schulz_msign(m_normalized)
            
            sigma, u_new, v_new = self._power_iteration(p_fp32, self.cached_u[idx], self.cached_v[idx])
            self.cached_u[idx], self.cached_v[idx] = u_new, v_new

            din, dout = p_fp32.shape

            R = self.c * math.sqrt(dout / din)

            p_retracted = p_fp32 * (R / (sigma + 1e-8))
            p_new = p_retracted - self.lr.get_lr() * R * phi
            paddle.assign(p_new.astype(p.dtype), p)
            
    def clear_grad(self):
        for p in self.params: p.clear_gradient()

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
        data.sort_values(Config.time_column, inplace=True)
        features = data[Config.features_column].values
        hours = data[Config.time_column].dt.hour.values.reshape(-1, 1)
        days = data[Config.time_column].dt.dayofyear.values.reshape(-1, 1)

        features = self.scaler.transform(features)

        data = np.concatenate([features, hours, days], axis=1)
        data = data.astype('float32')

        return data

    def inverse_transform(self, data: np.ndarray):
        features = data[:, :self.num_features]

        data = self.scaler.inverse_transform(features)
        data = data.astype('float32')

        return data
    
# -------------------- 数据集 --------------------
class WeatherDataset(paddle.io.Dataset):
    def __init__(self, data: np.ndarray):
        self.data = data
        self.seq_len = Config.seq_len

    def __len__(self):
        return len(self.data) - self.seq_len * 2 + 1

    def __getitem__(self, idx):
        x = self.data[idx: idx + self.seq_len]
        y = self.data[idx + self.seq_len: idx + self.seq_len * 2, :Config.num_features]
        return (paddle.to_tensor(x, dtype="float32"), paddle.to_tensor(y, dtype="float32"))

# -------------------- 模型 --------------------
class SwiGLU(nn.Layer):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias_attr=False)
        self.w2 = nn.Linear(dim, hidden_dim, bias_attr=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias_attr=False)
        self.act = nn.SiLU()

    def forward(self, x, attn_out):
        x = self.act(self.w1(x)) * self.w2(attn_out)
        out = self.w3(x)
        return out

def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (paddle.arange(0, dim, 2)[: (dim // 2)].astype('float32') / dim))
    t = paddle.arange(end, dtype='float32')
    freqs = paddle.outer(t, freqs)
    return paddle.concat([paddle.cos(freqs), paddle.sin(freqs)], axis=-1)

def apply_rotary_emb(xq, xk, freqs_cis):
    T, head_dim = xq.shape[2], xq.shape[3]
    xq_r, xq_i = paddle.split(xq, 2, axis=-1)
    xk_r, xk_i = paddle.split(xk, 2, axis=-1)
    freqs_cos = freqs_cis[:T, :head_dim//2].reshape([1, 1, T, head_dim//2])
    freqs_sin = freqs_cis[:T, head_dim//2:].reshape([1, 1, T, head_dim//2])
    xq_out = paddle.concat([xq_r * freqs_cos - xq_i * freqs_sin, xq_r * freqs_sin + xq_i * freqs_cos], axis=-1)
    xk_out = paddle.concat([xk_r * freqs_cos - xk_i * freqs_sin, xk_r * freqs_sin + xk_i * freqs_cos], axis=-1)
    return xq_out, xk_out

class AttnMLP(nn.Layer):
    def __init__(self, dim, n_heads, seq_len, hidden_dim):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads

        self.q_proj = nn.Linear(dim, dim, bias_attr=False)
        self.k_proj = nn.Linear(dim, dim, bias_attr=False)
        self.v_proj = nn.Linear(dim, dim, bias_attr=False)
        self.o_proj = SwiGLU(dim, hidden_dim)

        self.gate_q = nn.Linear(dim, dim, bias_attr=False)
        self.gate_k = nn.Linear(dim, dim, bias_attr=False)

        self.register_buffer('freqs_cis', precompute_freqs_cis(self.head_dim, seq_len * 2).astype(paddle.float32), persistable=False)

    def forward(self, x):
        B, T, C = x.shape
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * paddle.rsqrt(variance + 1e-7)

        q = self.q_proj(x).reshape([B, T, self.n_heads, self.head_dim])
        k = self.k_proj(x).reshape([B, T, self.n_heads, self.head_dim])
        v = self.v_proj(x).reshape([B, T, self.n_heads, self.head_dim])

        gq = nn.functional.sigmoid(self.gate_q(x)).reshape([B, T, self.n_heads, self.head_dim])
        gk = nn.functional.sigmoid(self.gate_k(x)).reshape([B, T, self.n_heads, self.head_dim])
        q = q * gq
        k = k * gk

        q_rot, k_rot = apply_rotary_emb(
            q.transpose([0, 2, 1, 3]), 
            k.transpose([0, 2, 1, 3]), 
            self.freqs_cis
        )
        q_rot = q_rot.transpose([0, 2, 1, 3])
        k_rot = k_rot.transpose([0, 2, 1, 3])

        out = paddle.nn.functional.scaled_dot_product_attention(
            q_rot, k_rot, v, is_causal=False
        )

        out = out.reshape([B, T, C])

        return self.o_proj(x.reshape([B, T, C]), out)

class InputLayer(nn.Layer):
    def __init__(self):
        super().__init__()
        self.num_features = Config.num_features
        self.d_model = Config.d_model
        self.fc = nn.Linear(self.num_features + 4, self.d_model, bias_attr=False)

    def time_embedding(self, hour, day):
        hour = paddle.cast(hour, 'float32')
        day = paddle.cast(day, 'float32')

        time = [
            paddle.sin(hour / 24 * 2 * np.pi), 
            paddle.cos(hour / 24 * 2 * np.pi),
            paddle.sin(day / 366 * 2 * np.pi), 
            paddle.cos(day / 366 * 2 * np.pi)
        ]

        time = paddle.concat(time, axis=-1)

        return time

    def forward(self, x):
        features, hours, days = paddle.split(x, [self.num_features, 1, 1], axis=-1)

        time = self.time_embedding(hours, days)

        x = paddle.concat([features, time], axis=-1)

        x = self.fc(x)

        return x

class Transformer(nn.Layer):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = InputLayer()
        self.layers = nn.LayerList([AttnMLP(config.d_model, config.nhead, config.seq_len, config.ffn_dim) for _ in range(config.num_layers)])
        self.fc = nn.Linear(config.d_model, config.num_features, bias_attr=False)
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.initializer.Normal(mean=0.0, std=0.02)(module.weight)
            if len(module.weight.shape) == 2 and not isinstance(module, nn.Embedding):
                din, dout = module.weight.shape
                R = self.config.c * math.sqrt(dout / din)
                _, s, _ = paddle.linalg.svd(module.weight.astype('float32'))
                sigma = s[0].item()
                module.weight.set_value(module.weight * (R / (sigma + 1e-8)))
        if isinstance(module, nn.Linear) and module.bias is not None: 
            nn.initializer.Constant(0.0)(module.bias)

    def forward(self, x):
        x = self.embedding(x)

        for layer in self.layers:
            x = x + layer(x)

        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * paddle.rsqrt(variance + 1e-7)
        out = self.fc(x)

        return out

class Trainer:
    def __init__(self):
        self.model = Transformer(Config)
        self.processor = Processor()

    def prepare_data(self, train_new_processor = True):
        data = pd.read_csv(Config.data_path, parse_dates=[Config.time_column])
        data_length = len(data)
        train_end = int(data_length * Config.train_ratio)
        val_end = int(data_length * (Config.train_ratio + Config.val_ratio))
        train_data_raw = data.iloc[:train_end]
        val_data_raw = data.iloc[train_end:val_end]
        test_data_raw = data.iloc[val_end:]

        if train_new_processor:
            self.processor.fit_by_features_column(train_data_raw)
            self.processor.save_scaler()

        train_data = self.processor.transform(train_data_raw)
        val_data = self.processor.transform(val_data_raw)
        test_data = self.processor.transform(test_data_raw)
        self.test_data = test_data

        self.train_dataset = WeatherDataset(train_data)
        self.val_dataset = WeatherDataset(val_data)
        self.test_dataset = WeatherDataset(test_data)

        self.train_loader = paddle.io.DataLoader(self.train_dataset, batch_size=Config.batch_size, shuffle=True)
        self.val_loader = paddle.io.DataLoader(self.val_dataset, batch_size=Config.batch_size, shuffle=False)
        self.test_loader = paddle.io.DataLoader(self.test_dataset, batch_size=Config.batch_size, shuffle=False)

        return self
    
    def load_model(self):
        self.model.set_state_dict(paddle.load(Config.parameter_save_path))
        self.processor.load_scaler()
        return self
    
    def verify(self, criterion):
        self.model.eval()
        total_loss = 0

        with paddle.no_grad():
            for x, y in self.val_loader:
                output = self.model(x)
                loss = criterion(output, y)
                total_loss += loss.item()
        
        return total_loss / len(self.val_loader)
    
    def evaluate(self):
        self.load_model()
        self.model.eval()
        self.prepare_data(train_new_processor=False)

        test_data = self.test_data

        forecast_dataset = WeatherDataset(test_data)
        forecast_loader = paddle.io.DataLoader(forecast_dataset, batch_size=Config.batch_size, shuffle=False)

        true_values = []
        pred_values = []

        with paddle.no_grad():
            for x, y in forecast_loader:
                pred = self.model(x)
                pred_values.append(pred.numpy())
                true_values.append(y.numpy())

        true_values = np.concatenate(true_values, axis=0).reshape(-1, Config.num_features)
        pred_values = np.concatenate(pred_values, axis=0).reshape(-1, Config.num_features)

        true_values = self.processor.inverse_transform(true_values)
        pred_values = self.processor.inverse_transform(pred_values)

        metrics = []
        for i in range(Config.num_features):
            mae = mean_absolute_error(true_values[:, i], pred_values[:, i])
            rmse = np.sqrt(mean_squared_error(true_values[:, i], pred_values[:, i]))
            r2 = r2_score(true_values[:, i], pred_values[:, i])
            metrics.append((mae, rmse, r2))

        total_points = len(true_values)
        plt.figure(figsize=(total_points // 20, 3 * Config.num_features))

        split_positions = np.arange(0, total_points, Config.seq_len)
        score = []
        for i, (feature, (mae, rmse, r2)) in enumerate(zip(Config.features_column, metrics)):
            ax = plt.subplot(Config.num_features, 1, i+1)

            ax.plot(true_values[:, i], label="True", linewidth=1.0)
            ax.plot(pred_values[:, i], label="Predicted", linewidth=1.0, alpha=0.8)

            for pos in split_positions:
                ax.axvline(x=pos, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)

            ax.set_title(f"{feature} | MAE: {mae:.2f} | RMSE: {rmse:.2f} | R²: {r2:.4f}", fontsize=12)
            ax.set_xlim(0, total_points)
            ax.legend(loc='upper left', fontsize=9)
            ax.grid(alpha=0.5)
            
            score.append((mae, rmse, r2, feature))

        plt.tight_layout()
        plt.savefig(Config.evaluate_photo_path, dpi=100, bbox_inches='tight')
        plt.close()

        return score

    def train(self):
        self.prepare_data()
        train_loader = self.train_loader
        val_loader = self.val_loader

        criterion = nn.MSELoss()

        scheduler = OneCycleLR(
            max_learning_rate=Config.lr_max,
            total_steps=Config.epochs * len(train_loader),
            divide_factor=Config.lr_max / Config.lr_start,
            end_learning_rate=Config.lr_end,
            phase_pct=Config.pct_start,
            anneal_strategy='cos'
        )

        optimizer = MuonSphere(
            params=self.model.parameters(),
            lr=scheduler,
            c=Config.c
        )

        self.model = paddle.amp.decorate(models=self.model, level=Config.amp_level, dtype=Config.amp_dtype, save_dtype='float32')

        print(f"训练集大小: {len(self.train_dataset) / 1000} K | 验证集大小: {len(self.val_dataset) / 1000} K")
        print(f"训练装载大小: {len(train_loader)} 批 | 验证装载大小: {len(val_loader)} 批")
        print(f"模型参数数: {sum(p.numel().item() for p in self.model.parameters()) / 1e6:.4f}M")

        best_val_loss = float("inf")

        for epoch in range(Config.epochs):
            start_time = time()
            total_loss = 0
            self.model.train()

            for x, y in train_loader:
                with paddle.amp.auto_cast(enable=Config.use_amp, dtype=Config.amp_dtype, level=Config.amp_level):
                    output = self.model(x)
                    loss = criterion(output, y)

                loss.backward()
                optimizer.step()
                optimizer.clear_grad()
                scheduler.step()

                total_loss += loss.item()

            val_loss = self.verify(criterion)
            train_loss = total_loss / len(train_loader)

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

    trainer.train()

    score = trainer.evaluate()

    trainer.save_onnx()

    for (mae, rmse, r2, feature) in score:
        print(f"{feature} | MAE: {mae:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}")
