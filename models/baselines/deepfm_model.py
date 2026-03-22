import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from models.base_model import BaseModel


class DeepFMNet(nn.Module):
    def __init__(self, input_dim, hidden_dims):
        super().__init__()

        # FM 二阶项
        self.v = nn.Parameter(torch.randn(input_dim, 8))

        # DNN
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.dnn = nn.Sequential(*layers)

    def fm_forward(self, x):
        xv = x @ self.v
        xv_square = xv ** 2
        x_square = x ** 2
        v_square = self.v ** 2
        second = 0.5 * (xv_square - x_square @ v_square).sum(dim=1, keepdim=True)
        return second

    def forward(self, x):
        linear = x.sum(dim=1, keepdim=True)
        fm = self.fm_forward(x)
        dnn = self.dnn(x)
        return linear + fm + dnn


class DeepFMModel(BaseModel):
    """
    DeepFM 因子融合
    """

    def __init__(self, config):
        super().__init__(model_name="deepfm", config=config)
        self.net = None
        if hasattr(config, "device"):
            if config.device == "cuda" and not torch.cuda.is_available():
                self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            else:
                self.device = torch.device(config.device)
        else:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
                
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")

    def fit(self, x_train, y_train, **kwargs):
        self.check_input_2d(x_train, y_train)
        x_train = np.asarray(x_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.float32).reshape(-1, 1)

        self.net = DeepFMNet(
            input_dim=x_train.shape[1],
            hidden_dims=self.config.hidden_dims,
        ).to(self.device)

        optimizer = optim.Adam(self.net.parameters(), lr=self.config.learning_rate)
        loss_fn = nn.MSELoss()
        batch_size = getattr(self.config, "batch_size", 256)
        
        x_train_t = torch.tensor(x_train, dtype=torch.float32, device=self.device)
        y_train_t = torch.tensor(y_train, dtype=torch.float32, device=self.device)
        
        ds = TensorDataset(x_train_t, y_train_t)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

        for _ in range(self.config.epochs):
            self.net.train()
            for xb, yb in dl:
                pred = self.net(xb)
                loss = loss_fn(pred, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        self.is_fitted = True
        return self

    def predict(self, x, **kwargs):
        x_t = torch.tensor(x, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            return self.net(x_t).detach().cpu().numpy().flatten()

    def get_factor_weights(self, x: np.ndarray) -> np.ndarray:
        if not self.is_fitted or self.net is None:
            raise RuntimeError("Model not fitted.")
        x = np.asarray(x, dtype=np.float32)
        batch_size = getattr(self.config, "batch_size", 256)
        grad_sum = None
        sample_count = 0
        self.net.eval()
        
        x_t = torch.tensor(x, dtype=torch.float32, device=self.device, requires_grad=True)
        
        for start in range(0, x.shape[0], batch_size):
            xt = x_t[start:start + batch_size]
            pred = self.net(xt).reshape(-1)
            grad = torch.autograd.grad(pred.sum(), xt, create_graph=False, retain_graph=False)[0]
            grad_abs = grad.detach().abs().sum(dim=0)
            grad_sum = grad_abs if grad_sum is None else (grad_sum + grad_abs)
            sample_count += int(xt.shape[0])
        w = grad_sum / max(sample_count, 1)
        w = w.detach().cpu().numpy().reshape(-1)
        denom = float(np.sum(np.abs(w)) + 1e-12)
        return w / denom
