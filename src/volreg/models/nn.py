"""PyTorch MLP and (stretch goal) LSTM regressors with a scikit-learn style interface."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from torch import nn

torch.set_num_threads(1)


def _train(model, X, y, lr, weight_decay, epochs, batch_size, seed):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = len(X)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad()
            loss = torch.mean((model(X[b]).squeeze(-1) - y[b]) ** 2)
            loss.backward()
            opt.step()
    model.eval()


class TorchMLPRegressor(BaseEstimator, RegressorMixin):
    """Feed-forward net on standardised inputs; targets standardised internally."""

    def __init__(self, hidden=(32,), lr=2e-3, weight_decay=1e-4, epochs=40, batch_size=256,
                 dropout=0.0, seed=0):
        self.hidden = hidden
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.dropout = dropout
        self.seed = seed

    def fit(self, X, y):
        X, y = np.asarray(X, np.float32), np.asarray(y, np.float32)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-8
        self.ym_, self.ys_ = float(y.mean()), float(y.std() + 1e-8)
        torch.manual_seed(self.seed)
        layers, d = [], X.shape[1]
        for hdim in self.hidden:
            layers += [nn.Linear(d, hdim), nn.ReLU()]
            if self.dropout:
                layers.append(nn.Dropout(self.dropout))
            d = hdim
        layers.append(nn.Linear(d, 1))
        self.net_ = nn.Sequential(*layers)
        Xt = torch.from_numpy((X - self.mu_) / self.sd_)
        yt = torch.from_numpy((y - self.ym_) / self.ys_)
        _train(self.net_, Xt, yt, self.lr, self.weight_decay, self.epochs, self.batch_size, self.seed)
        return self

    def predict(self, X):
        X = (np.asarray(X, np.float32) - self.mu_) / self.sd_
        with torch.no_grad():
            p = self.net_(torch.from_numpy(X)).squeeze(-1).numpy()
        return p * self.ys_ + self.ym_


class _LSTMNet(nn.Module):
    def __init__(self, d_in, hidden):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


def make_windows(X: np.ndarray, seq_len: int) -> np.ndarray:
    """Row i -> rows i-seq_len+1..i (left-padded by repeating the first row)."""
    pad = np.repeat(X[:1], seq_len - 1, axis=0)
    Xp = np.concatenate([pad, X], axis=0)
    idx = np.arange(len(X))[:, None] + np.arange(seq_len)[None, :]
    return Xp[idx]


class TorchLSTMRegressor(BaseEstimator, RegressorMixin):
    """LSTM over the last `seq_len` rows of features. Needs contiguous time-ordered rows;
    exposes `history` so `predict_range` supplies the preceding rows at prediction time."""

    def __init__(self, seq_len=22, hidden=16, lr=2e-3, weight_decay=1e-4, epochs=25,
                 batch_size=256, seed=0):
        self.seq_len = seq_len
        self.hidden = hidden
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

    @property
    def history(self):
        return self.seq_len - 1

    def fit(self, X, y):
        X, y = np.asarray(X, np.float32), np.asarray(y, np.float32)
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-8
        self.ym_, self.ys_ = float(y.mean()), float(y.std() + 1e-8)
        torch.manual_seed(self.seed)
        self.net_ = _LSTMNet(X.shape[1], self.hidden)
        W = torch.from_numpy(make_windows((X - self.mu_) / self.sd_, self.seq_len).astype(np.float32))
        yt = torch.from_numpy((y - self.ym_) / self.ys_)
        _train(self.net_, W, yt, self.lr, self.weight_decay, self.epochs, self.batch_size, self.seed)
        return self

    def predict(self, X):
        X = (np.asarray(X, np.float32) - self.mu_) / self.sd_
        W = torch.from_numpy(make_windows(X, self.seq_len).astype(np.float32))
        with torch.no_grad():
            p = self.net_(W).squeeze(-1).numpy()
        return p * self.ys_ + self.ym_
