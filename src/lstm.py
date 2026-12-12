"""A deliberately lightweight LSTM (NumPy only, BPTT) for sequence regression.

One recurrent layer with `hidden_dim` cells, followed by a linear readout.
No deep-learning framework is required, so the script also runs on the Pi.
"""
import numpy as np

EPS = 1e-8


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


class TinyLSTM:
    def __init__(self, input_dim, hidden_dim=16, seed=42, lr=0.02):
        rng = np.random.default_rng(seed)
        s = 0.08
        self.hdim = hidden_dim
        self.lr = lr
        self.Wi = rng.normal(0, s, (hidden_dim, input_dim))
        self.Ui = rng.normal(0, s, (hidden_dim, hidden_dim))
        self.bi = np.zeros(hidden_dim)
        self.Wf = rng.normal(0, s, (hidden_dim, input_dim))
        self.Uf = rng.normal(0, s, (hidden_dim, hidden_dim))
        self.bf = np.ones(hidden_dim)          # forget gate bias: remember by default
        self.Wg = rng.normal(0, s, (hidden_dim, input_dim))
        self.Ug = rng.normal(0, s, (hidden_dim, hidden_dim))
        self.bg = np.zeros(hidden_dim)
        self.Wo = rng.normal(0, s, (hidden_dim, input_dim))
        self.Uo = rng.normal(0, s, (hidden_dim, hidden_dim))
        self.bo = np.zeros(hidden_dim)
        self.Wy = rng.normal(0, s, (1, hidden_dim))
        self.by = np.zeros(1)

    def _step(self, xt, h, c):
        i = sigmoid(self.Wi @ xt + self.Ui @ h + self.bi)
        f = sigmoid(self.Wf @ xt + self.Uf @ h + self.bf)
        g = np.tanh(self.Wg @ xt + self.Ug @ h + self.bg)
        o = sigmoid(self.Wo @ xt + self.Uo @ h + self.bo)
        c_new = f * c + i * g
        h_new = o * np.tanh(c_new)
        return h_new, c_new, (xt, h, c, i, f, g, o, c_new)

    def forward(self, X):
        h = np.zeros(self.hdim)
        c = np.zeros(self.hdim)
        cache = []
        for xt in X:
            h, c, item = self._step(xt, h, c)
            cache.append(item)
        y = float((self.Wy @ h + self.by)[0])
        return y, cache, h

    def train_step(self, X, target):
        y, cache, hT = self.forward(X)
        dy = 2.0 * (y - target)                      # d MSE / d y, single sample
        dWy, dby = dy * hT, np.array([dy])
        dh_next = dy * self.Wy[0]
        dc_next = np.zeros(self.hdim)
        grads = {k: np.zeros_like(v) for k, v in self._params().items()}

        for xt, h_prev, c_prev, i, f, g, o, c_cur in reversed(cache):
            tanh_c = np.tanh(c_cur)
            dc = dh_next * o * (1 - tanh_c ** 2) + dc_next
            di = dc * g * i * (1 - i)
            df = dc * c_prev * f * (1 - f)
            dg = dc * i * (1 - g ** 2)
            do = dh_next * tanh_c * o * (1 - o)

            grads["Wi"] += np.outer(di, xt)
            grads["Ui"] += np.outer(di, h_prev)
            grads["bi"] += di
            grads["Wf"] += np.outer(df, xt)
            grads["Uf"] += np.outer(df, h_prev)
            grads["bf"] += df
            grads["Wg"] += np.outer(dg, xt)
            grads["Ug"] += np.outer(dg, h_prev)
            grads["bg"] += dg
            grads["Wo"] += np.outer(do, xt)
            grads["Uo"] += np.outer(do, h_prev)
            grads["bo"] += do

            dh_next = (self.Ui.T @ di + self.Uf.T @ df +
                       self.Ug.T @ dg + self.Uo.T @ do)
            dc_next = dc * f

        for k, g in grads.items():
            g = np.clip(g, -5, 5)
            setattr(self, k, getattr(self, k) - self.lr * g)
        return (y - target) ** 2

    def _params(self):
        return {k: getattr(self, k) for k in
                ("Wi", "Ui", "bi", "Wf", "Uf", "bf", "Wg", "Ug", "bg",
                 "Wo", "Uo", "bo", "Wy", "by")}

    def predict(self, X):
        return self.forward(X)[0]
