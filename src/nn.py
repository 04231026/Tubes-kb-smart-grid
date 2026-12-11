# ======================================================================
# src/nn.py  -  Neural Network (MLP) dari nol + metrik
# BAGIAN 5 (ditulis oleh Sel 9)
# Arsitektur:  input -> Dense(h1)+ReLU -> Dropout -> Dense(h2)+ReLU -> Dense(1)+Sigmoid
# ======================================================================
import copy
import json
import time

import numpy as np
import pandas as pd


def sigmoid(z):
    """[RUMUS R4c]  sigmoid(z) = 1 / (1 + e^(-z))  -> angka 0..1 (probabilitas 'unstable')."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def bce(y, p, w=None):
    """[RUMUS R6]  Binary cross-entropy (berbobot):
         L = -(1/N) * sum( w_i * [ y_i*log(p_i) + (1-y_i)*log(1-p_i) ] )
       w_i = bobot kelas sampel ke-i (None = semua 1)."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.mean(loss if w is None else w * loss))


class MLP:
    def __init__(self, n_in, h1=64, h2=32, dropout=0.2, lr=1e-3, seed=42):
        self.n_in, self.h1, self.h2 = int(n_in), int(h1), int(h2)
        self.dropout, self.lr = float(dropout), float(lr)
        rng = np.random.default_rng(seed)
        # inisialisasi He: bobot ~ Normal(0, 2/fan_in) cocok untuk ReLU
        self.params = {
            "W1": rng.normal(0, np.sqrt(2.0 / self.n_in), (self.n_in, self.h1)), "b1": np.zeros(self.h1),
            "W2": rng.normal(0, np.sqrt(2.0 / self.h1), (self.h1, self.h2)), "b2": np.zeros(self.h2),
            "W3": rng.normal(0, np.sqrt(1.0 / self.h2), (self.h2, 1)), "b3": np.zeros(1),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0
        self.epochs_run = 0

    # ---------------------------------------------------------- forward
    def _forward(self, X, rng=None):
        P = self.params
        # [RUMUS R4a]  z = a_sebelumnya @ W + b          (kombinasi linear tiap neuron)
        # [RUMUS R4b]  ReLU(z) = max(0, z)               (aktivasi lapisan tersembunyi)
        z1 = X @ P["W1"] + P["b1"]
        a1 = np.maximum(0.0, z1)
        mask = None
        if rng is not None and self.dropout > 0:
            # [RUMUS R5]  dropout (inverted):  a = a * mask / (1 - r) ;  mask ~ Bernoulli(1 - r)
            mask = (rng.random(a1.shape) >= self.dropout) / (1.0 - self.dropout)
            a1 = a1 * mask
        z2 = a1 @ P["W2"] + P["b2"]
        a2 = np.maximum(0.0, z2)
        z3 = a2 @ P["W3"] + P["b3"]
        p = sigmoid(z3).ravel()
        return p, (X, z1, a1, mask, z2, a2, p)

    def predict_proba(self, X):
        return self._forward(np.asarray(X, float))[0]

    # --------------------------------------------------------- backward
    def _backward(self, cache, y, w):
        """[RUMUS R7]  Gradien (aturan rantai).  Untuk sigmoid + BCE:
              dL/dz3 = w * (p - y) / N
           lalu mundur: dW = a_sebelumnya.T @ dz ;  db = jumlah dz ;
                        da = dz @ W.T ;  dz_lapisan_sebelumnya = da * 1[z > 0]  (turunan ReLU)."""
        X, z1, a1, mask, z2, a2, p = cache
        P, N = self.params, len(y)
        dz3 = (w * (p - y) / N)[:, None]
        g = {"W3": a2.T @ dz3, "b3": dz3.sum(axis=0)}
        dz2 = (dz3 @ P["W3"].T) * (z2 > 0)
        g["W2"], g["b2"] = a1.T @ dz2, dz2.sum(axis=0)
        da1 = dz2 @ P["W2"].T
        if mask is not None:
            da1 = da1 * mask
        dz1 = da1 * (z1 > 0)
        g["W1"], g["b1"] = X.T @ dz1, dz1.sum(axis=0)
        return g

    def _adam(self, grads, b1=0.9, b2=0.999, eps=1e-8):
        """[RUMUS R8]  Adam:
              m = b1*m + (1-b1)*g          v = b2*v + (1-b2)*g^2
              m_hat = m/(1-b1^t)           v_hat = v/(1-b2^t)
              theta = theta - lr * m_hat / (sqrt(v_hat) + eps)"""
        self.t += 1
        for k, g in grads.items():
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            m_hat = self.m[k] / (1 - b1 ** self.t)
            v_hat = self.v[k] / (1 - b2 ** self.t)
            self.params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    # -------------------------------------------------------------- fit
    def fit(self, Xtr, ytr, Xva, yva, class_weights, epochs=100, batch_size=64,
            patience=10, seed=42, track_train=True):
        """Latih dengan mini-batch + EarlyStopping (pantau val_loss, kembalikan bobot terbaik)."""
        rng = np.random.default_rng(seed)
        Xtr, ytr = np.asarray(Xtr, float), np.asarray(ytr, float)
        w_tr = np.where(ytr == 1, class_weights[1], class_weights[0])
        n = len(ytr)
        hist, best, best_state, wait = [], np.inf, None, 0
        for ep in range(1, epochs + 1):
            order = rng.permutation(n)
            for s in range(0, n, batch_size):
                b = order[s:s + batch_size]
                _, cache = self._forward(Xtr[b], rng)
                self._adam(self._backward(cache, ytr[b], w_tr[b]))
            p_va = self.predict_proba(Xva)
            row = {"epoch": ep, "val_loss": bce(yva, p_va),
                   "val_accuracy": float(np.mean((p_va >= 0.5) == yva))}
            if track_train:
                p_tr = self.predict_proba(Xtr)
                row["loss"] = bce(ytr, p_tr, w_tr)
                row["accuracy"] = float(np.mean((p_tr >= 0.5) == ytr))
            hist.append(row)
            if row["val_loss"] < best - 1e-6:
                best, wait = row["val_loss"], 0
                best_state = copy.deepcopy(self.params)
            else:
                wait += 1
                if wait >= patience:
                    break
        if best_state is not None:
            self.params = best_state          # restore_best_weights
        self.epochs_run = len(hist)
        return pd.DataFrame(hist)

    # ----------------------------------------------------- simpan / muat
    def save(self, path, extra=None):
        meta = {"n_in": self.n_in, "h1": self.h1, "h2": self.h2,
                "dropout": self.dropout, "lr": self.lr, "extra": extra or {}}
        np.savez(path, meta=np.array(json.dumps(meta)), **self.params)

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        m = cls(meta["n_in"], meta["h1"], meta["h2"], meta["dropout"], meta["lr"])
        for k in m.params:
            m.params[k] = d[k]
        return m, meta["extra"]


# ---------------------------------------------------------------- metrik
def roc_auc(y, p):
    """[RUMUS R10]  AUC lewat peringkat (Mann-Whitney):
         AUC = ( jumlah_peringkat_kelas1 - n1*(n1+1)/2 ) / (n1 * n0)"""
    y = np.asarray(y)
    ranks = pd.Series(p).rank(method="average").to_numpy()
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fbeta(precision, recall, beta=1.0):
    """[RUMUS R9b]  F_beta = (1+beta^2) * P * R / (beta^2 * P + R) ;  beta=1 -> F1, beta=2 -> recall lebih penting."""
    d = beta ** 2 * precision + recall
    return float((1 + beta ** 2) * precision * recall / d) if d > 0 else 0.0


def metrics_from_labels(y, yhat, score=None):
    """[RUMUS R9a]  dari confusion matrix (positif = unstable):
         accuracy  = (TP+TN)/N          precision = TP/(TP+FP)
         recall    = TP/(TP+FN)         F1 = 2*P*R/(P+R)       specificity = TN/(TN+FP)
       score = skor kontinu (untuk ROC-AUC); bila None, AUC tidak dihitung."""
    y, yhat = np.asarray(y), np.asarray(yhat).astype(int)
    tp = int(np.sum((yhat == 1) & (y == 1)))
    tn = int(np.sum((yhat == 0) & (y == 0)))
    fp = int(np.sum((yhat == 1) & (y == 0)))
    fn = int(np.sum((yhat == 0) & (y == 1)))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"accuracy": (tp + tn) / len(y), "precision": prec, "recall": rec,
            "f1": fbeta(prec, rec, 1.0), "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "roc_auc": roc_auc(y, score) if score is not None else float("nan"),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def metrics_from_probs(y, p, threshold=0.5):
    """Metrik dari probabilitas p dengan ambang `threshold`."""
    return metrics_from_labels(y, (np.asarray(p) >= threshold).astype(int), score=p)


def train_nn(D, feat_idx, params, cw, seed, epochs=150, patience=15, batch_size=64, track_train=True):
    """Latih satu MLP pada kolom feat_idx. params = {h1, h2, lr, dropout}."""
    m = MLP(len(feat_idx), params["h1"], params["h2"], params["dropout"], params["lr"], seed=seed)
    t0 = time.time()
    hist = m.fit(D["Z_tr"][:, feat_idx], D["y_tr"], D["Z_va"][:, feat_idx], D["y_va"], cw,
                 epochs=epochs, batch_size=batch_size, patience=patience, seed=seed,
                 track_train=track_train)
    return m, hist, time.time() - t0
