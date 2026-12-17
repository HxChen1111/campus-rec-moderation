"""课内四大有监督算法的极简实现(仅 numpy)。

约定: 输入 X (n_samples, n_features), y (n_samples,) 为整数标签。
所有模型都提供 fit / predict, 便于统一网格搜索。
"""
import numpy as np


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _onehot(y, n_cls):
    Y = np.zeros((len(y), n_cls))
    Y[np.arange(len(y)), y] = 1.0
    return Y


def _macro_f1(y, p):
    """各类 F1 的算术平均，只对出现过的类别取平均。"""
    f1s = []
    for c in np.unique(y):
        tp = float(((y == c) & (p == c)).sum())
        fp = float(((y != c) & (p == c)).sum())
        fn = float(((y == c) & (p != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


class LogisticRegression:
    """多分类逻辑回归(softmax)。

    损失 = 交叉熵 + 0.5 * l2 * ||w||^2, 用全批量梯度下降优化。
    """

    def __init__(self, lr=0.5, epochs=400, l2=0.01, grad_mean=False):
        self.lr, self.epochs, self.l2 = lr, epochs, l2
        # grad_mean=False 保持历史行为: w 的梯度逐样本求和, 未除以样本数,
        # 等效学习率被放大 n 倍(见 docs/逻辑回归实验.md 的 BUG-09)。
        # 置 True 后 w 的梯度改为按样本求均值, 与 b 的口径一致。
        self.grad_mean = grad_mean

    def fit(self, X, y, X_val=None, y_val=None, record_history=False,
            history_stride=1):
        """训练。

        record_history=True 时把每个 epoch 的 train_loss 记进 self.history_，
        传了 (X_val, y_val) 还额外记 val_loss / val_acc / val_macro_f1，
        用来画收敛曲线。默认 False，行为与原来完全一致。
        history_stride 用于抽稀：每 stride 个 epoch 记一条，末尾强制记一次。
        """
        self.n_cls_ = int(y.max()) + 1
        n, d = X.shape
        self.w_ = np.zeros((d, self.n_cls_))
        self.b_ = np.zeros(self.n_cls_)
        Y = _onehot(y, self.n_cls_)
        self.history_ = [] if record_history else None
        stride = max(1, int(history_stride))
        scale = 1.0 / n if self.grad_mean else 1.0
        for ep in range(1, self.epochs + 1):
            P = _softmax(X @ self.w_ + self.b_)
            err = P - Y
            # 权重衰减项保证参数不会无限增长
            self.w_ -= self.lr * (scale * (X.T @ err) + self.l2 * self.w_)
            self.b_ -= self.lr * err.mean(axis=0)
            if record_history and (ep % stride == 0 or ep == self.epochs):
                self.history_.append(
                    self._epoch_record(ep, X, y, X_val, y_val))
        return self

    def _epoch_record(self, ep, X, y, X_val, y_val):
        """当前参数下的一次快照：训练损失，若给了验证集则连验证指标一起记。"""
        Z = X @ self.w_ + self.b_
        P = _softmax(Z)
        eps = 1e-12
        row = {"epoch": ep,
               "train_loss": round(float(-np.log(P[np.arange(len(y)), y] + eps).mean()), 6),
               "train_acc": round(float((Z.argmax(axis=1) == y).mean()), 4)}
        if X_val is not None and y_val is not None:
            Zv = X_val @ self.w_ + self.b_
            Pv = _softmax(Zv)
            pv = Zv.argmax(axis=1)
            row["val_loss"] = round(float(-np.log(Pv[np.arange(len(y_val)), y_val] + eps).mean()), 6)
            row["val_acc"] = round(float((pv == y_val).mean()), 4)
            row["val_macro_f1"] = round(_macro_f1(y_val, pv), 4)
        return row

    def predict(self, X):
        return (X @ self.w_ + self.b_).argmax(axis=1)

    def predict_proba(self, X):
        return _softmax(X @ self.w_ + self.b_)


class KNN:
    """K 近邻, 距离用欧氏距离, 投票时按距离倒数加权。"""

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_, self.y_ = X, np.asarray(y)
        return self

    def predict(self, X):
        out = []
        for row in X:
            d = np.sqrt(((self.X_ - row) ** 2).sum(axis=1))
            idx = np.argsort(d)[:self.k]
            w = 1.0 / (d[idx] + 1e-6)
            votes = {}
            for i, ww in zip(idx, w):
                votes[self.y_[i]] = votes.get(self.y_[i], 0) + ww
            out.append(max(votes, key=votes.get))
        return np.array(out)


class GaussianNB:
    """高斯朴素贝叶斯, 各类特征独立假设下取对数后验最大者。"""

    def fit(self, X, y):
        self.cls_ = np.unique(y)
        self.theta_, self.var_, self.prior_ = [], [], []
        for c in self.cls_:
            Xc = X[y == c]
            self.theta_.append(Xc.mean(axis=0))
            self.var_.append(Xc.var(axis=0) + 1e-9)
            self.prior_.append(len(Xc) / len(y))
        self.theta_ = np.array(self.theta_)
        self.var_ = np.array(self.var_)
        self.prior_ = np.array(self.prior_)
        return self

    def predict(self, X):
        logp = []
        for k in range(len(self.cls_)):
            t, v = self.theta_[k], self.var_[k]
            ll = -0.5 * (((X - t) ** 2) / v + np.log(v)).sum(axis=1)
            logp.append(ll + np.log(self.prior_[k]))
        return self.cls_[np.argmax(np.array(logp), axis=0)]


class DecisionTree:
    """CART 分类树, 基尼指数选择分裂点, 支持 max_depth 剪枝。"""

    def __init__(self, max_depth=6):
        self.max_depth = max_depth

    def _gini(self, y):
        if len(y) == 0:
            return 0.0
        p = np.bincount(y) / len(y)
        return 1.0 - (p ** 2).sum()

    def _best_split(self, X, y):
        n, d = X.shape
        best = (None, None, 1e9)
        base = self._gini(y)
        for f in range(d):
            vals = np.unique(X[:, f])
            for v in vals:
                left = X[:, f] <= v
                if left.sum() < 2 or (~left).sum() < 2:
                    continue
                g = (left.sum() * self._gini(y[left])
                     + (~left).sum() * self._gini(y[~left])) / n
                if g < best[2]:
                    best = (f, v, g)
        return best

    def _build(self, X, y, depth):
        node = {"pred": int(np.bincount(y).argmax())}
        if depth >= self.max_depth or len(y) < 4:
            return node
        f, v, g = self._best_split(X, y)
        if f is None or g >= self._gini(y) - 1e-12:
            return node
        left = X[:, f] <= v
        node.update({"f": f, "v": v,
                     "left": self._build(X[left], y[left], depth + 1),
                     "right": self._build(X[~left], y[~left], depth + 1)})
        return node

    def fit(self, X, y):
        self.root_ = self._build(np.asarray(X), np.asarray(y), 0)
        return self

    def _one(self, x, node):
        while "f" in node:
            node = node["left"] if x[node["f"]] <= node["v"] else node["right"]
        return node["pred"]

    def predict(self, X):
        return np.array([self._one(x, self.root_) for x in X])


MODELS = {
    "logreg": LogisticRegression,
    "knn": KNN,
    "nb": GaussianNB,
    "tree": DecisionTree,
}