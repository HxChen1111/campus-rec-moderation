"""数据加载与切分。所有算法只依赖 numpy，便于学生逐行读懂。"""
import csv
import os
from collections import defaultdict

import numpy as np


def _read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_all(data_dir="data"):
    return {
        "users": _read(os.path.join(data_dir, "users.csv")),
        "items": _read(os.path.join(data_dir, "items.csv")),
        "social": _read(os.path.join(data_dir, "social.csv")),
        "inter": _read(os.path.join(data_dir, "interactions.csv")),
        "texts": _read(os.path.join(data_dir, "texts.csv")),
        "context": _read(os.path.join(data_dir, "context.csv")),
    }


def build_matrix(inter, n_users, n_items):
    """返回 0/1 隐式反馈矩阵 R (n_users x n_items)。"""
    R = np.zeros((n_users, n_items), dtype=np.float32)
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    iid = {f"i{j + 1:04d}": j for j in range(n_items)}
    for r in inter:
        R[uid[r["user_id"]], iid[r["item_id"]]] = 1.0
    return R


def train_test_split(rows, test_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    cut = int(len(rows) * (1 - test_ratio))
    return [rows[i] for i in idx[:cut]], [rows[i] for i in idx[cut:]]


_PUNCT = set("，。！？、；：\u201c\u201d\u2018\u2019（）《》【】…—·,.!?;:\"'()[]{}/\\|~`@#$%^&*+=_- \t\r\n")


def _segments(text):
    """按标点和空白把一句话切成短片段。中文原文本身没有空格,
    只能先切成片段, 双字特征才有意义(跨标点的组合是无意义的)。"""
    segs, cur = [], []
    for ch in text:
        if ch in _PUNCT:
            if cur:
                segs.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        segs.append("".join(cur))
    return segs


def _text_tokens(text, mode):
    """把一条文本切成 mode 对应的 token 序列。

    char / binary / tfidf 三种模式用同一套 token(原文逐字符, 含标点与空白),
    彼此只差权重怎么算 —— 这样三者的差异只来自「计数 / 二值 / TF-IDF」,
    不掺杂分词口径的区别, 且 char 与原实现逐元素一致, 基线可原样复现。
    char_bi 才换成「单字 + 片段内相邻双字」: 跨标点的双字组合没有意义,
    必须先切片段, 所以它的 token 集合与上面三种不同。
    """
    if mode == "char_bi":
        toks = []
        for s in _segments(text):
            toks.extend("1:" + c for c in s)
            toks.extend("2:" + s[i:i + 2] for i in range(len(s) - 1))
        return toks
    return list(text)


def build_text_matrix_v2(texts, mode="char"):
    """文本特征矩阵, 返回 X, y, vocab, labels。

    原 build_text_matrix 的 docstring 写的是「词袋 + 二元特征」, 实际实现
    只是逐字符计数: 既没有词, 也没有任何二元特征。这里把特征空间显式化,
    由 mode 决定, 让「声称」和「实现」对得上:

      char     单字计数。等价于原实现, 保留作基线对照
      char_bi  单字 + 片段内相邻双字。这才是原 docstring 声称的特征
      binary   单字二值(是否出现, 不看次数), 削弱长文本靠重复刷分的偏置
      tfidf    单字 TF-IDF, 各行 L2 归一, 进一步压掉文本长度的影响

    mode 不在上述四个里时抛 ValueError, 不再静默地退回某个默认实现。
    """
    if mode not in ("char", "char_bi", "binary", "tfidf"):
        raise ValueError(f"未知的文本特征模式: {mode}")

    token_lists = [_text_tokens(t["text"], mode) for t in texts]
    vocab = {tok: i for i, tok in enumerate(sorted({tk for tks in token_lists for tk in tks}))}
    counts = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, toks in enumerate(token_lists):
        for tok in toks:
            counts[i, vocab[tok]] += 1.0

    if mode in ("char", "char_bi"):
        X = counts
    elif mode == "binary":
        X = (counts > 0).astype(np.float32)
    else:  # tfidf
        df = (counts > 0).sum(axis=0).astype(np.float32)
        idf = np.log((1.0 + len(texts)) / (1.0 + df)) + 1.0
        tf = counts / (counts.sum(axis=1, keepdims=True) + 1e-9)
        X = tf * idf
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9

    labels = sorted({t["label"] for t in texts})
    y = np.array([labels.index(t["label"]) for t in texts])
    return X, y, vocab, labels


def build_text_matrix(texts):
    """单字计数特征(原实现, 行为不变), 保留给基线复现用。
    新代码请用 build_text_matrix_v2(texts, mode=...), 便于切换特征空间。"""
    X, y, vocab, labels = build_text_matrix_v2(texts, mode="char")
    return X, y, vocab, labels


def duplicate_groups(texts):
    """把行号按「原文完全一致」聚成组, 用来做分组切分。"""
    groups = defaultdict(list)
    for i, t in enumerate(texts):
        groups[t["text"]].append(i)
    return groups


def group_split(texts, test_ratio=0.25, seed=42):
    """按原文分组切分, 返回 (train_idx, test_idx)。

    为什么不能用 train_test_split: texts.csv 的 900 行里只有 121 篇不同原文,
    同一篇平均重复 7.4 次、最多的重复 38 次。按行随机切分时, 测试集里几乎
    每条文本都能在训练集里找到一模一样的副本 —— 模型是在背答案, 不是在学习。
    这直接解释了 reports/supervised.md 里 logreg 与 NB 指标完全相同、
    KNN 的 k=5 与 k=9 也完全相同: 指标已经撞到上限, 没法区分模型。

    分组切分保证同一原文的所有行落在同一侧, 指标才反映真实泛化能力。
    """
    groups = duplicate_groups(texts)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(keys))
    n_test = max(1, int(round(len(keys) * test_ratio)))
    test_keys = {keys[i] for i in order[:n_test]}
    tr, te = [], []
    for k in keys:
        (te if k in test_keys else tr).extend(groups[k])
    return sorted(tr), sorted(te)


def social_edges(social, n_users):
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    return [(uid[e["src"]], uid[e["dst"]], float(e["weight"])) for e in social]


def jaccard_matrix(R):
    """由交互矩阵估计用户相似度(社交关系的补充信号)。"""
    inter = R > 0
    n = R.shape[0]
    S = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            u, v = inter[i], inter[j]
            denom = u.sum() + v.sum() - (u & v).sum()
            S[i, j] = S[j, i] = (u & v).sum() / denom if denom else 0.0
    return S


def group_users_by_dept(users):
    g = defaultdict(list)
    for u in users:
        g[u["dept"]].append(u["user_id"])
    return dict(g)