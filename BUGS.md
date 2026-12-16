# 缺陷清单：注释与实现不一致

> 依据任务书第四节：「工程内与注释不一致的实现属于任务内容，报告需逐条指出并说明修正依据」。
> 每条按「注释声称 → 实际实现 → 影响 → 修正依据」四段记录；修完后在「验证」栏补上前后指标。
> 状态：🔴 未修　🟡 修中　🟢 已验证

| 编号 | 位置 | 一句话 | 状态 |
|---|---|---|---|
| BUG-01 | `ml/recommend.py:93-96` | SocialMF 社交正则梯度方向反了 | 🔴 |
| BUG-02 | `app/main.py:78-79` | 推荐流候选过滤条件极性反了 | 🔴 |
| BUG-03 | `ml/llm_client.py:40-48` | 证据抽取直接截前 12 字，与注释不符 | 🔴 |
| BUG-04 | `ml/llm_client.py:54` | `PROFILES` 缺 `mock` 键，模型名回落到 Qwen | 🔴 |
| BUG-05 | `ml/data.py:42-52` | 注释写「词袋 + 二元特征」，实为字符计数 | 🔴 |
| BUG-06 | `ml/llm_client.py:89-102` | 解析失败静默降级，无重试、无降级标记 | 🔴 |
| BUG-07 | `app/main.py:76-77` | 每次请求重算全量打分矩阵，缓存不失效 | 🔴 |
| BUG-08 | `ml/cluster.py:44-47` | `choose_k` 每个 k 把 kmeans 跑了两遍 | 🔴 |

---

## BUG-01　SocialMF 社交正则梯度方向反了

**位置** `ml/recommend.py:93-96`

**注释声称**
```
# 社交正则: 让关系紧密的用户向量彼此靠近
```

**实际实现**
```python
diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
self.P_[i] += self.lr * self.alpha * diff
```
目标函数含 `alpha * Σ W_ij ||P_i - P_j||²`，它对 `P_i` 的梯度正是 `diff`（方向指向「差异变大」）。
`+=` 等于沿梯度**上升**方向更新，做的是「把好友向量推开」，与注释目标相反。

**影响** 社交信号变成负收益：所以 `reports/recommend.json` 里 SocialMF 冷启动 P@10 只有 0.01，
低于单机 MF（0.1709）和 ItemKNN（0.2153）。复现任务书要求的「0.01 现象」，根因就在这里。

**修正依据** 梯度下降应为 `P_i -= lr * alpha * diff`（严格推导系数是 2·alpha，实际取 alpha 等效于把步长折半）。
改完后 SocialMF 应**不低于**同参数 MF，否则说明社交图本身无信息量。

**验证** 待补：修正前后 P@10 / 冷启动 P@10 对照表 → `experiments/runs/recommend/socialmf-{before,after}/`

---

## BUG-02　推荐流候选过滤条件极性反了

**位置** `app/main.py:78-79`

**注释声称**
```python
# 过滤掉该用户已经交互过的内容, 只保留未读候选
```

**实际实现**
```python
cand = [j for j in np.argsort(S[i])[::-1] if R[i, j] > 0][:k]
```
`R[i, j] > 0` 保留的是**已交互**物品，恰好把注释要排除的那批留下来了。

**影响** 「推荐流」页面实际展示的是用户的浏览历史，离线指标（`precision_at_k` 里用的是 `R_train[i, j] == 0`）
与线上行为完全对不上，属于「指标好看、产品是错的」。

**修正依据** 条件改为 `R[i, j] == 0`；并把候选生成抽成 `ml/recommend.py` 里的函数，
让离线和线上共用同一段逻辑，避免再次分叉。

**验证** 待补：同一用户修正前后 Top-10 列表对照截图

---

## BUG-03　证据抽取直接截前 12 字

**位置** `ml/llm_client.py:40-48`

**注释声称**
```
审核结果必须可回溯: 返回的片段要真的出现在原文里, 且尽量覆盖命中词。
```

**实际实现**
```python
if label == "normal":
    return ""
return text[:12]     # 与关键词无关，且不考虑词边界
```

**影响** 两个层面：
1. 证据与判定理由无关，前 12 字可能是「今天下午在」这种无信息片段；
2. `ml/train.py:150-151` 的校验是 `r["evidence"] in t["text"]`，而 `text[:12]` 恒为原文子串，
   **校验恒真**。所以基线报的「证据可回溯 96/200」实际上等于「非 normal 预测的条数」，不是回溯率。

**修正依据** 用关键词命中位置定位窗口：先 `EVIDENCE_PAT.finditer(text)` 找命中词，
取命中词前后各若干字并按标点/句末边界对齐；无命中时退回整句。抽取后再做一次
`evidence in text` 断言（这次是真校验）。

**验证** 待补：修正后 200 条的真实回溯率 + 人工抽检 20 条证据合理性

---

## BUG-04　`PROFILES` 缺 `mock` 键，模型名回落到 Qwen

**位置** `ml/llm_client.py:54`

**注释声称** `mock` 是默认后端，离线规则替身。

**实际实现**
```python
default_url, default_model = PROFILES.get(self.backend,
    PROFILES["mock"] if "mock" in PROFILES else PROFILES["local"])
```
`PROFILES` 里没有 `"mock"`，兜底取到 `local` 的 `("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct")`。

**影响** `reports/llm.json` 出现 `"backend": "mock"` 却 `"model": "Qwen2.5-7B-Instruct"`；
界面的 `/api/stats` 会显示正在用 Qwen2.5-7B，实际跑的是规则替身——**报告里写错模型等于学术不端风险**。

**修正依据** `PROFILES` 补 `"mock": ("", "rule-based-mock")`，并让 `_mock` 分支不参与 URL 解析。

**验证** 待补：`/api/stats` 与 `reports/llm.json` 的 backend/model 字段一致

---

## BUG-05　「词袋 + 二元特征」实为字符计数

**位置** `ml/data.py:42-52`

**注释声称**
```python
"""词袋 + 二元特征, 返回 X, y, vocab。"""
```

**实际实现**
```python
vocab = {w: i for i, w in enumerate(sorted({c for t in texts for c in t["text"]}))}
...
for c in t["text"]:
    X[i, vocab[c]] += 1.0        # 逐字符累加，不是词，也不是 0/1
```
`t["text"]` 是字符串，逐字符迭代 ⇒ 词表是**单字表**，特征是**字符计数**。

**影响** 特征是字符频次，中文单字区分度低，四个模型分数挤在一起
（`reports/supervised.md` 里 logreg 与 NB 都是 0.8999、KNN k=5 与 k=9 都是 0.8951），
超参数实验做不出差异——「算法与超参数实验 25 分」很难拿到。

**修正依据** 按注释对齐：分词（jieba 或按标点切分 + 二元组）→ 词袋 → 二值化可选；
对比「字符计数 / 词袋计数 / 词袋二值 + TF-IDF」三组，把差异写进报告。

**验证** 待补：三组特征 × 四模型的对比表 → `experiments/runs/features/`

---

## BUG-06　解析失败静默降级，无重试无标记

**位置** `ml/llm_client.py:89-102`

**注释声称** `"""输出严格 JSON: label / confidence / evidence。"""`

**实际实现**
```python
try:
    obj = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
except (ValueError, json.JSONDecodeError):
    obj = {"label": "normal", "confidence": 0.0, "evidence": ""}
```
只有一次尝试，失败即当成 normal；`raw` 里若没有 `{` 还会抛未捕获的 `ValueError`。

**影响** 任务书 3.1 要求的「补齐解析失败重试与离线降级逻辑」完全缺失；
真实模型输出偶发带 markdown 代码块会直接判成 normal，**漏审**比误审更危险。

**修正依据**
1. 解析做三级：严格 `json.loads` → 剥 ```json 围栏 → 正则捞第一个平衡括号；
2. 失败重试 1 次（带「只输出 JSON」的强化提示），仍失败才降级；
3. 降级结果带 `"degraded": true, "fallback_reason": "..."` 字段，进审计记录，不伪装成正常判定。

**验证** 待补：构造 50 条畸形输出，统计三级解析成功率与降级次数

---

## BUG-07　每次请求重算全量打分矩阵

**位置** `app/main.py:76-77`

**注释声称** `"""给指定用户返回 Top-K 推荐, 并附可核验的理由。"""`

**实际实现**
```python
S = ENGINE["rec"].score(R)          # 每次请求都对 320×60 全量重算
if ck in ENGINE["cache"]: ...       # 缓存键 user:k，永不失效
```

**影响** 单用户请求的成本与用户数无关但每次都付；`explain()` 又是一条条同步调模型，
P95 被解释生成拖长。任务书要求「缓存 + 批处理，给出优化前后 P95 耗时分解」，这里就是起点。

**修正依据** 启动时预计算 `S` 并常驻内存；候选排序按用户缓存（带版本号，发布新内容时递增失效）；
`explain` 改批量：一次请求拼多条依据，或对同 category 的条目复用模板。

**验证** 待补：优化前后 P95 分解表（预热 / 打分 / 排序 / 解释 / 审计）

---

## BUG-08　`choose_k` 每个 k 跑两遍 kmeans

**位置** `ml/cluster.py:44-47`

**注释声称** `"""遍历候选 k, 返回 [(k, silhouette, inertia), ...]。"""`

**实际实现**
```python
return [(k, silhouette(X, kmeans(X, k, seed)[0]), kmeans(X, k, seed)[2]) for k in ks]
```
同一行里 `kmeans` 调了两次，两次结果因随机初始化相同种子而一致，纯属重复计算。

**影响** 聚类网格耗时翻倍；更要紧的是**误导性**：写搜索日志时容易以为「跑了两次取了平均」，
实际是同一个结果算了两遍，报告里若写「多次运行取均值」就是造假。

**修正依据** 先算一次 `labels, C, inertia = kmeans(...)`，再复用。
统计波动应显式用 `seed` 循环多次，而不是靠这行巧合。

**验证** 待补：修正前后耗时对照；`k=2..8` 各 5 个种子的轮廓系数均值±标准差