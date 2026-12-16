# 实验记录目录

```
experiments/
├── runner.py          统一记录器：record() 落盘 {脚本/种子/参数/结果/git 提交/环境}
├── runs/              实验产物，随仓库提交（这是"数字可复现"的唯一证据）
└── README.md
```

## 为什么每个实验都要过 `record()`

任务书要求「报告中每个实验数字必须能在仓库中找到对应脚本、随机种子与输出文件，
答辩时随机抽取两处现场复现」。这意味着三类东西必须绑在一起：

| 要素 | 存在哪里 |
|---|---|
| 脚本 | `experiments/` 下的 .py，命名与 `runs/` 目录一一对应 |
| 种子与参数 | 写在 json 的 `seed` / `params` 字段 |
| 输出 | `runs/<实验名>/<时间戳>.json`，含 git 提交号 |

答辩时被抽到某个数字，只需两句话：报出 json 路径 → 用它里面的参数和种子重跑同一脚本。

## 命名约定

实验名用「模块/实验」两段式，和报告的章节对得上：

- `features/char-count`、`features/word-bag`、`features/tfidf-binary`
- `supervised/logreg-grid`、`supervised/knn-grid`
- `cluster/choose-k`
- `recommend/socialmf-before`、`recommend/socialmf-after`、`recommend/cold-start`
- `llm/evidence-trace`、`llm/parse-retry`
- `perf/p95-before`、`perf/p95-after`

变体（修正前/后、不同特征组）用 `tag` 区分，不要改实验名，否则对比会被拆散。

## 注意

- `runs/` **不要** 加进 `.gitignore`，它是证据不是缓存。
- 结果里的数字保留原始精度，四舍五入放在报告里做，别在记录层做。
- 同一个实验重跑会生成新时间戳文件，不要覆盖旧的——旧的那份可能是报告里引用的。