# 校园社群推荐与内容审核

数据由 `scripts/gen_data.py` 生成，不联网、不用 GPU 也能把整个流程跑完。报告里引用的每个数字，仓库里都有对应的脚本、随机种子和输出的 json，`experiments/a_audit_numbers.py` 会挨条回查，现在是 134 条全对。

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # 仅 numpy / fastapi / uvicorn

python scripts/gen_data.py             # 生成 D1/D2/D3 数据集到 data/
python ml/train.py --all               # 跑全部基线，结果写入 reports/
python app/main.py                     # 打开 http://127.0.0.1:8000
```

大模型后端默认 `mock`（纯离线规则实现），无网络也能跑通全流程；接国内开源模型只改环境变量，代码不动：

```bash
# 本地 vLLM 部署 Qwen2.5-7B-Instruct
export LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct

# 本地 Ollama
export LLM_BACKEND=ollama LLM_MODEL=qwen2.5:7b

# 阿里云百炼 / DeepSeek / 智谱（OpenAI 兼容模式）
export LLM_BACKEND=dashscope LLM_API_KEY=sk-xxx
export LLM_BACKEND=deepseek  LLM_API_KEY=sk-xxx
export LLM_BACKEND=zhipu     LLM_API_KEY=sk-xxx
```

## 目录结构

```
app/
  main.py            FastAPI 后端：登录、发布、推荐流、审核记录、性能指标
  static/            四个前端页面
ml/
  data.py            数据加载、矩阵构建、分组切分
  supervised.py      逻辑回归 / KNN / 高斯朴素贝叶斯 / CART
  cluster.py         K-Means 与轮廓系数
  recommend.py       Popularity / ItemKNN / MF / SocialMF 与 P@K、R@K、冷启动指标
  llm_client.py      大模型调用层（mock / local / ollama / dashscope / deepseek / zhipu）与三级降级
  train.py           基线实验入口
scripts/
  gen_data.py        D1/D2/D3 数据生成
  run_all.sh         一键重跑
experiments/
  a_*.py, b_*.py     21 个实验脚本，前缀 a/b 对应报告 6.1 的分工表，与 runs/ 目录对应
  runs/              实验产物（含脚本、种子、参数、git 提交号）
reports/             基线实验结果（JSON + Markdown）
data/                六张 csv 数据表
docs/                设计与实验文档、图表
```

## 文档索引

| 文档                                                | 内容                              |
| ------------------------------------------------- | ------------------------------- |
| `BUGS.md`                                         | 九处「注释与实现不一致」：注释、实际实现、影响、修正依据、验证 |
| `docs/数字台账.md`                                    | 报告中每个数字的出处，含脚本、种子、产物路径          |
| `docs/接口约定.md`                                    | 六张数据表与六个 HTTP 接口的实际字段           |
| `docs/数据说明书.md`                                   | 数据规模、分布、噪声与重复率                  |
| `docs/逻辑回归实验.md`、`docs/特征与超参.md`                  | 超参网格搜索与选参理由                     |
| `docs/推荐实验.md`、`docs/TopK排序实验.md`、`docs/冷启动分析.md` | 推荐算法复现、排序实现对比、冷启动四方案            |
| `docs/聚类实验.md`                                    | K-Means 的 k 选择、种子稳定性、与院系的一致性    |
| `docs/标注一致性.md`                                   | 标注一致性与准确率上限                     |
| `docs/联调记录.md`                                    | 四页五接口的真实返回与异常处理                 |
| `docs/复现手册.md`                                    | 换机复现的完整步骤                       |
| `交付说明.md`                                         | 四页面验收步骤、两个可以直接跑一遍的数字、缺陷章节索引     |

## 实验概览

| 方向    | 关键结论                                                          | 脚本                                                  |
| ----- | ------------------------------------------------------------- | --------------------------------------------------- |
| 数据与切分 | 正文重复率 86.6%，准确率上限 0.9156；分组切分 0.8836 对按行切分 0.8999             | `experiments/a_feature_split.py`                    |
| 超参    | 75 组网格只产生 27 种不同预测，最优 Macro-F1 0.8664，默认 0.7012               | `experiments/a_grid_logreg.py`、`a_random_search.py` |
| 推荐    | 修正分数符号后 P@10 0.1391→0.1920（配对 5/5，主配置 0.2153）                 | `experiments/a_recommend.py`                        |
| 冷启动   | 冷用户邻居 6.45 多于全网 6.07，真因是邻居口味≈大众热度                             | `experiments/a_cold_start.py`                       |
| 聚类    | k=2 轮廓 0.1433±0.0001、种子间 ARI 0.985；与院系 ARI≈0                  | `experiments/a_cluster_grid.py`                     |
| 大模型   | 三级解析 34/50→37/50，证据 span 0/200→200/200，Macro-F1 0.8091        | `experiments/a_llm_eval_recheck.py`                 |
| 性能    | 服务端 P95 0.589→0.164 ms（−72.1%），端到端 P95 2.228→1.470 ms（−34.0%） | `experiments/b_perf_bench.py`                       |

## 演示与验收

登录用 `u0124` / `u0220` / `u0320`；`u0001` 等 10 个用户已读满 60 条，推荐流返回 `[]` 是正确行为。

四页闭环（约 5 分钟）：

1. `python app/main.py`，打开 `http://127.0.0.1:8000`
2. 登录上述任一账号，进入推荐流，点开卡片应看到推荐理由（「社交邻居 N 人点击…」）
3. 发布一条含「代写论文」的广告，应被拦下，并在审核记录里高亮证据片段
4. 后台页查看审核记录与 `/api/perf` 的耗时、后端、模型名

四页截图与每一步的接口原始返回在 `docs/联调记录.md` 第一节。

数字自洽：

```bash
python3 experiments/a_audit_numbers.py    # 期望输出 134/134 一致
```

两个可以直接跑一遍的数字与对应命令见 `交付说明.md` 第三节。

## 说明

- 代码中九处实现与注释不一致属于项目任务内容，逐条说明见 `BUGS.md`。
- `data/` 六张 csv 由脚本生成，不接受外部数据集替换；`reports/` 为基线结果，供对照。
- 演示视频 3 分 36 秒，链接见 `交付说明.md` 第七节；视频不进仓库，四页截图在 `docs/figs/`。
