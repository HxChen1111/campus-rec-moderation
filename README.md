# 校园社群大模型推荐与内容审核平台（课程综合项目基线代码）

本代码包是《人工智能》课程综合项目的**起点工程**：可以离线跑通，但故意留了若干与注释不一致的实现，
需要两人一组在两周内完成功能完善、算法超参数实验与大模型模块改造，并据此撰写实验报告。

## 0. 开工先读这个（组内约定，不是课程原文）

这是两人组队作业。下面几份是组内约定，开工前先把它们读完，按顺序，不要跳：

| 顺序 | 文件 | 什么时候读 |
|---|---|---|
| 1 | `docs/协作交接说明.md` | **第一个读**。分工、开工三步、六条红线、每天怎么干、验收标尺 |
| 2 | **`docs/B线日程.md`** | **每天开工看这个**。一天一张卡：做什么、改哪个文件、验收命令、提交信息 |
| 3 | `docs/双方每日任务.md` | 依赖关系、技术口径、A 线任务，以及为什么这么排 |
| 4 | `docs/数字台账.md` | 报告里每个数字的唯一出处，每天收工往里加一行 |
| 5 | `docs/接口约定.md` | 6 张数据表 + 5 个 HTTP 接口，改代码前必看 |
| 6 | `BUGS.md` | 8 处「注释与实现不一致」的清单，各认各的 |

三条一句话规矩：

- **报告里的数字，台账里没有就不许写。**
- **`data/` 六张 csv 谁都不许改**，`reports/` 只读参考。
- **提交身份必须先配对**（`git config user.email` 用你 GitHub 账号的邮箱），否则提交不算在你名下，贡献图谱是空的。

## 1. 环境

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # 仅 numpy / fastapi / uvicorn
```

大模型后端默认 `mock`（纯离线规则实现），无 GPU、无网络也能跑通全部流程。
接入国内开源大模型时改环境变量即可，代码无需改动：

```bash
# 本地 vLLM 部署 Qwen2.5-7B-Instruct
export LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct

# 本地 Ollama
export LLM_BACKEND=ollama LLM_MODEL=qwen2.5:7b

# 阿里云百炼（Qwen 系列，OpenAI 兼容模式）
export LLM_BACKEND=dashscope LLM_API_KEY=sk-xxx

# DeepSeek（开源权重 + 官方 API）
export LLM_BACKEND=deepseek LLM_API_KEY=sk-xxx

# 智谱 GLM 系列
export LLM_BACKEND=zhipu LLM_API_KEY=sk-xxx
```

## 2. 一键复现

```bash
python scripts/gen_data.py                 # 生成 D1/D2/D3 数据集到 data/
python ml/train.py --all                   # 跑全部基线, 结果写入 reports/
python app/main.py                         # 打开 http://127.0.0.1:8000
```

## 3. 目录

```
ml/data.py          数据加载、矩阵构建、切分
ml/supervised.py    逻辑回归 / KNN / 高斯朴素贝叶斯 / CART 决策树
ml/cluster.py       K-Means 与轮廓系数
ml/recommend.py     Popularity / ItemKNN / MF / SocialMF 与 P@K、R@K、冷启动指标
ml/llm_client.py    国内开源大模型统一调用层（mock / local / ollama / dashscope / deepseek / zhipu）
ml/train.py         基线实验入口
app/main.py         FastAPI 后端（登录 / 发布 / 推荐流 / 审核记录）
app/static/         前端页面
scripts/gen_data.py 数据生成
reports/            基线实验结果（JSON + Markdown）
docs/实验任务书.md   任务书源文件
```

## 4. 注意

- 报告中出现的每个数字，都应能由 `reports/` 下对应脚本与随机种子复现。
- 代码中若干处实现与注释不一致，属于项目任务的一部分，请自行定位并在报告中说明修正依据。
- 本项目数据全部由 `scripts/gen_data.py` 合成，禁止替换为公开数据集冒充自建数据。
## 5. 演示与验收

**演示视频（3–5 分钟）**：【待填，B 交片后填飞书/网盘链接；视频不进仓库】

**四页面截图**：`docs/figs/` —— 登录、发布（含一条被拦的广告）、推荐流（含推荐理由）、审核记录（含证据高亮）

四页闭环 5 分钟自查：

1. `python app/main.py`，打开 `http://127.0.0.1:8000`
2. 登录用 `u0124` / `u0220` / `u0320`（`u0001` 等 10 个用户已读满 60 条，推荐流返回 `[]` 是正确行为）
3. 发布一条含"代写论文"的广告，应被拦下并在审核记录里高亮证据
4. 推荐流点开任一卡片，应看到推荐理由（"社交邻居 N 人点击…"）

**文档与产物自洽**：`python3 experiments/a_audit_numbers.py`，应输出 **134/134 条一致**（新克隆即可跑，已验证）。

**两个可现场抽验的数字**：见仓库根目录 `交付说明.md` 第三节。
