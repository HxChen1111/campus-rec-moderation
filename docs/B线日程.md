# B 线日程表（照着做，不用问人）

> 这份是**执行表**：一天一张卡，日期、做什么、改哪个文件、验收命令、提交信息全写在里面。
> 背景与理由看 `docs/协作交接说明.md`；依赖关系与技术口径看 `docs/双方每日任务.md`。
> **日期与当天清单以本表为准**，另外两份对不上时按本表执行。

## 怎么用（每天开工 3 分钟，不要跳）

```bash
cd campus-rec-moderation
git checkout dev && git pull origin dev
```

然后在下面总表里找**你的第一个 ☐**，跳到对应那一节，按卡片做完，跑到验收命令出结果，把 ☐ 改成 ☑ 再推送。

### 三条硬规矩（比卡片内容还重要）

1. **做完一项立刻打勾**（已完成但没打勾 = 没做）。
2. **一天只做「今天」那一张卡，严格按日期顺序，不许超前。** 今天的卡没做完、没打勾，不许开下一张；
   今天做完了、还剩时间，就把它做扎实（补验收、把数字来源写清、把提交信息写全），**不要提前开明天的卡**。
3. **打勾只打当天那一格，不许连打。** 一次推送里出现两天的 ☑，视为违规。

> **为什么不许超前**：任务要求「两人交错提交 ≥ 40 次」，本质是考察两周里持续推进的过程。
> 提前把后面的卡做完，最后一周就只剩零星提交，记录上看起来像「前期猛冲、后期停摆」；
> 而且没到日期的卡，验收标准往往依赖 A 还没产出的数字（例如 12/26 的 P95 优化后必须等 12/25 的缓存改完）。
> A 侧已经提前做到 12/22，那是**排期特批**（他这两天不在家），看板上每一条都标了「提前完成」，
> **B 不适用这条特批**，口头答应也不算，只有 A 在本表里改了日期才算。

> 自检：推进前跑一次 `python experiments/a_check_board.py`，它会读看板总表，
> 只要你有任何一格 ☑ 的日期在**今天之后**，就打印出来并返回非零。

## 总表

| 日期 | 当天任务 | 改哪个文件 | 预计 | ☐ |
|---|---|---|---|---|
| 12/16 | 开工准备（clone、配身份、跑通基线） | — | 1h | ☑ |
| 12/17 | 文本审计 + 双标 kappa | `experiments/b_audit_texts.py`、`docs/标注一致性.md` | 3h | ☑ |
| **12/18** | **修 BUG-04 + BUG-06 + 证据校验 + 解析压测** | `ml/llm_client.py`、`experiments/b_llm_parse_stress.py` | 3h | ☑ |
| 12/19 | 修 BUG-03 证据抽取 + 回溯率对照 | `ml/llm_client.py`、`experiments/b_llm_evidence.py` | 3h | ☑ |
| 12/20 | P95 基线测量（优化前） | `experiments/b_perf_bench.py`、`app/main.py` | 3h | ☐ |
| 12/21 | 前端两页改造（证据高亮 + 降级标记） | `app/static/index.html` | 3h | ☐ |
| 12/22 | 复现手册 + 换机自检（阶段验收） | `docs/复现手册.md` | 2h | ☐ |
| 12/23 | 修 BUG-02 候选过滤 + 线上线下一致性 | `app/main.py`（`ml/recommend.py` 走 PR） | 3h | ☐ |
| 12/24 | 推荐理由可核验 | `app/main.py` | 3h | ☐ |
| 12/25 | 修 BUG-07 预计算/缓存/批处理 | `app/main.py` | 4h | ☐ |
| 12/26 | P95 优化后测量 + 五段分解 | `experiments/b_perf_bench.py` | 2h | ☐ |
| 12/27 | 联调 + 录屏 | — | 3h | ☐ |
| 12/28 | 报告系统章节 + 分工表 + PPT | 报告、PPT | 5h | ☐ |
| 12/29 | 补漏 + 答辩演练 + 打 tag | — | 3h | ☐ |
| 12/30 | 提交 | — | 1h | ☐ |

---

## 12/18 周四 · 修 BUG-04 + BUG-06 + 证据校验 + 解析压测

**目标**：让审核模块在模型输出不规范时不再静默降级成「normal」，并且降级这件事必须留痕。

**改这里**：`ml/llm_client.py`、新建 `experiments/b_llm_parse_stress.py`

**做四步**

1. **BUG-04**：`PROFILES` 里缺 `"mock"` 键，兜底走了 local 分支，所以 mock 后端汇报的模型名是 `Qwen2.5-7B-Instruct`。补 `"mock": ("", "rule-based-mock")`，并且 mock 分支不解析 URL。
2. **BUG-06**：`moderate()` 改三级解析——
   - 一级：`json.loads` 严格解析
   - 二级：剥掉 ` ```json ` 围栏再解析
   - 三级：正则捞第一个配对括号再解析
   - 全失败：**重试 1 次**，提示词加一句「只输出 JSON，不要任何解释」
   - 再失败才降级，降级结果必须带 `degraded: true` 和 `fallback_reason`，不许伪装成正常判定
3. 新增 `verify_evidence(text, evidence, span=None) -> bool`，离线评测和线上展示共用这一个函数。
4. 新建压测脚本：造 **50 条畸形输出**（缺右括号、markdown 包裹、前后废话、空串、超长截断、中文引号），统计三级解析的成功率与降级次数。

**验收**

```bash
python3 experiments/b_llm_parse_stress.py
ls experiments/runs/llm/parse-stress/
```

应该看到一份 json。里面要能回答一句话：**「三级解析把成功率从 x% 提到 y%，降级 n 次」**。

**提交**（三个，分开推）

```
fix: mock 后端模型名错位（BUG-04）
fix: JSON 三级解析与降级标记（BUG-06）
exp: 畸形输出 50 条压力测试
```

**卡住怎么办**：如果 mock 分支改完连基线都跑不通，先 `python3 ml/train.py --llm` 看基线是不是本来就正常——基线报告 `reports/llm.json` 里 acc 是 0.825，能对上就说明你改坏了，回退重来。

---

## 12/19 周五 · 修 BUG-03 证据抽取 + 回溯率对照

**目标**：把「证据」从假的变成真的。现在 `extract_evidence` 直接 `return text[:12]`（取前 12 个字），而 `train.py` 用 `evidence in text` 校验，恒真，所以报告里「96/200 回溯率」是个假指标。

**改这里**：`ml/llm_client.py`、新建 `experiments/b_llm_evidence.py`

**做三步**

1. 重写 `extract_evidence(text, label)`：
   - 用 `EVIDENCE_PAT.finditer` 找命中词位置
   - 以命中词为中心，向两侧扩展到最近标点或 12–20 字窗口
   - 返回 `(片段, span)`，`span` 是 `[start, end)` 下标
2. `moderate()` 里断言 `evidence == text[span[0]:span[1]]`，并调用昨天写的 `verify_evidence`。
3. 新建对照脚本：200 条上算三个比例——片段是原文子串 / 覆盖命中词 / span 对齐；修正前用 `text[:12]` 模拟，做 before/after 对照。

**验收**

```bash
python3 experiments/b_llm_evidence.py
ls experiments/runs/llm/evidence-trace/before experiments/runs/llm/evidence-trace/after
```

判据：修正后「span 对齐」应该是 **200/200**；修正前应该大幅低于这个数——这就是「96/200 是假指标」的物证。

**提交**

```
fix: 证据抽取按命中词定位并返回 span（BUG-03）
exp: 200 条证据回溯率对照
```

**卡住怎么办**：`EVIDENCE_PAT` 在 `llm_client.py` 里已有定义，不要去改它；找不到就 `grep -n "EVIDENCE_PAT" ml/llm_client.py`。

---

## 12/20 周六 · P95 基线测量（优化前）

**目标**：先把「慢」量出来，否则 12/26 的优化没有 before 可比。

**改这里**：新建 `experiments/b_perf_bench.py`、`app/main.py`（加计时埋点）

**做三步**

1. 装依赖跑起来：`pip install -r requirements.txt`（只有 numpy/fastapi/uvicorn，这是白名单内的）。
2. 写压测脚本：用标准库 `urllib` 打 `GET /api/recommend?user_id=u00XX&k=10` **200 次**，前 **20 次预热丢弃**，记 P50/P95/P99。
3. 服务端埋点：把一次请求拆成四段计时——`score()` 打分、排序、`explain()` 解释、审计写入。

**验收**

```bash
python3 app/main.py &          # 起服务
python3 experiments/b_perf_bench.py --tag before
ls experiments/runs/perf/p95-before/
```

记下三个数：P95 是多少毫秒、四段里哪段最贵。**12/26 要拿这组数做对比，降不到 50% 就得继续找热点。**

**提交**

```
exp: 推荐接口 P95 基线（优化前）
```

**卡住怎么办**：`ModuleNotFoundError: fastapi` 就是没装依赖；端口占用就把 `app/main.py` 里的端口改掉或先 `lsof -i :8000` 杀掉旧进程。

---

## 12/21 周日 · 前端两页改造

**目标**：审核结果要能被用户看懂——证据高亮、降级标灰、发布被拦要说清理由。

**改这里**：`app/static/index.html`

**做三步**

1. 审核记录页：展示 `evidence`，并按 `evidence_span` **高亮**命中片段。
2. `degraded=true` 的记录整条标灰，加「已降级」角标——这是诚实展示，不是扣分项。
3. 发布页：拦截时展示 `label` + 证据片段，不要只弹一句「发布失败」。

**验收**

```bash
python3 app/main.py
```

浏览器开四个页面，逐个点一遍，截图存 `docs/figs/`。四页分别是：首页/登录、发布、推荐流、审核记录。

**提交**

```
feat: 审核页证据高亮与降级标记
feat: 发布页展示审核理由
```

---

## 12/22 周一 · 复现手册 + 换机自检（阶段验收）

**目标**：证明这套代码换台电脑也能跑起来——这是「可复现」这一项的硬证据。

**改这里**：新建 `docs/复现手册.md`

**做三步**

1. 写五步照抄能通的流程：建 venv → 装依赖 → 跑基线 → 起服务 → 打开页面。每一步给出**预期输出**。
2. 换机自检：删掉本地仓库重新 clone 一份到别的目录，严格照手册走，卡在哪就补哪句。
3. 晚上和 A 一起：`python3 ml/train.py --all` 完整跑通；此后**冻结实验口径**（切分方式、指标定义、种子，谁都不许再改）。

> ⚠ **跑完不要提交 `reports/`。** `--all` 会直接覆盖 `reports/` 下 6 个文件，而 `reports/` 是任务书的基线参照物。
> 实测本机重跑只有 **6/13 行**与基线一致（依赖梯度下降的 logreg 六行、以及 knn k=3 全变），
> 提交上去等于把基线抹掉、让报告「6/13 可复现」那一节没法演示。
> 跑完立刻 `git checkout -- reports/` 还原；要对照请用 `python experiments/a_baseline_repro.py`（它只落 `runs/`，不动 `reports/`）。
> 详见 `docs/阶段验收记录.md` 第三节。

**验收**：手册里每条命令都在新目录里真跑过一遍，不是抄的。

**提交**

```
docs: 复现手册（五步换机跑通）
```

**当天要确认的两个数**：`git shortlog -sn --all`，两人各应 ≥ 10 次提交。

---

## 12/23 周二 · 修 BUG-02 候选过滤 + 线上线下一致性

**目标**：现在推荐流返回的是「已读列表」——过滤条件写成了 `R[i,j] > 0`，把读过的留下了。

**改这里**：`app/main.py`；`ml/recommend.py` 要加公共函数，**走 PR 让 A 合，不要直接推**

**做三步**

1. 在 `ml/recommend.py` 新增 `rec_candidates(S, R_train, i, k)`，把「排除已交互 + 取 Top-K」抽成一个函数（离线评测和线上接口共用同一个，才不会两边不一致）。开 PR 说明：为什么需要改、改哪一行、影响什么。
2. `app/main.py:79` 条件改成 `R[i, j] == 0`，并调用 `rec_candidates`。
3. 新建 `experiments/b_cand_consistency.py`：抽 20 个用户，比对「离线 `precision_at_k` 的候选」与「线上接口返回的 Top-10」，要求 **20/20 一致**。

**验收**

```bash
python3 experiments/b_cand_consistency.py
```

输出必须是 20/20。只要有一个不一样，就是两条代码路径没真正共用。

**提交**

```
fix: 推荐流候选过滤极性（BUG-02）
exp: 线上线下候选一致性校验
```

---

## 12/24 周三 · 推荐理由可核验

**目标**：推荐理由不能是模板套话，每个数字都要能在数据里查回来。

**改这里**：`app/main.py`

**做三步**

1. `reason` 改结构化：`reason_type`（`content` / `social` / `hot`）+ 可核验数字。
2. 数字必须**现算**，不许写死：「同类别读过 3 篇」从 `items.csv` 的 category 和 `R` 算，「同班 5 人点击」从 `social.csv` 算。
3. 任取一条推荐，逐个数字回查数据，截图存 `docs/figs/`。

**验收**：随手点开一条推荐，理由里的每个数字都能指出「它来自哪张表的哪几行」。

**提交**

```
feat: 推荐理由带可核验来源
```

---

## 12/25 周四 · 修 BUG-07 预计算/缓存/批处理

**目标**：现在每个请求都重算全量 `score(R)`，缓存键 `user:k` 还永不失效，发布新内容后推荐是旧的。

**改这里**：`app/main.py`

**做四步**

1. 启动时预计算 `S = rec.score(R)` 常驻内存，请求内不再重算。
2. 缓存键加**版本号**，发布新内容时版本 +1 让缓存整体失效。
3. 缓存加 LRU 上限（500 条），防止内存一直涨。
4. `explain()` 改批处理：一次请求拼多条依据批量调用，失败整批降级到模板。

**验收**

```bash
python3 app/main.py
curl "http://127.0.0.1:8000/api/stats"
```

`/api/stats` 里 `cache_size`、`warm_sec` 要是合理值；发一条新内容后再请求推荐，要能看到变化（说明缓存失效生效）。

**提交**

```
fix: 推荐接口预计算与缓存失效（BUG-07）
feat: 解释生成批处理
```

---

## 12/26 周五 · P95 优化后测量 + 五段分解

**目标**：把 12/20 的基线打下来，并且说清每段降了多少、为什么。

**改这里**：`experiments/b_perf_bench.py`（加 `--tag after`）

**做两步**

1. 重跑压测：`python3 experiments/b_perf_bench.py --tag after`
2. 产出一张对比表：预热 / 打分 / 排序 / 解释 / 审计 五段，优化前后各一行，写清每段降了多少、为什么降。

**验收**：`runs/perf/p95-after/` 有数；**P95 至少降 50%**。达不到就继续找热点，**不许改数字**——改数字是学术不端。

**提交**

```
exp: P95 优化后测量与分段分解
```

---

## 12/27 周六 · 联调 + 录屏

**目标**：四页面完整闭环跑通，录一段 3–5 分钟的视频。

**做三步**

1. 走一遍完整闭环：登录 → 发布（故意发一条会被拦的广告）→ 推荐流（点开看理由）→ 审核记录（看证据高亮）。
2. 录屏：开头 30 秒讲清做了什么，中间演示闭环，结尾 30 秒讲指标对比（P@10、P95、回溯率）。一镜到底，不出镜，配音即可，不用打字幕。
3. 视频放仓库外（飞书/网盘），链接写进 `README.md`；四页截图进 `docs/figs/`。

**验收**：视频能从头看到尾不断，链接点开就能播。

**提交**

```
docs: 演示视频链接与四页面截图
```

---

## 12/28 周日 · 报告系统章节 + 分工表 + PPT

**做三件**

1. 报告系统章节：第 1 章需求与系统设计、第 2 章数据、3.3 大模型模块。
2. 分工表与**贡献占比**（按 `git shortlog -sn --all` 的提交数，四舍五入）。
3. 答辩 PPT，8–10 页。

**验收**：报告里每出现一个数字，都能在后面标出 `experiments/runs/...` 路径。

**提交**

```
docs: 报告系统章节与分工表
docs: 答辩 PPT
```

---

## 12/29 周一 · 补漏 + 答辩演练

- 上午补漏。
- 下午互相抽查：**随机挑两个数字，现场跑脚本复现**。答不上来的模块当晚补文档。
- 晚上打 tag：

```bash
git tag v1.0 && git push origin v1.0
```

---

## 12/30 周二 · 提交

交四样：仓库地址、报告 PDF、演示视频、答辩 PPT。下午留作应急。

---

## 附录 A：每天固定动作

```bash
# 开工
git checkout dev && git pull origin dev

# 干活（只动自己的文件）

# 收工
python3 experiments/b_xxx.py            # 产物进 experiments/runs/
git add -A
git commit -m "fix: 今天做了什么（BUG-0X）"
git push origin dev
```

- **每天 2–3 次提交**，别攒。三个交付点是：脚本 / 运行输出 / 结论文档——这正好对应「每个数字可倒查」。
- **禁止** `git commit --allow-empty`、改空格凑数、用 `GIT_AUTHOR_DATE` 伪造时间。老师看得到提交时间，凑数是自杀。
- 要动 A 的三个文件（`ml/supervised.py`、`ml/cluster.py`、`ml/recommend.py`）**必须开 PR**，不能直接推。

## 附录 B：八种故障速查

| 现象 | 原因 | 怎么办 |
|---|---|---|
| `git clone` 报 403/404 | 邀请没接受，或没登录 | 打开 `https://github.com/HxChen1111/campus-rec-moderation/invitations` 点 Accept |
| `git push` 报 `rejected` | 远端有你没有的提交 | `git pull --rebase origin dev` 再推 |
| `git pull` 报冲突 | 你和 A 改了同一个文件的同一处 | 只留一份，改完 `git add` 再 `git rebase --continue`，别 `--force` |
| `ModuleNotFoundError` | 没激活 venv 或没装依赖 | `source .venv/bin/activate && pip install -r requirements.txt` |
| 脚本跑出 `KeyError: 'u00XX'` | 用户 id 写错 | 用户 id 范围是 `u0001`–`u0320`，内容 `i0001`–`i0060` |
| `python3 app/main.py` 起不来 | 端口被占 | `lsof -i :8000` 杀掉旧进程，或改端口 |
| 指标和昨天差很多 | 可能改了切分/种子 | 查 `docs/数字台账.md` 认口径，别自己改种子 |
| 不知道该做啥 | — | 回到本文件总表，找你的第一个 ☐ |

## 附录 C：三个最容易踩的坑

1. **提交身份**。`git config user.email` 必须是 `165483693+bcd12313@users.noreply.github.com`，且要在**仓库目录里**配。配错了，你的提交不算你的，40 次交错直接不达标。
2. **改 `data/` 下的 csv**。六张 csv 是合成数据，改了就是学术不端，并且所有人的历史数字全部作废。派生数据放内存或 `experiments/runs/`。
3. **攒大招**。最后三天一次提交几千行，一眼就能看出没在推进，而且答辩抽到哪一行你都答不出。每天 2–3 次，小步走。

4. **跑完 `train.py --all` 顺手 commit**。它会把 `reports/` 里基线覆盖成本机值（13 行变 7 行），
   基线一没，报告第 3.2 节「6/13 可复现」就成了一句无凭据的话。跑完一律 `git checkout -- reports/`。

5. **超前做后面的卡**。今天做完就往前做，看着勤奋，实际会把提交记录摊平到最后一周没有动静，
   而且后面的卡常常依赖 A 尚未产出的数字（12/26 的 P95 优化后要等 12/25 的缓存）。
   一天一张卡，做完就停；空出来的时间用来补验收和提交信息。自检用 `python experiments/a_check_board.py`。

6. **改 `ml/recommend.py`**。那是 A 的文件（12/23 的 `rec_candidates` 要抽到这里）。
   要动就开 PR，A review 完再合，**不要直接推 main**。