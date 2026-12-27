"""A 线 12/22: 把文档里写过的数字逐条回查 runs/，一条对不上就退出码 1。

任务书第四节硬约束：「报告中每个实验数字必须能在仓库中找到对应脚本、随机种子与输出文件」。
这份脚本就是那条约束的执行器——它不训练、不产生新结论，只做「文档 ←→ 产物」的对账。

覆盖 12/16 – 12/21 的全部产出：数据审计、特征与切分、LR 网格、随机搜索、K-Means、
基线复现、推荐、大模型解析与证据回溯。

用法:
    python experiments/a_audit_numbers.py          # 全量对账
    python experiments/a_audit_numbers.py -v       # 每条都打印实际值
退出码 0 = 全部一致；1 = 有对不上的条目（会列出「文档写什么 / 实际是什么 / 出处」）。
"""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "experiments", "runs")
TOL = 5e-5          # 文档里的数都是 4 位小数，容差只要盖住四舍五入


def latest(pattern):
    """取匹配到的最新一份 json（文件名是时间戳，字典序即时间序）。"""
    paths = sorted(glob.glob(os.path.join(RUNS, pattern)))
    if not paths:
        raise FileNotFoundError(f"没找到产物: runs/{pattern}")
    with open(paths[-1], encoding="utf-8") as f:
        return json.load(f), os.path.relpath(paths[-1], ROOT)


def find_row(rows, **kw):
    """在结果列表里按字段定位一行。"""
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    raise KeyError(f"没有这一行: {kw}")


class Audit:
    def __init__(self, verbose=False):
        self.verbose = verbose
        self.ok = 0
        self.bad = []

    def check(self, label, expected, actual, source):
        """expected 可以是数、字符串或 None（None 表示只登记不校验）。"""
        good = True
        if expected is not None:
            if isinstance(expected, str):
                good = str(actual) == expected
            elif isinstance(expected, (int, float)):
                # 按文档写的精度比：文档写 205.1 就只比到 1 位小数，
                # 否则「205.129 四舍五入成 205.1」这种正确写法会被误判成错。
                text = f"{expected}"
                decimals = len(text.split(".")[1]) if "." in text else 0
                good = abs(round(float(actual), decimals) - float(expected)) <= TOL
            else:
                good = expected == actual
        if good:
            self.ok += 1
            if self.verbose:
                print(f"  ✅ {label}: {actual}   [{source}]")
        else:
            self.bad.append((label, expected, actual, source))
            print(f"  ❌ {label}: 文档 {expected} / 实际 {actual}   [{source}]")


def section(name):
    print(f"\n{name}")


def main():
    verbose = "-v" in sys.argv
    a = Audit(verbose)

    # ── 1. 数据事实（B 线，无随机性）────────────────────────────
    section("一、数据审计与标注一致性（12/16）")
    d, src = latest("data/audit-texts/*.json")
    r = d["result"]
    dup = r["duplicate_stats"]
    a.check("文本行数", 900, r["n_rows"], src)
    a.check("唯一 text_id 数", 900, r["n_unique_text_id"], src)
    a.check("唯一原文数", 121, r["n_unique_text"], src)
    a.check("平均重复次数", 7.438, dup["avg_repeat"], src)
    a.check("单篇最多出现次数", 38, dup["max_repeat"], src)
    a.check("重复原文组数", 116, dup["duplicate_groups"], src)
    a.check("有分歧的原文组", 49, dup["different_label_groups"], src)
    a.check("groupA 行数", 824, r["label_source"]["groupA"], src)
    a.check("groupB 行数", 76, r["label_source"]["groupB"], src)
    a.check("groupB 与 groupA 不同的行数", 76, r["disagreement_checks"]["groupB_rows_diff_from_groupA"], src)
    a.check("理论准确率上限", 0.9156, r["ceiling_from_group_majority"]["accuracy_ceiling"], src)

    d, src = latest("data/kappa/*.json")
    r = d["result"]
    a.check("配对总数", 76, r["n_pairs"], src)
    a.check("观测一致率 po", 0.0, r["po"], src)
    a.check("期望一致率 pe", 0.2497, r["pe"], src)
    a.check("Cohen kappa", -0.3327, r["kappa"], src)

    # ── 2. 特征与切分（A 线 12/16，32 组）──────────────────────
    section("二、特征与切分（12/16，4 特征 × 2 切分 × 4 模型 × 3 种子）")
    d, src = latest("feature-split/char-group/*.json")
    s = d["result"]["summary"]
    a.check("分组切分 nb Macro-F1", 0.8836, s["nb"]["f1_mean"], src)
    a.check("分组切分 logreg Macro-F1", 0.8087, s["logreg"]["f1_mean"], src)
    a.check("分组切分 knn Macro-F1", 0.8398, s["knn"]["f1_mean"], src)
    d, src = latest("feature-split/char-row/*.json")
    s = d["result"]["summary"]
    a.check("按行切分 nb Macro-F1", 0.8999, s["nb"]["f1_mean"], src)
    d, src = latest("feature-split/char_bi-group/*.json")
    s = d["result"]["summary"]
    a.check("二元特征 nb（负收益）", 0.8005, s["nb"]["f1_mean"], src)

    # ── 3. LR 网格（A 线 12/17）────────────────────────────────
    section("三、逻辑回归 75 组网格（12/17）")
    d, src = latest("supervised/logreg-grid-summary/*.json")
    r = d["result"]
    a.check("网格最优 Macro-F1", 0.8664, r["best"]["macro_f1"], src)
    a.check("网格最优 Acc", 0.875, r["best"]["acc"], src)
    a.check("基线默认 F1（lr=0.5/l2=0.01/ep400）", 0.7012, r["baseline_config"]["macro_f1"], src)
    a.check("最优−基线 = 16.52pt", 0.1652, r["best_minus_baseline_f1"], src)
    a.check("75 组只产生 27 种预测", 27, r["n_distinct_predictions"], src)
    a.check("最优类的预测指纹", "b779d996", r["top_distinct"][0]["pred_hash"], src)
    a.check("最优类之外的第一名 F1", 0.8431, r["top_distinct"][1]["macro_f1"], src)
    a.check("名义 lr=0.05 的有效步长", 35.8, r["top_distinct"][0]["eff_lr"], src)
    a.check("l2=0.1 的 F1 均值", 0.8280, r["by_l2"]["0.1"]["f1_mean"], src)
    a.check("l2=1.0 的 F1 均值", 0.6951, r["by_l2"]["1.0"]["f1_mean"], src)
    a.check("lr=0.05/0.1/0.2 边际完全相同", 0.8314, r["by_lr"]["0.1"]["f1_mean"], src)
    a.check("lr=0.5 的 F1 均值", 0.7000, r["by_lr"]["0.5"]["f1_mean"], src)
    a.check("epochs=400 的 F1 均值", 0.7751, r["by_epochs"]["400"]["f1_mean"], src)
    a.check("最优分数出现在前半程的组数", 72, r["early_peak_rows"], src)
    a.check("最大训练−测试差（过拟合）", 0.3275, r["overfit_rows"][0]["acc_gap"], src)
    a.check("权重归零时的 F1（全猜 normal）", 0.1118, find_row(r["underfit_rows"], lr=0.5, l2=1.0, epochs=400)["macro_f1"], src)
    a.check("三 seed 均值", 0.8836, r["rerun"][0]["f1_mean"], src)
    a.check("三 seed 标准差", 0.0424, r["rerun"][0]["f1_std"], src)

    d, src = latest("supervised/logreg-meangrad-summary/*.json")
    r = d["result"]
    a.check("均值口径最优 F1", 0.8664, r["best"]["macro_f1"], src)
    a.check("均值口径 l2=0.01 的 F1", 0.7309, find_row(r["table"], lr=1.0, l2=0.01)["macro_f1"], src)

    # ── 4. 随机搜索（A 线 12/18）───────────────────────────────
    section("四、随机搜索 vs 网格（12/18，各 75 次预算）")
    d, src = latest("supervised/random-search-summary/*.json")
    r = d["result"]
    a.check("结论字段 winner", "tie", r.get("winner"), src)
    a.check("随机最优 F1（三个采样种子的最大值）", 0.8664, r["random_best_max"], src)
    a.check("随机最优 F1（三个采样种子的均值）", 0.8664, r["random_best_mean"], src)
    a.check("网格最优 F1", 0.8664, r["grid_best"]["macro_f1"], src)
    a.check("网格落在最优等价类的组数", 21, r["grid_stats"]["n_same_as_best"], src)
    a.check("网格最优类的预测指纹", "b779d996", r["grid_stats"]["best_hash"], src)
    a.check("网格不同预测种类", 27, r["grid_stats"]["n_distinct_predictions"], src)
    a.check("网格首次命中最优的序号", 6, r["grid_stats"]["first_hit"], src)
    a.check("随机 seed=0 首次命中的序号", 3, r["random_runs"][0]["stats"]["first_hit"], src)
    a.check("随机 seed=2 首次命中的序号", 2, r["random_runs"][2]["stats"]["first_hit"], src)
    a.check("四个最优配置复跑均值", 0.8836, r["recheck"][0]["f1_mean"], src)
    a.check("四个最优配置复跑标准差", 0.0424, r["recheck"][0]["f1_std"], src)
    seed17 = find_row(r["recheck"][0]["per_seed"], split_seed=17)["macro_f1"]
    seed27 = find_row(r["recheck"][0]["per_seed"], split_seed=27)["macro_f1"]
    a.check("seed=17 的 F1", 0.8425, seed17, src)
    a.check("seed=27 的 F1", 0.9419, seed27, src)

    # ── 5. K-Means（A 线 12/21）────────────────────────────────
    section("五、K-Means k 网格（12/21，7 个 k × 5 种子）")
    d, src = latest("cluster/choose-k-grid/*.json")
    r = d["result"]
    byk = {row["k"]: row for row in r["rows"]}
    a.check("k=2 轮廓均值", 0.1433, byk[2]["sil_mean"], src)
    a.check("k=2 轮廓标准差", 0.0001, byk[2]["sil_std"], src)
    a.check("k=4 轮廓均值", 0.0626, byk[4]["sil_mean"], src)
    a.check("k=4 轮廓标准差", 0.0350, byk[4]["sil_std"], src)
    a.check("k=2 种子间 ARI", 0.985, byk[2]["ari_seed_mean"], src)
    a.check("k=4 种子间 ARI", 0.489, byk[4]["ari_seed_mean"], src)
    a.check("k=7 种子间 ARI", 0.508, byk[7]["ari_seed_mean"], src)
    a.check("k=2 与院系 ARI（≈0）", -0.001, byk[2]["ari_dept_mean"], src)
    a.check("inertia k=2", 205.1, byk[2]["inertia_mean"], src)
    a.check("inertia k=8", 177.1, byk[8]["inertia_mean"], src)
    prof = r["k2_profile"]
    a.check("簇0 用户数", 169, prof[0]["n_users"], src)
    a.check("簇1 用户数", 151, prof[1]["n_users"], src)
    a.check("簇0 讲座信息占比", 0.3493, prof[0]["share"]["讲座信息"], src)
    a.check("簇1 失物招领占比", 0.3951, prof[1]["share"]["失物招领"], src)
    a.check("簇1 二手交易占比", 0.3925, prof[1]["share"]["二手交易"], src)
    a.check("BUG-08 前耗时", None, round(r["timing"]["choose_k_old_sec"], 3), src)
    a.check("BUG-08 后耗时", None, round(r["timing"]["choose_k_new_sec"], 3), src)
    a.check("基线 seed=42 的 k=2 轮廓", 0.1432, r["baseline_seed42"]["2"], src)

    # ── 6. 基线复现（A 线 12/17）──────────────────────────────
    section("六、reports/supervised.json 13 行逐行复现（12/17）")
    d, src = latest("supervised/baseline-repro/*.json")
    rows = d["result"]["rows"]
    matched = [x for x in rows if x["match"]]
    a.check("13 行里逐位一致的条数", 6, len(matched), src)
    a.check("不一致的条数", 7, len(rows) - len(matched), src)
    logreg_rows = [x for x in rows if x["model"] == "logreg"]
    a.check("logreg 六行全部不一致", 0, sum(1 for x in logreg_rows if x["match"]), src)
    a.check("logreg lr=0.2/l2=0.01 复现值", 0.7653, find_row(logreg_rows, params={"lr": 0.2, "l2": 0.01})["ours_f1"], src)
    a.check("KNN k=3 复现值", 0.8815, find_row(rows, model="knn", params={"k": 3})["ours_f1"], src)
    a.check("NB 复现值", 0.8999, find_row(rows, model="nb")["ours_f1"], src)

    # ── 7. 推荐（A 线 12/17）──────────────────────────────────
    section("七、推荐算法与 BUG-01（12/17）")
    d, src = latest("recommend/itemknn-topk/*.json")
    rows = d["result"]["rows"]
    a.check("ItemKNN topk=30 的 P@10（基线值）", 0.2153, find_row(rows, topk=30)["p@10"], src)
    a.check("ItemKNN topk=50 的 P@10", 0.2097, find_row(rows, topk=50)["p@10"], src)
    a.check("ItemKNN topk=5 的 P@10", 0.1778, find_row(rows, topk=5)["p@10"], src)
    d, src = latest("recommend/bug01/*.json")
    rows = d["result"]["rows"]
    fixed = find_row(rows, variant="fixed", split_seed=42)
    broken = find_row(rows, variant="unfixed", split_seed=42)
    a.check("修复后 P@10", 0.195, fixed["p@10"], src)
    a.check("修复前 P@10", 0.1422, broken["p@10"], src)
    a.check("修复后冷启动 P@10", 0.03, fixed["cold_p@10"], src)
    a.check("修复前冷启动 P@10（基线 0.01 现象）", 0.01, broken["cold_p@10"], src)
    # 12/23 补到 5 个切分种子, 文档改用均值口径, 这几个数必须回查得到
    sm = d["result"]["summary"]
    a.check("种子个数", 5, len(d["params"]["split_seeds"]), src)
    a.check("5 种子 修复后 P@10 均值", 0.1920, sm["fixed"]["p@10"], src)
    a.check("5 种子 修复前 P@10 均值", 0.1391, sm["unfixed"]["p@10"], src)
    a.check("5 种子 修复后 R@10 均值", 0.6336, sm["fixed"]["r@10"], src)
    a.check("5 种子 修复前 R@10 均值", 0.4588, sm["unfixed"]["r@10"], src)
    a.check("5 种子 修复后冷启动均值", 0.0220, sm["fixed"]["cold_p@10"], src)
    a.check("5 种子 修复前冷启动均值", 0.0070, sm["unfixed"]["cold_p@10"], src)
    a.check("冷启动提升倍数", 3.14, sm["cold_multiple"], src)

    # ── 8. 大模型（B 线 12/17–19）──────────────────────────────
    section("八、大模型解析与证据回溯（12/17–19）")
    d, src = latest("llm/parse-stress/*.json")
    r = d["result"]
    a.check("畸形样本数", 50, r["n_cases"], src)
    a.check("旧的首尾切片成功率", 0.34, r["old_slice"]["rate"], src)
    a.check("严格 JSON 成功率", 0.0, r["strict_json"]["rate"], src)
    a.check("三级解析直出成功率", 0.68, r["three_level_direct"]["rate"], src)
    a.check("三级解析+重试成功率", 0.74, r["moderate_with_retry"]["rate"], src)
    a.check("降级条数", 13, r["moderate_with_retry"]["degraded"], src)
    a.check("中文全角引号三级解析成功数", 0, r["per_category"]["chinese_quotes"]["three_level_direct"], src)
    d, src = latest("llm/evidence-trace/after/*.json")
    r = d["result"]
    a.check("证据是原文子串（修正后）", 96, r["substring_count"], src)
    a.check("覆盖命中词（修正后）", 1.0, r["covers_hit_rate"], src)
    a.check("span 对齐（修正后）", 1.0, r["span_aligned_rate"], src)
    d, src = latest("llm/evidence-trace/before/*.json")
    r = d["result"]
    a.check("span 对齐（修正前，无 span）", 0.0, r["span_aligned_rate"], src)

    # ── 9. 冷启动四方案（A 线 12/24）─────────────────────────────
    section("九、冷启动四方案（12/24，4 方案 × 5 种子）")
    d, src = latest("recommend/cold-start/*.json")
    s = d["result"]["summary"]
    st = d["result"]["cold_stats"]
    a.check("冷用户人数", 20, st["n_cold"], src)
    a.check("纯 SocialMF 冷启 P@10", 0.022, s["plain"]["mean"], src)
    a.check("社交传播初始化冷启 P@10", 0.031, s["init"]["mean"], src)
    a.check("热度兜底冷启 P@10", 0.023, s["popular"]["mean"], src)
    a.check("混合方案冷启 P@10", 0.032, s["mix"]["mean"], src)
    a.check("初始化 5 种子配对 4 正 1 负", [0.015, 0.005, 0.02, -0.005, 0.01], s["init"]["paired_vs_plain"], src)
    a.check("冷用户平均邻居数（全网 6.07）", 6.45, st["nbr_cold_mean"], src)
    a.check("冷用户零邻居人数", 0, st["nbr_zero"], src)
    a.check("正则 40 轮累计收缩", 0.6349, st["reg_shrink_after_epochs"], src)
    a.check("初始化前后向量余弦（均值）", 0.9246, round(sum(r["_cos_plain_vs_init"] for r in d["result"]["rows"]) / len(d["result"]["rows"]), 4), src)

    # ── 10. 大模型 200 条评测复核（A 线 12/25）─────────────────────
    section("十、大模型 200 条评测复核（12/25，独立重算）")
    d, src = latest("llm/eval-recheck/*.json")
    r = d["result"]
    a.check("200 条 Accuracy", 0.825, r["acc"], src)
    a.check("200 条 Macro-F1", 0.8091, r["macro_f1"], src)
    a.check("证据回溯条数", "96/200", r["evidence_in_text"], src)
    a.check("非 normal 预测条数", 96, r["non_normal_count"], src)
    a.check("回溯条数恒等于非 normal 条数", True, r["evidence_equals_non_normal"], src)
    a.check("span 自证条数", "200/200", r["span_aligned"], src)
    a.check("模型原始 evidence 被规则覆盖条数", 96, r["model_raw_evidence_overwritten"], src)
    a.check("证据锚定命中词条数", "32/96", r["evidence_anchored_on_hit"], src)
    a.check("原文含命中词的条数（天花板 23%）", 46, r["hit_texts_total"], src)
    a.check("证据与标签判定词相关条数", "76/96", r["label_relevant_evidence"], src)
    a.check("abuse 类 F1（最弱类）", 0.7089, r["per_class"]["abuse"]["f1"], src)
    a.check("privacy 被误判为 abuse 的条数", 6, r["confusion"][3][2], src)

    # ── 11. Top-K 排序实现对比（A 线 12/26）──────────────────────
    section("十一、Top-K 排序实现对比（12/26）")
    d, src = latest("recommend/topk-bench/*.json")
    r = d["result"]
    a.check("popularity 唯一分数占比（并列极多）", 0.0018, r["tie_info"]["popularity"]["unique_score_ratio"], src)
    a.check("argpartition 与 argsort 一致用户数（popularity）", 63, r["equivalence"]["popularity"]["argpartition"]["same_users"], src)
    a.check("argpartition 与 argsort 一致用户数（socialmf）", 320, r["equivalence"]["socialmf"]["argpartition"]["same_users"], src)
    a.check("popularity P@10（argsort）", 0.1406, r["p_at_10"]["popularity"]["argsort"], src)
    a.check("popularity P@10（argpartition，会改数字）", 0.1419, r["p_at_10"]["popularity"]["argpartition"], src)
    a.check("socialmf P@10 三实现相同", True,
            len(set(r["p_at_10"]["socialmf"].values())) == 1, src)
    a.check("argpartition 全部等价", False, r["conclusion"]["argpartition_identical_all"], src)
    a.check("argpartition 无加速收益（<=1.10x）", True, r["conclusion"]["argpartition_no_speed_gain"], src)

    # ── 汇总 ───────────────────────────────────────────────────
    total = a.ok + len(a.bad)
    print(f"\n{'='*64}")
    print(f"对账完成：{a.ok}/{total} 条一致")
    if a.bad:
        print(f"\n对不上的 {len(a.bad)} 条：")
        for label, exp, act, s in a.bad:
            print(f"  - {label}：文档 {exp} / 实际 {act}（{s}）")
        print("\n请先查是文档写错还是产物被新一次运行覆盖，再决定改哪边。")
        return 1
    print("文档、台账、产物三方一致，可以定稿。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
