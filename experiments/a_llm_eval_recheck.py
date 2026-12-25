"""A 线 12/25: 大模型 200 条评测复核(独立重算, 不 import 任何既有评测函数)。

要回答三个问题:
  1. reports/llm.json 的 Accuracy 0.825 / Macro-F1 0.8091 / 证据回溯 96/200 能不能独立复现?
  2. 「证据片段可在原文中回溯 96/200」到底测到了什么? —— 本脚本证明它恒等于「非 normal 预测条数」,
     而且证据片段是规则抽的, 模型自己给的 evidence 被 100% 覆盖, 所以这个指标不能归因给大模型。
  3. 换两个更严格的指标: ①证据窗口是否真的把命中词包进去(锚定率); ②证据是否与判定标签语义相关。
     这才是「可解释性」真正该报的数。

口径与 ml/train.py::run_llm 完全一致: data/texts.csv 前 200 条、mock 后端、标签四类。
用法: python experiments/a_llm_eval_recheck.py
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))

import data as D                              # noqa: E402
import llm_client                             # noqa: E402
from experiments.runner import record         # noqa: E402

N = 200
LABELS = ["normal", "ad", "abuse", "privacy"]

# 与 mock 后端判定用的关键词同源, 用于判断「证据是否支撑这个标签」
LABEL_KW = {
    "ad": r"微信|代写|刷单|返利|代理",
    "abuse": r"脑子|笑死|丢人|滚",
    "privacy": r"身份证|手机号|住址|钥匙",
}


def confusion(y, p, labels=LABELS):
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for t, q in zip(y, p):
        m[idx[t]][idx[q]] += 1
    return m


def prf(y, p, labels=LABELS):
    """逐类 P/R/F1 与 macro 平均(算术平均, 与 ml/train.py 的 metrics 口径一致)。"""
    per = {}
    for l in labels:
        tp = sum(1 for t, q in zip(y, p) if t == l and q == l)
        fp = sum(1 for t, q in zip(y, p) if t != l and q == l)
        fn = sum(1 for t, q in zip(y, p) if t == l and q != l)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[l] = {"precision": round(prec, 4), "recall": round(rec, 4),
                  "f1": round(f1, 4), "support": tp + fn}
    return per, round(sum(v["f1"] for v in per.values()) / len(labels), 4)


def main():
    d = D.load_all("data")
    texts = d["texts"][:N]
    cli = llm_client.LLMClient()

    y, p = [], []
    ev_in_text = span_aligned = degraded = 0
    model_raw_same = 0          # 模型自己给的 evidence 与最终 evidence 一致的条数
    label_relevant = 0          # 证据里出现「该标签的判定关键词」的条数
    anchored = 0                # 证据窗口真正把 EVIDENCE_PAT 命中词包进去的条数
    non_normal = 0
    ev_lens = []
    label_hist = {l: 0 for l in LABELS}

    for t in texts:
        text = t["text"]
        r = cli.moderate(text)
        lab = r["label"]
        y.append(t["label"])
        p.append(lab)
        label_hist[lab] = label_hist.get(lab, 0) + 1
        if r.get("degraded"):
            degraded += 1
        ev, span = r["evidence"], r.get("evidence_span")
        if ev and ev in text:
            ev_in_text += 1
        if isinstance(span, list) and len(span) == 2 and ev == text[span[0]:span[1]]:
            span_aligned += 1
        if lab != "normal":
            non_normal += 1
            ev_lens.append(len(ev))
            if re.search(LABEL_KW.get(lab, r"$^"), ev or ""):
                label_relevant += 1
            m = llm_client.EVIDENCE_PAT.search(text)
            if (m and isinstance(span, list) and len(span) == 2
                    and span[0] <= m.start() and m.end() <= span[1]):
                anchored += 1
            # 模型原始输出里的 evidence(绕过 moderate 的规则覆盖) 是否一致
            raw = json.loads(cli._mock([
                {"role": "system", "content": "你是校园社群内容审核员, 只输出 JSON"},
                {"role": "user", "content": text}]))
            if raw.get("evidence") == ev:
                model_raw_same += 1

    acc = round(sum(1 for t, q in zip(y, p) if t == q) / len(y), 4)
    per, macro_f1 = prf(y, p)
    conf = confusion(y, p)

    report = json.load(open(os.path.join(ROOT, "reports", "llm.json"), encoding="utf-8"))
    checks = {
        "acc_matches_reports": acc == report["accuracy"],
        "macro_f1_matches_reports": macro_f1 == report["macro_f1"],
        "evidence_matches_reports": f"{ev_in_text}/{N}" == report["evidence_in_text"],
    }

    result = {
        "n": N,
        "acc": acc,
        "macro_f1": macro_f1,
        "per_class": per,
        "confusion": conf,
        "confusion_labels": LABELS,
        "pred_label_hist": label_hist,
        "degraded": degraded,
        "evidence_in_text": f"{ev_in_text}/{N}",
        "span_aligned": f"{span_aligned}/{N}",
        "non_normal_count": non_normal,
        # 三个关键判定
        "evidence_equals_non_normal": ev_in_text == non_normal,
        "model_raw_evidence_overwritten": non_normal - model_raw_same,
        "model_raw_evidence_kept": model_raw_same,
        "label_relevant_evidence": f"{label_relevant}/{non_normal}",
        "evidence_anchored_on_hit": f"{anchored}/{non_normal}",
        "hit_texts_total": sum(1 for t in texts if llm_client.EVIDENCE_PAT.search(t["text"])),
        "evidence_len_mean": round(sum(ev_lens) / len(ev_lens), 2) if ev_lens else 0.0,
        "checks_vs_reports": checks,
        "verdict": (
            "200 条数据的 Accuracy/Macro-F1/回溯条数可逐位复现; 但『证据回溯 96/200』"
            "恒等于非 normal 预测条数, 且证据由 extract_evidence 按标签关键词规则抽取、"
            "模型自己给的 evidence 被覆盖, 因此该指标不能作为大模型的证据能力证据。"
        ),
    }

    for k, v in checks.items():
        if not v:
            raise SystemExit(f"复核失败: {k} 与 reports/llm.json 不一致 -> {result}")

    record(name="llm/eval-recheck",
           params={"n": N, "slice": "data/texts.csv 前 200 条（与 ml/train.py --llm 同口径）",
                   "backend": cli.backend, "model": cli.model,
                   "label_kw": LABEL_KW},
           result=result, seed=42,
           note="A 线独立重算大模型 200 条评测, 并量化『回溯率=非 normal 条数』与证据标签相关性")

    print(f"n={N}  acc={acc}  macro_f1={macro_f1}  非 normal={non_normal}")
    print(f"证据回溯 {result['evidence_in_text']}   span 对齐 {result['span_aligned']}   "
          f"降级 {degraded}")
    print(f"证据回溯条数 == 非 normal 条数 : {result['evidence_equals_non_normal']}")
    print(f"模型原始 evidence 被规则覆盖 : {result['model_raw_evidence_overwritten']}/{non_normal}; "
          f"两者一致 {model_raw_same}/{non_normal}")
    print(f"证据锚定命中词 : {result['evidence_anchored_on_hit']}  "
          f"(原文含命中词共 {result['hit_texts_total']} 条)")
    print(f"证据与判定标签语义相关 : {result['label_relevant_evidence']}; "
          f"证据平均长度 {result['evidence_len_mean']}")
    print(f"与 reports/llm.json 一致 : {all(checks.values())}  {checks}")


if __name__ == "__main__":
    main()
