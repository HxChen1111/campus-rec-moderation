"""200 条证据回溯率对照：修正前 text[:12] 模拟 vs 修正后命中词窗口 + span。"""
import os
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "ml"))

import data as D  # noqa: E402
import llm_client  # noqa: E402
from experiments.runner import record  # noqa: E402


N = 200


def first_hit(text):
    m = llm_client.EVIDENCE_PAT.search(text)
    return [m.start(), m.end()] if m else None


def eval_before(texts, pred_labels):
    """修正前：normal 返回空串，其余返回 text[:12]，且没有 span 字段。"""
    substring = covers_hit = eligible = 0
    for t, label in zip(texts, pred_labels):
        text = t["text"]
        ev = "" if label == "normal" else text[:12]
        if ev and ev in text:
            substring += 1
        hit = first_hit(text)
        if label != "normal" and hit is not None:
            eligible += 1
            if hit[1] <= len(ev):
                covers_hit += 1
    return {
        "n": len(texts),
        "substring_count": substring,
        "substring_rate": substring / len(texts),
        "covers_hit_count": covers_hit,
        "covers_hit_eligible": eligible,
        "covers_hit_rate": covers_hit / eligible if eligible else 0.0,
        "span_aligned_count": 0,
        "span_aligned_rate": 0.0,
        "span_note": "修正前只返回字符串，没有 span，无法做下标对齐",
    }


def eval_after(texts):
    cli = llm_client.LLMClient()
    substring = covers_hit = eligible = span_aligned = verified = 0
    labels = Counter()
    for t in texts:
        text = t["text"]
        res = cli.moderate(text)
        label = res["label"]
        labels[label] += 1
        ev = res["evidence"]
        span = res.get("evidence_span")
        if ev and ev in text:
            substring += 1
        if isinstance(span, list) and len(span) == 2 and ev == text[span[0]:span[1]]:
            span_aligned += 1
        hit = first_hit(text)
        if label != "normal" and hit is not None:
            eligible += 1
            if (isinstance(span, list) and len(span) == 2
                    and ev == text[span[0]:span[1]]
                    and span[0] <= hit[0] and hit[1] <= span[1]):
                covers_hit += 1
        if label != "normal" and llm_client.verify_evidence(text, ev, span):
            verified += 1
    return {
        "n": len(texts),
        "substring_count": substring,
        "substring_rate": substring / len(texts),
        "covers_hit_count": covers_hit,
        "covers_hit_eligible": eligible,
        "covers_hit_rate": covers_hit / eligible if eligible else 0.0,
        "span_aligned_count": span_aligned,
        "span_aligned_rate": span_aligned / len(texts),
        "verify_evidence_passed": verified,
        "predicted_labels": dict(labels),
    }


def main():
    start = time.time()
    texts = D.load_all("data")["texts"][:N]
    cli = llm_client.LLMClient()
    pred_labels = [cli.moderate(t["text"])["label"] for t in texts]
    hit_texts_total = sum(1 for t in texts if first_hit(t["text"]) is not None)

    params = {
        "n": N,
        "slice": "data/texts.csv 前 200 条（与 ml/train.py --llm 同口径）",
        "substring": "evidence 非空且 evidence in text，分母 200",
        "covers_hit": "预测非 normal 且原文有 EVIDENCE_PAT 命中词的样本中，evidence 覆盖首个命中词",
        "span_aligned": "evidence == text[span[0]:span[1]]，分母 200；修正前无 span 记 0/200",
        "hit_texts_total": hit_texts_total,
        "predicted_label_counts": dict(Counter(pred_labels)),
    }

    before = eval_before(texts, pred_labels)
    before_path = record(
        "llm/evidence-trace",
        params=params,
        result=before,
        seed=42,
        tag="before",
        note="12/19 BUG-03 修正前模拟：text[:12]，无 span；基线 96/200 不可作为真实回溯率",
    )

    after = eval_after(texts)
    after_path = record(
        "llm/evidence-trace",
        params=params,
        result=after,
        seed=42,
        tag="after",
        note="12/19 BUG-03 修正后：命中词窗口 + span 严格对齐",
    )

    sec = round(time.time() - start, 3)
    print(f"before substring={before['substring_count']}/200 "
          f"covers_hit={before['covers_hit_count']}/{before['covers_hit_eligible']} "
          f"span_aligned={before['span_aligned_count']}/200")
    print(f"after  substring={after['substring_count']}/200 "
          f"covers_hit={after['covers_hit_count']}/{after['covers_hit_eligible']} "
          f"span_aligned={after['span_aligned_count']}/200")
    print(f"before json: {before_path}")
    print(f"after  json: {after_path}")
    print(f"elapsed: {sec}s")
    return before, after


if __name__ == "__main__":
    main()