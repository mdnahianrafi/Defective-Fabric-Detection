"""Shared photo decision and scoring for completed detector outputs."""
import math


def photo_verdict(case, detections, *, completed, width, height, labels,
                  threshold=0.25, limit=100):
    """Consume ranked or unsorted native-pixel detections after detector postprocessing."""
    if not case or completed is not True or not isinstance(detections, list):
        raise ValueError(f"Incomplete inference for {case!r}")
    if width <= 0 or height <= 0 or not labels or not 0 <= threshold <= 1 or limit < 1:
        raise ValueError("Invalid image or decision settings")
    for box in detections:
        left, top, right, bottom = box["xyxy"]
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError(f"Invalid coordinates for {case}")
        score = box["score"]
        if not math.isfinite(score) or not 0 <= score <= 1 or box["type"] not in labels:
            raise ValueError(f"Invalid detector output for {case}")
    ranked = sorted(detections, key=lambda b: -b["score"])[:limit]
    alarms = [b for b in ranked if b["score"] >= threshold]
    return {
        "case": case,
        "verdict": "defective" if alarms else "non-defective",
        "max_defect_score": ranked[0]["score"] if ranked else None,
        "threshold": threshold,
        "detections": alarms,
    }


def photo_metrics(truth, decisions):
    """Score one complete panel for a single run, keyed by unique photo ID."""
    if not truth or set(decisions) != set(truth):
        raise ValueError("Expected one completed result per reference photo")
    valid = {"defective", "non-defective"}
    if not set(truth.values()) <= valid or not set(decisions.values()) <= valid:
        raise ValueError("Unknown photo verdict")
    tp = tn = fp = fn = 0
    for case, actual in truth.items():
        alarm = decisions[case] == "defective"
        if actual == "defective":
            if alarm:
                tp += 1
            else:
                fn += 1
        elif alarm:
            fp += 1
        else:
            tn += 1

    def ratio(a, b):
        return a / b if b else None

    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    both = recall is not None and specificity is not None
    defect_f1 = ratio(2 * tp, 2 * tp + fp + fn) if tp + fn else None
    clean_f1 = ratio(2 * tn, 2 * tn + fn + fp) if tn + fp else None
    return {
        "n": len(truth), "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "accuracy": (tp + tn) / len(truth),
        "defect_precision": ratio(tp, tp + fp), "defect_recall": recall,
        "defect_f1": defect_f1, "clean_precision": ratio(tn, tn + fn),
        "specificity": specificity, "clean_f1": clean_f1,
        "false_alarm_rate": ratio(fp, tn + fp), "miss_rate": ratio(fn, tp + fn),
        "balanced_accuracy": (recall + specificity) / 2 if both else None,
        "macro_f1": (defect_f1 + clean_f1) / 2 if both else None,
    }
