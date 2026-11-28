"""Metricas operativas a umbral fijo; el mAP lo calcula Ultralytics."""
from __future__ import annotations

from collections import Counter


def iou(a: list[float], b: list[float]) -> float:
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def match_objects(truth: list[dict], predictions: list[dict], threshold: float) -> tuple[list, list, list]:
    """Emparejamiento uno a uno por confianza, misma clase e IoU >= threshold."""
    unmatched = set(range(len(truth)))
    matches, false_positives = [], []
    for prediction in sorted(predictions, key=lambda obj: obj["confidence"], reverse=True):
        candidates = [(iou(truth[i]["box"], prediction["box"]), i) for i in unmatched
                      if truth[i]["class_id"] == prediction["class_id"]]
        overlap, index = max(candidates, default=(0.0, -1))
        if index >= 0 and overlap >= threshold:
            unmatched.remove(index)
            matches.append((index, prediction))
        else:
            false_positives.append(prediction)
    return matches, false_positives, [truth[i] for i in sorted(unmatched)]


def evaluate_carts(records: list[dict], names: list[str], confidence: float, match_iou: float,
                   prices: dict[int, int] | None = None) -> dict:
    rows, per_class = [], {i: Counter() for i in range(len(names))}
    total_tp = total_fp = total_fn = 0
    for record in records:
        truth = record["truth"]
        predictions = [obj for obj in record["predictions"] if obj["confidence"] >= confidence]
        matches, fps, fns = match_objects(truth, predictions, match_iou)
        total_tp += len(matches)
        total_fp += len(fps)
        total_fn += len(fns)
        for _, obj in matches:
            per_class[obj["class_id"]]["tp"] += 1
        for obj in fps:
            per_class[obj["class_id"]]["fp"] += 1
        for obj in fns:
            per_class[obj["class_id"]]["fn"] += 1
        expected = Counter(obj["class_id"] for obj in truth)
        observed = Counter(obj["class_id"] for obj in predictions)
        missed = sum((expected - observed).values())
        extra = sum((observed - expected).values())
        row = {"image": record["image"], "tp": len(matches), "fp": len(fps), "fn": len(fns),
               "exact_cart": expected == observed, "missed_units": missed, "extra_units": extra,
               "count_absolute_error": sum(abs(expected[i] - observed[i]) for i in range(len(names))),
               "expected": {names[i]: expected[i] for i in range(len(names))},
               "predicted": {names[i]: observed[i] for i in range(len(names))}}
        if prices is not None:
            expected_total = sum(expected[i] * prices[i] for i in prices)
            observed_total = sum(observed[i] * prices[i] for i in prices)
            row.update(expected_cents=expected_total, predicted_cents=observed_total,
                       signed_error_cents=observed_total - expected_total,
                       absolute_error_cents=abs(observed_total - expected_total))
        rows.append(row)

    def prf(tp, fp, fn):
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
                "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}

    count = len(rows)
    return {"confidence": confidence, "match_iou": match_iou, "images": count,
            **prf(total_tp, total_fp, total_fn),
            "exact_cart_rate": sum(row["exact_cart"] for row in rows) / count if count else None,
            "mean_count_absolute_error": sum(row["count_absolute_error"] for row in rows) / count if count else None,
            "missed_units": sum(row["missed_units"] for row in rows),
            "extra_units": sum(row["extra_units"] for row in rows),
            "mean_absolute_error_cents": (sum(row["absolute_error_cents"] for row in rows) / count
                                          if prices is not None and count else None),
            "per_class": {names[i]: prf(values["tp"], values["fp"], values["fn"])
                          for i, values in per_class.items()}, "per_image": rows}
