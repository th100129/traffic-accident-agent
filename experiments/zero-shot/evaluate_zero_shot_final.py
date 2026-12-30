"""Evaluate frozen zero-shot predictions without loading the VLM or changing its parser.

Usage: python evaluate_zero_shot_final.py inference_results.jsonl --out evaluation_final
Requires numpy and sentence-transformers. Uses the original CPU embedding scorer.
"""
import argparse
import collections
import csv
import json
import re
import statistics
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
embedding_model = None

SETS = {"accident_participant", "object_detection"}
TEXT = {"accident_type", "fault_reasoning", "pedestrian_action", "road_environment", "vehicle_action"}

def mean(values):
    return statistics.mean(values) if values else None

def gold(row):
    category, answer = row["category"], row["ground_truth"]
    if category == "accident_participant":
        assert answer == "보행자와 차량입니다."
        return {"보행자", "차량"}
    if category == "object_detection":
        assert answer.startswith("관찰되는 객체 종류는 ") and answer.endswith("입니다.")
        return set(answer.removeprefix("관찰되는 객체 종류는 ").removesuffix("입니다.").split(", "))
    if category == "object_count":
        return int(re.search(r"\d+", answer)[0])
    if category == "fault_ratio":
        numbers = [int(s) for s in re.findall(r"\d+", answer)]
        assert len(numbers) == 2 and sum(numbers) == 100
        return dict(zip(("vehicle", "pedestrian"), numbers))
    if category == "accident_place":
        return answer.removesuffix("입니다.")
    return answer

def evaluate_text(golds, preds):
    # Same scoring formula and model as the supplied Train Pilot code.
    valid_pairs = [(g, p) for g, p in zip(golds, preds) if p is not None]
    exact_matches = [int(g == p) for g, p in zip(golds, preds)]
    similarities = []
    if valid_pairs:
        valid_golds, valid_preds = zip(*valid_pairs)
        gold_embeddings = embedding_model.encode(
            list(valid_golds), batch_size=32, normalize_embeddings=True,
            show_progress_bar=False
        )
        pred_embeddings = embedding_model.encode(
            list(valid_preds), batch_size=32, normalize_embeddings=True,
            show_progress_bar=False
        )
        similarities = np.clip(
            np.sum(gold_embeddings * pred_embeddings, axis=1),
            -1.0, 1.0
        ).tolist()
    return {
        "semantic_similarity": float(np.mean(similarities)) if similarities else None,
        "exact_match": float(np.mean(exact_matches)),
        "semantic_valid_count": len(valid_pairs),
        "coverage": len(valid_pairs) / len(golds)
    }

def pair_correct(category, predicted, expected):
    if predicted is None:
        return False
    if category in SETS:
        return set(predicted) == expected
    if category in TEXT:
        return predicted == expected
    return predicted == expected

def metrics(rows, strict=False):
    category = rows[0]["category"]
    predictions = [x["prediction"] if x["status"] == "success" and not (strict and x.get("schema_recovered")) else None for x in rows]
    targets = [gold(x) for x in rows]
    n = len(rows)
    valid = sum(x is not None for x in predictions)
    correct = sum(pair_correct(category, p, g) for p, g in zip(predictions, targets))
    result = {"category": category, "total": n, "valid_count": valid, "invalid_count": n-valid, "valid_rate": valid/n, "correct_count": correct}
    if category in SETS:
        pairs = list(zip([set(p or []) for p in predictions], targets))
        precision = [len(p&g)/len(p) if p else 0 for p,g in pairs]
        recall = [len(p&g)/len(g) if g else 0 for p,g in pairs]
        f1 = [2*p*r/(p+r) if p+r else 0 for p,r in zip(precision,recall)]
        result.update(precision=mean(precision), recall=mean(recall), f1=mean(f1), exact_match=correct/n)
    elif category == "accident_place":
        f1s = []
        for label in sorted(set(targets)):
            tp = sum(p == g == label for p,g in zip(predictions,targets))
            fp = sum(p == label and g != label for p,g in zip(predictions,targets))
            fn = sum(p != label and g == label for p,g in zip(predictions,targets))
            f1s.append(2*tp/(2*tp+fp+fn))
        result.update(accuracy=correct/n, macro_f1=mean(f1s))
    elif category == "object_count":
        result.update(accuracy=correct/n, mae=mean([abs(p-g) for p,g in zip(predictions,targets) if p is not None]), mae_valid_count=valid)
    elif category == "fault_ratio":
        ve = [abs(p["vehicle"]-g["vehicle"]) for p,g in zip(predictions,targets) if p is not None]
        pe = [abs(p["pedestrian"]-g["pedestrian"]) for p,g in zip(predictions,targets) if p is not None]
        result.update(exact_match=correct/n, vehicle_mae=mean(ve), pedestrian_mae=mean(pe), mae=mean(ve+pe), mae_valid_count=valid)
    elif category in TEXT:
        result.update(evaluate_text(targets, predictions))
    return result

def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False)+"\n")

def main():
    global embedding_model
    ap=argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", default="evaluation")
    args=ap.parse_args()
    rows=[json.loads(line) for line in Path(args.input).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    assert len(rows)==816 and len(set(r["qa_id"] for r in rows))==816
    assert all(r["split"]=="validation" for r in rows)
    print("Loading CPU evaluation encoder:", EMBEDDING_MODEL_ID, flush=True)
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_ID, device="cpu")
    destination=Path(args.out); destination.mkdir(parents=True,exist_ok=True)
    n=len(rows)
    recovered=sum(bool(r.get("schema_recovered")) for r in rows)
    counts=collections.Counter(r["status"] for r in rows)
    strict_counts=collections.Counter("invalid_schema" if r.get("schema_recovered") and r["status"]=="success" else r["status"] for r in rows)
    schemas=collections.Counter()
    for r in rows:
        try:
            parsed=json.loads(r["raw_output"])
            schemas["answer_object" if isinstance(parsed,dict) and "answer" in parsed else type(parsed).__name__]+=1
        except (ValueError,TypeError):
            schemas["invalid_json"]+=1
    overall={"total":n,"video_count":len({r["video_id"] for r in rows}),"status_counts":dict(counts),"strict_status_counts":dict(strict_counts),"valid_response_rate":counts["success"]/n,"strict_valid_response_rate":strict_counts["success"]/n,"json_valid_rate":sum(bool(r["json_valid"]) for r in rows)/n,"answer_object_rate":schemas["answer_object"]/n,"schema_counts":dict(schemas),"schema_recovered_count":recovered,"abstain_rate":counts["abstain"]/n,"inference_time_mean_sec":mean([r["inference_sec"] for r in rows]),"inference_time_sum_sec":sum(r["inference_sec"] for r in rows),"peak_memory_gb_max":max(r["peak_memory_gb"] for r in rows),"semantic_similarity_status":"computed", "embedding_model_id":EMBEDDING_MODEL_ID, "embedding_device":"cpu", "semantic_similarity_method":"mean_cosine_valid_pairs", "embedding_batch_size":32, "embedding_normalized":True, "text_exact_match_method":"literal_equality"}
    (destination/"metrics.json").write_text(json.dumps(overall,ensure_ascii=False,indent=2),encoding="utf-8")
    categories=sorted({r["category"] for r in rows})
    columns=["category","total","valid_count","invalid_count","valid_rate","correct_count","accuracy","macro_f1","precision","recall","f1","exact_match","mae","vehicle_mae","pedestrian_mae","mae_valid_count","coverage","semantic_similarity","semantic_valid_count"]
    for strict in (False,True):
        result=[]
        for c in categories:
            print(f"Evaluating {'strict' if strict else 'relaxed'}: {c}", flush=True)
            result.append(metrics([r for r in rows if r["category"]==c],strict))
        with (destination/("category_metrics_strict.csv" if strict else "category_metrics_relaxed.csv")).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(result)
    write_jsonl(destination/"failures.jsonl",[r for r in rows if r["status"]!="success"])
    write_jsonl(destination/"wrong_answers_structured.jsonl",[r for r in rows if r["status"]=="success" and r["category"] not in TEXT and not pair_correct(r["category"],r["prediction"],gold(r))])
    write_jsonl(destination/"semantic_review.jsonl",[r for r in rows if r["category"] in TEXT])
    print(json.dumps(overall,ensure_ascii=False,indent=2))
    print("Finished:", destination.resolve(), flush=True)

if __name__=="__main__":
    main()
