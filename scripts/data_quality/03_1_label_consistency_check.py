"""Compare AI Hub video labels against the supplied PDF, pp. 15–16.
Read-only audit. PDF ratios are reference values, not verified case outcomes.
"""
import argparse
import csv
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

FACTORS = ("accident_place", "accident_place_feature",
           "vehicle_a_progress_info", "vehicle_b_progress_info")
LIMITS = (15, 61, 180, 174)
# PDF class, place, feature, A action, B action, A reference percentage
# B reference percentage = 100 - A (all included PDF rows sum to 100).
# PDF p.5 code A79 has a typographical error; matched to p.16 class 169.
RULES = [
    (133, 7, 25, 62, 24, 0),
    (134, 7, 25, 62, 71, 0),
    (135, 8, 26, 63, 55, 70),
    (136, 8, 26, 63, 72, 70),
    (137, 8, 26, 63, 73, 70),
    (138, 8, 26, 63, 56, 50),
    (139, 8, 26, 63, 74, 50),
    (140, 8, 26, 63, 75, 50),
    (141, 8, 26, 63, 54, 40),
    (142, 8, 26, 63, 52, 40),
    (143, 8, 26, 63, 76, 40),
    (144, 8, 26, 64, 56, 30),
    (145, 8, 26, 64, 74, 30),
    (146, 8, 26, 65, 56, 0),
    (147, 8, 26, 65, 74, 0),
    (148, 8, 26, 65, 54, 0),
    (149, 8, 26, 65, 52, 0),
    (150, 8, 26, 65, 76, 0),
    (151, 8, 26, 66, 54, 20),
    (152, 8, 26, 66, 52, 20),
    (153, 8, 26, 66, 76, 20),
    (154, 8, 27, 63, 53, 70),
    (155, 8, 27, 65, 52, 0),
    (156, 8, 27, 67, 52, 20),
    (157, 8, 27, 68, 53, 10),
    (158, 8, 27, 69, 53, 20),
    (159, 8, 27, 70, 52, 5),
    (160, 9, 28, 71, 77, 10),
    (161, 9, 28, 72, 78, 30),
    (162, 9, 29, 73, 79, 20),
    (163, 9, 30, 73, 24, 20),
    (164, 9, 31, 74, 80, 0),
    (165, 9, 31, 75, 81, 10),
    (166, 9, 31, 76, 81, 20),
    (167, 9, 31, 77, 81, 30),
    (168, 9, 31, 78, 81, 40),
    (169, 9, 32, 79, 81, 0),
    (170, 9, 32, 80, 81, 20),
    (171, 9, 33, 81, 82, 0),
    (172, 9, 34, 73, 24, 10),
    (173, 9, 34, 82, 83, 20),
    (174, 9, 34, 83, 83, 10),
    (175, 10, 25, 84, 24, 20),
    (176, 11, 35, 85, 76, 10),
    (177, 11, 35, 85, 84, 10),
    (178, 11, 35, 85, 85, 10),
    (179, 11, 35, 86, 73, 60),
    (180, 11, 35, 86, 76, 40),
    (181, 11, 35, 86, 84, 40),
    (182, 11, 35, 86, 85, 50),
    (183, 11, 35, 86, 86, 50),
    (184, 11, 36, 85, 24, 20),
    (185, 11, 36, 86, 24, 40),
]
PLACE_CODES = {"횡단보도(신호등없음)": 7, "횡단보도(신호등있음)": 8,
               "횡단보도없음": 9, "횡단보도(신호등없음)부근": 10,
               "횡단보도(신호등있음)부근": 11}
MISSING = object()


def is_missing(value):
    return value is MISSING or value is None or (isinstance(value, str) and not value.strip())


def display(value):
    if value is MISSING:
        return "KEY_NOT_FOUND"
    return json.dumps(value, ensure_ascii=False) if not isinstance(value, (int, float, str)) else value


def stem(name):
    return PurePosixPath(name.replace("\\", "/")).stem.casefold()


def save_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_rules():
    index = defaultdict(list)
    assert [r[0] for r in RULES] == list(range(133, 186))
    for code, p, f, a, b, ratio in RULES:
        key = (p, f, a, b)
        assert all(0 <= x < n for x, n in zip(key, LIMITS))
        assert 0 <= ratio <= 100
        index[key].append((code, ratio, 100 - ratio))
    assert len(index) == len(RULES), "Duplicate factor combination in mapping"
    return index


def audit(video, row, index):
    factors = tuple(video.get(f, MISSING) for f in FACTORS)
    for field, value in zip(FACTORS, factors):
        row[field] = display(value)
    original_type = video.get("traffic_accident_type", MISSING)
    original_rate = video.get("accident_negligence_rate", MISSING)
    row["original_type"] = display(original_type)
    row["original_rate"] = display(original_rate)
    row["type_presence"] = ("MISSING" if is_missing(original_type) else
                            "IN_SCOPE" if type(original_type) is int and 133 <= original_type <= 185 else
                            "OUT_OF_SCOPE_OR_INVALID")
    row["rate_presence"] = ("MISSING" if is_missing(original_rate) else
                            "PRESENT" if type(original_rate) is int and 0 <= original_rate <= 100 else
                            "INVALID")
    invalid = [f for f, v, n in zip(FACTORS, factors, LIMITS)
               if type(v) is not int or not 0 <= v < n]
    row["invalid_factors"] = ";".join(invalid)
    row["category_check"] = ("NOT_CHECKED" if "accident_place" in invalid else
                             "MATCH" if factors[0] == PLACE_CODES[row["category"]] else "MISMATCH")
    candidates = [] if invalid else index.get(factors, [])
    row["mapping_status"] = ("INVALID_FACTORS" if invalid else
                             "NO_MATCH" if not candidates else
                             "AMBIGUOUS" if len(candidates) > 1 else "MATCHED")
    row["type_comparison"] = "NOT_COMPARABLE"
    row["rate_comparison"] = "NOT_COMPARABLE"
    if len(candidates) == 1:
        code, a, b = candidates[0]
        row.update(pdf_type=code, pdf_fault_a=a, pdf_fault_b=b,
                   pdf_page=15 if code <= 159 else 16)
        row["type_comparison"] = ("MISSING" if is_missing(original_type) else
                                  "MATCH" if type(original_type) is int and original_type == code else "MISMATCH")
        if row["rate_presence"] == "MISSING":
            row["rate_comparison"] = "MISSING"
        elif row["rate_presence"] == "PRESENT":
            row["rate_comparison"] = ("MATCH_BOTH" if original_rate == a == b else
                                      "MATCH_A_ONLY" if original_rate == a else
                                      "MATCH_B_ONLY" if original_rate == b else "MATCH_NEITHER")
    # A unique factor match with matching category and no contradictory type
    # is only a candidate for review; never an automatic label correction.
    row["missing_rate_candidate"] = int(
        row["rate_presence"] == "MISSING" and row["mapping_status"] == "MATCHED"
        and row["category_check"] == "MATCH" and row["type_comparison"] in ("MATCH", "MISSING"))
    row["missing_type_candidate"] = int(
        row["type_presence"] == "MISSING" and row["mapping_status"] == "MATCHED"
        and row["category_check"] == "MATCH")
    return row


FIELDS = ["split", "category", "label_zip", "label_file", "video_id", "integrity_excluded",
          *FACTORS, "invalid_factors", "category_check", "original_type", "original_rate",
          "type_presence", "rate_presence", "mapping_status", "pdf_type", "pdf_fault_a",
          "pdf_fault_b", "pdf_page", "type_comparison", "rate_comparison",
          "missing_rate_candidate", "missing_type_candidate", "error"]


def main():
    parser = argparse.ArgumentParser(description="PDF reference rule consistency audit")
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    report_root = root.parent / "data_quality_reports"
    out = report_root / "label_consistency"
    out.mkdir(parents=True, exist_ok=True)
    index = build_rules()
    rule_fields = ["pdf_type", *FACTORS, "pdf_fault_a", "pdf_fault_b", "pdf_page"]
    save_csv(out / "fault_ratio_rules.csv", [dict(zip(rule_fields, (*r, 100-r[-1], 15 if r[0] <= 159 else 16)))
             for r in RULES], rule_fields)
    excluded_path = report_root / "excluded_videos.csv"
    excluded = set()
    if excluded_path.is_file():
        with excluded_path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                excluded.add((row["split"], row["zip_name"], stem(row["file_name"])))
    else:
        print("WARNING: excluded_videos.csv missing; eligible-only summaries disabled")
    archives = [p for p in sorted(root.rglob("*.zip"))
                if p.name.startswith(("TL_", "VL_")) and "_영상_" in p.name
                and p.stem.split("_")[-1] in PLACE_CODES]
    if not archives:
        raise RuntimeError("No matching video label ZIPs")
    rows = []
    found = set()
    archive_errors = []
    for path in archives:
        split = "train" if path.name.startswith("TL_") else "validation"
        category = path.stem.split("_")[-1]
        source_zip = ("TS" if split == "train" else "VS") + path.name[2:]
        try:
            with zipfile.ZipFile(path) as zf:
                for info in zf.infolist():
                    if info.is_dir() or not info.filename.lower().endswith(".json"):
                        continue
                    identity = (split, source_zip, stem(info.filename))
                    if identity in excluded:
                        found.add(identity)
                    row = dict(split=split, category=category, label_zip=path.name,
                               label_file=info.filename, video_id=stem(info.filename),
                               integrity_excluded=int(identity in excluded) if excluded_path.is_file() else "UNKNOWN")
                    try:
                        with zf.open(info) as f:
                            video = json.load(f)["video"]
                        if not isinstance(video, dict):
                            raise ValueError("video is not a JSON object")
                        audit(video, row, index)
                    except Exception as e:
                        row.update(mapping_status="JSON_ERROR", error=f"{type(e).__name__}: {e}")
                    rows.append(row)
        except Exception as e:
            archive_errors.append({"label_zip": path.name, "error": str(e)})
        print(f"{path.name}: done")
    save_csv(out / "label_consistency_results.csv", rows, FIELDS)
    save_csv(out / "label_consistency_issues.csv", [r for r in rows if
             r.get("mapping_status") != "MATCHED" or r.get("category_check") != "MATCH"
             or r.get("type_comparison") != "MATCH" or r.get("rate_comparison") not in
             ("MATCH_A_ONLY", "MATCH_B_ONLY", "MATCH_BOTH")], FIELDS)
    save_csv(out / "archive_errors.csv", archive_errors, ["label_zip", "error"])
    summary = []
    scopes = [("all", rows)]
    if excluded_path.is_file() and excluded == found:
        scopes.append(("integrity_pass_candidates", [r for r in rows if r["integrity_excluded"] == 0]))
    for scope, selected in scopes:
        for split in ("all", "train", "validation"):
            subset = [r for r in selected if split == "all" or r["split"] == split]
            print(f"\n=== {scope} / {split}: {len(subset)} videos ===")
            counts = Counter({("total", "VIDEOS"): len(subset)})
            for r in subset:
                for field in ("mapping_status", "category_check", "type_presence", "rate_presence",
                              "type_comparison", "rate_comparison"):
                    counts[(field, r.get(field, "NOT_CHECKED"))] += 1
                if r.get("rate_presence") == "MISSING":
                    counts[("missing_rate_mapping", r.get("mapping_status", "NOT_CHECKED"))] += 1
                if r.get("missing_rate_candidate") == 1:
                    counts[("candidates", "MISSING_RATE")] += 1
                if r.get("missing_type_candidate") == 1:
                    counts[("candidates", "MISSING_TYPE")] += 1
            for (metric, status), count in sorted(counts.items()):
                print(f"{metric:24} | {status:25} | {count:4}")
                summary.append(dict(scope=scope, split=split, metric=metric, status=status, count=count))
    save_csv(out / "label_consistency_summary.csv", summary, ["scope", "split", "metric", "status", "count"])
    print(f"\nRules: {len(RULES)} | ZIPs: {len(archives)} | Videos: {len(rows)}")
    print(f"Integrity exclusions matched: {len(found)}/{len(excluded)}")
    print(f"Archive errors: {len(archive_errors)}")
    if len(rows) != 844 or len(archives) != 10 or archive_errors or found != excluded:
        print("WARNING: coverage differs from expected dataset; review before using results")
    print(f"Reports: {out}")
    print("Audit only: original labels unchanged.")


if __name__ == "__main__":
    main()
