"""Validate label-grounded fault reasoning QA (Python 3.10+)."""
import argparse
import json
import re
from pathlib import Path
from collections import Counter
from build_fault_reasoning_qa import assess, QUESTION


def read_jsonl(path):
    with path.open(encoding='utf-8-sig') as f:
        rows = []
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{n}: expected JSON object')
            rows.append(row)
        return rows


def validate(source, qa_dir, split):
    errors = []
    rows = read_jsonl(source)
    ids = [r['video_id'] for r in rows]
    if len(ids) != len(set(ids)):
        errors.append('Duplicate source video_id')
    labels = {r['video_id']: r for r in rows if r['split'] == split}
    expected = {v: assess(r) for v, r in labels.items()}
    valid = read_jsonl(qa_dir / f'{split}_fault_reasoning_qa.jsonl')
    excluded = read_jsonl(qa_dir / f'{split}_fault_reasoning_excluded.jsonl')
    ratio = read_jsonl(qa_dir / f'{split}_fault_ratio_qa.jsonl')
    ratio_by_id = {}
    for r in ratio:
        vid = r['video_id']
        if vid in ratio_by_id:
            errors.append(f'Duplicate fault_ratio video: {vid}')
        if r.get('split') != split or vid not in labels:
            errors.append(f'Fault ratio unknown video or wrong split: {vid}')
        ratio_by_id[vid] = r['qa_pairs'][0]['answer']
    seen, qids, covered, reasons = Counter(), Counter(), Counter(), Counter()
    valid_ids = set()
    for is_valid, records in ((True, valid), (False, excluded)):
        for r in records:
            vid = r.get('video_id')
            seen[vid] += 1
            if vid not in labels or r.get('split') != split:
                errors.append(f'Unknown video or wrong split: {vid}')
                continue
            pairs = r.get('qa_pairs')
            if not isinstance(pairs, list) or len(pairs) != 1 or not isinstance(pairs[0], dict):
                errors.append(f'Invalid qa_pairs: {vid}')
                continue
            q = pairs[0]
            qid = q.get('qa_id')
            qids[qid] += 1
            if qid != f'{vid}_fault_reasoning' or q.get('category') != 'fault_reasoning' or q.get('question') != QUESTION:
                errors.append(f'Invalid QA metadata: {vid}')
            answer, reason = expected[vid]
            if is_valid != (reason is None):
                errors.append(f'Incorrect eligibility: {vid}')
            if 'answer' not in q or q.get('answer') != answer:
                errors.append(f'Answer differs from verified template: {vid}')
            if is_valid:
                valid_ids.add(vid)
                covered[labels[vid]['original_label']['original_type']] += 1
                if 'exclusion_reason' in r:
                    errors.append(f'Unexpected exclusion reason: {vid}')
                actual = q.get('answer')
                m = re.search(r'기준 과실비율은 차량 (\d{1,3})%, 보행자 (\d{1,3})%입니다\.$', actual) if isinstance(actual, str) else None
                if not m:
                    errors.append(f'Missing ratio in reasoning: {vid}')
                else:
                    b, a = map(int, m.groups())
                    o, p = labels[vid]['original_label'], labels[vid]['reference_label']
                    if not (0 <= a <= 100 and 0 <= b <= 100 and a+b == 100 and (a,b)==(o['original_fault_a'],o['original_fault_b'])==(p['pdf_fault_a'],p['pdf_fault_b'])):
                        errors.append(f'Original/PDF ratio mismatch: {vid}')
                    if ratio_by_id.get(vid) != f'차량 {b}%, 보행자 {a}%':
                        errors.append(f'Fault ratio QA mismatch: {vid}')
            else:
                reasons[str(r.get('exclusion_reason'))] += 1
                if q.get('answer') is not None or r.get('exclusion_reason') != reason:
                    errors.append(f'Invalid excluded QA: {vid}')
    errors += [f'Duplicate output video: {v}' for v,n in seen.items() if n > 1]
    errors += [f'Duplicate QA ID: {v}' for v,n in qids.items() if n > 1]
    errors += [f'Missing video: {v}' for v in sorted(set(labels)-set(seen))]
    n_expected = sum(reason is None for _,reason in expected.values())
    if len(valid) != n_expected or len(excluded) != len(labels)-n_expected:
        errors.append('Unexpected output counts')
    print(f'[{split}] source={len(labels)}, valid={len(valid)}, excluded={len(excluded)}')
    print(f'Covered accident types: {len(covered)}')
    print(f'Fault ratio QA overlap: {len(valid_ids & set(ratio_by_id))}/{len(valid_ids)}')
    print(f'Fault ratio only (not necessarily an error): {len(set(ratio_by_id)-valid_ids)}')
    print(f'Exclusion reasons: {dict(reasons)}')
    print(f'[Validation] {"FAIL" if errors else "PASS"} | errors={len(errors)}')
    for e in errors[:30]:
        print(e)
    return not errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--qa-dir', type=Path, default=Path('data/qa_draft'))
    parser.add_argument('--split', choices=['train','validation','test'], default='train')
    args = parser.parse_args()
    raise SystemExit(0 if validate(args.source, args.qa_dir, args.split) else 1)
