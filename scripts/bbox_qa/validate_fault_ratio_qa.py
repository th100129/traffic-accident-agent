import argparse
import json
import re
from collections import Counter
from pathlib import Path

QUESTION = '이 사고 유형의 기준 과실비율은 차량과 보행자 각각 몇 퍼센트입니까?'


def read_jsonl(path):
    rows = []
    with path.open(encoding='utf-8-sig') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('JSON object required')
                rows.append(row)
            except ValueError as e:
                raise ValueError(f'{path}:{line_no}: {e}') from e
    return rows


def validate(source, qa_dir, split):
    rows = read_jsonl(source)
    valid = read_jsonl(qa_dir / f'{split}_fault_ratio_qa.jsonl')
    excluded = read_jsonl(qa_dir / f'{split}_fault_ratio_excluded.jsonl')
    errors = []
    counts = Counter()
    distribution = Counter()
    reasons = Counter()
    source_ids = Counter(r['video_id'] for r in rows)
    for vid, n in source_ids.items():
        if n > 1:
            errors.append(f'Duplicate source video_id: {vid}')
    labels = {r['video_id']: r for r in rows if r['split'] == split}
    expected = {}
    for vid, r in labels.items():
        o, p = r['original_label'], r['reference_label']
        a, b = o['original_fault_a'], o['original_fault_b']
        eligible = r['eligibility']['fault_qa_eligible'] == 1
        checks = (type(a) is int and type(b) is int and 0 <= a <= 100
                  and 0 <= b <= 100 and a + b == 100
                  and a == p['pdf_fault_a'] and b == p['pdf_fault_b']
                  and o['original_type'] == p['pdf_type'])
        expected[vid] = (a, b, None if eligible and checks else
                         ('not_eligible' if not eligible else 'label_validation_failed'))
    seen_video, seen_qa = Counter(), Counter()
    for is_valid, records in [(True, valid), (False, excluded)]:
        for r in records:
            vid = r.get('video_id')
            seen_video[vid] += 1
            if r.get('split') != split or vid not in labels:
                errors.append(f'Unknown video or wrong split: {vid}')
            pairs = r.get('qa_pairs')
            if not isinstance(pairs, list) or len(pairs) != 1 or not isinstance(pairs[0], dict):
                errors.append(f'Invalid qa_pairs: {vid}')
                continue
            q = pairs[0]
            qid = q.get('qa_id')
            seen_qa[qid] += 1
            if qid != f'{vid}_fault_ratio' or q.get('category') != 'fault_ratio' or q.get('question') != QUESTION:
                errors.append(f'Invalid QA metadata: {vid}')
            if 'answer' not in q:
                errors.append(f'Missing answer: {vid}')
            if vid not in expected:
                continue
            a, b, reason = expected[vid]
            if is_valid != (reason is None):
                errors.append(f'Incorrect inclusion/exclusion: {vid}')
            answer = q.get('answer')
            if is_valid:
                m = re.fullmatch(r'차량 (\d{1,3})%, 보행자 (\d{1,3})%', answer) if isinstance(answer, str) else None
                if not m:
                    errors.append(f'Invalid answer format: {vid}')
                else:
                    car, ped = map(int, m.groups())
                    distribution[(car, ped)] += 1
                    if not (0 <= car <= 100 and 0 <= ped <= 100 and car + ped == 100):
                        errors.append(f'Invalid ratio sum/range: {vid}')
                    if (car, ped) != (b, a):
                        errors.append(f'Original label mismatch: {vid}')
                if 'exclusion_reason' in r:
                    errors.append(f'Unexpected exclusion reason: {vid}')
            else:
                reasons[str(r.get('exclusion_reason'))] += 1
                if answer is not None or r.get('exclusion_reason') != reason:
                    errors.append(f'Invalid excluded QA: {vid}')
    for vid, n in seen_video.items():
        if n > 1:
            errors.append(f'Duplicate video_id across output files: {vid}')
    for qid, n in seen_qa.items():
        if n > 1:
            errors.append(f'Duplicate qa_id: {qid}')
    for vid in sorted(set(labels) - set(seen_video)):
        errors.append(f'Missing video: {vid}')
    expected_valid = sum(reason is None for _, _, reason in expected.values())
    if len(valid) != expected_valid or len(excluded) != len(labels) - expected_valid:
        errors.append('Output count differs from expected source count')
    print(f'[{split}] source={len(labels)}, valid={len(valid)}, excluded={len(excluded)}')
    print(f'Expected valid={expected_valid}, excluded={len(labels)-expected_valid}')
    print('\n[Ratio distribution: vehicle / pedestrian]')
    for (car, ped), n in distribution.most_common():
        print(f'{car:3d}% / {ped:3d}% : {n:4d} ({n / len(valid):.2%})')
    print('\n[Exclusion reasons]')
    for reason, n in reasons.most_common():
        print(f'{reason}: {n}')
    print(f'\n[Validation] {"FAIL" if errors else "PASS"} | errors={len(errors)}')
    for e in errors[:30]:
        print(e)
    return not errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--qa-dir', type=Path, default=Path('data/qa_draft'))
    parser.add_argument('--split', choices=['train', 'validation', 'test'], default='train')
    args = parser.parse_args()
    raise SystemExit(0 if validate(args.source, args.qa_dir, args.split) else 1)
