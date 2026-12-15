import argparse
import json
from pathlib import Path


def build(source, output, splits):
    rows = [json.loads(line) for line in source.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    ids = [row['video_id'] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate video_id in refined labels')
    output.mkdir(parents=True, exist_ok=True)
    for split in splits:
        valid, excluded = [], []
        for row in rows:
            if row['split'] != split:
                continue
            original = row['original_label']
            reference = row['reference_label']
            a, b = original['original_fault_a'], original['original_fault_b']
            eligible = row['eligibility']['fault_qa_eligible'] == 1
            checks = (type(a) is int and type(b) is int and 0 <= a <= 100 and 0 <= b <= 100 and a + b == 100 and a == reference['pdf_fault_a'] and b == reference['pdf_fault_b'] and original['original_type'] == reference['pdf_type'])
            usable = eligible and checks
            qa = {'qa_id': f"{row['video_id']}_fault_ratio", 'category': 'fault_ratio', 'question': '이 사고 유형의 기준 과실비율은 차량과 보행자 각각 몇 퍼센트입니까?', 'answer': f'차량 {b}%, 보행자 {a}%' if usable else None}
            item = {'video_id': row['video_id'], 'split': split, 'qa_pairs': [qa]}
            if usable:
                valid.append(item)
            else:
                item['exclusion_reason'] = 'not_eligible' if not eligible else 'label_validation_failed'
                excluded.append(item)
        for suffix, records in [('qa', valid), ('excluded', excluded)]:
            path = output / f'{split}_fault_ratio_{suffix}.jsonl'
            with path.open('x', encoding='utf-8') as f:
                for record in records:
                    f.write(json.dumps(record, ensure_ascii=False) + '\n')
        print(f'{split}: valid={len(valid)}, excluded={len(excluded)}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, default=Path('qa_draft'))
    parser.add_argument('--splits', nargs='+', choices=['train', 'validation', 'test'], default=['train'])
    args = parser.parse_args()
    build(args.source, args.output, args.splits)
