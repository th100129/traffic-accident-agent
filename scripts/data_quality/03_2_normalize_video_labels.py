"""Normalize video label aliases from existing audit CSVs, without modifying source.
Legacy single fault percentages retain unknown party semantics.
PDF values remain independent reference values, never replacements.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

TYPE_KEYS = ('traffic_accident_type', 'accident_type')
A_KEYS = ('accident_negligence_rateA', 'accidental_negligence_rateA')
B_KEYS = ('accident_negligence_rateB', 'accidental_negligence_rateB')
LEGACY = 'accident_negligence_rate'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def identity(row):
    return row['label_zip'], row['label_file'].replace('\\', '/')


def index_unique(rows):
    result = {}
    for row in rows:
        key = identity(row)
        if key in result:
            raise ValueError(f'Duplicate label identity: {key}')
        result[key] = row
    return result


def decode(raw):
    if raw in (None, '', 'KEY_NOT_FOUND'):
        return None
    return json.loads(raw)


def valid_rate(v):
    return type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 100


def valid_type(v):
    return type(v) is int and 0 <= v <= 433


def pick(values, keys, validator):
    present = [(k, values[k]) for k in keys if values[k] is not None]
    if not present:
        return None, '', 'MISSING'
    source = '|'.join(k for k, _ in present)
    if not all(validator(v) for _, v in present):
        return None, source, 'INVALID'
    if any(v != present[0][1] for _, v in present):
        return None, source, 'ALIAS_CONFLICT'
    return present[0][1], source, 'OK'


def audit(alias, ref):
    values = {k: decode(alias[k]) for k in (*TYPE_KEYS, *A_KEYS, *B_KEYS, LEGACY)}
    typ, typ_src, typ_status = pick(values, TYPE_KEYS, valid_type)
    a, a_src, a_status = pick(values, A_KEYS, valid_rate)
    b, b_src, b_status = pick(values, B_KEYS, valid_rate)
    legacy = values[LEGACY]
    if a_status == b_status == 'OK':
        pair_status = 'VALID_PAIR' if math.isclose(a+b, 100, rel_tol=0, abs_tol=1e-6) else 'SUM_NOT_100'
    elif a_status in ('INVALID', 'ALIAS_CONFLICT') or b_status in ('INVALID', 'ALIAS_CONFLICT'):
        pair_status = 'INVALID_OR_CONFLICT'
    elif a_status == b_status == 'MISSING':
        pair_status = 'LEGACY_PARTY_UNKNOWN' if valid_rate(legacy) else 'MISSING_OR_INVALID'
    else:
        pair_status = 'PARTIAL_PAIR'
    legacy_status = ('MISSING' if legacy is None else 'VALID' if valid_rate(legacy) else 'INVALID')
    if legacy_status == 'VALID' and pair_status == 'VALID_PAIR':
        legacy_status = ('MATCH_BOTH' if legacy == a == b else 'MATCH_A' if legacy == a else 'MATCH_B' if legacy == b else 'CONFLICT_WITH_PAIR')
    pdf_type = pdf_a = pdf_b = None
    type_cmp = pair_cmp = legacy_cmp = 'NOT_COMPARABLE'
    if ref['mapping_status'] == 'MATCHED':
        pdf_type, pdf_a, pdf_b = (int(ref[k]) for k in ('pdf_type', 'pdf_fault_a', 'pdf_fault_b'))
        if typ_status == 'OK':
            type_cmp = 'MATCH' if typ == pdf_type else 'MISMATCH'
        if pair_status == 'VALID_PAIR':
            pair_cmp = 'MATCH' if a == pdf_a and b == pdf_b else 'MISMATCH'
        if valid_rate(legacy):
            legacy_cmp = ('MATCH_BOTH' if legacy == pdf_a == pdf_b else 'MATCH_A_ONLY' if legacy == pdf_a else 'MATCH_B_ONLY' if legacy == pdf_b else 'MATCH_NEITHER')
    scope = ('IN_SCOPE' if 133 <= typ <= 185 else 'OUT_OF_SCOPE' ) if typ_status == 'OK' else typ_status
    issues = []
    if scope != 'IN_SCOPE': issues.append('TYPE_'+scope)
    if type_cmp != 'MATCH': issues.append('PDF_TYPE_'+type_cmp)
    if pair_status != 'VALID_PAIR': issues.append(pair_status)
    if pair_cmp == 'MISMATCH': issues.append('PDF_PAIR_MISMATCH')
    if legacy_status in ('INVALID', 'CONFLICT_WITH_PAIR'): issues.append('LEGACY_'+legacy_status)
    if legacy_cmp == 'MATCH_NEITHER': issues.append('PDF_LEGACY_MISMATCH')
    if ref['category_check'] != 'MATCH': issues.append('CATEGORY_'+ref['category_check'])
    # Conservative task eligibility: source pair structurally valid, no known
    # conflict with reference type/pair/category, integrity passed. Not ground truth.
    eligible = (ref['integrity_excluded'] == '0' and scope == 'IN_SCOPE' and
                type_cmp == 'MATCH' and pair_status == 'VALID_PAIR' and pair_cmp == 'MATCH' and
                ref['category_check'] == 'MATCH' and legacy_status not in ('INVALID','CONFLICT_WITH_PAIR'))
    row = {k: ref[k] for k in ('split','category','label_zip','label_file','video_id','integrity_excluded',
           'accident_place','accident_place_feature','vehicle_a_progress_info','vehicle_b_progress_info','mapping_status','category_check')}
    row.update(original_type=typ, type_source=typ_src, type_status=typ_status, type_scope=scope,
               original_fault_a=a, original_fault_b=b, fault_a_source=a_src, fault_b_source=b_src,
               fault_a_status=a_status, fault_b_status=b_status, pair_status=pair_status,
               legacy_fault_unknown_party=legacy, legacy_status=legacy_status,
               pdf_type=pdf_type, pdf_fault_a=pdf_a, pdf_fault_b=pdf_b,
               type_comparison=type_cmp, pair_comparison=pair_cmp, legacy_comparison=legacy_cmp,
               conservative_fault_qa_candidate=int(eligible), review_reasons=';'.join(issues))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    args = p.parse_args()
    reports = args.data_root.resolve().parent / 'data_quality_reports'
    aliases = index_unique(read_csv(reports/'bbox'/'video_field_alias_audit.csv'))
    refs = index_unique(read_csv(reports/'label_consistency'/'label_consistency_results.csv'))
    if not aliases or aliases.keys() != refs.keys():
        raise ValueError(f'CSV coverage mismatch: aliases={len(aliases)}, reference={len(refs)}, alias_only={len(aliases.keys()-refs.keys())}, ref_only={len(refs.keys()-aliases.keys())}')
    rows = [audit(aliases[key], ref) for key,ref in refs.items()]
    out = reports/'normalized_labels'
    out.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    write_csv(out/'normalized_video_labels.csv', rows, fields)
    write_csv(out/'label_review_required.csv', [r for r in rows if r['review_reasons']], fields)
    summary = []
    for scope, subset in [('all',rows),('integrity_pass',[r for r in rows if r['integrity_excluded']=='0'])]:
        print(f'\n=== {scope}: {len(subset)} videos ===')
        counts = Counter({('total','VIDEOS'):len(subset)})
        for r in subset:
            for f in ('type_status','type_scope','pair_status','legacy_status','type_comparison','pair_comparison','legacy_comparison','conservative_fault_qa_candidate'):
                counts[(f,str(r[f]))]+=1
        for (metric,status),count in sorted(counts.items()):
            print(f'{metric:34} | {status:24} | {count:4}')
            summary.append(dict(scope=scope,metric=metric,status=status,count=count))
    write_csv(out/'normalization_summary.csv',summary,['scope','metric','status','count'])
    print(f'\nReports: {out}\nSource labels unchanged. Legacy single ratios not assigned to either party.')

if __name__ == '__main__':
    main()
