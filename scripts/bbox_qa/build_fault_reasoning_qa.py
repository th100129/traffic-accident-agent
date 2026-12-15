"""Generate label-grounded fault reasoning QA (Python 3.10+).
Reference: AI Hub 1-56_교통사고 영상 데이터_과실비율 내용 정리.pdf,
pp.15-16. Templates are paraphrases of the class table, not legal opinions.
Only the 32 types observed in eligible TRAIN labels are enabled.
"""
import argparse
import json
from pathlib import Path
from collections import Counter

# type: (place, feature, pedestrian action, vehicle action, pedestrian %, vehicle %, condition)
# Numeric factor tuples checked against TRAIN; condition and ratios checked against PDF.
RULES = {
    133: (7,25,62,24,0,100,'신호등이 없는 직선도로의 횡단보도에서 보행자가 횡단하고 차량이 직진한 사고입니다.'),
    135: (8,26,63,55,70,30,'신호등이 있는 횡단보도에서 차량이 교차로를 통과한 뒤, 보행자가 적색신호에 횡단을 시작해 적색신호에 충돌했고 차량은 녹색 좌회전 신호에 좌회전한 사고입니다.'),
    136: (8,26,63,72,70,30,'신호등이 있는 횡단보도에서 차량이 교차로를 통과한 뒤, 보행자가 적색신호에 횡단을 시작해 적색신호에 충돌했고 차량은 녹색 직진 신호에 직진한 사고입니다.'),
    137: (8,26,63,73,70,30,'신호등이 있는 횡단보도에서 차량이 교차로를 통과한 뒤, 보행자가 적색신호에 횡단을 시작해 적색신호에 충돌했고 차량은 녹색 우회전 신호에 우회전한 사고입니다.'),
    143: (8,26,63,76,40,60,'신호등이 있는 횡단보도에서 차량이 교차로를 통과한 뒤, 보행자가 적색신호에 횡단을 시작해 적색신호에 충돌했고 차량은 적색 우회전 신호에 우회전한 사고입니다.'),
    148: (8,26,65,54,0,100,'신호등이 있는 횡단보도에서 차량이 교차로를 통과한 뒤, 보행자가 녹색신호에 횡단을 시작해 녹색 또는 녹색점멸 신호에 충돌했고 차량은 적색신호에 좌회전한 사고입니다.'),
    149: (8,26,65,52,0,100,'신호등이 있는 횡단보도에서 차량이 교차로를 통과한 뒤, 보행자가 녹색신호에 횡단을 시작해 녹색 또는 녹색점멸 신호에 충돌했고 차량은 적색신호에 직진한 사고입니다.'),
    153: (8,26,66,76,20,80,'신호등이 있는 횡단보도에서 차량이 교차로를 통과한 뒤, 보행자가 녹색 또는 녹색점멸 신호에 횡단을 시작해 적색신호에 충돌했고 차량은 적색 우회전 신호에 우회전한 사고입니다.'),
    154: (8,27,63,53,70,30,'신호등이 있는 횡단보도에서 차량이 교차로를 통과하기 전, 보행자가 적색신호에 횡단을 시작해 적색신호에 충돌했고 차량은 녹색신호에 직진한 사고입니다.'),
    155: (8,27,65,52,0,100,'신호등이 있는 횡단보도에서 차량이 교차로를 통과하기 전, 보행자가 녹색신호에 횡단을 시작해 녹색 또는 녹색점멸 신호에 충돌했고 차량은 적색신호에 직진한 사고입니다.'),
    157: (8,27,68,53,10,90,'신호등이 있는 횡단보도에서 차량이 교차로를 통과하기 전, 보행자가 녹색신호에 횡단을 시작해 적색신호에 충돌했고 차량은 녹색신호에 직진한 사고입니다.'),
    158: (8,27,69,53,20,80,'신호등이 있는 횡단보도에서 차량이 교차로를 통과하기 전, 보행자가 녹색점멸 신호에 횡단을 시작해 적색신호에 충돌했고 차량은 녹색신호에 직진한 사고입니다.'),
    160: (9,28,71,77,10,90,'횡단보도가 없는 대로와 소로의 교차로에서 보행자가 소로를 횡단하고 차량이 소로를 주행한 사고입니다(좌회전과 우회전도 같은 기준).'),
    161: (9,28,72,78,30,70,'횡단보도가 없는 대로와 소로의 교차로에서 보행자가 대로를 횡단하고 차량이 대로를 주행한 사고입니다(좌회전과 우회전도 같은 기준).'),
    162: (9,29,73,79,20,80,'횡단보도가 없는 동일 폭 도로의 교차로에서 보행자가 횡단하고 차량이 교차로를 주행한 사고입니다(좌회전과 우회전도 같은 기준).'),
    163: (9,30,73,24,20,80,'횡단보도와 중앙선이 없는 단일로에서 보행자가 횡단하고 차량이 직진한 사고입니다.'),
    164: (9,31,74,80,0,100,'횡단보도가 없는 곳에서 보행자는 보도로 보행했고 차량은 보도를 침범한 사고입니다.'),
    166: (9,31,76,81,20,80,'횡단보도가 없고 보도와 차도가 구분된 곳에서 보행자가 별다른 이유 없이 보도와 차도 경계로부터 1m 이내의 차도를 보행하고 차량이 차도를 주행한 사고입니다.'),
    167: (9,31,77,81,30,70,'횡단보도가 없고 보도와 차도가 구분된 곳에서 보행자가 별다른 이유 없이 보도와 차도 경계로부터 1m 이상의 차도를 보행하고 차량이 차도를 주행한 사고입니다.'),
    168: (9,31,78,81,40,60,'횡단보도가 없고 보도와 차도가 구분된 곳에서 보행자가 차도에서 놀거나 누워 있는 등 유사한 행동을 하고 차량이 차도를 주행한 사고입니다.'),
    169: (9,32,79,81,0,100,'보도와 차도의 구분이 없는 도로에서 보행자가 차도 가장자리로 보행하고 차량이 차도를 주행한 사고입니다.'),
    170: (9,32,80,81,20,80,'보도와 차도의 구분이 없는 도로에서 보행자가 차도 중앙 부분으로 보행하고 차량이 차도를 주행한 사고입니다.'),
    171: (9,33,81,82,0,100,'보행자 전용도로에서 보행자가 보행하고 차량이 해당 전용도로를 주행한 사고입니다.'),
    172: (9,34,73,24,10,90,'횡단보도가 없고 차도가 아닌 장소에서 보행자가 횡단하고 차량이 직진한 사고입니다.'),
    173: (9,34,82,83,20,80,'차도가 아닌 장소에서 차량이 후진하는 동안 보행자가 차량 뒤쪽 3m 이내에서 횡단한 사고입니다.'),
    174: (9,34,83,83,10,90,'차도가 아닌 장소에서 차량이 후진하는 동안 보행자가 차량 뒤쪽 3m 이상 거리에서 횡단한 사고입니다.'),
    175: (10,25,84,24,20,80,'신호등 없는 횡단보도 부근의 직선도로에서 보행자가 횡단보도 10m 이내에서 횡단하고 차량이 직진한 사고입니다.'),
    177: (11,35,85,84,10,90,'신호등 있는 횡단보도 부근에서 차량이 횡단보도를 통과한 뒤, 보행자가 녹색신호에 횡단보도 10m 이내에서 횡단하고 차량은 적색신호에 직진 또는 좌회전한 사고입니다.'),
    182: (11,35,86,85,50,50,'신호등 있는 횡단보도 부근에서 차량이 횡단보도를 통과한 뒤, 보행자가 적색신호에 횡단보도 10m 이내에서 횡단하고 차량은 황색신호에 직진 또는 좌회전한 사고입니다.'),
    183: (11,35,86,86,50,50,'신호등 있는 횡단보도 부근에서 차량이 횡단보도를 통과한 뒤, 보행자가 적색신호에 횡단보도 10m 이내에서 횡단하고 차량은 녹색신호에 직진 또는 녹색 좌회전 신호에 좌회전한 사고입니다.'),
    184: (11,36,85,24,20,80,'신호등 있는 횡단보도 부근에서 차량이 횡단보도를 통과하기 전, 보행자가 녹색신호에 횡단보도 10m 이내에서 횡단하고 차량이 직진한 사고입니다.'),
    185: (11,36,86,24,40,60,'신호등 있는 횡단보도 부근에서 차량이 횡단보도를 통과하기 전, 보행자가 적색신호에 횡단보도 10m 이내에서 횡단하고 차량이 직진한 사고입니다.'),
}
FIELDS = ('accident_place','accident_place_feature','vehicle_a_progress_info','vehicle_b_progress_info','original_fault_a','original_fault_b')
QUESTION = '이 사고의 기준 과실비율을 판단하는 근거는 무엇입니까?'

def assess(row):
    o, ref, elig = row['original_label'], row['reference_label'], row['eligibility']
    if any(elig.get(k)!=1 for k in ('fault_qa_eligible','factor_qa_eligible','type_qa_eligible')):
        return None, 'not_eligible'
    t = o.get('original_type')
    if type(t) is not int or t != ref.get('pdf_type'):
        return None, 'type_mismatch'
    rule = RULES.get(t)
    if rule is None:
        return None, 'unsupported_type'
    vals = tuple(o.get(k) for k in FIELDS)
    if any(type(v) is not int for v in vals) or vals != rule[:6]:
        return None, 'factor_or_ratio_mismatch'
    a,b=vals[-2:]
    if a+b!=100 or (a,b)!=(ref.get('pdf_fault_a'),ref.get('pdf_fault_b')):
        return None,'reference_ratio_mismatch'
    return f'{rule[6]} 이러한 조건에 해당하는 사고 유형의 기준 과실비율은 차량 {b}%, 보행자 {a}%입니다.', None

def build(source, output, splits):
    rows=[json.loads(line) for line in source.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    ids=[r['video_id'] for r in rows]
    if len(ids)!=len(set(ids)):
        raise ValueError('Duplicate video_id')
    paths=[output/f'{s}_fault_reasoning_{suffix}.jsonl' for s in splits for suffix in ('qa','excluded')]
    if any(p.exists() for p in paths):
        raise FileExistsError('Output already exists. Use a new --output directory or remove old results explicitly.')
    output.mkdir(parents=True,exist_ok=True)
    for split in splits:
        valid,excluded=[],[]
        types=Counter(); reasons=Counter()
        for row in rows:
            if row['split']!=split: continue
            answer,reason=assess(row)
            vid=row['video_id']
            item={'video_id':vid,'split':split,'qa_pairs':[{'qa_id':f'{vid}_fault_reasoning','category':'fault_reasoning','question':QUESTION,'answer':answer}]}
            if reason is None:
                valid.append(item); types[row['original_label']['original_type']]+=1
            else:
                item['exclusion_reason']=reason; excluded.append(item); reasons[reason]+=1
        for suffix,records in [('qa',valid),('excluded',excluded)]:
            with (output/f'{split}_fault_reasoning_{suffix}.jsonl').open('x',encoding='utf-8') as f:
                for record in records: f.write(json.dumps(record,ensure_ascii=False)+'\n')
        print(f'{split}: valid={len(valid)}, excluded={len(excluded)}, covered_types={len(types)}')
        print(f'Exclusion reasons: {dict(reasons)}')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--output',type=Path,default=Path('data/qa_draft'))
    parser.add_argument('--splits',nargs='+',choices=['train','validation','test'],default=['train'])
    args=parser.parse_args()
    build(args.source,args.output,args.splits)
