"""Check saved BBox QA against curated manifests and source ZIPs (Python 3.10+)."""
import argparse
import csv
import json
import os
import io
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CLASSES = {'vehicle':'차량','pedestrian':'보행자','crosswalk':'횡단보도',
           'traffic-sign':'교통표지판','traffic-light-green':'녹색 신호등',
           'traffic-light-red':'적색 신호등','traffic-light-etc':'기타 신호등',
           'two-wheeled-vehicle':'이륜차','bike':'자전거'}
CATEGORIES = {'accident_participant','object_detection','object_count','spatial_relation'}
SIZES = {'train':659,'validation':82,'test':82}

def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)

def require(condition, message):
    if not condition:
        raise ValueError(message)

def inspect_image(blob):
    """Detect the actual format and fully decode PNG/JPEG content."""
    with Image.open(io.BytesIO(blob)) as image:
        require(image.format in {'PNG', 'JPEG'}, 'unsupported_image_format')
        image.load()
        return image.format, image.size


def expected_answer(q, objects, width):
    counts = Counter(o['category'] for o in objects)
    cat = q['category']
    if cat == 'object_detection':
        require(bool(counts) and set(counts) <= set(CLASSES), 'unknown_or_empty_classes')
        return '관찰되는 객체 종류는 ' + ', '.join(CLASSES[k] for k in CLASSES if counts[k]) + '입니다.'
    if cat == 'object_count':
        if q['question'] == '제시된 프레임에서 보행자는 몇 명인가요?':
            require(counts['pedestrian'] > 0, 'no_pedestrian')
            return f"{counts['pedestrian']}명입니다."
        require(q['question'] == '제시된 프레임에서 차량은 몇 대인가요?', 'unknown_count_question')
        require(counts['vehicle'] > 0, 'no_vehicle')
        return f"{counts['vehicle']}대입니다."
    a = [o for o in objects if o['isObjectA'] is True]
    b = [o for o in objects if o['isObjectB'] is True]
    require(len(a)==len(b)==1 and a[0]['category']=='pedestrian' and b[0]['category']=='vehicle', 'invalid_role_pair')
    if cat == 'accident_participant':
        return '보행자와 차량입니다.'
    require(counts['pedestrian']==counts['vehicle']==1, 'ambiguous_visual_reference')
    ax, _, aw, _ = a[0]['bbox']; bx, _, bw, _ = b[0]['bbox']
    require(abs(ax+aw/2-bx-bw/2) >= width*0.05, 'small_center_gap')
    if ax+aw <= bx:
        return '차량의 화면상 왼쪽에 위치합니다.'
    require(bx+bw <= ax, 'horizontal_overlap')
    return '차량의 화면상 오른쪽에 위치합니다.'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=os.environ.get('DATA_DIR'))
    p.add_argument('--raw-dir',type=Path,default=os.environ.get('RAW_DIR'))
    p.add_argument('--output-dir',type=Path,default=ROOT/'data'/'qa_draft'/'bbox_v2')
    p.add_argument('--split',choices=SIZES,default='train')
    args=p.parse_args()
    if args.data_dir is None or args.raw_dir is None:
        p.error('Set DATA_DIR and RAW_DIR or pass --data-dir and --raw-dir')
    split=args.split
    manifest={}
    for r in csv_rows(args.data_dir/f'{split}_manifest.csv'):
        require(r['video_id'] not in manifest and r['retained']=='1' and r['final_split']==split,'invalid_manifest')
        manifest[r['video_id']]=r
    require(len(manifest)==SIZES[split],'manifest_size')
    with (args.output_dir/f'{split}_bbox_qa.jsonl').open(encoding='utf-8-sig') as f:
        records=[json.loads(line) for line in f if line.strip()]
    needed=set()
    for rec in records:
        for q in rec['qa_pairs']:
            ev=q.get('evidence')
            if q.get('is_valid') is True and isinstance(ev,dict):
                needed.add((rec['video_id'],str(ev['frame_number']),ev['label_zip_path'],ev['label_file']))
    selected={}
    for r in csv_rows(args.data_dir/f'{split}_bbox_manifest.csv'):
        key=(r['video_id'],r['frame_number'],r['label_zip_path'],r['label_file'])
        if key in needed and r['bbox_qa_eligible']=='1' and r['status']=='PASS' and r['final_split']==split:
            require(key not in selected,'duplicate_evidence_manifest_row')
            selected[key]=r
    seen_v=set(); seen_q=set(); valid=Counter(); invalid=Counter(); errors=[]
    answers=defaultdict(Counter); checked_images={}; image_formats=Counter()
    with ExitStack() as stack:
        cache={}
        def get_zip(rel):
            path=args.raw_dir/rel
            if path not in cache:
                cache[path]=stack.enter_context(zipfile.ZipFile(path))
            return cache[path]
        for rec in records:
            vid=rec['video_id']
            try:
                require(vid in manifest and vid not in seen_v,'unknown_or_duplicate_video')
                seen_v.add(vid)
                require(rec['split']==split and rec['group_id']==manifest[vid]['group_id'],'split_or_group_mismatch')
                require(PurePosixPath(rec['video_path']).name==manifest[vid]['source_file'],'video_path_mismatch')
                require(Counter(q['category'] for q in rec['qa_pairs']) == Counter({'accident_participant':1, 'object_detection':1, 'object_count':2, 'spatial_relation':1}), 'category_set_mismatch')
            except (ValueError,KeyError,TypeError) as e:
                errors.append({'id':vid,'error':str(e)}); continue
            for q in rec['qa_pairs']:
                qid=q.get('qa_id','?'); cat=q['category']
                try:
                    index = 1
                    if cat == 'object_count':
                        question = q['question']
                        require(question in ('제시된 프레임에서 보행자는 몇 명인가요?', '제시된 프레임에서 차량은 몇 대인가요?'), 'unknown_count_question')
                        index = 2 if question == '제시된 프레임에서 차량은 몇 대인가요?' else 1
                    require(qid==f'{vid}_{cat}_{index:02d}' and qid not in seen_q,'invalid_or_duplicate_qa_id')
                    seen_q.add(qid)
                    require(q['source']==['bbox'] and q['input_type']==('video' if cat=='accident_participant' else 'frame'),'source_or_input_type')
                    require(type(q['is_valid']) is bool,'invalid_validity_type')
                    if not q['is_valid']:
                        invalid[cat]+=1
                        require(q['answer'] is None and q['evidence'] is None and bool(q.get('exclusion_reason')),'invalid_null_record')
                        continue
                    valid[cat]+=1
                    require(isinstance(q['answer'],str) and bool(q['answer'].strip()),'empty_answer')
                    ev=q['evidence']; key=(vid,str(ev['frame_number']),ev['label_zip_path'],ev['label_file'])
                    require(key in selected,'evidence_not_eligible')
                    r=selected[key]
                    require(r['group_id']==rec['group_id'] and ev['image_zip_path']==r['source_zip_path'] and ev['image_file']==r['source_file'],'evidence_manifest_mismatch')
                    data=json.loads(get_zip(ev['label_zip_path']).read(ev['label_file']).decode('utf-8-sig'))
                    require(Path(data['video_file_name']).stem==vid and int(data['sequence_frame_number'])==ev['frame_number'] and data['file_name']==PurePosixPath(ev['image_file']).name,'label_identity_mismatch')
                    require(len(data['objects'])==int(r['objects']),'object_count_manifest_mismatch')
                    require(q['answer']==expected_answer(q,data['objects'],int(data['width'])),'answer_mismatch')
                    ikey=(ev['image_zip_path'],ev['image_file'])
                    if ikey not in checked_images:
                        fmt, size = inspect_image(get_zip(ikey[0]).read(ikey[1]))
                        checked_images[ikey] = size
                        image_formats[fmt] += 1
                    require(checked_images[ikey]==(int(data['width']),int(data['height'])),'image_dimensions_mismatch')
                    answers[cat][q['answer']]+=1
                    if cat == 'object_count':
                        answers['count_pedestrian' if index == 1 else 'count_vehicle'][q['answer']] += 1
                except (ValueError,KeyError,TypeError,OSError,zipfile.BadZipFile,RuntimeError) as e:
                    errors.append({'id':qid,'error':str(e)})
    if seen_v!=set(manifest): errors.append({'id':'dataset','error':'missing_video_records'})
    report={'split':split,'videos':len(records),'qa_valid':sum(valid.values()),'qa_invalid':sum(invalid.values()),'unique_images_decoded':len(checked_images),'image_formats':dict(image_formats),'error_count':len(errors),'errors':errors,'answer_distribution':{k:dict(v) for k,v in answers.items()}}
    dest=args.output_dir/f'{split}_bbox_qa_validation.json'
    dest.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('answer_distribution','errors')},ensure_ascii=False,indent=2))
    print('Spatial answers:', dict(answers['spatial_relation']))
    print('Pedestrian count answers:', answers['count_pedestrian'].most_common(10))
    print('Vehicle count answers:', answers['count_vehicle'].most_common(10))
    print('First errors:',errors[:10]); print('Saved:',dest)
    if errors: raise SystemExit(1)

if __name__=='__main__': main()
