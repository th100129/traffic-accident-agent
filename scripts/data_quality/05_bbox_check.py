"""Read-only AI Hub image annotation geometry audit (XYWH)."""
import argparse
import csv
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from PIL import Image
from tqdm import tqdm

CATEGORIES = {'횡단보도(신호등없음)', '횡단보도(신호등없음)부근', '횡단보도(신호등있음)', '횡단보도(신호등있음)부근', '횡단보도없음'}

def norm(s):
    return PurePosixPath(s.replace('\\', '/'))

def key(s):
    p = norm(s)
    return p.parent.name.casefold(), p.stem.casefold()

def numeric(v):
    return type(v) in (int, float) and math.isfinite(v)

def writer(path, fields):
    f = path.open('w', encoding='utf-8-sig', newline='')
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    return f, w

def save(path, fields, rows):
    f, w = writer(path, fields)
    with f:
        w.writerows(rows)

def inspect(data, size):
    issues = []
    counts = Counter()
    classes = Counter()
    def add(code, severity, index='', detail=''):
        issues.append((code, severity, index, str(detail)))
    if not isinstance(data, dict):
        add('INVALID_JSON_STRUCTURE', 'ERROR')
        return issues, counts, classes
    W, H = data.get('width'), data.get('height')
    valid_size = type(W) is int and type(H) is int and W > 0 and H > 0
    if not valid_size:
        add('INVALID_LABEL_SIZE', 'ERROR', detail=(W,H))
    if size is not None and (W,H) != size:
        add('IMAGE_SIZE_MISMATCH', 'ERROR', detail=f'label={W}x{H}, image={size}')
    if size is not None:
        W,H = size
    elif not valid_size:
        W,H = None,None
    objects = data.get('objects')
    if not isinstance(objects, list):
        add('INVALID_OBJECTS', 'ERROR')
        return issues, counts, classes
    if not objects:
        counts['empty_object_images'] += 1
    seen = set()
    for i,obj in enumerate(objects):
        counts['objects'] += 1
        start = len(issues)
        if not isinstance(obj, dict):
            add('INVALID_OBJECT', 'ERROR', i)
        else:
            cls = obj.get('category')
            if not isinstance(cls, str) or not cls.strip():
                add('MISSING_CATEGORY', 'ERROR', i)
            else:
                classes[cls] += 1
            bbox = obj.get('bbox')
            if not isinstance(bbox,list) or len(bbox) != 4 or not all(numeric(v) for v in bbox):
                add('INVALID_BBOX', 'ERROR', i, bbox)
            else:
                x,y,w,h = bbox
                if w <= 0 or h <= 0:
                    add('NONPOSITIVE_SIZE', 'ERROR', i, bbox)
                if x < 0 or y < 0 or (W is not None and (x+w > W or y+h > H or x >= W or y >= H)):
                    add('OUT_OF_BOUNDS', 'ERROR', i, bbox)
                sig = (str(cls),tuple(bbox))
                if sig in seen:
                    add('DUPLICATE_GEOMETRY', 'REVIEW', i, bbox)
                seen.add(sig)
            for flag in ('isObjectA','isObjectB','isObjectOthers','isOtherObjects'):
                if flag in obj and type(obj[flag]) is not bool:
                    add('INVALID_FLAG_TYPE','REVIEW',i,flag)
            if obj.get('isObjectA') is True:
                counts['object_a_true'] += 1
            if obj.get('isObjectB') is True:
                counts['object_b_true'] += 1
            if obj.get('isObjectA') is True and obj.get('isObjectB') is True:
                add('A_AND_B_TRUE','REVIEW',i)
            if 'isOtherObjects' not in obj and 'isObjectOthers' not in obj:
                add('MISSING_OTHER_FLAG','REVIEW',i)
            if 'isOtherObjects' in obj and 'isObjectOthers' in obj and obj['isOtherObjects'] != obj['isObjectOthers']:
                add('OTHER_FLAG_CONFLICT','REVIEW',i)
        if any(s == 'ERROR' for _,s,_,_ in issues[start:]):
            counts['error_objects'] += 1
        elif len(issues) > start:
            counts['review_objects'] += 1
        else:
            counts['pass_objects'] += 1
    return issues,counts,classes

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root',type=Path,required=True)
    args=ap.parse_args()
    root=args.data_root.resolve()
    if not root.is_dir(): raise FileNotFoundError(root)
    out=root.parent/'data_quality_reports'/'bbox'; out.mkdir(parents=True,exist_ok=True)
    archives={}
    for p in root.rglob('*.zip'):
        if p.name.startswith(('TL_','VL_','TS_','VS_')) and '_차대보행자_' in p.name and p.stem.split('_')[-1] in CATEGORIES:
            if p.name in archives: raise RuntimeError(f'Duplicate ZIP: {p.name}')
            archives[p.name]=p
    labels={n:p for n,p in archives.items() if n.startswith(('TL_','VL_')) and '_이미지_' in n}
    if not labels: raise RuntimeError('No target image label ZIPs')
    overall=Counter(); by_group=defaultdict(Counter); class_counts=Counter(); archive_errors=[]
    fields=['split','category','source_zip','source_file','label_zip','label_file','video_id','frame_number']
    f1,w1=writer(out/'bbox_image_results.csv',fields+['status','width','height','actual_width','actual_height','objects','error_objects','review_objects','issue_count'])
    f2,w2=writer(out/'bbox_issues.csv',fields+['issue_type','severity','object_index','detail'])
    with f1,f2:
        for name,path in sorted(labels.items()):
            split='train' if name.startswith('T') else 'validation'; category=path.stem.split('_')[-1]; source_name=name[0]+'S'+name[2:]
            stats=by_group[split,category]
            try:
                with zipfile.ZipFile(path) as lz, zipfile.ZipFile(archives[source_name]) as sz:
                    index=defaultdict(list)
                    for i in sz.infolist():
                        if not i.is_dir() and norm(i.filename).suffix.lower() in {'.png','.jpg','.jpeg'}: index[key(i.filename)].append(i)
                    matched=set()
                    entries=[i for i in lz.infolist() if not i.is_dir() and norm(i.filename).suffix.lower()=='.json']
                    label_keys=Counter(key(i.filename) for i in entries)
                    for li in tqdm(entries,desc=f'{split} {category}',unit='image'):
                        stats['images']+=1
                        base=dict(split=split,category=category,source_zip=source_name,source_file='',label_zip=name,label_file=li.filename,video_id='',frame_number='')
                        size=None; data={}; issues=[]; oc=Counter(); cc=Counter()
                        candidates=index.get(key(li.filename),[])
                        if len(candidates)!=1 or label_keys[key(li.filename)]!=1:
                            issues.append(('SOURCE_LABEL_MATCH_ERROR','ERROR','',f'sources={len(candidates)}, labels={label_keys[key(li.filename)]}'))
                        else:
                            si=candidates[0]; matched.add(key(li.filename)); base['source_file']=si.filename
                            try:
                                # Read image header, no pixel decoding or extraction.
                                with sz.open(si) as stream, Image.open(stream) as im: size=im.size
                            except Exception as e: issues.append(('IMAGE_HEADER_ERROR','ERROR','',str(e)))
                        try:
                            with lz.open(li) as stream: data=json.load(stream)
                            if isinstance(data,dict):
                                base.update(video_id=data.get('video_file_name',''),frame_number=data.get('sequence_frame_number',''))
                            new,oc,cc=inspect(data,size); issues.extend(new)
                        except Exception as e: issues.append(('LABEL_READ_ERROR','ERROR','',str(e)))
                        status='ERROR' if any(s=='ERROR' for _,s,_,_ in issues) else 'REVIEW' if issues else 'PASS'
                        stats[status+'_images']+=1; stats.update(oc)
                        class_counts.update(cc)
                        for code,severity,i,detail in issues:
                            stats['issue_'+code]+=1
                            w2.writerow(dict(base,issue_type=code,severity=severity,object_index=i,detail=detail))
                        d=data if isinstance(data,dict) else {}
                        w1.writerow(dict(base,status=status,width=d.get('width',''),height=d.get('height',''),actual_width=size[0] if size else '',actual_height=size[1] if size else '',objects=oc['objects'],error_objects=oc['error_objects'],review_objects=oc['review_objects'],issue_count=len(issues)))
                    stats['unmatched_source_files']+=sum(len(v) for k,v in index.items() if k not in matched)
            except Exception as e:
                archive_errors.append(dict(label_zip=name,error=f'{type(e).__name__}: {e}'))
    for counts in by_group.values(): overall.update(counts)
    overall['archive_errors']=len(archive_errors)
    save(out/'bbox_summary.csv',['metric','count'],[dict(metric=k,count=v) for k,v in sorted(overall.items())])
    save(out/'bbox_group_summary.csv',['split','category','metric','count'],[dict(split=s,category=c,metric=k,count=v) for (s,c),counts in sorted(by_group.items()) for k,v in sorted(counts.items())])
    save(out/'bbox_categories.csv',['category','count'],[dict(category=k,count=v) for k,v in class_counts.most_common()])
    save(out/'bbox_archive_errors.csv',['label_zip','error'],archive_errors)
    # Audit alternate video label keys documented by AI Hub; never merge aliases automatically.
    aliases=('accident_negligence_rate','accidental_negligence_rateA','accidental_negligence_rateB','accident_negligence_rateA','accident_negligence_rateB','traffic_accident_type','accident_type')
    alias_stats=Counter(); alias_rows=[]
    for name,path in sorted(archives.items()):
        if not name.startswith(('TL_','VL_')) or '_영상_' not in name: continue
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if info.is_dir() or norm(info.filename).suffix.lower()!='.json': continue
                try:
                    with z.open(info) as f: v=json.load(f)['video']
                    alias_stats['videos']+=1
                    row=dict(label_zip=name,label_file=info.filename)
                    for field in aliases:
                        val=v.get(field)
                        row[field]=json.dumps(val,ensure_ascii=False) if field in v else 'KEY_NOT_FOUND'
                        if field in v and val is not None and val!='': alias_stats[field]+=1
                    if 'accident_negligence_rate' not in v and any(numeric(v.get(f)) for f in aliases[1:5]): alias_stats['missing_old_rate_with_numeric_alternate']+=1
                    if 'traffic_accident_type' not in v and numeric(v.get('accident_type')): alias_stats['missing_old_type_with_numeric_alternate']+=1
                    alias_rows.append(row)
                except Exception as e:
                    alias_stats['errors']+=1
                    print(f'Video alias read error: {name}/{info.filename}: {e}')
    save(out/'video_field_alias_audit.csv',['label_zip','label_file',*aliases],alias_rows)
    save(out/'video_field_alias_summary.csv',['metric','count'],[dict(metric=k,count=alias_stats[k]) for k in ['videos',*aliases,'missing_old_rate_with_numeric_alternate','missing_old_type_with_numeric_alternate','errors']])
    print('\n=== BBox audit ===')
    for k in sorted(set(overall)|{'PASS_images','REVIEW_images','ERROR_images','empty_object_images','objects','error_objects','review_objects','pass_objects','unmatched_source_files'}): print(f'{k:40} | {overall[k]:,}')
    print('\n=== Video field alias audit ===')
    for k in ['videos',*aliases,'missing_old_rate_with_numeric_alternate','missing_old_type_with_numeric_alternate','errors']: print(f'{k:45} | {alias_stats[k]:,}')
    print(f'Reports: {out}\nRead-only audit. No source changes.')

if __name__=='__main__': main()
