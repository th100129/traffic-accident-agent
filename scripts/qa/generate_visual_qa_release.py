"""Frozen Visual QA release generator. Only local files, no model or network.
Run from the repository root. is_valid records rule validity only.
"""
import argparse, csv, hashlib, io, json, re, struct, sys, uuid, zipfile
from pathlib import Path
from contextlib import ExitStack
from collections import Counter, defaultdict
from statistics import median
from difflib import SequenceMatcher

import cv2
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'scripts/qa/generate_label_qa.py').is_file())
DATA = ROOT.parent/'data'
CUR = DATA/'curated_balanced/curated_balanced'
LEGACY = ROOT/'outputs/train_rules'
sys.path[:0] = [str(ROOT/'scripts/qa'),str(ROOT/'scripts/bbox_qa')]
import build_bbox_qa_v2 as bbox
import generate_label_qa as label
import generate_visual_qa as visual

SIZES = {'train':659,'validation':82,'test':82}
TRAIN_HASH = '5361fa4a3233aa91c0395a388860be1aef2459ed61cde094e01d46d2c1cd39cd'

def require(ok,msg):
    if not ok: raise ValueError(msg)

def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def atoms(data):
    i=0
    while i+8<=len(data):
        n,tag=struct.unpack_from('>I4s',data,i)
        require(8<=n<=len(data)-i,'mp4 box')
        yield tag,data[i+8:i+n]
        i+=n

def clock(video):
    for tag,track in atoms(dict(atoms(video))[b'moov']):
        if tag!=b'trak': continue
        media=dict(atoms(dict(atoms(track))[b'mdia']))
        if media[b'hdlr'][8:12]!=b'vide': continue
        hdr=media[b'mdhd']
        scale=struct.unpack_from('>I',hdr,20 if hdr[0] else 12)[0]
        st=dict(atoms(dict(atoms(media[b'minf']))[b'stbl']))
        entries=list(struct.iter_unpack('>II',st[b'stts'][8:]))
        count=sum(n for n,_ in entries)
        require(len(entries)==1 and entries[0][1]>0 and scale>0 and count>0 and
            struct.unpack_from('>I',st[b'stsz'],8)[0]==count,'variable or inconsistent timestamps')
        return [count,scale/entries[0][1],b'ctts' in st]
    raise ValueError('no video track')

def scan(dest,split,m,labels_by_id):
    raw=next(DATA.glob('095.*/01.*'))
    states={v:bbox.new_state() for v in m}
    tracks=defaultdict(dict)
    issues=defaultdict(set)
    sizes={}
    with ExitStack() as stack:
        cache={}
        def archive(name):
            p=(raw/name).resolve()
            require(p.is_relative_to(raw.resolve()),'archive path')
            if p not in cache: cache[p]=stack.enter_context(zipfile.ZipFile(p))
            return cache[p]
        for r in rows(CUR/f'{split}_bbox_manifest.csv'):
            v=r['video_id']
            require(r['final_split']==split and r['group_id']==m[v]['group_id'],'bbox join')
            if r['bbox_qa_eligible']!='1' or r['status']!='PASS':continue
            try:
                frame=json.loads(archive(r['label_zip_path']).read(r['label_file']).decode('utf-8-sig'))
                objs,w=bbox.validate_frame(frame,r)
                bbox.analyze_frame(states[v],r,objs,w)
                n=int(r['frame_number'])
                require(n>=1 and n not in tracks[v],'frame index')
                shape=[w,int(r['height'])]
                require(sizes.setdefault(v,shape)==shape,'resolution')
                ab=[]
                for role,cat in [('A','pedestrian'),('B','vehicle')]:
                    found=[o for o in objs if o['isObject'+role]]
                    require(len(found)<=1 and all(o['category']==cat and not o['isObjectOthers'] for o in found),'ambiguous role')
                    ab.append(found[0]['bbox'] if found else None)
                tracks[v][n]=ab
            except (ValueError,KeyError,TypeError,zipfile.BadZipFile) as e:
                issues[v].add(str(e)[:64])
        print('frames',sum(map(len,tracks.values())),len(tracks),'errors',len(issues),flush=True)
        with dest.open('x',encoding='utf8') as f:
            for v,r in m.items():
                meta=json.loads(archive(r['label_zip_path']).read(r['label_file']).decode('utf-8-sig'))['video']
                lab=labels_by_id[v]
                if meta['video_name']!=v or any(str(meta[k])!=str(lab['original_label'][k]) or
                        str(meta[k])!=r[k] for k in ('accident_place','accident_place_feature','vehicle_a_progress_info','vehicle_b_progress_info')):
                    issues[v].add('raw_label_conflict')
                z=archive(r['source_zip_path'])
                member,=[s for s in z.namelist() if Path(s).name==r['source_file']]
                video=z.read(member)
                try:
                    timing=clock(video)
                    require(max(tracks[v],default=0)<=timing[0],'timestamp range')
                except (ValueError,KeyError,struct.error) as e:
                    timing=None
                    issues[v].add('timing:'+str(e))
                rec=dict(video_id=v,group_id=r['group_id'],timing=timing,view=meta['video_point_of_view'],
                    video_sha256=hashlib.sha256(video).hexdigest(),size=sizes.get(v),frames=tracks[v],
                    errors=sorted(issues[v]),bbox_qa=bbox.build_record(r,states[v],'videos',split)['qa_pairs'])
                print(json.dumps(rec,ensure_ascii=False),file=f)
    print('issues',Counter(y for x in issues.values() for y in x))

# EXP-13: conservative screen-space evidence.
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def clean(text):
    return re.sub(r'[^가-힣a-z0-9]','',text.lower())

def motion(x):
    # Only triples of closely spaced annotations, never interpolate missing boxes.
    w,h=x['size']
    points=[]
    for key,(a,b) in x['frames'].items():
        if not a: continue
        left,top,width,height=a
        gap=None
        if b:
            bx,by,bw,bh=b
            gap=max(left-bx-bw,bx-left-width,0)/w
            if min(top+height,by+bh)<=max(top,by): gap=None
        points.append((int(key),(left+width/2)/w,(top+height)/h,height/h,gap))
    points.sort()
    windows=[]
    for i in range(len(points)-2):
        a,b,c=points[i:i+3]
        if c[0]-a[0]>4 or max(abs(t[1]-b[1]) for t in (a,c))>.06: continue
        if min(t[3] for t in (a,b,c))<.025: continue
        if max(t[3] for t in (a,b,c))>1.4*min(t[3] for t in (a,b,c)): continue
        windows.append((a,b,c))
    return windows

def zone(x):
    return '왼쪽' if x<1/3 else '오른쪽' if x>2/3 else '중앙'

def action(code):
    if code in range(62,74) or code in range(82,87): return '도로를 횡단하는'
    if code in (75,76,77,79,80): return '차도를 걷는'
    if code in (74,81): return '보행 공간을 걷는'
    return None

def vehicle(code):
    if code in (24,52,53,72,74,85):return '차량 직진'
    if code in (54,55,56):return '차량 좌회전'
    if code in (73,75,76):return '차량 우회전'
    return {77:'차량의 소로 주행',78:'차량의 대로 주행',79:'차량의 교차로 주행',
            80:'차량의 보도 침범',81:'차량의 차도 주행',82:'차량의 보행자 전용도로 주행',
            83:'차량 후진'}.get(code)

def evidence(x,*windows):
    return [dict(frame=p[0],sec=round((p[0]-1)/x['timing'][1],4),
                 boxes=x['frames'][str(p[0])]) for win in windows for p in win]

def propose(cat,x,lab):
    if cat=='collision_time':return None,[],'no_verified_first_contact'
    if x['errors']:return None,[],x['errors'][0]
    if not x['frames']:return None,[],'no_bbox'
    if not lab['eligibility']['factor_qa_eligible']:return None,[],'label_ineligible'
    code=lab['original_label']['vehicle_a_progress_info']
    act=action(code)
    if not act:return None,[],'ambiguous_action'
    windows=motion(x)
    if not windows:return None,[],'no_stable_pedestrian'
    if cat=='risk_factor':
        if code in (74,81):return None,[],'no_specific_road_risk'
        if x['view']==1:
            # A screen location is not a metric distance or proof of the ego path.
            for win in windows:
                if all(.33<=p[1]<=.67 and p[2]>=.55 and p[3]>=.12 for p in win):
                    return (f'{act} 보행자가 {win[0][0]}~{win[-1][0]}번 구간의 주석 프레임에서 '
                            '화면 가로 중앙부에 보이며, 보행자 표시 영역이 화면 아래쪽 절반까지 이어집니다.',evidence(x,win),None)
        elif x['view']==3:
            for win in windows:
                if all(p[4] is not None and p[4]<=.04 for p in win):
                    return (
                            f'{act} 보행자와 사고 관련 차량의 표시 영역이 {win[0][0]}~{win[-1][0]}번 구간의 주석 프레임에서 '
                            '세로로 일부 겹치며 가로 간격은 화면 폭의 4% 이내입니다.',evidence(x,win),None)
        return None,[],'no_sustained_position_risk'
    first=windows[0]
    later=[w for w in windows if w[0][0]-first[2][0]>=8]
    if not later:return None,[],'insufficient_time_span'
    a=first[1]
    last=max(later,key=lambda win:max(abs(win[1][1]-a[1])/.1,
                 abs(win[1][3]-a[3])/.08))
    b=last[1]
    if abs(a[1]-b[1])>=.10:
        direction='오른쪽' if b[1]>a[1] else '왼쪽'
        change=f'화면에서 중심 위치가 {direction}으로 화면 폭의 약 {abs(b[1]-a[1]):.0%}만큼 달라졌습니다.'
    elif abs(a[3]-b[3])>=.08:
        change=f'화면 높이에서 차지하는 비율이 약 {a[3]:.0%}에서 {b[3]:.0%}로 변했습니다.'
    else:return None,[],'no_clear_change'
    text=(f'{act} 보행자는 {a[0]}번 프레임에서 화면 {zone(a[1])}에 보입니다. '
          f'이후 {b[0]}번 프레임에서는 {change}')
    context=vehicle(lab['original_label']['vehicle_b_progress_info'])
    if context: text+=f' 사고 라벨에는 {context} 상황으로 기록되어 있습니다.'
    return text,evidence(x,first,last),None

# EXP-14/15: local optical flow, at most one alternative.
def assess(points,imgs):
    pairs=[]
    for a,b in zip(points,points[1:]):
        ia,ib=a['frame'],b['frame']
        if ib-ia>4:continue
        first,last=imgs[ia],imgs[ib]
        def scaled(p):
            x,y,w,h=p['boxes'][0]
            return np.array([x*640/first[1],y*360/first[2],w*640/first[1],h*360/first[2]])
        box=scaled(a)
        x,y,w,h=box
        mask=np.zeros_like(first[0])
        mask[int(y+.1*h):int(y+.9*h),int(x+.1*w):int(x+.9*w)]=255
        p=cv2.goodFeaturesToTrack(first[0],50,.01,3,mask=mask)
        item=dict(frames=[ia,ib],ok=False,tracked=0)
        pairs.append(item)
        if p is None or len(p)<4:continue
        q,s,_=cv2.calcOpticalFlowPyrLK(first[0],last[0],p,None)
        back,t,_=cv2.calcOpticalFlowPyrLK(last[0],first[0],q,None)
        keep=(s[:,0]>0)&(t[:,0]>0)&(np.linalg.norm((p-back)[:,0,:],axis=1)<1.5)
        item['tracked']=int(keep.sum())
        if keep.sum()<4:continue
        end=scaled(b)
        predicted=(p[keep,0]-box[:2])/box[2:]*end[2:]+end[:2]
        residual=float(np.median(np.linalg.norm(q[keep,0]-predicted,axis=1)))
        item.update(error_px=round(residual,2),ok=bool(residual<=max(3,.10*h)))
    return pairs

def best(x,cat,old,lab):
    if old and old['pixel_check']['consistent']:return
    failed=set()
    if old:
        failed={tuple(z['frames']) for z in old['pixel_check']['links'] if not z['ok']}
    def quality(w):
        return min(t[3] for t in w)/(w[-1][0]-w[0][0])
    def allowed(w):
        return all((a[0],b[0]) not in failed for a,b in zip(w,w[1:]))
    windows=[w for w in motion(x) if allowed(w)]
    if not windows:return
    if cat=='risk_factor':
        for w in sorted(windows,key=quality,reverse=True):
            trimmed=dict(x,frames={str(t[0]):x['frames'][str(t[0])] for t in w})
            text,ev,reason=propose(cat,trimmed,lab)
            if not reason:return text,ev
    else:
        options=[]
        for a in windows:
            for b in windows:
                if b[0][0]-a[2][0]<8:continue
                delta=max(abs(a[1][1]-b[1][1])/.10,abs(a[1][3]-b[1][3])/.08)
                if delta<1:continue
                score=min(quality(a),quality(b))*min(delta,2)
                options.append((score,a,b))
        if options:
            _,a,b=max(options,key=lambda z:z[0])
            trimmed=dict(x,frames={str(t[0]):x['frames'][str(t[0])] for t in a+b})
            text,ev,reason=propose(cat,trimmed,lab)
            if not reason:return text,ev

# EXP-16: independent reread of cited annotations.
def source(cs,m,split):
    needed={(c['video_id'],e['frame']) for c in cs for e in c['evidence']}
    videos={}
    boxes={}
    errors=defaultdict(set)
    raw=next(DATA.glob('095.*/01.*'))
    with ExitStack() as stack:
        files={}
        def load(r):
            path=(raw/r['label_zip_path']).resolve()
            require(path.is_relative_to(raw.resolve()),'archive scope')
            if path not in files:files[path]=stack.enter_context(zipfile.ZipFile(path))
            return json.loads(files[path].read(r['label_file']).decode('utf-8-sig'))
        for v in sorted({c['video_id'] for c in cs}):
            videos[v]=load(m[v])['video']
        for r in rows(CUR/f'{split}_bbox_manifest.csv'):
            v=r['video_id']
            k=v,int(r['frame_number'])
            if k not in needed:continue
            require(r['final_split']==split and m[v]['group_id']==r['group_id'],'manifest join')
            try:
                require(k not in boxes and r['status']=='PASS' and r['bbox_qa_eligible']=='1','frame status')
                objs,w=bbox.validate_frame(load(r),r)
                ab=[]
                for role,kind in [('isObjectA','pedestrian'),('isObjectB','vehicle')]:
                    hit=[obj for obj in objs if obj[role]]
                    require(len(hit)<=1 and all(z['category']==kind and not z['isObjectOthers'] for z in hit),'role')
                    ab.append(hit[0]['bbox'] if hit else None)
                require(ab[0] is not None,'missing A')
                boxes[k]=([w,int(r['height'])],ab)
            except (ValueError,KeyError,TypeError):errors[k].add('invalid_bbox')
    return videos,boxes,errors

def pedestrian(description):
    if '횡단' in description or '건너' in description:return '도로를 횡단하는'
    if '걷고' in description:
        if '차도' in description:return '차도를 걷는'
        if '보도' in description or '보행자 전용도로' in description:return '보행 공간을 걷는'
    raise ValueError('unsupported_action')

def car(description):
    if '또는' in description or '하거나' in description:return ''
    for verb in ['후진','좌회전','우회전','직진']:
        if verb+'하고' in description:return '차량 '+verb
    for name in ['보행자 전용도로','소로','대로','교차로','차도']:
        if name+'를 주행' in description:return '차량의 '+name+' 주행'
    if '보도를 침범' in description:return '차량의 보도 침범'
    raise ValueError('unsupported_car')

def audit(c,r,l,video,boxes,errors,split):
    v=c['video_id']
    require(c['split']==l['split']==r['final_split']==split and
            c['group_id']==l['group_id']==r['group_id'] and video['video_name']==v and
            c['qa_id']==v+'_'+c['category']+'_01','identity')
    require(c['view']==video['video_point_of_view'] and r['exact_label_conflict']=='0'
            and l['eligibility']['factor_qa_eligible']==1,'label_conflict')
    for k in ('accident_place','accident_place_feature','vehicle_a_progress_info','vehicle_b_progress_info'):
        require(str(video[k])==str(l['original_label'][k])==r[k],'raw_refined_mismatch')
    require(c['action_code']==video['vehicle_a_progress_info'] and
            c['vehicle_code']==video['vehicle_b_progress_info'],'action_code_mismatch')
    act=pedestrian(label.PEDESTRIAN_ACTION_ANSWERS[c['action_code']])
    txt=c['candidate_answer']
    ev=c['evidence']
    ns=[e['frame'] for e in ev]
    risk=c['category']=='risk_factor'
    require(c['fps']==15 and len(ev)==(3 if risk else 6) and ns==sorted(set(ns))
            and all(1<=i<=150 for i in ns),'frame_sequence')
    pts=[]
    for e in ev:
        k=v,e['frame']
        require(k in boxes and not errors.get(k),'missing_or_invalid_frame')
        size,ab=boxes[k]
        require(size==c['size'] and ab==e['boxes'],'bbox_mismatch')
        require(abs(e['sec']-(k[1]-1)/15)<=.000051,'timestamp_mismatch')
        w,h=size
        x,y,bw,bh=ab[0]
        pts.append(((x+bw/2)/w,bh/h,(y+bh)/h,ab[0],ab[1]))
    links=c['pixel_check']['links']
    edges=[(i,i+1) for i in range(len(ns)-1) if i!=2]
    require(len(links)==len(edges),'flow_length')
    for link,(i,j) in zip(links,edges):
        require(0<ns[j]-ns[i]<=4 and link['frames']==[ns[i],ns[j]] and link['tracked']>=4
                and link['ok'] and link['error_px']<=max(3,36*pts[i][1])+.0051,'flow_evidence')
    facts=dict(action=act,frames=ns)
    hold=[]
    if risk:
        prefix=f'{act} 보행자'
        if c['view']==1:
            require(txt==prefix+f'가 {ns[0]}~{ns[2]}번 구간의 주석 프레임에서 화면 가로 중앙부에 보이며, 보행자 표시 영역이 화면 아래쪽 절반까지 이어집니다.','risk_text')
            require(all(.33<=a<=.67 and b>=.12 and d>=.55 for a,b,d,_,_ in pts),'position_mismatch')
            hold.append('ego_path_unconfirmed')
        else:
            require(c['view']==3 and txt==prefix+f'와 사고 관련 차량의 표시 영역이 {ns[0]}~{ns[2]}번 구간의 주석 프레임에서 세로로 일부 겹치며 가로 간격은 화면 폭의 4% 이내입니다.','risk_text')
            gaps=[]
            for _,_,_,a,b in pts:
                require(b and min(a[1]+a[3],b[1]+b[3])>max(a[1],b[1]),'pair_missing')
                gaps.append(max(0,b[0]-a[0]-a[2],a[0]-b[0]-b[2])/w)
            require(max(gaps)<=.04,'gap_mismatch')
            facts['max_screen_gap_fraction']=max(gaps)
    else:
        require(ns[3]-ns[2]>=8,'short_interval')
        before,after=pts[1],pts[4]
        zone=lambda x: '왼쪽' if x<1/3 else '오른쪽' if x>2/3 else '중앙'
        start=f'{act} 보행자는 {ns[1]}번 프레임에서 화면 {zone(before[0])}에 보입니다. 이후 {ns[4]}번 프레임에서는 '
        context=car(label.VEHICLE_ACTION_ANSWERS[c['vehicle_code']])
        if not context and '사고 라벨에는 차량' in txt:
            raise ValueError('unsupported_single_vehicle_action')
        end=f' 사고 라벨에는 {context} 상황으로 기록되어 있습니다.' if context else ''
        require(txt.startswith(start) and txt.endswith(end),'summary_text_or_label')
        body=txt[len(start):len(txt)-len(end)]
        side=re.fullmatch(r'화면에서 중심 위치가 (오른쪽|왼쪽)으로 화면 폭의 약 (\d+)%만큼 달라졌습니다\.',body)
        height=re.fullmatch(r'화면 높이에서 차지하는 비율이 약 (\d+)%에서 (\d+)%로 변했습니다\.',body)
        if side:
            idx,threshold=0,.10
            delta=after[0]-before[0]
            require(side[1]==('오른쪽' if delta>0 else '왼쪽') and
                    abs(abs(delta)*100-int(side[2]))<=.500001,'direction_or_amount')
        elif height:
            idx,threshold=1,.08
            require(all(abs(z[1]*100-int(val))<=.500001 for z,val in zip((before,after),height.groups())),'height_amount')
        else:raise ValueError('unparsed_claim')
        delta=after[idx]-before[idx]
        med=median(p[idx] for p in pts[3:])-median(p[idx] for p in pts[:3])
        facts.update(metric=['horizontal_center','relative_height'][idx],delta=delta,median_delta=med,vehicle=context)
        require(abs(delta)>=threshold,'change_threshold')
        if med*delta<=0 or abs(med)<threshold:hold.append('unstable_window_change')
        if len({zone(p[0]) for p in pts[:3]})!=1:hold.append('unstable_start_zone')
        if not context:hold.append('ambiguous_vehicle_action')
    if c.get('vlm_status') not in ('not_run','partial_agreement'):hold.append('vlm_disagreement')
    return facts,hold

# EXP-17: pre-rendering deduplication key.
def proximity(a,b):
    return SequenceMatcher(None,clean(a),clean(b),autojunk=False).ratio()

def groupkey(c):
    return c['group_id'],c['category'],clean(c['candidate_answer'])

def fmt(t):
    return f'{t:.2f}초'

def revise(c,lab,track):
    e=c['evidence'];ns=[z['frame'] for z in e]
    orig=lab['original_label']
    ac,vc=orig['vehicle_a_progress_info'],orig['vehicle_b_progress_info']
    require(lab['eligibility']['factor_qa_eligible']==1 and
            (ac,vc)==(c['action_code'],c['vehicle_code']),'label mismatch')
    f=c['exp16_facts']
    act=pedestrian(label.PEDESTRIAN_ACTION_ANSWERS[ac])
    require(act==f['action'] and ns==f['frames'] and sorted(set(ns))==ns,'action/time')
    require(track['video_sha256']==c['video_sha256'] and track['size']==c['size']
            and not track['errors'] and c['fps']==track['timing'][1]==15,'track')
    for p in e:
        require(track['frames'][str(p['frame'])]==p['boxes'] and
                abs((p['frame']-1)/15-p['sec'])<.000051,'source frame')
    w,h=c['size']
    if c['category']=='risk_factor':
        require(len(e)==3 and c['view']==3,'pair')
        ts=[fmt(p['sec']) for p in e]
        gaps=[]
        for p in e:
            a,b=p['boxes']
            require(b and max(a[1],b[1])<min(a[1]+a[3],b[1]+b[3]),'vertical gap')
            gaps.append(max(0,b[0]-a[0]-a[2],a[0]-b[0]-b[2])/w)
        gap=max(gaps)
        require(gap==f['max_screen_gap_fraction'] and gap<=.04,'gap')
        question='영상에서 보행자와 사고 관련 차량이 화면상 가까이 보이는 시점과 그 근거는 무엇인가요?'
        text=f'{ts[0]}, {ts[1]}, {ts[2]}에 {act} 보행자와 차량이 화면상 가깝게 보입니다. '
        if not gap:
            text+='세 시점 모두 두 객체의 경계 상자가 맞닿거나 겹칩니다.'
        else:
            extent='1% 미만입니다.' if gap<.01 else f'약 {gap:.1%}입니다.'
            text+='세 시점 모두 두 객체의 경계 상자가 세로 방향으로 겹치며, 가장 큰 가로 간격은 화면 폭의 '+extent
        kind='pair_overlap' if not gap else 'pair_gap'
        span=(ns[-1]-ns[0])/15
        shared=['pedestrian_action','accident_participant']
        delta=None
    else:
        require(c['category']=='accident_summary' and len(e)==6,'summary')
        vehicle=car(label.VEHICLE_ACTION_ANSWERS[vc])
        require(vehicle and vehicle==f['vehicle'],'vehicle action')
        a,b=e[1]['boxes'][0],e[4]['boxes'][0]
        t,u=fmt(e[1]['sec']),fmt(e[4]['sec'])
        span=(ns[4]-ns[1])/15
        kind=f['metric']
        require(span>0,'time range')
        question='영상 속 두 시점에서 보행자의 위치나 크기가 어떻게 달라졌나요? 차량 행동은 라벨에 어떻게 기록됐나요?'
        if kind=='horizontal_center':
            delta=((b[0]+b[2]/2)-(a[0]+a[2]/2))/w
            direction='오른쪽' if delta>0 else '왼쪽'
            text=(f'{t}에서 {u} 사이에 {act} 보행자의 화면상 중심점이 '
                  f'{direction}으로 화면 폭의 약 {abs(delta):.0%}만큼 이동했습니다.')
        else:
            require(kind=='relative_height','metric')
            delta=(b[3]-a[3])/h
            text=(f'{act} 보행자가 화면 높이에서 차지하는 비율은 '
                  f'{t}에 약 {a[3]/h:.0%}, {u}에 약 {b[3]/h:.0%}였습니다.')
        require(abs(delta-f['delta'])<1e-8 and delta*f['median_delta']>0,'change')
        text+=f' 라벨에 기록된 차량 행동은 ‘{vehicle}’입니다.'
        shared=['pedestrian_action','vehicle_action']
    require(not any(term in text for term in ('과실','속도','부상','충돌했다','때문','의도','급정거','접촉했다')),'unsupported')
    require(len(text.split())>=8 and '  ' not in text and question.endswith('?') and text.endswith('.'),'format')
    return dict(question=question,candidate_answer=text,kind=kind,span_sec=round(span,4),
                shared_facts=shared,delta=delta)

def sentence(text):
    return text.strip().rstrip(".") + "."

def subject_sentence(subject, text):
    text = text.strip().rstrip(".")
    if text.startswith(subject):
        return sentence(text)
    return sentence(subject + " " + text)

def render(c):
    context = c["label_context"]
    evidence = c["evidence"]
    w, h = c["size"]
    parts = []

    if c["category"] == "accident_summary":

        for key in ["accident_place", "road_environment"]:
            if context.get(key):
                parts.append(sentence(context[key]))

        if context.get("pedestrian_action"):
            parts.append(subject_sentence(
                "보행자는", context["pedestrian_action"]
            ))

        if context.get("vehicle_action"):
            parts.append(subject_sentence(
                "차량은", context["vehicle_action"]
            ))

        a = evidence[1]
        b = evidence[4]

        t1, t2 = a["sec"], b["sec"]
        aa, bb = a["boxes"][0], b["boxes"][0]

        if c["kind"] == "horizontal_center":
            delta = (
                bb[0] + bb[2] / 2 -
                aa[0] - aa[2] / 2
            ) / w

            direction = "오른쪽" if delta > 0 else "왼쪽"

            parts.append(
                f"{t1:.2f}초와 {t2:.2f}초를 비교하면 "
                f"보행자의 화면상 중심 위치가 {direction}으로 "
                f"화면 폭의 약 {abs(delta):.0%}만큼 달라졌습니다."
            )

        elif c["kind"] == "relative_height":
            parts.append(
                "보행자가 화면 높이에서 차지하는 비율은 "
                f"{t1:.2f}초에 약 {aa[3]/h:.0%}, "
                f"{t2:.2f}초에 약 {bb[3]/h:.0%}였습니다."
            )

        else:
            raise RuntimeError("Unknown summary kind")

    elif c["category"] == "risk_factor":

        start = evidence[0]["sec"]
        end = evidence[-1]["sec"]

        gap = c["exp16_facts"]["max_screen_gap_fraction"]

        if c["kind"] == "pair_overlap":
            parts.append(
                f"{start:.2f}~{end:.2f}초 구간의 세 관찰 시점에서 "
                "보행자와 차량의 화면상 경계 상자가 "
                "맞닿거나 겹칩니다."
            )

        elif c["kind"] == "pair_gap":
            parts.append(
                f"{start:.2f}~{end:.2f}초 구간에서 "
                "보행자와 차량이 화면상 가까이 보이며, "
                f"최대 가로 간격은 화면 폭의 약 {gap:.1%}입니다."
            )

        else:
            raise RuntimeError("Unknown risk kind")

        parts.append(
            "화면상 근접은 잠재적인 위험 단서이지만 "
            "실제 거리나 접촉 여부를 확정할 수는 없습니다."
        )

    else:
        raise RuntimeError("Unexpected category")

    answer = " ".join(parts)

    assert "입니다입니다" not in answer
    assert "있었습니다입니다" not in answer
    assert "였습니다입니다" not in answer

    return answer


def jsonl(path):
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def encode(data):
    return json.dumps(data,ensure_ascii=False,sort_keys=True,allow_nan=False)

def publish(path,text):
    data=text.encode('utf8')
    if path.exists():
        require(path.read_bytes()==data,f'Preserving different file: {path.name}')
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.part')
    with tmp.open('xb') as f:
        f.write(data)
    tmp.rename(path)

def csv_text(records):
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue()

def inputs(split):
    rs=list(rows(CUR/f'{split}_manifest.csv'))
    m={r['video_id']:r for r in rs}
    require(len(m)==len(rs)==SIZES[split],'manifest size')
    for v,r in m.items():
        require(r['retained']=='1' and r['final_split']==split and r['group_id'] and
                r['source_file']==v+'.mp4','manifest identity')
    labs={}
    for x in jsonl(CUR/'refined_labels.jsonl'):
        v=x['video_id']
        if v not in m:continue
        require(x['split']==split and x['group_id']==m[v]['group_id'] and v not in labs,'label join')
        labs[v]=x
    require(labs.keys()==m.keys(),'label coverage')
    team={r['video_id']:r['qa_pairs'] for r in label.build_records(list(labs.values()),m,'videos')}
    return m,labs,team

def make_record(r):
    record=visual.build_record(r,'videos')
    for q in record['qa_pairs']:
        q['source']=['video','bbox']+([] if q['category']=='collision_time' else ['label'])
    return record

def proposals(m,labs,tracks,team,decisions):
    result=[]
    for v,r in m.items():
        x=tracks[v]
        require(x['group_id']==r['group_id'],'track mismatch')
        if r['exact_label_conflict']!='0':x['errors'].append('exact_label_conflict')
        for q in make_record(r)['qa_pairs']:
            cat=q['category']
            text,ev,why=propose(cat,x,labs[v])
            if text and duplicate(v,text,q,tracks,team):why='duplicate'
            decisions[q['qa_id']]=why or 'candidate'
            if not why:result.append(candidate(r,x,q,text,ev,labs[v],'original'))
    return result

def duplicate(v,text,q,tracks,team):
    pairs=team[v]+tracks[v]['bbox_qa']
    answers=[p['answer'] for p in pairs if p['is_valid']]
    f={p['category']:p['answer'] for p in team[v] if p['is_valid']}
    if set(label.FACTORS)<=f.keys():
        answers.append(' '.join([f['accident_place'],f['road_environment'],
                                '보행자는 '+f['pedestrian_action'],'차량은 '+f['vehicle_action']]))
    return any(proximity(text,a)>=.85 for a in answers) or any(
        q['qa_id']==p['qa_id'] or clean(q['question'])==clean(p['question']) for p in pairs)

def candidate(r,x,q,text,ev,lab,version):
    return dict(q,video_id=r['video_id'],group_id=r['group_id'],split=r['final_split'],
                candidate_answer=text,evidence=ev,evidence_version=version,view=x['view'],
                action_code=lab['original_label']['vehicle_a_progress_info'],
                vehicle_code=lab['original_label']['vehicle_b_progress_info'],
                video_sha256=x['video_sha256'],size=x['size'],fps=x['timing'][1],vlm_status='not_run')

def check_pixels(items,split,folder,version,replay):
    if not items:return
    if replay:
        path=LEGACY/('exp14/candidates.jsonl' if version=='original' else 'exp15/alternative_history.jsonl')
        saved={c['qa_id']:c for c in jsonl(path)}
        require(len(saved)==len(items),'Train candidate count at '+version)
        for c in items:
            old=saved[c['qa_id']]
            require(all(c[k]==old[k] for k in ('video_sha256','evidence','candidate_answer','group_id')),'Train evidence replay')
            c['pixel_check']=old['pixel_check']
        return
    needed={(c['video_id'],e['frame']):None for c in items for e in c['evidence']}
    grouped=defaultdict(list)
    for c in items:grouped[c['video_id']].append(c)
    for r in rows(CUR/f'{split}_bbox_manifest.csv'):
        v=r['video_id']
        k=v,int(r['frame_number'])
        if k not in needed:continue
        require(needed[k] is None and r['final_split']==split and r['group_id']==grouped[v][0]['group_id']
                and r['status']=='PASS' and r['bbox_qa_eligible']=='1','image source')
        needed[k]=r
    raw=next(DATA.glob('095.*/01.*'))
    with ExitStack() as stack:
        files={}
        for v,g in grouped.items():
            key=hashlib.sha256(encode(g).encode()).hexdigest()
            target=folder/'pixels'/(key+'.json')
            if target.exists():
                checks=json.loads(target.read_text())
            else:
                imgs={}
                for n in sorted({p['frame'] for c in g for p in c['evidence']}):
                    r=needed[v,n]
                    require(r is not None,'missing frame')
                    z=(raw/r['source_zip_path']).resolve()
                    require(z.is_relative_to(raw.resolve()),'archive scope')
                    if z not in files:files[z]=stack.enter_context(zipfile.ZipFile(z))
                    data=files[z].read(r['source_file'])
                    img=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
                    require(img is not None and list(img.shape[::-1])==g[0]['size'],'frame shape')
                    imgs[n]=(cv2.resize(img,(640,360),interpolation=cv2.INTER_AREA),*img.shape[::-1])
                checks={}
                for c in g:
                    links=assess(c['evidence'],imgs)
                    checks[c['qa_id']]=dict(links=links,consistent=len(links)==2*len(c['evidence'])//3
                                            and all(t['ok'] for t in links))
                publish(target,encode(checks))
            for c in g:c['pixel_check']=checks[c['qa_id']]
    print(split,version,'pixel checks complete',flush=True)

def select(split,folder,m,labs,tracks,team,replay):
    reasons={}
    initial=proposals(m,labs,tracks,team,reasons)
    check_pixels(initial,split,folder,'original',replay)
    old={c['qa_id']:c for c in initial}
    chosen={k:c for k,c in old.items() if c['pixel_check']['consistent']}
    alternatives=[]
    for v,r in m.items():
        for q in make_record(r)['qa_pairs']:
            k=q['qa_id']
            if k in chosen or reasons[k] not in ('candidate','no_clear_change'):continue
            res=best(tracks[v],q['category'],old.get(k),labs[v])
            if res:
                text,ev=res
                alternatives.append(candidate(r,tracks[v],q,text,ev,labs[v],'alternative'))
    check_pixels(alternatives,split,folder,'alternative',replay)
    for c in alternatives:
        if c['pixel_check']['consistent'] and not duplicate(c['video_id'],c['candidate_answer'],c,tracks,team):
            chosen[c['qa_id']]=c
    for k in old:
        if k not in chosen:reasons[k]='tracking_hold'
    return chosen,reasons

def language(c,team,track,seen):
    """EXP-17 duplicate key precedes the EXP-18 question and EXP-19 surface form."""
    v=c['video_id']
    draft=revise(c,team[0],track)
    shared=team[1]+track['bbox_qa']
    scores=[round(proximity(obj[field],p[other]),4) for obj in (c,draft)
            for field,other in [('question','question'),('candidate_answer','answer')]
            for p in shared if p['is_valid']]
    key=(c['group_id'],c['category'],clean(draft['candidate_answer']))
    repeat=key in seen
    seen.add(key)
    if repeat:return 'same_group_repeat'
    if max(scores,default=0)>=.85:return 'team_similarity'
    c.update(draft)
    risk=c['category']=='risk_factor'
    fields=['accident_place','road_environment','pedestrian_action']
    if not risk:fields.append('vehicle_action')
    c['label_context']={p['category']:p['answer'].strip().rstrip('.') for p in team[1]
                        if p['category'] in fields and p['is_valid']}
    require(set(c['label_context'])==set(fields),'label provenance')
    e=c['evidence']
    if risk:
        c['question']=(f"영상의 {e[0]['sec']:.2f}~{e[-1]['sec']:.2f}초 구간에서 "
                       "보행자와 차량의 위치 관계로 확인할 수 있는 잠재적 위험 단서는 무엇인가요?")
        c['source']=['video','bbox']
        c['qa_scope']='potential_risk_cue'
    else:
        c['question']=(f"영상의 {e[1]['sec']:.2f}초와 {e[4]['sec']:.2f}초에 확인되는 "
                       "보행자의 변화와 사고 상황을 설명하세요.")
        c['qa_scope']='partial_observable_event_summary'
    c['candidate_answer']=render(c)
    return 'rule_valid'

def check_claims(c,lab):
    """Separate numeric check of the final text, not just its intermediate fields."""
    e=c['evidence']
    w,h=c['size']
    answer=c['candidate_answer']
    risk=c['category']=='risk_factor'
    i,j=(0,-1) if risk else (1,4)
    stamps=[f"{(e[k]['frame']-1)/c['fps']:.2f}" for k in (i,j)]
    nums=lambda s:re.findall(r'\d+\.\d{2}',s)
    require(nums(c['question'])==stamps and nums(answer)==stamps,'text timestamp')
    require(c['span_sec']>0 and float(stamps[1])>float(stamps[0]),'time order')
    for k,text in c['label_context'].items():
        field,mapping,_=label.FACTORS[k]
        require(text==mapping[lab['original_label'][field]].strip().rstrip('.'),'mapping')
        if not risk:require(text in answer,'missing context')
    if risk:
        gaps=[max(0,b[0]-(a[0]+a[2]),a[0]-(b[0]+b[2]))/w for a,b in (p['boxes'] for p in e)]
        gap=max(gaps)
        require(gap<=.04 and ('실제 거리나 접촉 여부를 확정할 수는 없습니다.' in answer),'risk scope')
        if gap==0:require('맞닿거나 겹칩니다.' in answer and '%' not in answer,'overlap')
        else:require(f'{gap:.1%}' in answer and '최대 가로 간격' in answer,'gap')
    else:
        a,b=e[i]['boxes'][0],e[j]['boxes'][0]
        if c['kind']=='horizontal_center':
            delta=(2*b[0]+b[2]-2*a[0]-a[2])/(2*w)
            require(('오른쪽' if delta>0 else '왼쪽') in answer and f'{abs(delta):.0%}' in answer,'center')
        else:
            require(answer.endswith(f"{stamps[0]}초에 약 {a[3]/h:.0%}, {stamps[1]}초에 약 {b[3]/h:.0%}였습니다."),'height')

def build(split,work,replay=False):
    m,labs,team=inputs(split)
    folder=work/split
    folder.mkdir(parents=True,exist_ok=True)
    track_path=folder/'tracks.jsonl'
    if replay:
        track_path=LEGACY/'tracks.jsonl'
        require(digest(track_path)==json.loads((LEGACY/'run02/run.json').read_text())['cache_sha256'],'Train cache')
    elif not track_path.exists():
        tmp=folder/(uuid.uuid4().hex+'.part')
        scan(tmp,split,m,labs)
        tmp.rename(track_path)
    tracks={x['video_id']:x for x in jsonl(track_path)}
    require(tracks.keys()==m.keys(),'track coverage')
    selected,reasons=select(split,folder,m,labs,tracks,team,replay)
    videos,boxes,errors=source(selected.values(),m,split)
    results=[];checks=[];evidence_rows=[];seen=set()
    for v,r in m.items():
        record=make_record(r)
        for q in record['qa_pairs']:
            k=q['qa_id']
            c=selected.get(k)
            reason=reasons[k]
            if c:
                try:
                    facts,holds=audit(c,r,labs[v],videos[v],boxes,errors,split)
                except ValueError as exc:
                    reason=str(exc)
                else:
                    c['exp16_facts']=facts
                    reason=holds[0] if holds else language(c,(labs[v],team[v]),tracks[v],seen)
                if reason=='rule_valid':
                    check_claims(c,labs[v])
                    q.update(answer=c['candidate_answer'],question=c['question'],source=c['source'],is_valid=True)
                    evidence_rows.append({field:c[field] for field in (
                        'qa_id','video_id','group_id','split','video_sha256','fps','size','evidence',
                        'pixel_check','kind','evidence_version','qa_scope','label_context','exp16_facts')})
            require(reason!='candidate','unresolved slot')
            checks.append(dict(split=split,video_id=v,group_id=r['group_id'],qa_id=k,category=q['category'],
                rule_valid=int(q['is_valid']),reason=reason,scope=c.get('qa_scope','') if c else '',
                evidence_version=c['evidence_version'] if c else '',independently_approved=False,team_review='pending'))
        results.append(record)
    return results,checks,evidence_rows,tracks

def stream(records):
    return ''.join(encode(r)+'\n' for r in records)

def replay_train(work):
    path=LEGACY/'exp19/training_candidates.jsonl'
    require(digest(path)==TRAIN_HASH,'EXP-19 input changed')
    train=build('train',work,True)
    rows19={c['qa_id']:c for c in jsonl(path)}
    require(len(rows19)==349,'EXP-19 size')
    valid={q['qa_id']:q for r in train[0] for q in r['qa_pairs'] if q['is_valid']}
    require(valid.keys()==rows19.keys(),'Train changed IDs: '+str(len(valid)))
    for ev in train[2]:
        k=ev['qa_id'];old=rows19[k]
        require(old['candidate_answer']==valid[k]['answer'] and old['question']==valid[k]['question']
                and all(old[f]==ev[f] for f in ['video_id','group_id','kind','label_context','evidence','video_sha256','qa_scope']),'EXP19 mismatch')
    prior=LEGACY/'visual_qa_release_candidate/visual_qa.jsonl'
    require(stream(train[0]).encode()==prior.read_bytes(),'Train JSONL differs')
    print('STEP 25 PASS: 349 QA and 1977 slots reproduced byte-for-byte.',flush=True)
    return train

def rule_hash():
    # Recreate the exact line endings used for the pre-evaluation digest on Windows.
    def original_bytes(path,lf=False):
        data=Path(path).read_bytes().replace(b'\r\n',b'\n')
        return data if lf else data.replace(b'\n',b'\r\n')
    content=original_bytes(__file__).split(b'\ndef rule_hash():')[0]
    return hashlib.sha256(content+b''.join(original_bytes(mod.__file__,mod is visual)
        for mod in (bbox,label,visual,sys.modules['accident_types']))).hexdigest()

def frozen_build(split,work):
    key=rule_hash()
    paths=[CUR/f'{split}_manifest.csv',CUR/f'{split}_bbox_manifest.csv',CUR/'refined_labels.jsonl']
    manifest=dict(rules=key,files={p.name:digest(p) for p in paths},opencv=cv2.__version__,numpy=np.__version__)
    saved=work/split/'frozen.json'
    if saved.exists() and saved.read_text(encoding='utf8')!=encode(manifest):
        work=work/hashlib.sha256(encode(manifest).encode()).hexdigest()[:16]
    publish(work/split/'frozen.json',encode(manifest))
    result=build(split,work)
    require(rule_hash()==key,'generator changed during run')
    publish(work/split/'records.jsonl',stream(result[0]))
    publish(work/split/'audit.csv',csv_text(result[1]))
    publish(work/split/'evidence.jsonl',stream(result[2]))
    print(split,'finished',len(result[0]),len(result[2]),flush=True)
    return result



def validate_release(records,checks,evidence_rows,hashes):
    master={r['video_id']:r for r in visual.load_manifest(CUR)}
    require(visual.validate_final_records(records)==2469,'QA schema/count')
    require(len(records)==len(master)==len(hashes)==823 and
            set(hashes)=={r['video_id'] for r in records}==master.keys(),'coverage')
    require(len(set(hashes.values()))==823,'identical video bytes under different IDs')
    audit_index={r['qa_id']:r for r in checks}
    ev={r['qa_id']:r for r in evidence_rows}
    require(len(audit_index)==len(checks)==2469 and len(ev)==len(evidence_rows),'audit coverage')
    groups={};pairs=defaultdict(list);by_id={}
    for r in records:
        v=r['video_id'];m=master[v];s=r['split']
        require(s==m['final_split'] and m['group_id']==r['group_id'] and
                r['video_path']=='videos/'+m['source_file'],'master mismatch')
        require(groups.setdefault(r['group_id'],s)==s,'group leak')
        for q in r['qa_pairs']:
            k=q['qa_id'];cat=q['category'];a=audit_index[k]
            require(a['video_id']==v and a['group_id']==r['group_id'] and a['split']==s and
                    a['category']==cat and int(a['rule_valid'])==int(q['is_valid']),'audit identity')
            require(q['is_valid']==(a['reason']=='rule_valid')==(k in ev),'evidence membership')
            require(q['question'].strip() and isinstance(q['source'],list),'empty question/source')
            if cat=='collision_time':
                require(not q['is_valid'] and q['answer'] is None,'unverified contact')
            if not q['is_valid']:continue
            e=ev[k]
            require(e['video_sha256']==hashes[v] and e['group_id']==r['group_id'] and
                    e['split']==s and e['video_id']==v and e['category']==cat,'evidence identity')
            require(q['source']==(['video','bbox'] if cat=='risk_factor' else ['video','bbox','label']),'source')
            d=(cat,clean(q['question']),clean(q['answer']))
            pairs[d].append((k,s,r['group_id']))
            by_id[k]=s
    require(len(by_id)==len(ev),'unlinked evidence')
    # Identical templates can legitimately recur on distinct videos. Keep split assignments intact.
    repeats=[]
    for key,hits in pairs.items():
        if len(hits)<2:continue
        repeats.append(dict(pair_digest=hashlib.sha256(encode(key).encode()).hexdigest(),
             category=key[0],qa_ids='|'.join(k for k,_,_ in hits),
             cross_split=len({s for _,s,_ in hits})>1,same_group=len({g for _,_,g in hits})<len(hits)))
    return groups,repeats

def export(dest,batches,train_mode):
    records=[];checks=[];events=[];hashes={}
    for split in SIZES:
        rec,audit_rows,ev,tracks=batches[split]
        records.extend(rec)
        checks.extend(audit_rows)
        category_by_id={r['qa_id']:r['category'] for r in audit_rows}
        events.extend(dict(e,category=category_by_id[e['qa_id']]) for e in ev)
        hashes.update({v:x['video_sha256'] for v,x in tracks.items()})
    groups,repeats=validate_release(records,checks,events,hashes)
    summary=[];reasons=[];coverage={}
    for s in [*SIZES,'all']:
        subset=[r for r in records if s=='all' or r['split']==s]
        coverage[s]=dict(videos=len(subset),groups=len({r['group_id'] for r in subset}),
                         videos_with_valid_qa=sum(any(q['is_valid'] for q in r['qa_pairs']) for r in subset))
        for cat in [*visual.CATEGORIES,'all']:
            pool=[a for a in checks if (s=='all' or a['split']==s) and (cat=='all' or a['category']==cat)]
            n=sum(a['rule_valid'] for a in pool)
            summary.append(dict(split=s,category=cat,total=len(pool),rule_valid=n,excluded=len(pool)-n,
                                valid_pct=round(100*n/len(pool),2),independently_approved=0))
            if cat!='all':
                counter=Counter(a['reason'] for a in pool if not a['rule_valid'])
                reasons.extend(dict(split=s,category=cat,reason=k,count=val) for k,val in sorted(counter.items()))
    n=len(events)
    report=dict(status='release_candidate',videos=len(records),qa_slots=len(checks),
        rule_valid=n,invalid_slots=len(checks)-n,by_category={c:sum(e['category']==c for e in events) for c in visual.CATEGORIES},
        coverage=coverage,summary=summary,train_mode=train_mode,train_input_sha256=TRAIN_HASH if train_mode=='replayed' else None,
        split_definitions=SIZES,rule_sha256=rule_hash(),generator_sha256=digest(Path(__file__)),
        input_hashes={name:digest(CUR/name) for name in ['master_manifest.csv','refined_labels.jsonl']+
                      [s+k for s in SIZES for k in ['_manifest.csv','_bbox_manifest.csv']]},
        runtime=dict(python=sys.version.split()[0],opencv=cv2.__version__,numpy=np.__version__,threads=1,model_calls=0),
        checks=dict(qa_id_duplicates=0,video_id_duplicates=0,video_sha256_duplicates=0,group_leaks=0,
                    normalized_qa_text_repeat_sets=len(repeats),cross_split_text_repeat_sets=sum(r['cross_split'] for r in repeats),
                    within_group_text_repeat_sets=sum(r['same_group'] for r in repeats),numbers_and_label_fields_checked=n,
                    bounds_and_timestamps_checked=True,matching_evidence_rows=n),
        is_valid_definition='passed frozen rules only; no semantic or team approval',
        train_ai_sample_review={'risk_factor_provisional_pass':4,'accident_summary_hold':8,'human_review':False},
        limitations=['Screen-space proximity only; no causal attribution, distance or contact inference.',
          'Partial annotation context and two sampled observations, not a complete accident chronology.',
          'Signal, location and action terms in summaries come from labels, not independent visual confirmation.',
          'MP4 time is relative to start; annotations assumed one-based. Local feature tracks do not establish identity across views.',
          'No eligible first-contact time. Validation/test generation uses fixed Train rules, not performance evaluation.'],
        independently_approved=0,team_review='pending',training_ready=False)
    publish(dest/'visual_qa.jsonl',stream(records))
    publish(dest/'visual_qa_summary.csv',csv_text(summary))
    publish(dest/'exclusions.csv',csv_text(reasons))
    publish(dest/'validation_audit.csv',csv_text(checks))
    publish(dest/'evidence.jsonl',stream(events))
    publish(dest/'text_repeats.csv',csv_text(repeats) if repeats else 'pair_digest,category,qa_ids,cross_split,same_group\r\n')
    validate_release(list(jsonl(dest/'visual_qa.jsonl')),list(rows(dest/'validation_audit.csv')),
                     list(jsonl(dest/'evidence.jsonl')),hashes)
    report['output_hashes']={f:digest(dest/f) for f in ['visual_qa.jsonl','visual_qa_summary.csv',
                         'exclusions.csv','validation_audit.csv','evidence.jsonl','text_repeats.csv']}
    publish(dest/'qa_validation_report.json',json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('PASS: 823 videos, 2469 QA slots.',report['by_category'],n,'rule-valid, independently approved 0')

def main():
    import os
    global DATA, CUR
    DATA = Path(os.environ.get("VISUAL_QA_DATA", DATA)).resolve()
    CUR = DATA / "curated_balanced/curated_balanced"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/visual_qa_release")
    args = parser.parse_args()
    dest = args.out.resolve()
    protected = [LEGACY.resolve(), (ROOT / "outputs/visual_qa_final").resolve()]
    require((ROOT / "outputs").resolve() in dest.parents and
            not any(dest.is_relative_to(p) for p in protected), "Use a separate directory under outputs")
    cv2.setNumThreads(1)
    require(rule_hash() == "fda6533d904aa22edbeb93a19ffbedc109bcdee852303fce56bfeb076ced3070",
            "Frozen rules or shared modules changed")
    batches = {split: frozen_build(split, dest / ".cache") for split in SIZES}
    expected = "31d0e8105de20c01fab61c1b38b8bbaca65b2eb64170ad632d258eb97c616290"
    records = [r for batch in batches.values() for r in batch[0]]
    require(hashlib.sha256(stream(records).encode()).hexdigest() == expected,
            "JSONL differs from STEP 28. Check input versions and use a new --out directory.")
    export(dest, batches, "fresh")


if __name__ == "__main__":
    main()
