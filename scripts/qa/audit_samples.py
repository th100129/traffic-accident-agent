"""Read-only checks for the frozen 72-sample release. Run from the data checkout."""
import csv
import io
import json
import re
import struct
from collections import Counter
from pathlib import Path

from integrate_qa import LABEL, SIZES, jsonl, require, sha, read_inputs
from generate_label_qa import FACTORS, make_factor_qa, make_accident_type_qa
from build_bbox_qa_v2 import CLASSES, QUESTIONS
from build_fault_reasoning_qa import assess, QUESTION

ROOT = Path("outputs")
BASE = ROOT / "qa_integration"
PAGE = ROOT / "qa_review_local"


def inspect(q, m, vis):
    c, a, question = q["category"], q["answer"], q["question"]
    r, raw = m["refined"], m["original"]
    o, ref = r["original_label"], r["reference_label"]
    flags, facts = [], []
    def check(ok, name):
        if not ok:
            flags.append(name)

    for k in [f[0] for f in FACTORS.values()]:
        check(raw[k] == o[k], k)
    type_key = r["label_source"]["type_source"]
    check(type_key in raw and raw[type_key] == o["original_type"], "원본 유형")
    if type_key == "accident_type":
        facts.append(f"구형 필드 {type_key}={raw.get(type_key)}")
    if c in LABEL:
        qa = make_factor_qa(r,c) if c in FACTORS else make_accident_type_qa(r)
        check((question,a) == (qa["question"],qa["answer"]), "라벨 문답")
        field = FACTORS[c][0] if c in FACTORS else "original_type"
        facts.append(f"{field}={o[field]}")
        guide = dict(accident_type="장소·양측 동작과 유형 설명의 세부 조건",
                     accident_place="횡단보도 위/부근 구별과 신호등 유무",
                     road_environment="도로 경계와 교차로 진입·통과 위치",
                     pedestrian_action="보행자 이동 경로와 신호·거리의 판독 가능성",
                     vehicle_action="사고 차량의 주행 방향과 도로 종류")[c]
    elif c.startswith("fault"):
        x,y = o["original_fault_a"],o["original_fault_b"]
        facts.append(f"유형 {o['original_type']} A보행자 {x} B차량 {y}")
        check((x,y)==(raw["accident_negligence_rateA"],raw["accident_negligence_rateB"])
              ==(ref["pdf_fault_a"],ref["pdf_fault_b"]) and x+y==100, "원본/참조 비율")
        if c=="fault_reasoning":
            check(question==QUESTION and assess(r)[0]==a, "근거 규칙")
        else:
            check("차량과 보행자" in question and a==f"차량 {y}%, 보행자 {x}%", "당사자 순서")
        guide="해당 유형의 PDF 기준표와 A/B 순서, 영상에서 판단하기 어려운 전제"
    else:
        frames=q["frames"]
        boxes=[]
        for n in frames:
            f=m["frames"][str(n)]
            with (PAGE/f["image"]).open("rb") as stream:
                w,h=struct.unpack(">II",stream.read(24)[16:])
            objs=f["objects"]
            check(1<=n<=m["total"],"프레임 범위")
            for obj in objs:
                x,y,b,d=obj["bbox"]
                check(0<=x<x+b<=w and 0<=y<y+d<=h, f"#{n} 좌표")
            counts=Counter(t["category"] for t in objs)
            facts.append(f"#{n} {(n-1)/m['fps']:.2f}s "+' '.join(f"{CLASSES.get(k,k)}{v}" for k,v in counts.items()))
            roles=[[t for t in objs if t["isObject"+s]] for s in "AB"]
            boxes.append(roles)
        if c in QUESTIONS:
            check(frames==[q["evidence"]["frame_number"]],"근거 번호")
            vehicle=c=="object_count" and "차량" in question
            check(question==("제시된 프레임에서 차량은 몇 대인가요?" if vehicle else QUESTIONS[c]),"질문")
            if c=="object_count":
                expected=str(counts["vehicle" if vehicle else "pedestrian"])+("대" if vehicle else "명")
                check(a==expected+"입니다.","수량")
                guide=expected+"과 가림·가장자리 객체를 표시 끄고 재대조"
            elif c=="object_detection":
                check(set(a.removeprefix("관찰되는 객체 종류는 ").removesuffix("입니다.").split(", "))==
                      {CLASSES[k] for k in counts},"종류")
                guide="신호 색·작은 객체 누락과 중복"
            else:
                p,v=roles
                check([t["category"] for t in p+v]==["pedestrian","vehicle"] and len(p)==1,"A/B")
                if c=="accident_participant":
                    check(a=="보행자와 차량입니다.","당사자")
                    guide="전후 영상으로 A/B가 실제 당사자인지 확인"
                else:
                    x,_,b,_=p[0]["bbox"]
                    y,_,d,_=v[0]["bbox"]
                    gap=x+b/2-y-d/2
                    facts.append(f"A-B 중심차 {gap}px")
                    check(abs(gap)>=.05*w and ((x+b<=y and "왼쪽" in a) or (y+d<=x and "오른쪽" in a)),"좌우")
                    guide="화면 기준 좌우와 대상 쌍의 유일성"
        else:
            ev=vis[q["qa_id"]]["evidence"]
            check(frames==[e["frame"] for e in ev],"시점 목록")
            for e, pair in zip(ev,boxes):
                check(abs((e["frame"]-1)/m["fps"]-e["sec"])<.0001,"초")
                for box,role in zip(e["boxes"],pair):
                    if box:
                        check(box in [t["bbox"] for t in role],"역할 좌표")
            risk=c=="risk_factor"
            times=[f"{ev[i]['sec']:.2f}" for i in ([0,2] if risk else [1,4])]
            check(all(re.findall(r"\d+\.\d+",s)==times for s in (question,a)),"문답 시각")
            if risk:
                for e in ev:
                    (x,y,b,d),(u,v,g,j)=e["boxes"]
                    check(max(x,u)<=min(x+b,u+g) and max(y,v)<=min(y+d,v+j)
                          and "겹칩니다" in a and "위험" in question,"교차 설명")
                guide="세 시점에서 동일 쌍인지, 투영 겹침과 접촉 구별"
            else:
                p,t=[ev[i]["boxes"][0] for i in (1,4)]
                delta=(t[0]+t[2]/2-p[0]-p[2]/2)/w
                if "높이" in a:
                    values=[round(z[3]*100/h) for z in (p,t)]
                else:
                    values=[round(abs(delta)*100)]
                    check(("왼쪽" if delta<0 else "오른쪽") in a,"방향")
                facts.append(f"계산 % {values}")
                check(values==list(map(int,re.findall(r"(\d+)%",a))) and "변화" in question,"변화량")
                for k in FACTORS:
                    phrase=make_factor_qa(r,k)["answer"]
                    check(phrase and phrase in a,k)
                guide="두 중앙 프레임의 동일인·카메라 이동과 라벨 문맥"
    return [" / ".join(dict.fromkeys(flags)) or "규칙상 불일치 미검출"," | ".join(facts),guide]


def main():
    report=json.loads((BASE/"qa_validation_report.json").read_text("utf8"))
    records,_,_,hashes=read_inputs(Path.cwd(),Path("../data"))
    require(hashes==report["input_sha256"],"release changed")
    for file,digest in report["output_sha256"].items():
        require(sha(BASE/file)==digest,file)
    page=(PAGE/"review.html").read_text("utf8")
    data,_=json.JSONDecoder().raw_decode(page.split("const data=",1)[1])
    require(data["key"]==sha(BASE/"review_samples.jsonl"),"page key")
    vis={v["qa_id"]:v for v in jsonl(ROOT/"visual_qa_release/evidence.jsonl")}
    ids={}
    empty=[]
    for s in SIZES:
        for row in jsonl(BASE/f"{s}_qa.jsonl"):
            v=row["video_id"]
            original=records[v]["qa_pairs"]
            require(row["qa_pairs"]==[q for q in original if q["is_valid"] and q["answer"]],v)
            if not row["qa_pairs"]:
                empty.append([v,s,Counter(q.get("exclusion_reason") for q in original)])
            for q in row["qa_pairs"]:
                ids[q["qa_id"]]=(s,q)
    rows=[]
    samples=list(jsonl(BASE/"review_samples.jsonl"))
    require(len(samples)==len(data["samples"])==72,"sample count")
    for i,(q,src) in enumerate(zip(data["samples"],samples),1):
        require({k:v for k,v in q.items() if k!="frames"}==src,"sample")
        rows.append([i,q["qa_id"],q["category"],q["question"],q["answer"],
                     *inspect(q,data["media"][q["video_id"]],vis)])
    repeats=Counter()
    overlap=Counter()
    for issue in jsonl(BASE/"text_checks.jsonl"):
        group=[ids[k] for k in issue["qa_ids"]]
        c=group[0][1]["category"]
        repeats[c]+=1
        if any(s=="train" for s,q in group):
            overlap.update((c,s) for s,q in group if s!="train")
    print(empty,Counter(q.get("input_type") for s,q in ids.values()),repeats,overlap,Counter(r[5] for r in rows))
    with io.StringIO(newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["번호","qa_id","유형","질문","답변","자동 대조","근거","사람 확인"])
        writer.writerows(rows)
        content=stream.getvalue().encode("utf-8-sig")
    target=PAGE/"auto_checks.csv"
    if target.exists():
        require(target.read_bytes()==content,"different auto_checks.csv already exists")
    else:
        with target.open("xb") as stream:
            stream.write(content)


if __name__=="__main__":
    main()
