#!/usr/bin/env python3
"""
43_reconcile_and_complete_mini_v4.py

Correction to V3: do NOT exclude a record merely because its case_id begins
with L3AUDIT_. Some valid benchmark sequence records were deliberately derived
from an L3 audit anchor and retain that identifier (notably QF_RELATIVE_MOTION).

A record is calibration-only only when its current family payload itself is
not a complete benchmark instance.

Run:
  cd ~/Desktop/nuscenes/driveanswer_world_truth_completion
  python 43_reconcile_and_complete_mini_v4.py
"""

from __future__ import annotations
import argparse, csv, json, re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

EXACT_FAMILIES = {
    "QF_SPATIAL_RELATION","QF_MAP_RELATION","QF_MOTION_STATE",
    "QF_RELATIVE_MOTION","QF_TEMPORAL_RELATION_CHANGE",
    "QF_PAIRWISE_DISTANCE_CHANGE","QF_TEMPORAL_RELATION_PERSISTENCE",
    "QF_TEMPORAL_RELATION_TRANSITION","QF_TEMPORAL_RECOVERY",
    "QF_CROSS_VIEW_RECOVERY","QF_EVIDENCE_CONDITIONED_DECISION",
}
TEMPORAL_SEQ = {
    "QF_RELATIVE_MOTION","QF_PAIRWISE_DISTANCE_CHANGE",
    "QF_TEMPORAL_RELATION_PERSISTENCE","QF_TEMPORAL_RELATION_TRANSITION",
}
DECISION="QF_EVIDENCE_CONDITIONED_DECISION"

def norm(v): return "" if v is None else str(v).strip()
def upper(v): return norm(v).upper().replace(" ","_").replace("-","_")

def read_jsonl(p):
    with p.open(encoding="utf-8") as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def write_jsonl(p, rows):
    with p.open("w",encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")

def walk(obj):
    if isinstance(obj,dict):
        yield obj
        for v in obj.values(): yield from walk(v)
    elif isinstance(obj,list):
        for v in obj: yield from walk(v)

def recursive_values(obj, keys):
    wanted=set(keys); out=[]
    for d in walk(obj):
        for k in wanted:
            if k in d: out.append(d[k])
    return out

def case_id(r):
    return norm(r.get("case_id") or r.get("question_id") or r.get("id"))

def cand(r):
    if isinstance(r.get("candidate"),dict): return r["candidate"]
    if isinstance(r.get("source_record"),dict):
        s=r["source_record"]
        return s.get("candidate",s) if isinstance(s,dict) else r
    return r

def human(r):
    out={}
    for obj in (r.get("review"),r.get("human")):
        if isinstance(obj,dict): out.update(obj)
    return out

def hfield(r,*keys):
    h=human(r)
    for k in keys:
        if norm(h.get(k)): return upper(h[k])
    return ""

def family(r):
    c=cand(r)
    for obj in (c,r):
        for k in ("question_family","normalized_family","family"):
            f=upper(obj.get(k))
            if f in EXACT_FAMILIES: return f
    cid=case_id(r).upper()
    mapping=(
        ("PAIRWISE_DISTANCE_CHANGE","QF_PAIRWISE_DISTANCE_CHANGE"),
        ("TEMPORAL_RELATION_PERSISTENCE","QF_TEMPORAL_RELATION_PERSISTENCE"),
        ("TEMPORAL_RELATION_TRANSITION","QF_TEMPORAL_RELATION_TRANSITION"),
        ("TEMPORAL_RELATION_CHANGE","QF_TEMPORAL_RELATION_CHANGE"),
        ("RELATIVE_MOTION","QF_RELATIVE_MOTION"),
        ("MOTION_STATE","QF_MOTION_STATE"),
        ("SPATIAL_RELATION","QF_SPATIAL_RELATION"),
        ("MAP_RELATION","QF_MAP_RELATION"),
    )
    for t,f in mapping:
        if t in cid:return f
    if cid.startswith("TR_"): return "QF_TEMPORAL_RECOVERY"
    if cid.startswith("CV_"): return "QF_CROSS_VIEW_RECOVERY"
    if cid.startswith("DD_"): return DECISION
    return "UNKNOWN"

def qtext(r):
    c=cand(r); h=human(r)
    if norm(h.get("corrected_question")): return norm(h["corrected_question"])
    for o in (c,r):
        for k in ("benchmark_question","question","question_text","generated_question"):
            if norm(o.get(k)): return norm(o[k])
    return ""

def answer(r):
    c=cand(r); h=human(r)
    for k in ("corrected_answer","correct_answer","reference_answer"):
        v=upper(h.get(k))
        if v and v not in {"UNRESOLVED","UNKNOWN","NOT_APPLICABLE"}: return v,f"human:{k}"
    for k in ("reference_answer","automatic_reference_answer","automatic_answer","correct_answer","gold_answer"):
        v=upper(c.get(k))
        if v and v not in {"UNRESOLVED","UNKNOWN","NOT_APPLICABLE","NONE"}:
            return v,f"candidate:{k}"
    raw=c.get("raw_record")
    if isinstance(raw,dict):
        for k in ("reference_answer","label","provisional_target_label"):
            v=upper(raw.get(k))
            if v and v not in {"UNRESOLVED","UNKNOWN","NOT_APPLICABLE"}:
                return v,f"raw_record:{k}"
        dec=hfield(r,"case_decision","final_status")
        if dec in {"ACCEPT","ACCEPTED"}:
            v=upper(raw.get("provisional_label"))
            if v:return v,"human_accepted:provisional_label"
    return "",""

def actual_sequence(c):
    frames=c.get("frames")
    if isinstance(frames,list) and len(frames)>=2:
        return True
    n=c.get("sequence_length")
    if isinstance(n,(int,float)) and n>=2:
        return True
    ts=c.get("selected_sample_tokens")
    if isinstance(ts,list) and len(ts)>=2:
        return True
    asa=c.get("automatic_support_assessment")
    if isinstance(asa,dict) and isinstance(asa.get("selected_temporal_trace"),dict):
        return True
    return False

def calibration_only(r,f):
    c=cand(r)
    # Key correction: L3AUDIT_ prefix alone is NOT enough.
    if f=="QF_RELATIVE_MOTION" and actual_sequence(c):
        return False
    if f in {"QF_PAIRWISE_DISTANCE_CHANGE","QF_TEMPORAL_RELATION_PERSISTENCE",
             "QF_TEMPORAL_RELATION_TRANSITION"} and actual_sequence(c):
        return False
    if f=="QF_MOTION_STATE":
        # These audit-derived records were never given a benchmark answer.
        return upper(c.get("automatic_answer"))=="NOT_APPLICABLE"
    if f=="QF_TEMPORAL_RELATION_CHANGE":
        # Aggregate L3 relation audit without actual sequence input.
        return not actual_sequence(c)
    if f==DECISION:
        # Single L3-audit decision placeholders are calibration assets;
        # proper decision candidates are separately rebuilt as sequences.
        return case_id(r).upper().startswith("L3AUDIT_") and not actual_sequence(c)
    return False

def crossview(c):
    labels=c.get("automatic_labels",{})
    if not isinstance(labels,dict): labels={}
    elig=upper(labels.get("family_eligibility"))
    if elig in {"NOT_ELIGIBLE","INELIGIBLE","FALSE","FAIL"}:
        return False,"EXPLICIT_NOT_ELIGIBLE"
    av=upper(labels.get("anchor_visibility"))
    sv=upper(labels.get("support_visibility"))
    ident=upper(labels.get("cross_view_identity_match"))
    if av in {"PARTIALLY_VISIBLE","NOT_VISIBLE","UNAVAILABLE","AMBIGUOUS"} and \
       sv in {"VISIBLE","OBSERVABLE","FULLY_VISIBLE"} and \
       (ident.startswith("SUPPORTED") or ident in {"MATCHED","SAME_STATE_ID"}):
        return True,"AUTOMATIC_LABELS"
    ev=c.get("evidence")
    if isinstance(ev,list) and len(ev)>=2:
        def obs(frame):
            x=frame.get("observations",[])
            return x[0] if isinstance(x,list) and x and isinstance(x[0],dict) else {}
        a,s=obs(ev[0]),obs(ev[1])
        avf=a.get("visible_fraction_estimate"); svf=s.get("visible_fraction_estimate")
        weak=bool(a.get("boundary_clipped")) or upper(a.get("observability"))=="PARTIALLY_OBSERVABLE" or \
             (isinstance(avf,(int,float)) and avf<.4)
        clean=upper(s.get("observability"))=="OBSERVABLE" and \
              (not isinstance(svf,(int,float)) or svf>=.6)
        same=norm(a.get("state_id")) and norm(a.get("state_id"))==norm(s.get("state_id"))
        if weak and clean and same:return True,"DIRECT_EVIDENCE"
    return None,"UNCONFIRMED"

def temporal_visible(c, min_px):
    # Relative motion is target-vs-ego, not a two-endpoint pair.
    if family({"candidate":c})=="QF_RELATIVE_MOTION":
        frames=c.get("frames",[])
        if not isinstance(frames,list) or len(frames)<2:return None
        # Accept calibrated eligibility if sequence already passed support assessment.
        elig=upper(c.get("automatic_family_eligibility"))
        suff=upper(c.get("automatic_sufficiency"))
        ans=upper(c.get("automatic_answerability"))
        if elig=="ELIGIBLE" and suff=="SUFFICIENT" and ans=="ANSWERABLE":
            return True
        return None

    asa=c.get("automatic_support_assessment",{})
    tr=asa.get("selected_temporal_trace") if isinstance(asa,dict) else None
    if not isinstance(tr,dict): return None
    obs=tr.get("observation_records")
    if not isinstance(obs,list) or not obs:return None
    by=defaultdict(dict)
    for o in obs:
        role=upper(o.get("entity_role")); t=o.get("timestep_index")
        if role in {"ENDPOINT_A","ENDPOINT_B"} and isinstance(t,int):by[t][role]=o
    if not by:return None
    ts=sorted(by)
    f=family({"candidate":c})
    req=ts if f=="QF_TEMPORAL_RELATION_PERSISTENCE" else [ts[0],ts[-1]]
    for t in req:
        for role in ("ENDPOINT_A","ENDPOINT_B"):
            o=by[t].get(role)
            if not o:return False
            ph=o.get("pixel_height"); vf=o.get("visible_fraction_estimate")
            if isinstance(ph,(int,float)) and ph<min_px:return False
            if isinstance(vf,(int,float)) and vf<.4:return False
            if o.get("boundary_clipped"):return False
            if upper(o.get("observability")) not in {"","OBSERVABLE"}:return False
    return True

def classify(r,min_px):
    c=cand(r); f=family(r); q=qtext(r); a,prov=answer(r)
    dec=hfield(r,"case_decision","final_status")
    grounding=hfield(r,"grounding","identity_grounding","grounding_status")
    reasons=[]; warnings=[]

    if calibration_only(r,f):
        st="EXCLUDE_CALIBRATION_ONLY"; reasons=["CALIBRATION_ASSET_NOT_FINAL_INSTANCE"]
    elif dec in {"REJECT","REPLACE"}:
        st="EXCLUDE_REJECTED"; reasons=["HUMAN_REJECTED"]
    elif grounding=="INCORRECT":
        st="EXCLUDE_REJECTED"; reasons=["GROUNDING_FAILED"]
    elif grounding in {"AMBIGUOUS","UNSUPPORTED"}:
        st="NEEDS_HUMAN_REVIEW"; reasons=["GROUNDING_AMBIGUOUS"]
    elif f==DECISION:
        st="NEEDS_GENERATION"; reasons=["REGENERATE_AS_TEMPORAL_DECISION_SEQUENCE"]
    elif f=="QF_CROSS_VIEW_RECOVERY":
        cv,mode=crossview(c)
        if cv is False: st="NEEDS_REGENERATION"; reasons=["CROSS_VIEW_STRUCTURALLY_INELIGIBLE"]
        elif cv is None:
            st="NEEDS_HUMAN_REVIEW"; reasons=["CROSS_VIEW_CONTRAST_UNCONFIRMED"]
        elif not q or not a:
            st="NEEDS_HUMAN_REVIEW"; reasons=["MISSING_QUESTION_OR_REFERENCE"]
        else: st="READY"
    elif f in TEMPORAL_SEQ:
        tv=temporal_visible(c,min_px)
        if tv is False: st="NEEDS_REGENERATION"; reasons=["TEMPORAL_FOREGROUND_VISIBILITY_FAILED"]
        elif tv is None: st="NEEDS_HUMAN_REVIEW"; reasons=["TEMPORAL_SEQUENCE_EVIDENCE_UNCONFIRMED"]
        elif not q: st="NEEDS_GENERATION"; reasons=["MISSING_QUESTION"]
        elif not a: st="NEEDS_GENERATION"; reasons=["REFERENCE_ANSWER_NOT_RECOVERED"]
        else: st="READY"
    elif f=="QF_TEMPORAL_RECOVERY":
        # Preserve human-reviewed/current calibrated recovery cases from V3 logic.
        if not q or not a:
            st="NEEDS_HUMAN_REVIEW"; reasons=["MISSING_QUESTION_OR_REFERENCE"]
        else: st="READY"
    else:
        if not q: st="NEEDS_GENERATION"; reasons=["MISSING_QUESTION"]
        elif not a: st="NEEDS_HUMAN_REVIEW"; reasons=["REFERENCE_ANSWER_NOT_VERIFIED"]
        else: st="READY"

    return {
        "case_id":case_id(r),"question_family":f,"question":q,
        "reference_answer":a,"reference_answer_provenance":prov,
        "sufficiency":hfield(r,"sufficiency","human_sufficiency","sufficiency_label") or upper(c.get("automatic_sufficiency")),
        "answerability":hfield(r,"answerability","human_answerability","answer_abstain_target") or upper(c.get("automatic_answerability")),
        "human_decision":dec,"grounding":grounding,
        "reconciliation_status":st,"reconciliation_reasons":reasons,
        "reconciliation_warnings":warnings,
        "leakage_group":r.get("leakage_group"),"source_record":r,
    }

def split(ready,n):
    by=defaultdict(list)
    for r in ready:by[r["question_family"]].append(r)
    few=[]; groups=set()
    for f,rows in sorted(by.items()):
        rows=sorted(rows,key=lambda x:(0 if x["human_decision"] in {"ACCEPT","ACCEPTED"} else 1,x["case_id"]))
        for r in rows:
            if sum(1 for x in few if x["question_family"]==f)>=n:break
            g=r["leakage_group"] or "case:"+r["case_id"]
            if g in groups:continue
            few.append(r);groups.add(g)
    ids={r["case_id"] for r in few}
    gold=[r for r in ready if r["case_id"] not in ids and (r["leakage_group"] or "case:"+r["case_id"]) not in groups]
    return few,gold

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=Path.home()/"Desktop/nuscenes/driveanswer_world_truth_completion")
    ap.add_argument("--foreground-min-px",type=float,default=24.0)
    ap.add_argument("--fewshot-per-family",type=int,default=3)
    args=ap.parse_args()
    root=args.root.expanduser().resolve()
    source=root/"driveanswer_mini_release_candidate"/"audit_all.jsonl"
    out=root/"driveanswer_mini_reconciled_v4";out.mkdir(parents=True,exist_ok=True)
    rows=[r for r in read_jsonl(source) if family(r) in EXACT_FAMILIES]
    rec=[classify(r,args.foreground_min_px) for r in rows]
    ready=[r for r in rec if r["reconciliation_status"]=="READY"]
    few,gold=split(ready,args.fewshot_per_family)
    statuses=("NEEDS_HUMAN_REVIEW","NEEDS_GENERATION","NEEDS_REGENERATION")
    write_jsonl(out/"mini_reconciled_all.jsonl",rec)
    write_jsonl(out/"mini_benchmark_ready.jsonl",ready)
    for s in statuses:
        write_jsonl(out/("mini_"+s.lower()+".jsonl"),[r for r in rec if r["reconciliation_status"]==s])
    write_jsonl(out/"mini_excluded.jsonl",[r for r in rec if r["reconciliation_status"].startswith("EXCLUDE")])
    write_jsonl(out/"fewshot_frozen.jsonl",few)
    write_jsonl(out/"gold_frozen_candidates.jsonl",gold)
    few_ids={r["case_id"] for r in few}
    qwen=[{
        "case_id":r["case_id"],"question_family":r["question_family"],
        "question":r["question"],"reference_answer":r["reference_answer"],
        "sufficiency":r["sufficiency"],"answerability":r["answerability"],
        "leakage_group":r["leakage_group"]
    } for r in ready if r["case_id"] not in few_ids]
    write_jsonl(out/"mini_qwen_benchmark_index.jsonl",qwen)

    st=Counter(r["reconciliation_status"] for r in rec)
    fams=defaultdict(Counter)
    for r in rec:fams[r["question_family"]][r["reconciliation_status"]]+=1
    summary={
        "status_counts":dict(st),
        "exact_family_status_counts":{k:dict(v) for k,v in sorted(fams.items())},
        "ready_count":len(ready),
        "ready_by_family":dict(Counter(r["question_family"] for r in ready)),
        "fewshot_count":len(few),
        "fewshot_by_family":dict(Counter(r["question_family"] for r in few)),
        "gold_candidate_count":len(gold),
        "gold_by_family":dict(Counter(r["question_family"] for r in gold)),
        "qwen_benchmark_count":len(qwen),
        "correction":"L3AUDIT identifier alone no longer implies calibration-only; valid temporal sequence records are retained."
    }
    (out/"reconciliation_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("=== DRIVEANSWER MINI RECONCILIATION V4 ===")
    print(json.dumps(summary,indent=2))
    print("Wrote:",out)

if __name__=="__main__":
    main()
