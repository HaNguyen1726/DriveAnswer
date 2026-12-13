from common import *
from collections import defaultdict
from itertools import combinations
import argparse
from pathlib import Path

def labels(a,b,cfg):
    dx,dy=a[0]-b[0],a[1]-b[1]; r=[]
    if dx>cfg["tau_long_m"]: r.append("AHEAD_OF")
    elif dx<-cfg["tau_long_m"]: r.append("BEHIND")
    if dy>cfg["tau_lat_m"]: r.append("LEFT_OF")
    elif dy<-cfg["tau_lat_m"]: r.append("RIGHT_OF")
    d=ground_distance(a,b)
    if d<=cfg["near_distance_m"]: r.append("NEAR")
    return r or ["OVERLAPPING_OR_UNRESOLVED"],d

def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",default="config.yaml"); a=p.parse_args(); cfg=load_config(a.config); out=Path(cfg["output_dir"])/"temporal_relation_changes.jsonl"; out.unlink(missing_ok=True); total=0; w=int(cfg["window_length"])
    for path in sorted(Path(".").glob(cfg["graph_glob"])):
        g=load_graph(path); gid=infer_graph_id(path,g); bys=defaultdict(list)
        for n in get_nodes(g):
            if type_matches(node_type(n,cfg),cfg["schema"]["agent_state_types"]) and get_sample_id(n) and vector3(n): bys[str(get_sample_id(n))].append(n)
        samples=sorted(bys.items(),key=lambda kv:min([timestamp_seconds(x) or 0 for x in kv[1]] or [0])); batch=[]
        for i in range(len(samples)-w+1):
            sid0,s0=samples[i]; sid1,s1=samples[i+w-1]; t0={str(get_track_id(x)):x for x in s0 if get_track_id(x)}; t1={str(get_track_id(x)):x for x in s1 if get_track_id(x)}
            for ta,tb in combinations(sorted(set(t0)&set(t1)),2):
                a0,b0,a1,b1=vector3(t0[ta]),vector3(t0[tb]),vector3(t1[ta]),vector3(t1[tb]); r0,d0=labels(a0,b0,cfg); r1,d1=labels(a1,b1,cfg); ch=[]
                if set(r0)==set(r1): ch.append("UNCHANGED")
                else:
                    ch += [f"CHANGED_TO_{r}" for r in r1 if r not in r0]; ch += [f"LEAVING_{r}" for r in r0 if r not in r1]
                delta=d1-d0
                if delta<=-cfg["minimum_relation_change_m"]: ch.append("APPROACHING")
                elif delta>=cfg["minimum_relation_change_m"]: ch.append("SEPARATING")
                batch.append({"graph_id":gid,"subject_track_id":ta,"object_track_id":tb,"sample_t0":sid0,"sample_t1":sid1,"relation_t0":r0,"relation_t1":r1,"distance_t0_m":d0,"distance_t1_m":d1,"distance_change_m":delta,"change_labels":ch or ["UNCHANGED"],"derivation_version":"temporal_relation_v1"})
        append_jsonl(out,batch); total+=len(batch)
    print(f"Wrote {total} records to {out}")
if __name__=="__main__": main()
