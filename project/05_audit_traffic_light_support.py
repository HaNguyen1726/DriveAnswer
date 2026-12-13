from common import *
import argparse
from pathlib import Path

def bbox_size(b):
    if not isinstance(b,(list,tuple)) or len(b)!=4: return None
    x1,y1,x2,y2=map(float,b); return max(0,x2-x1),max(0,y2-y1)
def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",default="config.yaml"); a=p.parse_args(); cfg=load_config(a.config); out=Path(cfg["output_dir"])/"traffic_light_support_audit.jsonl"; out.unlink(missing_ok=True); total=0
    for path in sorted(Path(".").glob(cfg["graph_glob"])):
        g=load_graph(path); gid=infer_graph_id(path,g); rec=[]
        for n in get_nodes(g):
            if not type_matches(node_type(n,cfg),cfg["schema"]["traffic_light_types"]): continue
            state=first_present(n,["state","traffic_light_state","color"]); b=get_bbox_2d(n); s=bbox_size(b)
            if state is not None: status="STATE_ANNOTATED"
            elif b is None: status="OUT_OF_VIEW"
            elif s and s[0]>=cfg["traffic_light_min_pixel_width"] and s[1]>=cfg["traffic_light_min_pixel_height"]: status="STATE_VISUALLY_READABLE_CANDIDATE"
            else: status="STATE_VISIBLE_BUT_UNREADABLE"
            rec.append({"graph_id":gid,"sample_id":get_sample_id(n),"traffic_light_id":node_id(n,cfg),"camera_id":first_present(n,["camera_id","sensor_id","frame_id"]),"bbox_2d":b,"pixel_width":s[0] if s else None,"pixel_height":s[1] if s else None,"annotated_state":state,"support_status":status,"association_status":first_present(n,["lane_association","controlled_lane","map_association"],"ASSOCIATION_UNCERTAIN"),"requires_visual_state_annotation":state is None,"recommended_benchmark_policy":"USE_CONTROL_QUESTION" if state is not None else "MANUAL_OR_VLM_STATE_REVIEW"})
        if not rec: rec=[{"graph_id":gid,"support_status":"NO_RELEVANT_TRAFFIC_LIGHT_OBJECT","recommended_benchmark_policy":"EXCLUDE_CONTROL_DEPENDENT_QUESTION"}]
        append_jsonl(out,rec); total+=len(rec)
    print(f"Wrote {total} records to {out}")
if __name__=="__main__": main()
