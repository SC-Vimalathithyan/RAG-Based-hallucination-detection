"""Build Phase 6.4.3 claim eligibility and duplicate-exclusion manifests."""
from __future__ import annotations
import argparse, hashlib, json, unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
AUDIT=ROOT/"results/phase6/4/evidence_set_completeness_report.json"
DATA=ROOT/"data/processed/fever"
OUT=ROOT/"results/phase6/4"
SPLITS=("train","paper_dev","paper_test")

def normalize_claim(text):
    if not isinstance(text,str): raise ValueError("claim text must be a string")
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())

def load_jsonl(path):
    records=[]
    with path.open(encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            try: x=json.loads(line)
            except json.JSONDecodeError as e: raise ValueError(f"{path}:{n}: invalid JSON") from e
            if not isinstance(x,dict): raise ValueError(f"{path}:{n}: expected object")
            records.append(x)
    return records

def build(audit, claims_by_split):
    source={}
    for split,rows in claims_by_split.items():
        for c in rows:
            k=(split,str(c.get("example_id")))
            if k in source: raise ValueError(f"duplicate source claim {k}")
            if c.get("split")!=split or c.get("source_record_id") is None or c.get("example_id")!=f"FEVER:{c.get('source_record_id')}": raise ValueError(f"inconsistent source identity {k}")
            source[k]=c
    primary=[]; nei=[]; incomplete=[]; duplicate=[]; candidates=defaultdict(list)
    for rec in audit.get("claim_records",[]):
        split=rec.get("split"); eid=rec.get("example_id"); key=(split,str(eid)); c=source.get(key)
        if c is None: raise ValueError(f"audit claim missing from source records: {key}")
        if c.get("source_record_id")!=rec.get("source_record_id") or c.get("source_label")!=rec.get("source_label"): raise ValueError(f"audit/source mismatch: {key}")
        x={"example_id":eid,"source_record_id":c["source_record_id"],"split":split,"source_label":c["source_label"],"claim":c["claim"],"normalized_claim":normalize_claim(c["claim"]),"evidence_sets":c.get("evidence_sets",[]),"set_classifications":rec.get("set_classifications",[])}
        if rec["claim_category"]=="primary_eligible": primary.append(x)
        elif rec["claim_category"]=="nei_verifier_eligible":
            x["evidence_sets"]=[]; x["retrieval_recall"]="not_applicable"; x["evidence_coverage"]="not_applicable"; nei.append(x)
        elif rec["source_label"] in ("SUPPORTS","REFUTES"):
            incomplete.append({**x,"exclusion_reason":rec["claim_category"],"all_set_classifications":rec.get("set_classifications",[]),"details":rec.get("reasons",[])})
        candidates[x["normalized_claim"]].append(x)
    # Duplicate retention precedence: train, then paper_dev, then paper_test; stable ID tie-break.
    rank={"train":0,"paper_dev":1,"paper_test":2}
    for norm,group in candidates.items():
        if len({x["split"] for x in group})<2: continue
        group=sorted(group,key=lambda x:(rank[x["split"]],str(x["source_record_id"])))
        kept=group[0]
        for x in group[1:]:
            if x["split"]=="train": continue
            reason="held_out_duplicate_of_training" if kept["split"]=="train" else "test_duplicate_of_development"
            if x["split"]=="paper_dev" and kept["split"]=="train": reason="development_duplicate_of_training"
            duplicate.append({"excluded_example_id":x["example_id"],"excluded_source_record_id":x["source_record_id"],"retained_example_id":kept["example_id"],"retained_source_record_id":kept["source_record_id"],"original_split":x["split"],"retained_split":kept["split"],"original_label":x["source_label"],"normalized_claim":norm,"reason":reason})
    return {"primary":sorted(primary,key=lambda x:(rank[x["split"]],str(x["source_record_id"]))),"nei":sorted(nei,key=lambda x:(rank[x["split"]],str(x["source_record_id"]))),"incomplete":sorted(incomplete,key=lambda x:(rank[x["split"]],str(x["source_record_id"]))),"duplicate":sorted(duplicate,key=lambda x:(rank[x["original_split"]],str(x["excluded_source_record_id"]))) }

def run(audit_path=AUDIT,data_dir=DATA,out_dir=OUT):
    audit=json.loads(Path(audit_path).read_text(encoding="utf-8")); by={s:load_jsonl(Path(data_dir)/f"{s}.jsonl") for s in SPLITS}; manifests=build(audit,by)
    paths={"primary":"primary_verifier_eligible.json","nei":"nei_verifier_only_eligible.json","incomplete":"incomplete_evidence_exclusions.json","duplicate":"duplicate_claim_exclusions.json"}
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    for key,name in paths.items():
        with (out/name).open("w",encoding="utf-8",newline="\n") as f:
            json.dump({"schema_version":1,"records":manifests[key]},f,ensure_ascii=False,separators=(",",":")); f.write("\n")
    input_counts=Counter((c["split"],c["source_label"]) for rows in by.values() for c in rows)
    def mc(which): return Counter((x["split"],x["source_label"]) for x in manifests[which])
    primary_counts,nei_counts,incomplete_counts=mc("primary"),mc("nei"),mc("incomplete")
    totals={s:{"input":sum(input_counts[(s,l)] for l in ("SUPPORTS","REFUTES","NOT ENOUGH INFO")),"primary_eligible":sum(primary_counts[(s,l)] for l in ("SUPPORTS","REFUTES","NOT ENOUGH INFO")),"nei_verifier_only":sum(nei_counts[(s,l)] for l in ("SUPPORTS","REFUTES","NOT ENOUGH INFO")),"incomplete_evidence_excluded":sum(incomplete_counts[(s,l)] for l in ("SUPPORTS","REFUTES","NOT ENOUGH INFO")),"duplicate_excluded":sum(x["original_split"]==s for x in manifests["duplicate"])} for s in SPLITS}
    labels={f"{sp}|{label}":{"input_claims":input_counts[(sp,label)],"primary_evidence_eligible":primary_counts[(sp,label)],"nei_verifier_only_eligible":nei_counts[(sp,label)],"incomplete_evidence_excluded":incomplete_counts[(sp,label)]} for sp in SPLITS for label in ("SUPPORTS","REFUTES","NOT ENOUGH INFO")}
    summary={"schema_version":1,"input_audit_sha256":hashlib.sha256(Path(audit_path).read_bytes()).hexdigest(),"counts_by_split":totals,"counts_by_split_and_original_label":labels,"manifest_counts":{k:len(v) for k,v in manifests.items()},"duplicate_retention_precedence":["train","paper_dev","paper_test"],"exclusion_precedence":"Evidence eligibility and duplicate exclusion are separate manifests; duplicate exclusions may overlap any evidence category and are not added to evidence exclusions.","files":paths}
    (out/"phase6_4_3_manifest_summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return summary,manifests

def main():
    p=argparse.ArgumentParser(); p.add_argument("--audit",type=Path,default=AUDIT); p.add_argument("--data-dir",type=Path,default=DATA); p.add_argument("--output-dir",type=Path,default=OUT); a=p.parse_args(); s,_=run(a.audit,a.data_dir,a.output_dir); print(json.dumps(s,indent=2))
if __name__=="__main__": main()
