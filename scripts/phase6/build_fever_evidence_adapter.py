"""Resolve accepted FEVER manifests into isolated verifier evidence inputs."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]; DATA=ROOT/"data/processed/fever"; MAN=ROOT/"results/phase6/4"; OUT=ROOT/"results/phase6/4_4"
def jsonl(path):
    if not path.is_file(): raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            try: x=json.loads(line)
            except json.JSONDecodeError as e: raise ValueError(f"invalid JSON {path}:{n}") from e
            if not isinstance(x,dict): raise ValueError(f"non-object {path}:{n}")
            yield x
def load(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def resolve(primary,nei,links,pages,sentences):
    result=[]; seen=set()
    for c in primary:
        identity=(c["split"],c["example_id"],c["source_record_id"])
        if identity in seen: raise ValueError(f"duplicate manifest claim identity {identity}")
        seen.add(identity)
        for si,alt in enumerate(c["evidence_sets"]):
            ev=[]
            for ii,ref in enumerate(alt):
                if not isinstance(ref,list) or len(ref)!=4: raise ValueError(f"invalid source ref {identity} set {si} item {ii}")
                key=(c["split"],c["example_id"],si,ii); found=links.get(key,[])
                if len(found)!=1: raise ValueError(f"expected exactly one link for {key}, got {len(found)}")
                l=found[0]; pg,sid=ref[2],ref[3]
                if l.get("source_record_id")!=c["source_record_id"] or l.get("evidence_set_index")!=si or l.get("evidence_item_index")!=ii or l.get("source_reference")!=ref or (l.get("page_id"),l.get("sentence_id"))!=(pg,sid) or l.get("recovery_status")!="recovered": raise ValueError(f"link identity/status mismatch {key}")
                p=pages.get(pg); s=sentences.get((pg,sid))
                if p is None or s is None: raise ValueError(f"recovered page/sentence missing for {key}")
                text=l.get("recovered_sentence_text")
                if not text or text!=s.get("sentence_text") or l.get("source_archive_member")!=s.get("source_archive_member") or s.get("source_archive_member")!=p.get("source_archive_member") or s.get("page_title")!=p.get("page_title"): raise ValueError(f"provenance/text mismatch {key}")
                ev.append({"evidence_document_id":f"FEVER-WIKI:{pg}:{sid}","page_id":pg,"sentence_id":sid,"text":text,"source_archive_member":l["source_archive_member"],"source_claim_id":c["example_id"],"source_record_id":c["source_record_id"],"evidence_set_index":si,"evidence_item_index":ii,"source_reference":ref})
            result.append({"input_type":"primary_verifier","claim_id":c["example_id"],"source_record_id":c["source_record_id"],"split":c["split"],"source_label":c["source_label"],"claim":c["claim"],"evidence_set_index":si,"evidence":ev,"retrieval_metrics":"not_applicable_gold_evidence_supplied"})
    nei_out=[]
    for c in nei:
        if c.get("source_label")!="NOT ENOUGH INFO" or c.get("evidence_sets")!=[]: raise ValueError(f"invalid NEI manifest record {c.get('example_id')}")
        nei_out.append({"input_type":"nei_verifier_only","claim_id":c["example_id"],"source_record_id":c["source_record_id"],"split":c["split"],"source_label":c["source_label"],"claim":c["claim"],"evidence":[],"retrieval_recall":"not_applicable","evidence_coverage":"not_applicable"})
    return result,nei_out
def run(manifest_dir=MAN,data_dir=DATA,out_dir=OUT):
    md=Path(manifest_dir); dd=Path(data_dir)
    primary=load(md/"primary_verifier_eligible.json")["records"]; nei=load(md/"nei_verifier_only_eligible.json")["records"]
    links={};
    for l in jsonl(dd/"evidence_links.jsonl"): links.setdefault((l.get("split"),l.get("example_id"),l.get("evidence_set_index"),l.get("evidence_item_index")),[]).append(l)
    pages={x["page_id"]:x for x in jsonl(dd/"evidence_pages.jsonl")}; sentences={(x["page_id"],x["sentence_id"]):x for x in jsonl(dd/"evidence_sentences.jsonl")}
    main,empty=resolve(primary,nei,links,pages,sentences); out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    for name,records in (("primary_verifier_inputs.jsonl",main),("nei_verifier_inputs.jsonl",empty)):
        with (out/name).open("w",encoding="utf-8",newline="\n") as f:
            for x in records: f.write(json.dumps(x,ensure_ascii=False,separators=(",",":"))+"\n")
    summary={"schema_version":1,"primary_claims":len(primary),"primary_alternative_inputs":len(main),"nei_verifier_inputs":len(empty),"primary_inputs_by_split":{},"nei_inputs_by_split":{},"input_manifest_sha256":{n:hashlib.sha256((md/n).read_bytes()).hexdigest() for n in ("primary_verifier_eligible.json","nei_verifier_only_eligible.json")}}
    for split in ("train","paper_dev","paper_test"):
        summary["primary_inputs_by_split"][split]=sum(x["split"]==split for x in main); summary["nei_inputs_by_split"][split]=sum(x["split"]==split for x in empty)
    (out/"adapter_summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",encoding="utf-8"); return summary
def main():
    p=argparse.ArgumentParser(); p.add_argument("--manifest-dir",type=Path,default=MAN); p.add_argument("--data-dir",type=Path,default=DATA); p.add_argument("--output-dir",type=Path,default=OUT); a=p.parse_args(); print(json.dumps(run(a.manifest_dir,a.data_dir,a.output_dir),indent=2))
if __name__=="__main__": main()
