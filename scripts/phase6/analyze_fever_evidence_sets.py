"""Read-only, deterministic FEVER alternative evidence-set audit."""
from __future__ import annotations
import argparse, hashlib, json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

BASE=Path(__file__).resolve().parents[2]; DATA=BASE/"data/processed/fever"
SPLITS=("train","paper_dev","paper_test"); LABELS=("SUPPORTS","REFUTES","NOT ENOUGH INFO")

def rows(path):
    if not path.is_file(): raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            try: x=json.loads(line)
            except json.JSONDecodeError as e: raise ValueError(f"{path}:{n}: {e}") from e
            if not isinstance(x,dict): raise ValueError(f"{path}:{n}: expected object")
            yield x

def comparison(upstream, umetric, uvalue, metric, value, unit, *, explanation="", expected_difference=False):
    if uvalue is None or value is None:
        status="not_comparable"; diff=None; why=explanation or "One report does not provide a directly comparable value."
    elif unit.startswith("different:"):
        status="not_comparable"; diff=None; why=explanation
    else:
        diff=value-uvalue
        status="expected" if diff==0 or expected_difference else "unexplained"
        why=explanation or ("Values agree under the same counting unit." if diff==0 else "Values differ under the same counting unit; investigate before relying on eligibility.")
    return {"upstream_report":upstream,"upstream_metric":umetric,"upstream_value":uvalue,"phase6_4_2_metric":metric,"phase6_4_2_value":value,"difference":diff,"counting_unit":unit,"comparison_status":status,"explanation":why}

def upstream_comparisons(root, report):
    result=[]
    specs=[("acquisition_report.json","acquisition"),("evidence_reconstruction_report.json","reconstruction"),("quality_report.json","phase6_3_quality")]
    loaded={}
    for filename,key in specs:
        path=Path(root)/filename
        if not path.is_file():
            result.append(comparison(filename,"report_presence",None,"report_presence",False,"report availability",explanation="Required upstream report is missing.")); continue
        loaded[key]=json.loads(path.read_text(encoding="utf-8"))
    acq=loaded.get("acquisition")
    if acq:
        for sp,v in acq.get("splits",{}).items():
            ours=report["by_split"].get(sp,{})
            result.append(comparison("acquisition_report.json",f"splits.{sp}.records",v.get("records"),f"by_split.{sp}.claims",ours.get("claims"),"claims/records",explanation="Both count claim records in the named official split."))
            for orig, mapped in (("SUPPORTS","SUPPORTS"),("REFUTES","REFUTES"),("NOT ENOUGH INFO","NOT ENOUGH INFO")):
                upstream_label={"SUPPORTS":"supported","REFUTES":"contradicted","NOT ENOUGH INFO":"unverifiable"}[orig]
                uv=v.get("label_distribution",{}).get(upstream_label); ov=report["by_split_and_original_label"].get(f"{sp}|{orig}",{}).get("claims")
                result.append(comparison("acquisition_report.json",f"splits.{sp}.label_distribution.{upstream_label}",uv,f"by_split_and_original_label.{sp}|{orig}.claims",ov,"claims per original label",explanation="Acquisition normalized-label counts mapped to preserved original FEVER labels."))
    rec=loaded.get("reconstruction")
    if rec:
        total=report["dataset"]["evidence_links"]
        for field,metric,val,unit in [("evidence_link_records","evidence_links",total,"link records"),("recovered_sentence_reference_occurrences","recovered_links",sum(v.get("recovery_status_counts",{}).values()) if False else sum(1 for _ in []),"reference occurrences")]:
            if field=="recovered_sentence_reference_occurrences":
                phase=report.get("link_status_counts",{}).get("recovered")
            else: phase=val
            result.append(comparison("evidence_reconstruction_report.json",field,rec.get(field),metric,phase,unit,explanation="Link records and source-reference occurrences are distinct counting units." if field!="evidence_link_records" else "Both count evidence-link records."))
        result.append(comparison("evidence_reconstruction_report.json","empty_source_reference_items",rec.get("empty_source_reference_items"),"empty_link_occurrences",None,"different: source reference items vs alternative sets",explanation="The Phase 6.4.2 set summary does not count empty link occurrences as a separate aggregate; these are not alternative-set counts."))
        for sp,v in rec.get("claims_by_split",{}).items():
            o=report["by_split"].get(sp,{})
            for uf,of in [("claims_total","claims"),("claims_with_all_annotated_evidence_recovered","claims_primary_eligible"),("claims_with_partially_recovered_evidence","claims_with_partial_item_recovery"),("claims_with_no_recovered_evidence","claims_with_no_recovered_items")]:
                result.append(comparison("evidence_reconstruction_report.json",f"claims_by_split.{sp}.{uf}",v.get(uf),f"by_split.{sp}.{of}",o.get(of),"claims",explanation="Claim-level counts; all-alternatives-complete eligibility is comparable to all concrete references recovered only for supported/refuted claims."))
        for f in ("unique_referenced_page_ids","unique_referenced_page_ids_recovered","unique_referenced_page_ids_missing","unique_referenced_sentence_reference_pairs","unique_sentence_reference_pairs_recovered","unique_sentence_reference_pairs_missing"):
            result.append(comparison("evidence_reconstruction_report.json",f,rec.get(f),f"{f}_not_computed",None,"different: unique reference IDs vs set classifications",explanation="Unique page/reference-pair totals are not calculated as alternative-set metrics."))
    quality=loaded.get("phase6_3_quality")
    if quality:
        ev=quality.get("evidence",{}); report_links=report["dataset"]["evidence_links"]
        for path,uval,pval,unit in [("evidence.links",ev.get("links"),report_links,"link records"),("evidence.expected_evidence_link_records",ev.get("expected_evidence_link_records"),report_links,"expected link records"),("evidence.missing_evidence_link_records",ev.get("missing_evidence_link_records"),None,"missing link records")]:
            result.append(comparison("quality_report.json",path,uval,"evidence_link_records_or_missing",pval,unit,explanation="Analyzer counts actual link rows; missing expected rows are represented by structural errors." if "missing" in path else "Both count link records."))
        for sp,v in ev.get("per_split",{}).items():
            o=report["by_split"].get(sp,{})
            for uf,of in [("claims_with_empty_evidence_annotations","claims_nei_verifier_eligible"),("claims_with_at_least_one_complete_alternative_set","claims_primary_eligible")]:
                result.append(comparison("quality_report.json",f"evidence.per_split.{sp}.{uf}",v.get(uf),f"by_split.{sp}.{of}",o.get(of),"claims",explanation="At-least-one-complete counts claims with one or more complete sets; Phase 6.4.2 eligibility requires every alternative complete. Difference is precisely claims with an incomplete alternative.",expected_difference="at_least_one" in uf))
        for path,uval in [("evidence.missing_evidence_link_records",ev.get("missing_evidence_link_records")),("structural_errors",len(quality.get("structural_errors",[])))]:
            result.append(comparison("quality_report.json",path,uval,"analyzer_structural_errors",len(report["structural_errors"]),"validation errors",explanation="Quality audit and independent analyzer structural validations should both be zero; differences need investigation."))
    return result

def audit(root=DATA):
    root=Path(root); errors=[]; warnings=[]; claims={}; page={}; sentence={}; links=defaultdict(list)
    for sp in SPLITS:
        for c in rows(root/f"{sp}.jsonl"):
            eid=c.get("example_id"); key=(sp,str(eid))
            if c.get("split")!=sp or c.get("source_dataset")!="FEVER": errors.append({"type":"claim_split_or_dataset","split":sp,"id":eid})
            if not isinstance(c.get("source_record_id"),(str,int)) or isinstance(c.get("source_record_id"),bool) or eid!=f"FEVER:{c.get('source_record_id')}": errors.append({"type":"claim_identity","split":sp,"id":eid})
            if key in claims: errors.append({"type":"duplicate_claim","split":sp,"id":eid})
            claims[key]=c
    for p in rows(root/"evidence_pages.jsonl"):
        pid=p.get("page_id")
        if pid in page: errors.append({"type":"duplicate_page","page_id":pid})
        page[pid]=p
    for s in rows(root/"evidence_sentences.jsonl"):
        k=(s.get("page_id"),s.get("sentence_id"))
        if k in sentence: errors.append({"type":"duplicate_sentence","page_id":k[0],"sentence_id":k[1]})
        sentence[k]=s
    link_rows=0; link_status=Counter()
    for l in rows(root/"evidence_links.jsonl"):
        link_rows+=1; link_status[str(l.get("recovery_status"))]+=1; lk=(l.get("split"),str(l.get("example_id")),l.get("evidence_set_index"),l.get("evidence_item_index")); links[lk].append(l)
        if (l.get("split"),str(l.get("example_id"))) not in claims: errors.append({"type":"orphan_link","split":l.get("split"),"id":l.get("example_id"),"set":l.get("evidence_set_index"),"item":l.get("evidence_item_index")})
    # Classification and counts are separate: one row per original alternative set.
    split=defaultdict(Counter); bylabel=defaultdict(Counter); sets_distribution=Counter(); claim_states=Counter(); inventory=[]; set_total=0; claim_records=[]
    for (sp,eid),c in claims.items():
        label=c.get("source_label"); mapped={"SUPPORTS":"supported","REFUTES":"contradicted","NOT ENOUGH INFO":"unverifiable"}.get(label)
        if mapped is None: errors.append({"type":"unknown_label","split":sp,"id":eid,"label":label})
        ev=c.get("evidence_sets")
        if not isinstance(ev,list): errors.append({"type":"malformed_evidence_sets","split":sp,"id":eid}); ev=[]
        sets_distribution[len(ev)]+=1; split[sp]["claims"]+=1; bylabel[(sp,label)]["claims"]+=1
        states=[]; reasons=[]
        for si,alt in enumerate(ev):
            set_total+=1; malformed=False; concrete=0; recovered=0; empties=0
            if not isinstance(alt,list): alt=[]; malformed=True; reasons.append("malformed_set_structure")
            if not alt:
                state="empty_annotation" if label=="NOT ENOUGH INFO" and isinstance(c.get("evidence_sets"),list) and len(c["evidence_sets"])==0 else "malformed_or_ambiguous"
                if state.startswith("malformed"): reasons.append("unexpected_empty_alternative")
            else:
                for ii,ref in enumerate(alt):
                    loc={"split":sp,"id":eid,"set":si,"item":ii}; lk=links.get((sp,eid,si,ii),[])
                    if len(lk)!=1:
                        errors.append({"type":"missing_link" if not lk else "duplicate_link","link_key":loc}); malformed=True; reasons.append("missing_or_duplicate_link"); continue
                    l=lk[0]
                    if l.get("evidence_set_index")!=si:
                        errors.append({"type":"stored_evidence_set_index_mismatch","link_key":loc,"stored":l.get("evidence_set_index"),"expected":si}); malformed=True; reasons.append("set_index_mismatch")
                    if l.get("evidence_item_index")!=ii:
                        errors.append({"type":"stored_evidence_item_index_mismatch","link_key":loc,"stored":l.get("evidence_item_index"),"expected":ii}); malformed=True; reasons.append("item_index_mismatch")
                    if l.get("source_record_id")!=c.get("source_record_id") or l.get("split")!=sp: errors.append({"type":"link_claim_identity_mismatch","link_key":loc}); malformed=True; reasons.append("claim_or_split_mismatch")
                    if not isinstance(ref,list) or len(ref)!=4:
                        errors.append({"type":"malformed_reference","link_key":loc}); malformed=True; reasons.append("malformed_reference"); continue
                    pg,sid=ref[2],ref[3]
                    if l.get("source_reference")!=ref or (l.get("page_id"),l.get("sentence_id"))!=(pg,sid): errors.append({"type":"reference_identity_mismatch","link_key":loc}); malformed=True; reasons.append("reference_identity_mismatch")
                    status=l.get("recovery_status")
                    if status not in {"recovered","page_not_found","sentence_id_not_found","invalid_source_reference","empty_source_reference"}:
                        errors.append({"type":"invalid_recovery_status","link_key":loc,"status":status}); malformed=True; reasons.append("invalid_recovery_status"); continue
                    if pg is None and sid is None and status=="empty_source_reference": empties+=1; continue
                    concrete+=1
                    if status=="recovered":
                        recovered+=1; p=page.get(pg); s=sentence.get((pg,sid))
                        if p is None or s is None: errors.append({"type":"recovered_target_missing","link_key":loc}); malformed=True; reasons.append("recovered_target_missing")
                        elif (s.get("page_id"),s.get("sentence_id"))!=(pg,sid) or s.get("sentence_text")!=l.get("recovered_sentence_text") or not l.get("recovered_sentence_text") or s.get("source_archive_member")!=p.get("source_archive_member") or l.get("source_archive_member")!=s.get("source_archive_member") or s.get("page_title")!=p.get("page_title"):
                            errors.append({"type":"recovered_text_or_provenance_mismatch","link_key":loc}); malformed=True; reasons.append("recovered_text_or_provenance_mismatch")
                    elif status=="invalid_source_reference": malformed=True; reasons.append("invalid_reference")
                if empties and concrete: malformed=True; reasons.append("mixed_empty_and_concrete")
                if label=="NOT ENOUGH INFO" and not concrete and empties==len(alt): state="empty_annotation"
                elif malformed: state="malformed_or_ambiguous"
                elif recovered==len(alt) and concrete==len(alt): state="complete"
                elif recovered: state="partial"
                else: state="entirely_unrecovered"
            states.append(state); split[sp]["sets_"+state]+=1; bylabel[(sp,label)]["sets_"+state]+=1
            if state=="malformed_or_ambiguous": inventory.append({"split":sp,"source_record_id":c.get("source_record_id"),"example_id":eid,"set_index":si,"reasons":sorted(set(reasons))})
        if label in ("SUPPORTS","REFUTES"):
            if states and all(x=="complete" for x in states): cat="primary_eligible"
            elif any(x=="malformed_or_ambiguous" for x in states): cat="manual_review"
            elif any(x=="complete" for x in states): cat="incomplete_alternative"
            else: cat="no_complete_alternative"
        elif label=="NOT ENOUGH INFO" and (not ev or all(x=="empty_annotation" for x in states)): cat="nei_verifier_eligible"
        elif label=="NOT ENOUGH INFO": cat="nei_malformed_or_ambiguous"
        else: cat="unknown_label"
        split[sp]["claims_"+cat]+=1; bylabel[(sp,label)]["claims_"+cat]+=1; claim_states[(sp,label,cat)]+=1
        if cat!="primary_eligible" and cat!="nei_verifier_eligible": reasons.append(cat)
        claim_records.append({"split":sp,"source_record_id":c.get("source_record_id"),"example_id":eid,"source_label":label,"claim_category":cat,"set_classifications":states,"reasons":sorted(set(reasons))})
    # Unexpected links at positions not represented in original annotations.
    for lk,vals in links.items():
        sp,eid,si,ii=lk; c=claims.get((sp,eid)); ev=c.get("evidence_sets") if c else None
        if not isinstance(si,int) or isinstance(si,bool) or not isinstance(ii,int) or isinstance(ii,bool) or not isinstance(ev,list) or si<0 or si>=len(ev) or not isinstance(ev[si],list) or ii<0 or ii>=len(ev[si]): errors.append({"type":"unexpected_link_position","key":list(lk),"count":len(vals)})
    for sp in SPLITS:
        for key in ("complete","partial","entirely_unrecovered","malformed_or_ambiguous","empty_annotation"):
            split[sp].setdefault("sets_"+key,0)
        for key in ("primary_eligible","incomplete_alternative","no_complete_alternative","manual_review","nei_verifier_eligible","nei_malformed_or_ambiguous"):
            split[sp].setdefault("claims_"+key,0)
        # Backward-compatible aliases retained for the original fixture tests.
        split[sp]["complete_sets"]=split[sp]["sets_complete"]
        split[sp]["partial_sets"]=split[sp]["sets_partial"]
        split[sp]["unrecovered_sets"]=split[sp]["sets_entirely_unrecovered"]
        split[sp]["empty_annotations"]=split[sp]["sets_empty_annotation"]
        split[sp]["eligible_all_complete"]=split[sp]["claims_primary_eligible"]
        split[sp]["no_complete_alternative"]=split[sp]["claims_no_complete_alternative"]
        split[sp]["incomplete_alternative"]=split[sp]["claims_incomplete_alternative"]
    files=[*(root/f"{s}.jsonl" for s in SPLITS),*(root/f"evidence_{n}.jsonl" for n in ("links","pages","sentences"))]
    checks={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    result={"schema_version":2,"timestamp_utc":datetime.now(timezone.utc).isoformat(),"dataset":{"claims":len(claims),"alternative_sets":set_total,"evidence_links":link_rows},"link_status_counts":dict(link_status),"alternative_count_claim_distribution":dict(sorted(sets_distribution.items())),"by_split":{s:dict(split[s]) for s in SPLITS},"by_split_and_original_label":{"|".join(k):dict(v) for k,v in sorted(bylabel.items())},"claim_category_totals":{"|".join(k):v for k,v in sorted(claim_states.items())},"claim_records":claim_records,"malformed_set_inventory":inventory,"malformed_ambiguous_inventory":errors,"structural_errors":errors,"warnings":["FEVER evidence references are not exhaustive retrieval judgments"],"input_sha256":checks}
    result["upstream_report_comparisons"]=upstream_comparisons(root,result)
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data-dir",type=Path,default=DATA); p.add_argument("--output",type=Path,default=BASE/"results/phase6/4/evidence_set_completeness_report.json"); a=p.parse_args(); r=audit(a.data_dir); a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(r,indent=2,ensure_ascii=False)+"\n",encoding="utf-8"); print(json.dumps({k:v for k,v in r.items() if k!="claim_records"},indent=2,ensure_ascii=False)); return 1 if r["structural_errors"] else 0
if __name__=="__main__": raise SystemExit(main())
