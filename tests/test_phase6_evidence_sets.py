import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/phase6"))
from analyze_fever_evidence_sets import audit
from analyze_fever_evidence_sets import comparison

def write(path, rows): path.write_text("".join(json.dumps(x)+"\n" for x in rows),encoding="utf-8")
def fixture(tmp, alternatives, label="SUPPORTS", omit=(), duplicate=(), mutate=None, claim_present=True):
    tmp.mkdir(); c={"example_id":"FEVER:1","source_record_id":1,"split":"train","source_label":label,"evidence_sets":alternatives}
    for s in ("train","paper_dev","paper_test"): write(tmp/f"{s}.jsonl",[c] if s=="train" and claim_present else [])
    links=[]; pages=[]; sentences=[]
    for si,alt in enumerate(alternatives):
      for ii,r in enumerate(alt if isinstance(alt,list) else []):
        if (si,ii) in omit: continue
        pg=r[2]; sid=r[3]; status="empty_source_reference" if pg is None else ("recovered" if pg=="P" else "page_not_found")
        l={"example_id":"FEVER:1","source_record_id":1,"split":"train","evidence_set_index":si,"evidence_item_index":ii,"source_reference":r,"page_id":pg,"sentence_id":sid,"recovery_status":status,"recovered_sentence_text":"text" if status=="recovered" else None,"source_archive_member":"m" if status=="recovered" else None}
        links.append(l)
        if status=="recovered": pages=[{"page_id":"P","page_title":"P","source_archive_member":"m"}]; sentences=[{"page_id":"P","sentence_id":0,"sentence_text":"text","page_title":"P","source_archive_member":"m"}]
        if (si,ii) in duplicate: links.append(l.copy())
    if mutate: mutate(links)
    for n,rows in (("evidence_links",links),("evidence_pages",pages),("evidence_sentences",sentences)): write(tmp/f"{n}.jsonl",rows)
    return audit(tmp)

R=[[1,2,"P",0]]; M=[[1,2,"M",0]]; E=[[1,None,None,None]]
def test_complete_and_multiple(tmp_path):
    a=fixture(tmp_path/"a",[R]); b=fixture(tmp_path/"b",[R,R]); assert a["by_split"]["train"]["complete_sets"]==1; assert b["by_split"]["train"]["eligible_all_complete"]==1
def test_partial_unrecovered_and_none_complete(tmp_path):
    a=fixture(tmp_path/"a",[R,[[1,2,"P",0],M[0]]]); b=fixture(tmp_path/"b",[R,M]); c=fixture(tmp_path/"c",[M]); assert a["by_split"]["train"]["partial_sets"]==1; assert b["by_split"]["train"]["unrecovered_sets"]==1; assert c["by_split"]["train"]["no_complete_alternative"]==1
def test_empty_and_malformed_links(tmp_path):
    a=fixture(tmp_path/"a",[E],"NOT ENOUGH INFO"); assert a["by_split"]["train"]["empty_annotations"]==1
    b=fixture(tmp_path/"b",[R],omit={(0,0)}); assert b["malformed_ambiguous_inventory"]
    c=fixture(tmp_path/"c",[R],duplicate={(0,0)}); assert c["malformed_ambiguous_inventory"]

def state(r, expected):
    return r["claim_records"][0]["set_classifications"][0] == expected

def test_01_one_complete_set(tmp_path):
    r=fixture(tmp_path/"x",[R]); assert state(r,"complete") and r["by_split"]["train"]["eligible_all_complete"]==1
def test_02_multiple_complete_alternatives(tmp_path):
    r=fixture(tmp_path/"x",[R,R]); assert r["claim_records"][0]["set_classifications"]==["complete","complete"] and r["claim_records"][0]["claim_category"]=="primary_eligible"
def test_03_complete_plus_partial(tmp_path):
    r=fixture(tmp_path/"x",[R,[[1,2,"P",0],[1,3,"M",1]]]); assert r["claim_records"][0]["set_classifications"]==["complete","partial"] and r["claim_records"][0]["claim_category"]=="incomplete_alternative"
def test_04_complete_plus_unrecovered(tmp_path):
    r=fixture(tmp_path/"x",[R,M]); assert r["claim_records"][0]["set_classifications"]==["complete","entirely_unrecovered"] and r["claim_records"][0]["claim_category"]=="incomplete_alternative"
def test_05_all_unrecovered(tmp_path):
    r=fixture(tmp_path/"x",[M,M]); assert r["claim_records"][0]["claim_category"]=="no_complete_alternative"
def test_06_legitimate_empty_nei(tmp_path):
    r=fixture(tmp_path/"x",[],"NOT ENOUGH INFO"); assert r["claim_records"][0]["claim_category"]=="nei_verifier_eligible"
def test_07_unexpected_empty_supported(tmp_path):
    r=fixture(tmp_path/"x",[[]]); assert r["claim_records"][0]["claim_category"]=="manual_review" and state(r,"malformed_or_ambiguous")
def test_08_missing_link(tmp_path):
    r=fixture(tmp_path/"x",[R],omit={(0,0)}); assert state(r,"malformed_or_ambiguous") and any(e["type"]=="missing_link" for e in r["structural_errors"])
def test_09_duplicate_link(tmp_path):
    r=fixture(tmp_path/"x",[R],duplicate={(0,0)}); assert state(r,"malformed_or_ambiguous") and any(e["type"]=="duplicate_link" for e in r["structural_errors"])
def test_10_wrong_page_id(tmp_path):
    r=fixture(tmp_path/"x",[R],mutate=lambda ls:ls[0].update(page_id="Q")); assert state(r,"malformed_or_ambiguous")
def test_11_wrong_sentence_id(tmp_path):
    r=fixture(tmp_path/"x",[R],mutate=lambda ls:ls[0].update(sentence_id=9)); assert state(r,"malformed_or_ambiguous")
def test_12_wrong_set_index(tmp_path):
    r=fixture(tmp_path/"x",[R],mutate=lambda ls:ls[0].update(evidence_set_index=3)); assert state(r,"malformed_or_ambiguous") and any(e["type"]=="unexpected_link_position" for e in r["structural_errors"])
def test_13_wrong_item_index(tmp_path):
    r=fixture(tmp_path/"x",[[R[0],R[0]]],mutate=lambda ls:ls[0].update(evidence_item_index=4)); assert r["claim_records"][0]["claim_category"]=="manual_review"
def test_14_mixed_empty_concrete(tmp_path):
    r=fixture(tmp_path/"x",[[E[0],R[0]]]); assert state(r,"malformed_or_ambiguous")
def test_15_malformed_nested_set(tmp_path):
    r=fixture(tmp_path/"x",["bad"]); assert state(r,"malformed_or_ambiguous")
def test_16_missing_source_claim(tmp_path):
    r=fixture(tmp_path/"x",[R],claim_present=False); assert any(e["type"]=="orphan_link" for e in r["structural_errors"])
def test_17_inconsistent_split_or_source_id(tmp_path):
    r=fixture(tmp_path/"x",[R],mutate=lambda ls:ls[0].update(source_record_id=8)); assert state(r,"malformed_or_ambiguous")
def test_18_invalid_recovery_status(tmp_path):
    r=fixture(tmp_path/"x",[R],mutate=lambda ls:ls[0].update(recovery_status="wat")); assert state(r,"malformed_or_ambiguous") and any(e["type"]=="invalid_recovery_status" for e in r["structural_errors"])
def test_19_missing_recovered_text(tmp_path):
    r=fixture(tmp_path/"x",[R],mutate=lambda ls:ls[0].update(recovered_sentence_text=None)); assert state(r,"malformed_or_ambiguous")
def test_20_wrong_archive_provenance(tmp_path):
    r=fixture(tmp_path/"x",[R],mutate=lambda ls:ls[0].update(source_archive_member="wrong")); assert state(r,"malformed_or_ambiguous")

def test_21_stored_set_index_checked_independently(tmp_path):
    r=fixture(tmp_path/"x",[R],mutate=lambda ls:ls[0].update(evidence_set_index=7))
    assert state(r,"malformed_or_ambiguous") and any(e["type"]=="unexpected_link_position" for e in r["structural_errors"])
def test_22_stored_item_index_checked_independently(tmp_path):
    r=fixture(tmp_path/"x",[[R[0],R[0]]],mutate=lambda ls:ls[0].update(evidence_item_index=7))
    assert r["claim_records"][0]["claim_category"]=="manual_review" and any(e["type"]=="unexpected_link_position" for e in r["structural_errors"])
def test_23_wrong_index_metadata_is_not_normalized(tmp_path):
    r=fixture(tmp_path/"x",[R],mutate=lambda ls:ls[0].update(evidence_set_index=2,evidence_item_index=3))
    assert state(r,"malformed_or_ambiguous") and any(e["type"]=="unexpected_link_position" for e in r["structural_errors"])
def test_24_multiple_conflicting_links_for_reference(tmp_path):
    r=fixture(tmp_path/"x",[R],duplicate={(0,0)})
    assert state(r,"malformed_or_ambiguous") and any(e["type"]=="duplicate_link" for e in r["structural_errors"])

def test_comparison_exact_agreement():
    c=comparison("up.json","n",0,"n",0,"records"); assert c["comparison_status"]=="expected" and c["difference"]==0
def test_comparison_different_counting_units():
    c=comparison("up.json","items",4,"sets",2,"different: items vs sets",explanation="Distinct units."); assert c["comparison_status"]=="not_comparable" and c["difference"] is None
def test_comparison_unexpected_difference():
    c=comparison("up.json","n",4,"n",5,"records"); assert c["comparison_status"]=="unexplained" and c["difference"]==1
def test_comparison_missing_upstream_metric():
    c=comparison("up.json","absent",None,"n",0,"records"); assert c["comparison_status"]=="not_comparable"
def test_comparison_missing_upstream_report(tmp_path):
    # missing report behavior is represented by the comparison helper's missing-value row
    c=comparison("missing.json","report_presence",None,"report_presence",False,"report availability"); assert c["comparison_status"]=="not_comparable"
def test_comparison_zero_is_valid():
    c=comparison("up.json","errors",0,"errors",0,"validation errors"); assert c["comparison_status"]=="expected" and c["difference"]==0
def test_comparison_split_discrepancy():
    c=comparison("up.json","train.records",10,"train.claims",8,"claims"); assert c["comparison_status"]=="unexplained" and c["difference"]==-2
