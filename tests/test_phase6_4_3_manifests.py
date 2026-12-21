import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/phase6"))
from build_fever_eligibility_manifests import build,normalize_claim

def make_claim(eid,split="train",label="SUPPORTS",category="primary_eligible",states=None,text="Claim."):
    return {"example_id":eid,"source_record_id":int(eid.split(":")[1]),"split":split,"source_label":label,"claim":text,"evidence_sets":[[[1,2,"P",0]]],"set_classifications":states or ["complete"],"claim_category":category,"reasons":[]}
def data(rows): return {s:[r for r in rows if r["split"]==s] for s in ("train","paper_dev","paper_test")}
def go(rows): return build({"claim_records":rows},data(rows))

def test_01_all_alternatives_complete_is_eligible(): assert len(go([make_claim("FEVER:1")])["primary"])==1
def test_02_one_incomplete_alternative_excludes_whole_claim(): assert len(go([make_claim("FEVER:1",category="incomplete_alternative",states=["complete","partial"])])["incomplete"])==1
def test_03_partial_evidence_excludes_claim(): assert go([make_claim("FEVER:1",category="no_complete_alternative",states=["partial"])])["primary"]==[]
def test_04_unrecovered_evidence_excludes_claim(): assert go([make_claim("FEVER:1",category="no_complete_alternative",states=["entirely_unrecovered"])])["primary"]==[]
def test_05_malformed_evidence_manual_review(): assert go([make_claim("FEVER:1",category="manual_review",states=["malformed_or_ambiguous"])])["incomplete"][0]["exclusion_reason"]=="manual_review"
def test_06_empty_nei_verifier_eligible(): assert len(go([make_claim("FEVER:1",label="NOT ENOUGH INFO",category="nei_verifier_eligible",states=["empty_annotation"])])["nei"])==1
def test_07_nei_has_no_fabricated_evidence(): assert go([make_claim("FEVER:1",label="NOT ENOUGH INFO",category="nei_verifier_eligible",states=["empty_annotation"])])["nei"][0]["evidence_sets"]==[]
def test_08_nfkc_normalization(): assert normalize_claim("Ａ") == "a"
def test_09_casefold_duplicate(): assert normalize_claim("CLAIM") == normalize_claim("claim")
def test_10_whitespace_normalization(): assert normalize_claim(" a  b\t c ")=="a b c"
def test_11_punctuation_remains_significant(): assert normalize_claim("claim.")!=normalize_claim("claim")
def test_12_heldout_train_duplicate_excluded():
    m=go([make_claim("FEVER:1","train",text="Same"),make_claim("FEVER:2","paper_dev",text="same")]); assert m["duplicate"][0]["excluded_example_id"]=="FEVER:2" and m["duplicate"][0]["retained_example_id"]=="FEVER:1"
def test_13_test_duplicate_dev_excluded():
    m=go([make_claim("FEVER:1","paper_dev",text="Same"),make_claim("FEVER:2","paper_test",text="same")]); assert m["duplicate"][0]["reason"]=="test_duplicate_of_development"
def test_14_shared_evidence_does_not_trigger_duplicate(): assert not go([make_claim("FEVER:1",text="A"),make_claim("FEVER:2","paper_dev",text="B")])["duplicate"]
def test_15_source_split_and_label_preserved():
    x=make_claim("FEVER:1","paper_dev","REFUTES"); assert go([x])["primary"][0]["split"]=="paper_dev" and go([x])["primary"][0]["source_label"]=="REFUTES"
def test_16_generation_is_deterministic():
    x=[make_claim("FEVER:1"),make_claim("FEVER:2","paper_dev")]; assert go(x)==go(x)
def test_17_inconsistent_source_reference_fails_safely():
    x=make_claim("FEVER:1"); x["source_record_id"]=99
    with pytest.raises(ValueError): go([x])
def test_18_summary_manifest_counts_reconcile():
    m=go([make_claim("FEVER:1"),make_claim("FEVER:2","train","NOT ENOUGH INFO","nei_verifier_eligible",["empty_annotation"])]); assert len(m["primary"])+len(m["nei"])+len(m["incomplete"])==2
