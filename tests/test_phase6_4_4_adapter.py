import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts/phase6"))
from build_fever_evidence_adapter import resolve

REF=[1,2,"Page",0]
def c(sets): return {"example_id":"FEVER:1","source_record_id":1,"split":"train","source_label":"SUPPORTS","claim":"Claim","evidence_sets":sets}
def data(sets):
    claim=c(sets); links={}; pages={"Page":{"source_archive_member":"member","page_title":"Page"}}; sentences={("Page",0):{"sentence_text":"Text","source_archive_member":"member","page_title":"Page"}}
    for si,alt in enumerate(sets):
      for ii,r in enumerate(alt): links[("train","FEVER:1",si,ii)]=[{"source_record_id":1,"evidence_set_index":si,"evidence_item_index":ii,"source_reference":r,"page_id":r[2],"sentence_id":r[3],"recovery_status":"recovered","recovered_sentence_text":"Text","source_archive_member":"member"}]
    return claim,links,pages,sentences
def run(sets,nei=None,mut=None):
    claim,links,pages,sents=data(sets)
    if mut: mut(links,pages,sents)
    return resolve([claim],nei or [],links,pages,sents)
def test_01_one_complete_alternative_one_input(): assert len(run([[REF]])[0])==1
def test_02_multiple_alternatives_separate_inputs(): assert len(run([[REF],[REF]])[0])==2
def test_03_alternatives_not_pooled(): assert [x["evidence_set_index"] for x in run([[REF],[REF]])[0]]==[0,1]
def test_04_item_order_preserved(): assert [x["evidence_item_index"] for x in run([[REF,REF]])[0][0]["evidence"]]==[0,1]
def test_05_text_resolves(): assert run([[REF]])[0][0]["evidence"][0]["text"]=="Text"
def test_06_page_sentence_provenance(): assert run([[REF]])[0][0]["evidence"][0]["source_archive_member"]=="member"
def test_07_missing_link_fails():
    with pytest.raises(ValueError,match="exactly one link"): resolve([c([[REF]])],[],{}, {}, {})
def test_08_wrong_set_index_fails():
    with pytest.raises(ValueError,match="exactly one link"): resolve([c([[REF]])],[],{("train","FEVER:1",3,0):[{}]}, {"Page":{}},{("Page",0):{}})
def test_09_wrong_item_index_fails():
    with pytest.raises(ValueError,match="exactly one link"): resolve([c([[REF]])],[],{("train","FEVER:1",0,3):[{}]}, {"Page":{}},{("Page",0):{}})
def test_10_missing_sentence_fails():
    with pytest.raises(ValueError,match="page/sentence missing"): run([[REF]],mut=lambda l,p,s:s.clear())
def test_11_provenance_mismatch_fails():
    with pytest.raises(ValueError,match="provenance/text"): run([[REF]],mut=lambda l,p,s:p["Page"].update(source_archive_member="wrong"))
def test_12_empty_nei_input():
    n={"example_id":"FEVER:2","source_record_id":2,"split":"train","source_label":"NOT ENOUGH INFO","claim":"Unknown","evidence_sets":[]}; assert resolve([], [n],{}, {}, {})[1][0]["evidence"]==[]
def test_13_nei_retrieval_na():
    n={"example_id":"FEVER:2","source_record_id":2,"split":"train","source_label":"NOT ENOUGH INFO","claim":"Unknown","evidence_sets":[]}; r=resolve([], [n],{}, {}, {})[1][0]; assert r["retrieval_recall"]==r["evidence_coverage"]=="not_applicable"
def test_14_label_split_preserved(): assert (run([[REF]])[0][0]["source_label"],run([[REF]])[0][0]["split"])==("SUPPORTS","train")
def test_15_deterministic_resolution(): assert run([[REF]])==run([[REF]])
def test_16_duplicate_link_fails():
    claim,links,p,s=data([[REF]]); links[("train","FEVER:1",0,0)].append(links[("train","FEVER:1",0,0)][0]);
    with pytest.raises(ValueError,match="exactly one link"): resolve([claim],[],links,p,s)
