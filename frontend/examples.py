"""Live question prompts and verified saved paper_dev claim examples."""

LIVE_QUESTION_EXAMPLES = (
    "Who created Python?",
    "Where does photosynthesis occur?",
    "What is the capital city of Japan?",
)

# These are copied from the saved TF-IDF paper_dev per-claim output. They are
# displayed as historical benchmark records, not represented as live results.
SAVED_PAPER_DEV_EXAMPLES = (
    {
        "claim_id": "FEVER:100038",
        "claim": "Ripon College's student number totaled in at around 840.",
        "gold_label": "supported",
        "prediction": "supported",
        "retrieval_hit": True,
        "document_id": "FEVER-WIKI:Umlwb25fQ29sbGVnZV8tTFJCLVdpc2NvbnNpbi1SUkIt:1",
        "page_title": "Ripon_College_-LRB-Wisconsin-RRB-",
        "text": (
            "As of 2015 , Ripon College 's student body stood at around 840 , "
            "the majority of whom live on campus ."
        ),
    },
    {
        "claim_id": "FEVER:100280",
        "claim": "Camden, New Jersey is outside of Camden County, New Jersey.",
        "gold_label": "contradicted",
        "prediction": "contradicted",
        "retrieval_hit": True,
        "document_id": "FEVER-WIKI:Q2FtZGVuLF9OZXdfSmVyc2V5:0",
        "page_title": "Camden,_New_Jersey",
        "text": "Camden is a city in Camden County , New Jersey .",
    },
    {
        "claim_id": "FEVER:100428",
        "claim": "Lost (TV series) is a series of stories.",
        "gold_label": "unverifiable",
        "prediction": "unverifiable",
        "retrieval_hit": None,
        "document_id": "FEVER-WIKI:VGhlX1NvcHJhbm9z:19",
        "page_title": "The_Sopranos",
        "text": (
            "In 2013 , the Writers Guild of America named The Sopranos the "
            "best-written TV series of all time , while TV Guide ranked it "
            "the best television series of all time ."
        ),
    },
)
