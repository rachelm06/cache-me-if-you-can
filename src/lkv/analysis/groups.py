"""Method groups shown in tables and figures: name -> the (scorer|allocation) variants it may use; the best
(variant, precision) per budget is shown, chosen on the test documents (this favors the baselines)."""
OURS = "head-chosen (ours)"
GROUPS = {
    OURS: ["learned|head-chosen"],
    "learned ranking + one precision": ["learned|uniform"],
    "KVzip": ["kvzip|uniform", "kvzip|global"],
    "Expected Attention": ["expected_attention|uniform", "expected_attention|global"],
    "SnapKV-full (whole-document window)": ["snapkv_full|uniform", "snapkv_full|global"],
    "RDKV-style": ["rdkv|rd"],
    "KVzip + RD allocation": ["kvzip|rd"],
    "best simple rule": ["random|uniform", "recent|uniform", "surprisal|uniform", "snapkv|uniform"],
}
ORACLE = {"oracle (sees the questions)": ["oracle|uniform"]}
OTHER = {"SnapKV (last 32 tokens)": ["snapkv|uniform"],
         "PyramidKV-style layer budgets": ["snapkv|pyramid", "learned|pyramid"]}
ABLATIONS = {
    OURS: ["learned|head-chosen"],
    "head's per-document layer split + one precision": ["learned|head split"],
    "fixed average layer split + one precision": ["learned|fixed split"],
    "head-chosen, equal memory per layer": ["learned|head-chosen equal layers"],
    "PyramidKV-style layer budgets": ["snapkv|pyramid", "learned|pyramid"],
    "learned ranking + one precision": ["learned|uniform"],
}
WINDOW = {
    "SnapKV (last 32 tokens)": ["snapkv|uniform"],
    "SnapKV-full, same budget per head": ["snapkv_full|uniform"],
    "SnapKV-full, global top-k": ["snapkv_full|global"],
    "random": ["random|uniform"],
}
# Dataset order in tables and files (row order matters for byte-identical exports), and display labels.
DATASET_ORDER = ["squad", "needles", "hard_needles", "hotpotqa", "musique"]
DS_LABEL = {"squad": "SQuAD (in distribution)", "needles": "needles (OOD)", "hard_needles": "hard needles (OOD)",
            "hotpotqa": "HotpotQA (multi-hop, OOD)", "musique": "MuSiQue (multi-hop, OOD)"}
