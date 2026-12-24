"""Datasets for the rolling evaluation (docs/rolling-evaluation-plan.md), one per retraining date, with the real build_dataset.
Bugs filed from 2026-06-01 on (sealed test and later) are dropped as the dump is read.

  cd ai-dev && PY ../scripts/rolling_datasets.py extract|build [DATE ...]      (2026-06-01 is the final model; extract: one pass over the dump, keeps only the fields that are used)
"""
import io, json, multiprocessing as mp, os, sys

import pandas as pd

sys.path.insert(0, ".")
D = "../data/derived/rolling"
DATES = ["2026-03-01", "2026-03-16", "2026-04-01", "2026-04-16", "2026-05-01", "2026-05-16"]
END = "2026-06-01"


def work(lines):
    from scripts.component_routing_dataset import MAX_COMMENT_LENGTH, METADATA_FIELDS
    fields = set(METADATA_FIELDS) | {"product", "component", "assigned_to", "status", "severity", "resolution", "summary"}
    keep = {"id", "creator", "creation_time", "product", "component", "summary"} | set(METADATA_FIELDS)
    out = []
    for line in lines:
        b = json.loads(line)
        if b["creation_time"] >= END:
            continue
        history = [{"when": h["when"], "who": h["who"], "changes": [c for c in h["changes"] if c["field_name"] in fields]} for h in b["history"]]
        comments = [{"text": (b["comments"][0]["text"] or "")[:MAX_COMMENT_LENGTH]}] if b["comments"] else []
        out.append(json.dumps({k: b[k] for k in keep if k in b} | {"comments": comments, "history": [h for h in history if h["changes"]]}) + "\n")
    return "".join(out)


def chunks(f, n=500):
    buf = []
    for line in f:
        buf.append(line)
        if len(buf) == n:
            yield buf
            buf = []
    yield buf


def extract():
    import zstandard
    f = io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(open("../data/bugbug_dump/bugs.json.zst", "rb")), 1 << 22)
    with mp.Pool(3) as p, open(f"{D}/bugs.jsonl", "w") as out:
        for text in p.imap(work, chunks(f)):
            out.write(text)


def build():
    from scripts import component_routing_dataset as m
    bugs = [json.loads(line) for line in open(f"{D}/bugs.jsonl")]
    bugs = [b for b in bugs if ({b["product"]} | {c["removed"] for h in b["history"] for c in h["changes"] if c["field_name"] == "product"}) & m.PRODUCTS]
    assert max(b["creation_time"] for b in bugs) < END
    m.bugzilla.get_bugs = lambda **kwargs: iter(bugs)
    for date in sys.argv[2:] or DATES:
        # devA is March and April, devB is May, as everywhere else.
        bounds = [m.parse_time(f"{x}T00:00:00Z") for x in (date, max(date, "2026-05-01"), END, "2026-09-01")]
        d = m.build_dataset(bounds, filed_before=m.parse_time(f"{END}T00:00:00Z"))
        assert set(d.split) <= {"train", "devA", "devB"} and d.created.max() < bounds[2] and d.created[d.train].max() < bounds[0]
        os.makedirs(f"{D}/{date}", exist_ok=True)
        d.to_parquet(f"{D}/{date}/dataset.parquet")
        old = {"2026-03-01": "port", "2026-05-01": "fresh"}.get(date)
        if old:  # same as the datasets used so far, apart from the parking fix and `evaluate`
            o = pd.read_parquet(f"../data/derived/{old}/dataset.parquet", filters=[("split", "in", ["train", "devA", "devB"])]).set_index("id").sort_index()
            n = d.set_index("id").sort_index()
            assert o.index.equals(n.index), (len(o), len(n))
            print(date, "columns that differ from", old, {c: int((o[c].astype(object).fillna("") != n[c].astype(object).fillna("")).sum()) for c in o.columns if c in n}, flush=True)
        print(date, "train", int(d.train.sum()), "to score", d[d.evaluate].split.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    {"extract": extract, "build": build}[sys.argv[1]]()
