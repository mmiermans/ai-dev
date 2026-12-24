"""One pass over the raw Bugzilla dump for docs/evaluation-definition.md. Writes one row per validation catch-all bug
(devA/devB only): the bug it duplicates, when its reporter was first assigned a bug that was fixed at some point, and
since when both an assignment and a fix of the same bug were on record (what was known when a report was filed).
Bugs filed on or after 2026-06-01 (the test period) are skipped as they are read. Bug text is not used.

  extract_links.py dataset.parquet out.parquet [END SPLIT]      (final_test.py passes the test period: 2026-09-01 test)
"""
import io, json, sys
from multiprocessing import Pool

import pandas as pd, pyarrow.parquet as pq, zstandard

DUMP = "data/bugbug_dump/bugs.json.zst"
NOBODY = {"", "nobody@mozilla.org"}


def chunks(size=2000):
    buf = []
    with open(DUMP, "rb") as f:
        for line in io.BufferedReader(zstandard.ZstdDecompressor().stream_reader(f), 1 << 22):
            buf.append(line)
            if len(buf) == size:
                yield buf
                buf = []
    yield buf


def read_dump(work, setup=None, args=()):
    """work(lines) for every part of the dump, in order, on three processes."""
    with Pool(3, setup, args) as pool:
        yield from pool.imap(work, chunks())


def setup(ids_, end):
    global ids, END
    ids, END = ids_, end


def work(lines):
    rows, people = [], []  # people: (person, assigned at, first fix of that bug, the bug is fixed today)
    for line in lines:
        b = json.loads(line)
        if b["creation_time"] >= END:
            continue
        if b["id"] in ids:
            rows.append({"id": b["id"], "creator": b["creator"], "dupe_of": b.get("dupe_of")})
        changes = [(h["when"], c) for h in b.get("history", []) for c in h["changes"]]
        fixes = [when for when, c in changes if c["field_name"] == "resolution" and c["added"] == "FIXED"]
        if b.get("resolution") != "FIXED" and not fixes:
            continue
        owners = [(when, c["added"]) for when, c in changes if c["field_name"] == "assigned_to"]
        first = next((c["removed"] for _, c in changes if c["field_name"] == "assigned_to"), b.get("assigned_to") or "")
        done = min(fixes, default=b["creation_time"])
        people += [(who, when, done, b.get("resolution") == "FIXED") for when, who in [(b["creation_time"], first)] + owners if who not in NOBODY]
    return rows, people


def main(dataset, out, end="2026-06-01", split=None):
    splits = [split] if split else ["devA", "devB"]
    ds = pq.read_table(dataset, columns=["id", "split", "catch_all"], filters=[("split", "in", splits)]).to_pandas()
    assert set(ds.split) <= set(splits)
    wanted = set(ds[ds.catch_all].id.astype(int))
    rows, assigned, fixed = {}, {}, {}  # assigned/fixed: person -> earliest assignment to a fixed bug / earliest time with both on record
    for part, people in read_dump(work, setup, (wanted, end)):
        rows |= {r["id"]: r for r in part}  # the dump repeats some bugs; the last copy wins
        for who, when, done, fixed_today in people:
            if fixed_today:
                assigned[who] = min(assigned.get(who, "9"), when)
            fixed[who] = min(fixed.get(who, "9"), max(when, done))
    d = pd.DataFrame(rows.values())
    d["reporter_first_assigned"], d["reporter_first_fix"] = d.creator.map(assigned), d.creator.map(fixed)
    print(len(wanted), "wanted;", len(d), "found;", d.dupe_of.notna().sum(), "duplicates;", d.reporter_first_fix.notna().sum(), "from people ever assigned a fixed bug")
    d.drop(columns="creator").to_parquet(out, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
