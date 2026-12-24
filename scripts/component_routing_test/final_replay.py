"""The system retrained every two weeks through the test period (docs/final-test-plan.md). Reported beside the frozen system, never deciding.
Runs after "final_test.py score" and before "evaluate". No step prints how often a system is right.

  final_replay.py datasets|embed|tfidf|encoders|fetch|predict  test|rehearse

datasets  one training set per retraining date, with labels as known on that date; later outcomes are removed
embed     embeddings of the bugs that have none yet (GPU)
tfidf     word-count classifier per date (slow; tfidf MODE DATE runs one)
encoders  submits three encoder jobs per date to the cloud; fetch downloads their scores
predict   predictions of the model in use when each bug was filed, its threshold on that date, and the checksum
"rehearse" uses March to May 2026: it rebuilds the known training sets, then predicts from the saved scores of the rolling run.
"trial" runs every step of the test path on bugs of May 1 to 15, 2026, and compares the predictions with the saved ones.
"""
import copy, json, os, shutil, subprocess, sys

import numpy as np
import pandas as pd

import final_test as ft
import rolling_datasets
from definition_eval import FG, INBOX, D, dest, load_bugs
from extract_links import read_dump
from rolling_eval import threshold_at

step, mode = sys.argv[1:3]
R, OUT = f"{D}/rolling", f"{ft.OUT}/replay"
DATES = {"test": ["2026-06-16", "2026-07-01", "2026-07-16", "2026-08-01", "2026-08-16"], "trial": ["2026-05-01"], "rehearse": ["2026-03-16", "2026-04-01", "2026-04-16", "2026-05-01", "2026-05-16"]}[mode]
WORK = R if mode == "rehearse" else OUT  # the rehearsal predicts from the artifacts of the rolling run
START, END = ft.M["start"], ft.M["end"]
rolling_datasets.END = END  # here and not in a function: the processes that read the dump import this file again
BUCKET = os.environ["COMPONENT_ROUTING_BUCKET"]
SYSTEMS = {"system": "rolling", "s0": "rolling_s0", "s1": "rolling_s1", "s2": "rolling_s2"}
utc = lambda x: pd.Timestamp(x, tz="UTC")
block = lambda created, date: (created >= utc(date)) & (created < utc(next((d for d in DATES if d > date), END)))


def training_set(bugs, date):
    """The bugs filed before the date with their label on that date, and the bugs to score until the next date without any outcome."""
    from scripts import component_routing_dataset as m
    t = lambda x: m.parse_time(f"{x}T00:00:00Z")
    m.bugzilla.get_bugs = lambda **kwargs: iter(bugs)
    d = m.build_dataset([t(date), t("2100-01-01"), t("2100-01-02"), t("2100-01-03")])
    later = d.split != "train"
    d["evaluate"] = later & d.filed_label.isin(INBOX) & block(d.created, date)
    d = d[d.train | d.evaluate].reset_index(drop=True)
    # accepted_label and bugbot_label can hold events after the date. No step needs them, and the trainers can't report accuracy without them.
    d["accepted_label"], d["acceptance"], d["bugbot_label"] = None, None, None
    d.loc[~d.train, "train_label"], d.loc[~d.train, "split"] = None, "test"
    assert d.created[d.train].max() < utc(date) <= d.created[d.evaluate].min()
    return d


def change_future(bugs, date):
    """The same bugs, but after the date all of them were moved to Core::Graphics, fixed there by a person and given severity S1."""
    out, routing, late = [], ("product", "component", "status", "resolution", "assigned_to"), f"{date}T00:00:00Z"
    for bug in bugs:
        b, now = copy.copy(bug), {k: bug.get(k) or "" for k in routing}
        for h in reversed(bug["history"]):  # back to the values on the date
            now.update({c["field_name"]: c["removed"] for c in h["changes"] if h["when"] >= late and c["field_name"] in routing})
        new = {"product": "Core", "component": "Graphics", "status": "RESOLVED", "resolution": "FIXED", "assigned_to": "someone@example.com"}
        # Later changes of the other fields stay, because the values at filing are derived from them.
        kept = [h if h["when"] < late else {**h, "changes": [c for c in h["changes"] if c["field_name"] not in routing]} for h in bug["history"]]
        moved = {"when": late, "who": "someone@example.com", "changes": [{"field_name": k, "removed": now[k], "added": new[k]} for k in routing if now[k] != new[k]]}
        last = {"when": "2026-11-01T00:00:00Z", "who": "someone@example.com", "changes": [{"field_name": "severity", "removed": b.get("severity") or "--", "added": "S1"}]}
        b.update(new, severity="S1", history=[h for h in kept if h["when"] < late] + [moved] + [h for h in kept if h["when"] >= late] + [last])
        out.append(b)
    return out


def datasets():
    assert mode != "test" or os.path.exists(f"{ft.OUT}/predictions.sha256"), "the predictions of the frozen system come first"
    from scripts import component_routing_dataset as m
    bugs = [json.loads(x) for part in read_dump(rolling_datasets.work) for x in part.splitlines()]
    bugs = [b for b in bugs if ({b["product"]} | {c["removed"] for h in b["history"] for c in h["changes"] if c["field_name"] == "product"}) & m.PRODUCTS]
    assert DATES[-1] < max(b["creation_time"] for b in bugs) < END
    text = pd.read_parquet(f"{ft.OUT}/inputs.parquet").set_index("id").comment0 if mode != "trial" else pd.Series(dtype=object)
    for date in DATES:
        d = training_set(bugs, date)
        d["comment0"] = d.comment0.where(~d.evaluate | (mode == "trial"), d.id.map(text))  # the frozen system's text: hidden descriptions are empty
        assert d.comment0[d.evaluate].notna().all()
        os.makedirs(f"{OUT}/{date}", exist_ok=True)
        d.to_parquet(f"{OUT}/{date}/dataset.parquet")
        print(date, "training bugs", int(d.train.sum()), "bugs to score", int(d.evaluate.sum()), flush=True)
        if mode != "test":
            old = pd.read_parquet(f"{R}/{date}/dataset.parquet")
            cols = ["id", "created", "title", "comment0", "metadata", "filed_label", "catch_all", "train_label"]
            same = lambda a, b, c: a[c].sort_values("id").reset_index(drop=True).equals(b[c].sort_values("id").reset_index(drop=True))
            assert same(d[d.train], old[old.train], cols), "training set differs from the rolling run"
            assert same(d[d.evaluate], old[old.evaluate & old.filed_label.isin(INBOX) & block(old.created, date)], cols[:-1])
            if mode == "rehearse" and date == DATES[2]:
                assert same(training_set(change_future(bugs, date), date), d, cols), "events after the date change the training set"
                print("  events after the date change nothing")


def embed():
    known = [f"{ft.F}/emb_2026-06-01.npz", f"{ft.OUT}/emb.npz"] if mode == "test" else [f"{R}/emb.npz"]
    ids, vectors = (np.concatenate(x) for x in zip(*((z["ids"], z["embeddings"]) for z in map(np.load, known))))
    ids, first = np.unique(ids, return_index=True)
    vectors = vectors[first]
    need = pd.concat([pd.read_parquet(f"{WORK}/{d}/dataset.parquet") for d in DATES]).drop_duplicates("id")
    need = need[need.train | need.evaluate]
    if mode == "trial":
        vectors, ids = vectors[~np.isin(ids, need.id[need.evaluate])], ids[~np.isin(ids, need.id[need.evaluate])]
    again = need[need.id.isin(ids)].sample(200, random_state=0)  # embedded again, to compare
    missing = need[~need.id.isin(ids)]
    pd.concat([missing, again]).assign(train=False, evaluate=True).to_parquet(f"{OUT}/missing.parquet")
    ft.run("ai-dev/scripts/component_routing_encoder.py", "embed", f"{OUT}/missing.parquet", f"{OUT}/missing.npz")
    new = dict(np.load(f"{OUT}/missing.npz"))
    old = np.isin(new["ids"], again.id)
    cosine = (vectors[np.searchsorted(ids, new["ids"][old])].astype(np.float32) * new["embeddings"][old].astype(np.float32)).sum(1)
    assert old.sum() == 200 and cosine.min() > 0.999, cosine.min()
    ids, vectors = np.r_[ids, new["ids"][~old]], np.r_[vectors, new["embeddings"][~old]]
    assert set(need.id) <= set(ids) and len(set(ids)) == len(ids)
    np.savez(f"{OUT}/emb.npz", ids=ids, embeddings=vectors)
    print("embedded", len(missing), "bugs; lowest similarity of 200 repeated ones", float(cosine.min()))


def tfidf():
    assert mode != "rehearse", "the rehearsal uses the saved scores"
    for date in sys.argv[3:] or DATES:
        os.makedirs(f"{OUT}/{date}/tfidf", exist_ok=True)
        ft.run("ai-dev/scripts/component_routing_tfidf.py", f"{OUT}/{date}/dataset.parquet", f"{OUT}/{date}/tfidf", "--skip-oof")


def encoders():
    assert mode != "rehearse", "the rehearsal uses the saved scores"
    for date in DATES:
        os.makedirs(f"{OUT}/replay-{date}", exist_ok=True)  # the cloud folder takes this name
        link = f"{OUT}/replay-{date}/dataset.parquet"
        shutil.copy(f"{OUT}/{date}/dataset.parquet", link)
        subprocess.run(["gcloud", "storage", "cp", link, f"{BUCKET}/data/port/replay-{date}/"], check=True)  # cloud_encoder.sh would keep an older one
        for s in ft.SEEDS:
            job = subprocess.run(["scripts/cloud_encoder.sh", f"replay/{date}_s{s}", link, "--seed", str(s), "--epochs", "2"], check=True, capture_output=True, text=True).stdout.strip()
            print(date, s, job, flush=True)


def fetch():
    for date in DATES:
        for s in ft.SEEDS:
            os.makedirs(f"{OUT}/{date}_s{s}", exist_ok=True)
            subprocess.run(["gcloud", "storage", "cp", f"{BUCKET}/out/port/replay/{date}_s{s}/scores.npz", f"{OUT}/{date}_s{s}/"], check=True)


def rerank(date):
    """Predictions for the bugs filed from the date until the next one."""
    from scripts import component_routing_reranker as r
    data = pd.read_parquet(f"{WORK}/{date}/dataset.parquet")
    training = data[data.train].reset_index(drop=True)
    bugs = data[data.evaluate & data.filed_label.isin(INBOX) & block(data.created, date)].reset_index(drop=True)
    bugs["accepted_label"] = None
    classes = np.array(sorted(training.train_label.unique()))
    model = r.ConditionalLogit.from_dict(json.load(open(ft.WEIGHTS))["reranker"])
    seeds = [r.load_scores([f"{WORK}/{date}_s{s}/scores.npz"], bugs, classes, r.ENCODER_FILL) for s in ft.SEEDS]
    lexical = r.load_scores([f"{WORK}/{date}/tfidf/tfidf_eval.npz"], bugs, classes, r.TFIDF_FILL)
    similar = r.SimilarBugs(training, f"{WORK}/emb.npz").find(bugs)
    out = []
    for name, scores in [("system", r.average_seeds(seeds))] + [(f"s{i}", x) for i, x in enumerate(seeds)]:
        c = r.get_candidates(bugs, bugs.accepted_label, classes, scores, lexical, similar)
        out.append(bugs[["id", "created", "filed_label"]].join(model.predict(c)).assign(system=name))
    print(date, "scored", len(bugs), flush=True)
    return pd.concat(out)


def history(b, p):
    """What the threshold rule needs of each bug: see rolling_eval.threshold_at."""
    x = b.loc[p.id]
    bot = x.bugbot_label.map(dest)
    created = pd.to_datetime(x.created_at, utc=True)
    return pd.DataFrame({"created": created.to_numpy(), "filed": p.filed_label.to_numpy(object), "ok": (x.outside & ~x.early_1).to_numpy(bool), "bot": (bot.notna() & (bot != FG)).to_numpy(),
                         "bot_at": (created + pd.to_timedelta(x.delay, unit="h")).to_numpy(), "pred": p.pred.map(dest).to_numpy(object), "conf": p.conf.to_numpy()})


def before(name):
    """The bugs of the two months before the period, predicted by models that had not trained on them."""
    old = {"system": "rolling"}.get(name, name)
    if mode == "test":  # the rolling run on March to May
        p = pd.concat([pd.read_parquet(f"{R}/predictions_{d}.parquet") for d in ("2026-03-01", "2026-03-16", "2026-04-01", "2026-04-16", "2026-05-01", "2026-05-16")])
        p["cutoff"] = p.cutoff.astype(str).str[:10]
        p = p[(p.system == old) & (p.cutoff == p.created.map(lambda t: max(d for d in p.cutoff.unique() if utc(d) <= t)))]
        b = load_bugs()
        return history(b, p[p.id.isin(b.index)])
    p, i = pd.read_parquet(f"{R}/predictions_recent.parquet"), pd.read_parquet(f"{R}/recent.parquet").set_index("id")
    p = p[p.system == old]
    i, bot = i.loc[p.id], p.bugbot_label.map(dest)
    return pd.DataFrame({"created": p.created.to_numpy(), "filed": p.filed_label.to_numpy(object), "ok": (i.outside & ~i.early_1).to_numpy(bool), "bot": (bot.notna() & (bot != FG)).to_numpy(),
                         "bot_at": i.bot_at.to_numpy(), "pred": p.pred.map(dest).to_numpy(object), "conf": p.conf.to_numpy()})


def predict():
    for name in ("predictions.parquet", "predictions.sha256"):
        if os.path.exists(f"{OUT}/{name}"):
            os.remove(f"{OUT}/{name}")
    if mode == "trial":
        new, old = rerank(DATES[0]), pd.read_parquet(f"{R}/predictions_{DATES[0]}.parquet")
        both = new.replace({"system": {"system": "rolling"}}).merge(old, on=["id", "system"], suffixes=("", "_old"))
        same = 100 * (both.pred == both.pred_old).groupby(both.system).mean()
        print("same component as in the rolling run, %:", same.round(1).to_dict(), "| largest median change of confidence", float((both.conf - both.conf_old).abs().groupby(both.system).median().max()))
        assert len(both) == len(new) and same["rolling"] > 90
        return new.to_parquet(ft.REPLAY)
    made = os.path.getmtime(f"{ft.OUT}/predictions.sha256")
    assert mode == "rehearse" or all(os.path.getmtime(f"{OUT}/{x}") > made for d in DATES for x in ("emb.npz", f"{d}/dataset.parquet", f"{d}/tfidf/tfidf_eval.npz", *(f"{d}_s{s}/scores.npz" for s in ft.SEEDS))), "files of an earlier replay"
    frozen = pd.read_parquet(f"{ft.OUT}/predictions.parquet")
    assert ft.sha(f"{ft.OUT}/predictions.parquet") == open(f"{ft.OUT}/predictions.sha256").read()
    frozen = frozen[frozen.created < utc(DATES[0])]  # until the first retraining the two systems are the same
    p, b = pd.concat([frozen, *map(rerank, DATES)]), ft.labeled()
    assert all(set(x.id) == set(b.index) and x.id.is_unique for _, x in p.groupby("system")) and p.pred.notna().all()
    out, used = [], {}
    for name, x in p.groupby("system"):
        t = pd.concat([before(name), history(b, x)])
        t["created"], t["bot_at"] = pd.to_datetime(t.created, utc=True), pd.to_datetime(t.bot_at, utc=True)
        assert t.bot_at[t.bot].notna().all()
        cut = pd.Series(ft.threshold(), index=x.index) if name == "system" else pd.Series(threshold_at(t, utc(START))[2], index=x.index)
        for date in DATES:
            cut[block(x.created, date)] = threshold_at(t, utc(date))[2]
        q = x.pred.map(dest)
        out.append(x.assign(threshold=cut, moved=(q != x.filed_label) & (q != FG) & (x.conf >= cut), system=SYSTEMS[name]))
        used[name] = cut.groupby(x.created.dt.strftime("%Y-%m-%d").map(lambda day: max([START] + [d for d in DATES if d <= day]))).first().round(4).to_dict()
    os.makedirs(OUT, exist_ok=True)
    pd.concat(out).to_parquet(f"{OUT}/predictions.tmp")
    open(f"{OUT}/predictions.sha256", "w").write(ft.sha(f"{OUT}/predictions.tmp"))
    os.rename(f"{OUT}/predictions.tmp", ft.REPLAY)  # complete, with its checksum, or absent
    print("thresholds of the averaged system", used["system"], "\nchecksum", ft.sha(ft.REPLAY))


if __name__ == "__main__":
    if mode == "test":
        assert os.path.exists(f"{D}/final_test/PERMISSION"), "the sealed test needs the owner's explicit permission"
        assert not os.path.exists(f"{ft.OUT}/results.json"), "the test has been evaluated already"
        assert os.path.exists(f"{ft.OUT}/predictions.sha256"), "the predictions of the frozen system come first"
    ft.verify_frozen()
    os.makedirs(OUT, exist_ok=True)
    {"datasets": datasets, "embed": embed, "tfidf": tfidf, "encoders": encoders, "fetch": fetch, "predict": predict}[step]()
