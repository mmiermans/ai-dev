"""One-time evaluation of the frozen model on the sealed test set (docs/final-test-plan.md). Each step refuses to run out of order.

  final_test.py inputs|score|check|evaluate  test|rehearse|dress ["reason"]      (freeze rehearse: checksums of code and data, after the last rehearsal)

inputs    one pass over the dump: filing-time inputs (inputs.parquet) and, in a separate file, BugBot's moves (outcomes.parquet)
score     predictions from filing-time inputs only (predictions.parquet), then their checksum
check     blind checks: counts and data quality, no accuracy of any system. A sign of broken data stops it; if a search finds no
          error, "reason" records that and the test goes on
evaluate  reads labels and predictions together, writes results.json, then prints it
"rehearse" runs the same code on March to May 2026 with the March 1 model, whose results are known. "test" needs the file
data/derived/final_test/PERMISSION, which only the owner's explicit approval may create.
"""
import hashlib, json, os, subprocess, sys

import numpy as np
import pandas as pd

sys.path[:0] = ["ai-dev", "scripts"]
from definition_eval import ANDROID, FG, INBOX, TEAMS, Boot, D, clusters, dest, load_bugs, pick, same_team
from extract_links import read_dump

F, R = f"{D}/final", f"{D}/rolling"
MODES = {
    "test": dict(start="2026-06-01", end="2026-09-01", training=f"{F}/dataset_2026-06-01.parquet", embeddings=f"{F}/emb_2026-06-01.npz",
                 encoder=f"{F}/2026-06-01_s{{}}/model", threshold=f"{F}/threshold_2026-06-01.json"),
    "rehearse": dict(start="2026-03-01", end="2026-06-01", training=f"{R}/2026-03-01/dataset.parquet", embeddings=f"{R}/emb.npz",
                     encoder=f"{D}/e2/full_s{{}}/model", threshold=None),
    # Dress rehearsal: the frozen files of the test on bugs they were trained on. Only for inputs and score; its accuracy means nothing.
    "dress": dict(start="2026-05-16", end="2026-06-01", training=f"{F}/dataset_2026-06-01.parquet", embeddings=f"{F}/emb_2026-06-01.npz",
                  encoder=f"{F}/2026-06-01_s{{}}/model", threshold=f"{F}/threshold_2026-06-01.json"),
    "trial": dict(start="2026-05-01", end="2026-05-16"),  # only for final_replay.py
}
WEIGHTS = f"{F}/reranker_weights_2026-03-01.json"
SEEDS = (0, 1, 2)
FILED = ["id", "created", "title", "comment0", "metadata", "filed_label", "catch_all"]  # known when the bug is filed
AGENT = "hackbot@mozilla.tld"  # Mozilla's triage agent; a bot for the label rules
FOLLOW_UP = 60  # days, for the check with the same follow-up for every bug
# Blind checks, fixed before the test is opened (docs/final-test-plan.md). STOP: signs of broken data, to be looked into. FLAG: reported, never a reason to stop.
STOP = {"labeled_share_per_month": (45, 75), "fixed_with_commit_per_month": (55, 100), "bugs_per_week": (80, np.inf), "empty_description_share": (0, 5)}
FLAG = {"bugbot_moved_per_half_month": (50, 90), "bugbot_delay_minutes_per_month": (0, 120), "system_moved_per_month": (55, 90), "bugbot_moved_again_after_parking": (0, 2),
        "labeled_set": (600, np.inf), "fixed_set": (100, np.inf), "fixed_set_per_month": (20, np.inf)}
CODE = ["scripts/final_test.py", "scripts/definition_eval.py", "scripts/label_definition.py", "scripts/extract_links.py", "scripts/final_replay.py", "scripts/rolling_eval.py", "scripts/rolling_datasets.py", "scripts/cloud_encoder.sh", "docs/final-test-plan.md", "docs/evaluation-definition.md",
        *(f"ai-dev/scripts/component_routing_{x}.py" for x in ("dataset", "encoder", "tfidf", "reranker"))]
DATA = ["data/bugbug_dump/bugs.json.zst", f"{D}/bugs_events_2024plus.jsonl", f"{D}/bugs_sev_2025h2plus.jsonl", f"{D}/bugs_compact.parquet", f"{D}/label_study/commit_files.parquet", TEAMS, f"{F}/SHA256SUMS",
        f"{D}/fair/validation_links.parquet", *(f"{R}/predictions_2026-{x}.parquet" for x in ("03-01", "03-16", "04-01", "04-16", "05-01", "05-16"))]  # the last two set the thresholds of the replay
FROZEN = f"{D}/final_test/FROZEN.json"  # written by "freeze" after the last rehearsal

# The March 1 model on March to May 2026, computed by separate code before this version was rehearsed (analysis_results/20261223_rehearsal_reference.json).
REFERENCE = "analysis_results/20261223_rehearsal_reference.json"
TOLERANCE = 1.2  # points; rescoring with another batch composition changes about 0.7% of the top-1 predictions

step, mode, reason = (sys.argv[1:] + [None])[:3]
M, OUT = MODES[mode], f"{D}/final_test/{mode}"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


run = lambda *a: subprocess.run([sys.executable, "-W", "ignore", *a], check=True)


def clear(*names):
    """Later steps may not use files of an earlier run, and nothing runs again once there is a result."""
    assert mode == "rehearse" or not os.path.exists(f"{OUT}/results.json"), "the test has been evaluated already"
    for name in names:
        if os.path.exists(f"{OUT}/{name}"):
            os.remove(f"{OUT}/{name}")


def verify_frozen():
    if mode == "test":
        for path, digest in json.load(open(FROZEN)).items():
            assert sha(path) == digest, f"{path} changed since the script was frozen"
    for line in open(f"{F}/SHA256SUMS"):
        digest, path = line.split()
        assert sha(f"{F}/{path}") == digest, path


def freeze():
    """Only after a full rehearsal and a dress rehearsal of exactly this code, and never after the test."""
    assert not os.path.exists(f"{D}/final_test/test/results.json"), "the test has been evaluated already"
    changed = max(os.path.getmtime(p) for p in CODE if p.endswith(".py"))
    for done in ("rehearse/inputs.parquet", "rehearse/results.json", "rehearse/replay/2026-05-16/dataset.parquet", "rehearse/replay/emb.npz", "rehearse/replay/predictions.parquet", "dress/predictions.parquet", "trial/replay/predictions.parquet"):
        assert os.path.getmtime(f"{D}/final_test/{done}") > changed, f"{done} is older than the code: rehearse again"
    json.dump({p: sha(p) for p in CODE + DATA}, open(FROZEN, "w"), indent=1)


def of_period(lines):
    return [b for b in map(json.loads, lines) if M["start"] <= b["creation_time"] < M["end"]]


def inputs():
    clear("results.json", "inputs.parquet", "outcomes.parquet", "links.parquet", "check.json", "predictions.parquet", "predictions.sha256", "replay/predictions.parquet", "replay/predictions.sha256")
    from scripts import component_routing_dataset as m
    bugs = [b for part in read_dump(of_period) for b in part]
    hidden = 0
    agent = {b["id"]: min((c["creation_time"] for c in b["comments"] if c["creator"] == AGENT), default=None) for b in bugs}
    for b in bugs:
        c = b["comments"][0] if b["comments"] else None
        if c and not (c["count"] == 0 and c["creator"] == b["creator"] and c["creation_time"] == b["creation_time"]):
            b["comments"], hidden = [], hidden + 1  # not the description the reporter filed, so the model gets the title only
        assert [h["when"] for h in b["history"]] == sorted(h["when"] for h in b["history"]), b["id"]
    m.bugzilla.get_bugs = lambda **kwargs: iter(bugs)
    t = lambda x: m.parse_time(f"{x}T00:00:00Z")
    d = m.build_dataset([t(M["start"]), t("2100-01-01"), t("2100-01-02"), t("2100-01-03")])
    d = d[d.filed_label.isin(INBOX)].reset_index(drop=True)
    assert d.id.is_unique and d.created.min() >= t(M["start"]) and d.created.max() < t(M["end"])
    # The scoring step gets no outcome: every column that depends on later events is left out.
    d[FILED].assign(split="test", train=False, evaluate=True, accepted_label=None, train_label=None).to_parquet(f"{OUT}/inputs.parquet")
    times = {b["id"]: len({h["when"] for h in b["history"] if h["who"] == m.BUGBOT and any(c["field_name"] in ("product", "component") for c in h["changes"])}) for b in bugs}
    # Renames that label_definition.RENAMED doesn't know: the component replayed from the history differs from today's.
    replayed = {}
    for b in bugs:
        moves = sorted((h["when"], c["field_name"], c["added"]) for h in b["history"] for c in h["changes"] if c["field_name"] in ("product", "component"))
        last = dict((f, v) for _, f, v in moves)
        replayed[b["id"]] = f"{last.get('product', b['product'])}::{last.get('component', b['component'])}", f"{b['product']}::{b['component']}"
    d["replayed"], d["current"] = zip(*d.id.map(replayed))
    first = {b["id"]: min(((h["when"], h["who"]) for h in b["history"] if any(c["field_name"] in ("product", "component") for c in h["changes"])), default=(None, None))[1] for b in bugs}
    d[["id", "filed_label", "catch_all", "bugbot_label", "replayed", "current"]].assign(split="test", evaluate=True, bugbot_moves=d.id.map(times), first_mover=d.id.map(first), agent_at=d.id.map(agent)).to_parquet(f"{OUT}/outcomes.parquet")
    print("bugs filed in the two components:", len(d), "| bugs of any component whose description is hidden:", hidden)


def score():
    clear("results.json", "check.json", "predictions.parquet", "predictions.sha256", "replay/predictions.parquet", "replay/predictions.sha256")
    from scripts import component_routing_reranker as r
    bugs, full = pd.read_parquet(f"{OUT}/inputs.parquet"), pd.read_parquet(M["training"])
    training = full[full.train].reset_index(drop=True)
    assert mode == "dress" or (not set(bugs.id) & set(training.id) and training.created.max() < bugs.created.min())
    pd.concat([training, bugs]).to_parquet(f"{OUT}/tfidf_input.parquet")
    run("ai-dev/scripts/component_routing_tfidf.py", f"{OUT}/tfidf_input.parquet", OUT, "--skip-oof")
    for s in SEEDS:
        run("ai-dev/scripts/component_routing_encoder.py", "score", f"{OUT}/inputs.parquet", f"{OUT}/s{s}", "--model", M["encoder"].format(s))
    # 50 training bugs are embedded again: the embedding model must be the one the index was made with.
    again = training[~training.id.isin(bugs.id)].sample(50, random_state=0)
    pd.concat([bugs, again.assign(train=False, evaluate=True)]).to_parquet(f"{OUT}/embed_input.parquet")
    run("ai-dev/scripts/component_routing_encoder.py", "embed", f"{OUT}/embed_input.parquet", f"{OUT}/emb_new.npz")
    old, new = np.load(M["embeddings"]), dict(np.load(f"{OUT}/emb_new.npz"))
    twice = np.isin(new["ids"], again.id)
    at = pd.Series(np.arange(len(old["ids"])), index=old["ids"])[new["ids"][twice]].to_numpy()
    cosine = (old["embeddings"][at].astype(np.float32) * new["embeddings"][twice].astype(np.float32)).sum(1)
    assert twice.sum() == 50 and cosine.min() > 0.999, cosine.min()
    new = {k: v[~twice] for k, v in new.items()}
    keep = np.isin(old["ids"], training.id) & ~np.isin(old["ids"], bugs.id)
    np.savez(f"{OUT}/emb.npz", ids=np.r_[old["ids"][keep], new["ids"]], embeddings=np.r_[old["embeddings"][keep], new["embeddings"]])

    classes = np.array(sorted(training.train_label.unique()))
    model = r.ConditionalLogit.from_dict(json.load(open(WEIGHTS))["reranker"])
    seeds = [r.load_scores([f"{OUT}/s{s}/scores.npz"], bugs, classes, r.ENCODER_FILL) for s in SEEDS]
    lexical = r.load_scores([f"{OUT}/tfidf_eval.npz"], bugs, classes, r.TFIDF_FILL)
    similar = r.SimilarBugs(training, f"{OUT}/emb.npz").find(bugs)
    out = []
    for name, scores in [("system", r.average_seeds(seeds))] + [(f"s{s}", x) for s, x in zip(SEEDS, seeds)]:
        c = r.get_candidates(bugs, bugs.accepted_label, classes, scores, lexical, similar)
        out.append(bugs[["id", "created", "filed_label"]].join(model.predict(c)).assign(system=name))
    out = pd.concat(out)
    assert out.pred.notna().all() and out.conf.between(0, 1).all() and len(out) == 4 * len(bugs)
    out.to_parquet(f"{OUT}/predictions.parquet")
    open(f"{OUT}/predictions.sha256", "w").write(sha(f"{OUT}/predictions.parquet"))
    if mode == "test":
        open(f"{OUT}/predictions.frozen", "w").write(sha(FROZEN))
    print("scored", len(bugs), "bugs, checksum", sha(f"{OUT}/predictions.parquet"))


def labeled(days=None):
    """Bugs with labels, by the same code as the validation results."""
    links = f"{OUT}/links.parquet"
    if not os.path.exists(links):
        run("scripts/extract_links.py", f"{OUT}/outcomes.parquet", links, M["end"], "test")
    b = load_bugs(f"{OUT}/outcomes.parquet", links, ["test"], M["start"], M["end"], days).sort_index()
    b["eligible"] = b.outside & ~b.early_1
    b["in_labeled"], b["in_fixed"] = b.eligible & b.grade.notna(), b.eligible & b.fixed
    b["month"] = b.created_at.str[:7]
    return b


def threshold():
    if M["threshold"]:
        return json.load(open(M["threshold"]))["threshold"]
    return json.load(open("analysis_results/20261223_rolling_eval.json"))["threshold_rule"]["by_date"]["2026-03-01"]["threshold"]


REPLAY = f"{OUT}/replay/predictions.parquet"  # the system retrained every two weeks (final_replay.py); reported, never deciding


def replayed():
    """Its predictions exist and are the ones it sealed."""
    if not os.path.exists(REPLAY):
        return False
    assert sha(REPLAY) == open(f"{OUT}/replay/predictions.sha256").read()
    return True


def check():
    clear("check.json", "links.parquet")
    b, p = labeled(), pd.read_parquet(f"{OUT}/predictions.parquet")
    assert sha(f"{OUT}/predictions.parquet") == open(f"{OUT}/predictions.sha256").read()
    assert mode != "test" or open(f"{OUT}/predictions.frozen").read() == sha(FROZEN), "the code or data changed after scoring: repeat inputs and score"
    s = p[p.system == "system"].set_index("id")
    assert set(s.index) == set(b.index)
    moved = (s.pred != s.filed_label) & (s.pred.map(dest) != FG) & (s.conf >= threshold())
    # Nothing here may show how often a system is right. That includes the label reasons: "chosen by a person" mostly means that BugBot was wrong.
    b["half"] = s.created.dt.strftime("%Y-%m") + np.where(s.created.dt.day < 16, "a", "b")
    x = b[b.outside]
    weeks = [w for w in pd.period_range(M["start"], M["end"], freq="W") if w.start_time >= pd.Timestamp(M["start"]) and w.end_time < pd.Timestamp(M["end"])]
    per_week = s.created.dt.tz_convert(None).dt.to_period("W").value_counts().reindex(weeks, fill_value=0)
    share = lambda v: (100 * v).round(1).to_dict()
    bugbot_label = x.bugbot_label.map(dest)
    raw = pd.read_parquet(f"{OUT}/outcomes.parquet").set_index("id").reindex(x.index)
    out = {"bugs": len(b), "outside": len(x), "labeled": int(x.grade.notna().sum()), "labeled_set": int(b.in_labeled.sum()), "fixed_set": int(b.in_fixed.sum()),
           "bugs_per_month": x.month.value_counts().sort_index().to_dict(), "fixed_set_per_month": b.in_fixed.groupby(b.month).sum().to_dict(),
           "labeled_share_per_month": share(x.grade.notna().groupby(x.month).mean()), "fixed_with_commit_per_month": share(x.code[x.resolution == "FIXED"].groupby(x.month).mean()),
           "bugbot_moved_per_half_month": share((bugbot_label.notna() & (bugbot_label != FG))[~x.early_1].groupby(x.half).mean()), "bugbot_delay_minutes_per_month": (60 * x.delay.groupby(x.month).median()).round(0).to_dict(),
           "bugs_per_week": {str(k): int(v) for k, v in per_week.items()},
           "bugbot_parked_per_month": share((bugbot_label == FG)[~x.early_1].groupby(x.month).mean()),
           "bugbot_moved_again_after_parking": int(((bugbot_label == FG) & (raw.bugbot_moves > 1))[x.in_fixed].sum()),
           "unknown_renames": sorted({f"{o} -> {n}" for o, n in zip(raw.replayed, raw.current) if dest(o) != dest(n)}), "first_movers_within_an_hour": raw.first_mover[x.early_1].value_counts().head(8).to_dict(),
           "system_moved_per_month": share(moved[b.outside & ~b.early_1].groupby(b.month).mean()), "median_confidence": float(s.conf.median()),
           "empty_description_share": float(100 * (pd.read_parquet(f"{OUT}/inputs.parquet").comment0.str.strip() == "").mean()),
           "bugs_with_agent_comment": {k: int(raw.agent_at.notna()[x[k]].sum()) for k in ("in_labeled", "in_fixed")}}
    def beyond(limits):
        return [f"{k} {when}: {v}" for k, (low, high) in limits.items() for when, v in (out[k] if isinstance(out[k], dict) else {"": out[k]}).items() if not low <= v <= high]
    out["flags"], stop = beyond(FLAG), beyond(STOP)
    print(json.dumps(out, indent=1))
    assert not out["unknown_renames"], "if the old name no longer exists in Bugzilla, add the rename to label_definition.RENAMED, rehearse, freeze and check again"
    assert not stop or reason, f"look for an error in the data or code. If there is one, fix it, rehearse and freeze again; if not, repeat this step with the reason: {stop}"
    # Only a passed check leaves a file, and only for these predictions.
    json.dump(out | {"stop": stop, "reason": reason, "predictions": sha(f"{OUT}/predictions.parquet"), "frozen": sha(FROZEN) if mode == "test" else None}, open(f"{OUT}/check.json", "w"), indent=1)


def compare_all(b, P, moved, boots, sets):
    """Every system in P against BugBot on every set. boots: name -> Boot; the first one gives the intervals that decide."""
    label, filed = b.label.fillna("none").to_numpy(object), b.filed_label.to_numpy(object)
    bot = np.array([dest(x) for x in b.bugbot_label], dtype=object)
    bot_moved, held = b.bugbot_label.notna().to_numpy() & (bot != FG), label == FG
    team = {dest(f"{q['name']}::{c['name']}"): c.get("team_name") for q in json.load(open(TEAMS))["products"] for c in q["components"]} | {ANDROID: ANDROID}

    def outcome(m, pred):
        right = m & (pred == label)
        return np.array([m, right, right | (~m & held), m & np.array([same_team(x, y, team) for x, y in zip(pred, label)])], float)

    def summary(o, m):
        n, (k, right, decision, close) = m.sum(), (o * m).sum(1)
        return {"moved": int(k), "right": int(right), "wrong, same team": int(close - right), "wrong, other team": int(k - close), "left": int(n - k), "coverage": 100 * k / n, "precision": 100 * right / k if k else None,
                "decision_acc": 100 * decision / n, "team_precision": 100 * close / k if k else None, "right_per_100": 100 * right / n, "wrong_per_100": 100 * (k - right) / n}

    def diffs(o, m, boot):
        return {"precision": boot.ratio(o[1] * m, o[0] * m, them[1] * m, them[0] * m), "decision_acc": boot.diff(o[2], them[2], m), "team_precision": boot.ratio(o[3] * m, o[0] * m, them[3] * m, them[0] * m)}

    def matched(k, m, boot):
        """Our most confident moves within m, as many as BugBot made there. The number and the choice are redone in every resample."""
        q, c = P[k]
        order = np.where(m & (q != filed) & (q != FG))[0]
        order = order[np.lexsort((b.index[order], -c[order]))]
        if len(order) < (bot_moved & m).sum():
            return None  # cannot reach BugBot's number of moves
        def value(w):
            quota, here = (w * (bot_moved & m)).sum(1), w[:, order]
            take = np.clip(quota[:, None] - (np.cumsum(here, 1) - here), 0, here)
            total, right = (w * m).sum(1), (take * (q == label)[order]).sum(1)
            decision = right + (w * (m & held)).sum(1) - (take * held[order]).sum(1)
            theirs = (w * them[1] * m).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                return 100 * np.stack([right / take.sum(1) - theirs / quota, (decision - (w * them[2] * m).sum(1)) / total])
        point, v = value(np.ones((1, len(b)), np.float64))[:, 0], value(boot.w.astype(np.float64))
        chosen = np.zeros(len(b), bool)
        chosen[order[: int((bot_moved & m).sum())]] = True
        return {"system": summary(outcome(chosen, q), m), "diff": {x: {"diff": float(point[i]), "ci95": [float(z) for z in np.nanpercentile(v[i], [2.5, 97.5])]} for i, x in enumerate(("precision", "decision_acc"))}}

    them, first = outcome(bot_moved, bot), next(iter(boots.values()))
    out = {}
    for name, m in sets.items():
        if not m.any():
            continue
        out[name] = {"n": int(m.sum()), "bot": summary(them, m)}
        for k in moved:
            o = outcome(moved[k], P[k][0])
            a, c = (o[2] * m) > 0, (them[2] * m) > 0
            out[name][k] = summary(o, m) | {"diff": diffs(o, m, first), "right_decisions": {"both": int((a & c).sum()), "only system": int((a & ~c).sum()), "only bugbot": int((~a & c).sum()), "neither": int((m & ~a & ~c).sum())}}
            if name in ("labeled", "fixed") and "_s" not in k:
                out[name][k] |= {"matched": matched(k, m, first), "other_intervals": {x: {y: z["ci95"] for y, z in diffs(o, m, boot).items()} for x, boot in boots.items() if boot is not first}}
                # As many moves as BugBot over all eligible bugs, chosen without any label.
                q, c = P[k]
                whole = outcome(pick(q, c, filed, [b.eligible.to_numpy(bool)], [int((bot_moved & b.eligible).sum())]), q)
                out[name][k]["matched_over_all_eligible"] = summary(whole, m) | {"diff": diffs(whole, m, first)}
    return out


def verdict(result):
    """The rule of docs/final-test-plan.md: ahead beyond doubt on the labeled set, and ahead on the fixed set."""
    x, y = result["labeled"]["system"]["diff"], result["fixed"]["system"]["diff"]
    proven = all(x[k] and x[k]["ci95"][0] > 0 for k in ("precision", "decision_acc"))
    ahead = all(y[k] and y[k]["diff"] > 0 for k in ("precision", "decision_acc"))
    return {"labeled set: both intervals above zero": proven, "fixed set: both estimates above zero": ahead, "passes": proven and ahead}


def evaluate():
    assert os.path.exists(f"{OUT}/check.json"), "run check first"
    checked = json.load(open(f"{OUT}/check.json"))
    assert checked["predictions"] == sha(f"{OUT}/predictions.parquet") and (mode == "rehearse" or checked["frozen"] == sha(FROZEN)), "these predictions or this code have not been checked"
    assert mode == "rehearse" or not os.path.exists(f"{OUT}/results.json"), "the test has been evaluated already"
    b, p = labeled(), pd.read_parquet(f"{OUT}/predictions.parquet")
    assert sha(f"{OUT}/predictions.parquet") == open(f"{OUT}/predictions.sha256").read()
    if replayed():
        p = pd.concat([p, pd.read_parquet(REPLAY).loc[lambda x: x.id.isin(b.index)]])
    P = {k: v.set_index("id").loc[b.index] for k, v in p.groupby("system")}
    filed, cut = b.filed_label.to_numpy(object), threshold()
    # The threshold of the single-seed systems is the one of the frozen system. The replay brings its own moves.
    moved = {k: v.moved.to_numpy(bool) if k.startswith("rolling") else (v.pred.map(dest) != filed).to_numpy() & (v.pred.map(dest) != FG).to_numpy() & (v.conf >= cut).to_numpy() for k, v in P.items()}
    P = {{"s0": "system_s0", "s1": "system_s1", "s2": "system_s2"}.get(k, k): (np.array([dest(x) for x in v.pred], dtype=object), v.conf.to_numpy()) for k, v in P.items()}
    moved = {f"system_{k}" if k in ("s0", "s1", "s2") else k: v for k, v in moved.items()}
    raw = pd.read_parquet(f"{OUT}/outcomes.parquet").set_index("id").loc[b.index]

    def boots(x):
        dupes = x.dupe_of.dropna().astype(int).to_dict()
        week = pd.factorize(pd.to_datetime(x.created_at).dt.strftime("%G-%V"))[0]
        return {"duplicates and reporters": Boot(len(x), clusters(x.index, dupes, x.creator)), "duplicates": Boot(len(x), clusters(x.index, dupes)), "bugs": Boot(len(x)), "weeks": Boot(len(x), week)}

    bb, a = boots(b), lambda s: s.to_numpy(bool)
    lab, fix, early = a(b.in_labeled), a(b.in_fixed), a(b.early_1)
    parked = (b.bugbot_label.map(dest) == FG).to_numpy()
    fixed_any, label_any = a(b.outside & b.fixed), a(b.outside & b.grade.notna())
    sets = {"labeled": lab, "fixed": fix,
            **{f"labeled, {g} labels": lab & a(b.grade == g) for g in ("confirmed", "weak")}, **{f"{n}, filed {m}": s & a(b.month == m) for n, s in (("labeled", lab), ("fixed", fix)) for m in sorted(b.month.unique())},
            "labeled, no duplicates": lab & a(b.resolution != "DUPLICATE"), **{f"{n}, no comment by the triage agent": s & a(raw.agent_at.isna()) for n, s in (("labeled", lab), ("fixed", fix))},
            "labeled, without parked bugs": lab & ~parked, "fixed, without parked bugs": fix & ~parked,
            **{f"{n}, human-first limit {h}": s & ~e for n, s in (("labeled", label_any), ("fixed", fixed_any)) for h, e in (("15 minutes", a(b["early_0.25"])), ("2 hours", a(b.early_2)), ("none", np.zeros(len(b), bool)))},
            "labeled, filed by developers": a(b.developer & ~b.bot_reporter & b.grade.notna()) & ~early}
    out = {"threshold": cut, "sets": compare_all(b, P, moved, bb, sets)}
    out["verdict"] = verdict(out["sets"])
    if "rolling" in P:
        out["verdict_rolling_not_deciding"] = verdict({k: {"system": v["rolling"]} for k, v in out["sets"].items() if k in ("labeled", "fixed")})
    out["groups"] = {k: {n: {"groups": len(set(g[s])), "largest": int(np.bincount(g[s]).max())} for n, s in (("labeled", lab), ("fixed", fix))} for k, g in
                     {"duplicates and reporters": clusters(b.index, b.dupe_of.dropna().astype(int).to_dict(), b.creator), "duplicates": clusters(b.index, b.dupe_of.dropna().astype(int).to_dict())}.items()}
    # The same follow-up for every bug.
    d = labeled(FOLLOW_UP)
    assert d.index.equals(b.index) and (d.eligible == b.eligible).all()
    out[f"after_{FOLLOW_UP}_days"] = compare_all(d, P, moved, boots(d), {"labeled": a(d.in_labeled), "fixed": a(d.in_fixed)}) | {"label_changed_later": int((d.label != b.label)[d.in_labeled & b.in_labeled].sum())}
    # The labels miss correct moves that nobody touched. The other extreme: every such move by BugBot was right.
    alone = b.eligible & b.grade.isna() & (b.reason == "nobody looked") & b.bugbot_label.notna() & (b.bugbot_label.map(dest) != FG)
    u = b.assign(label=b.label.where(~alone, b.bugbot_label.map(dest)))
    out["untouched_bugbot_moves_taken_as_right"] = compare_all(u, P, moved, {"duplicates and reporters": bb["duplicates and reporters"]}, {"labeled": lab | a(alone)}) | {"added": int(alone.sum())}
    # Bugs without a label: what each system did, and how far they could move the difference in decision accuracy.
    x, moves = b[b.eligible], b.bugbot_label.notna().to_numpy() & ~parked
    q, own, theirs = P["system"][0], moved["system"], b.bugbot_label.map(dest).to_numpy(object)
    differ = (own != moves) | (own & moves & (q != theirs))
    none, net = a(b.eligible & b.grade.isna()), out["sets"]["labeled"]["system"]["right_decisions"]
    u, n, net = int((differ & none).sum()), int(b.eligible.sum()), net["only system"] - net["only bugbot"]
    out["flow"] = {"outside": int(b.outside.sum()), "human-first": int((b.outside & b.early_1).sum()), "eligible": n, "labeled": int(lab.sum()), "fixed": int(fix.sum()), "no label, by reason": x.reason[x.grade.isna()].value_counts().to_dict(),
                   "no label, moved": {"system": int((own & none).sum()), "bot": int((moves & none).sum())}, "no label, systems differ": u, "bounds of the difference in decision accuracy over all eligible bugs": [100 * (net - u) / n, 100 * (net + u) / n]}
    inv = a(b.eligible & (b.reason == "invalid product"))
    out["invalid_reports"] = {"n": int(inv.sum()), "bot": int((moves & inv).sum())} | {k: int((v & inv).sum()) for k, v in moved.items() if "_s" not in k}
    grade, top = b.grade.fillna(""), a(b.outside)
    out["top1"] = {k: {"n": int(m.sum())} | {s: bb["duplicates and reporters"].mean((P[s][0] == b.label.fillna("none").to_numpy(object)).astype(float), m) for s in P if "_s" not in s} for k, m in
                   {"all": top & a(grade != ""), "confirmed": top & a(grade == "confirmed"), "weak": top & a(grade == "weak")}.items()}
    if mode == "rehearse":
        for path, expected in json.load(open(REFERENCE)).items():
            v = out
            for key in path.split("/"):
                v = v[int(key)] if isinstance(v, list) else v[key]
            exact = isinstance(expected, int) and ("/bot/" in path or path.endswith("/n") or path == "flow/eligible")
            assert v == expected if exact else abs(v - expected) < (6.5 if isinstance(expected, int) else TOLERANCE), (path, v, expected)
        known = json.load(open("analysis_results/20261223_rolling_eval.json"))["threshold_rule"]["rolling"]  # the replay, against the rolling run
        assert all(abs(out["sets"]["fixed"]["rolling"][k] - known[k]) < 0.01 for k in ("moved", "precision", "decision_acc")), known
        print("the rehearsal reproduces the known results")
    json.dump(out, open(f"{OUT}/results.tmp", "w"), indent=1)
    os.rename(f"{OUT}/results.tmp", f"{OUT}/results.json")  # complete or absent
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if mode == "test":
        assert os.path.exists(f"{D}/final_test/PERMISSION"), "the sealed test needs the owner's explicit permission"
    os.makedirs(OUT, exist_ok=True)
    verify_frozen()
    {"freeze": freeze, "inputs": inputs, "score": score, "check": check, "evaluate": evaluate}[step]()
