"""Main validation evaluation (devA + devB only) under docs/evaluation-definition.md.

Two comparisons on bugs that outside reporters filed in Firefox::Untriaged or Firefox::General:
- production: proposed system vs. BugBot's recorded moves, on bugs fixed with a code change that no person moved within an
  hour of filing. Matched coverage: within each validation block a system moves as many bugs as BugBot did, taking its most
  confident predictions. No label is used to match.
- model: top-1 accuracy of the proposed system, the retrained BugBug models and the ablations, on every labeled bug.
Every Android component is one destination. BugBot's move to Firefox::General is no decision, for every system.

  definition_eval.py out.json      (needs data/derived/fair/validation_links.parquet from extract_links.py)
"""

import json
import re
import sys
from datetime import timedelta

import numpy as np
import pandas as pd
import pyarrow.dataset as pads
import pyarrow.parquet as pq

from label_definition import get_label, is_bot, is_home, name, parse

D = "data/derived"
TEAMS = "api_responses/20261110_component_teams.json"  # Bugzilla's team_name per component, November 10, 2026
DEV = ["devA", "devB"]
TEST_START = "2026-06-01"
READ_AT = parse("2026-11-06T00:00:00Z")  # date of the dump
FG, ANDROID = "Firefox::General", "Android"
INBOX = ["Firefox::Untriaged", FG]
ANDROID_PRODUCTS = ("Firefox for Android", "Fenix", "GeckoView", "Focus")
NOT_REAL = ("INVALID", "INCOMPLETE", "WORKSFORME")
NO_TEAM = (None, "", "Other", "Mozilla")  # placeholders in Bugzilla, not teams
B = 10_000


# ---- Rules of the definition ----------------------------------------------------------------------------------------
def dest(label):
    """Today's component name, with every Android component as one destination."""
    if not isinstance(label, str):
        return None
    label = name(*label.split("::", 1)) if "::" in label else label
    return ANDROID if label.split("::")[0] in ANDROID_PRODUCTS else label


def label_bug(bug, original=None, read_at=None):
    """(label, 'confirmed' or 'weak' or None, reason). bug: filed, creator, resolution, events; original: usable
    component of the bug it duplicates. label_definition.get_label plus the user's later decisions."""
    label, grade, reason = get_label(bug["filed"], bug["creator"], sorted(bug["events"]), read_at or READ_AT, original)
    chosen = reason == "chosen by a person"
    if bug["resolution"] == "DUPLICATE" and label and not chosen and original is None:
        return None, None, "duplicate, original not usable"
    if bug["resolution"] in NOT_REAL and grade == "unchallenged" and reason != "put in General by a person":
        return None, None, "INVALID, INCOMPLETE or WORKSFORME, component not chosen by a person"
    return dest(label), {"confirmed": "confirmed", "unchallenged": "weak"}.get(grade), reason


def original_component(o):
    """Component of a duplicate's original if it can be a label. General needs a fix there or a person who put it there."""
    label = name(o["product"], o["component"])
    if not is_home(label):
        return None
    if label.endswith("::General") and o["resolution"] != "FIXED":
        moves = sorted(list(m) for m in o["moves"])
        if not moves or is_bot(moves[-1][1]) or moves[-1][1] == o["creator"]:
            return None
    return label


def is_developer(creator, created, since):
    """since: when the person first had both an assignment and a fix of the same bug on record."""
    return creator.endswith("@mozilla.com") or (isinstance(since, str) and since < created)


def at_horizon(bug, end):
    """The bug as it stood at `end`."""
    events = [e for e in bug["events"] if e[0] <= end]
    return bug | {"events": events, "resolution": next((e[4] for e in sorted(events, reverse=True) if e[2] == "resolution"), "")}


def original_at(o, end):
    """The original of a duplicate in the component it had at `end`. Its resolution stays today's, because the compact file has no history of it."""
    moves, now = sorted(list(m) for m in o["moves"]), {"product": o["product"], "component": o["component"]}
    for when, _, field, removed, _ in reversed(moves):
        if when > end:
            now[field] = removed
    return o | now | {"moves": [m for m in moves if m[0] <= end]}


def clusters(ids, dupe_of, reporters=None):
    """Number of the group of each bug: bugs linked by duplicates (chains included) and, if given, by reporter."""
    parent = {}
    def root(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x
    for i, o in dupe_of.items():
        parent[root(i)] = root(o)
    for i, who in zip(ids, reporters if reporters is not None else []):
        parent[root(i)] = root(("reporter", who))
    return pd.factorize(np.array([str(root(i)) for i in ids]))[0]


def person_moved_first(bug, hours):
    moves = sorted(e for e in bug["events"] if e[2] in ("product", "component"))
    return bool(moves) and not is_bot(moves[0][1]) and (parse(moves[0][0]) - parse(bug["created"])).total_seconds() <= 3600 * hours


def same_team(a, b, team):
    return a == b or (a is not None and team.get(a) not in NO_TEAM and team.get(a) == team.get(b))


def pick(pred, conf, filed, cells, quota, general_is_move=False):
    """Move the `quota[c]` most confident eligible predictions within each cell (boolean mask)."""
    moved = np.zeros(len(pred), bool)
    for cell, k in zip(cells, quota):
        cand = np.where(cell & (pred != filed) & ((pred != FG) | general_is_move))[0]
        moved[cand[np.argsort(-conf[cand], kind="stable")][:k]] = True
    return moved


def check():
    bot, dev, rep = "release-mgmt-account-bot@mozilla.tld", "dev@example.com", "rep@example.com"

    def bug(*events, resolution="", filed="Firefox::Untriaged"):
        ev = [[f"2026-03-{day:02d}T00:00:00Z", who, field, "", added] for day, who, field, added in events]
        return {"filed": filed, "creator": rep, "resolution": resolution, "created": "2026-03-01T00:00:00Z", "events": ev}

    def move(day, who, product, component):
        return (day, who, "product", product), (day, who, "component", component)

    gtk, tabs, tabs_general = move(1, bot, "Core", "Widget: Gtk"), move(2, dev, "Firefox", "Tabbed Browser"), move(2, dev, FG[:7], "General")
    close = lambda r: (3, dev, "resolution", r)
    assert label_bug(bug(*gtk, close("FIXED"), resolution="FIXED"))[:2] == ("Core::Widget: Gtk", "confirmed")
    # A duplicate takes the original's component, and has no label if the original cannot be used.
    dup = bug(*gtk, close("DUPLICATE"), resolution="DUPLICATE")
    assert label_bug(dup, "Firefox::Sidebar")[:2] == ("Firefox::Sidebar", "weak") and label_bug(dup)[0] is None
    assert label_bug(bug(*gtk, *tabs, close("DUPLICATE"), resolution="DUPLICATE"), "Firefox::Sidebar")[:2] == ("Firefox::Tabbed Browser", "confirmed")
    # INVALID, INCOMPLETE and WORKSFORME count only if a person chose the component.
    for r in NOT_REAL:
        assert label_bug(bug(*gtk, close(r), resolution=r))[0] is None
        assert label_bug(bug(*gtk, *tabs, close(r), resolution=r))[:2] == ("Firefox::Tabbed Browser", "confirmed")
    assert label_bug(bug(*tabs_general, close("WORKSFORME"), resolution="WORKSFORME"))[:2] == (FG, "weak")
    assert label_bug(bug(*move(2, dev, "Invalid Bugs", "General"), close("INVALID"), resolution="INVALID"))[0] is None
    # General: only if fixed there or put there by a person.
    assert label_bug(bug(close("WONTFIX"), resolution="WONTFIX", filed=FG))[0] is None
    assert label_bug(bug(*tabs_general))[:2] == (FG, "weak")
    o = {"product": "Core", "component": "General", "resolution": "", "creator": rep, "moves": [["2026-01-01", bot, "component", "", "General"]]}
    assert original_component(o) is None and original_component(o | {"resolution": "FIXED"}) == "Core::General"
    assert original_component(o | {"moves": [["2026-01-01", dev, "component", "", "General"]]}) == "Core::General"
    assert original_component(o | {"component": "Untriaged"}) is None and original_component(o | {"product": "Invalid Bugs"}) is None
    # Every Android component is one destination, and renamed components match.
    assert dest("Fenix::General") == dest("GeckoView::IME") == dest("Focus::General") == dest("Firefox for Android::Tabs") == ANDROID
    assert dest("Firefox for iOS::General") != ANDROID and dest("Core::Performance") == "Core::Performance: General" and dest(None) is None
    # Developers: a Mozilla address, or a fixed bug assigned to them on record before filing.
    assert is_developer("a@mozilla.com", "2026", None) and is_developer(rep, "2026-03", "2026-02") and not is_developer(rep, "2026-03", "2026-04")
    assert not is_developer(rep, "2026-03", None) and not is_developer(rep, "2026-03", float("nan"))
    # Human-first: the first move, by a person, within the limit.
    assert person_moved_first(bug((1, dev, "component", "x")), 1) and not person_moved_first(bug((1, bot, "component", "x"), (2, dev, "component", "y")), 48)
    assert not person_moved_first(bug((2, dev, "component", "x")), 1) and not person_moved_first(bug(), 1)
    # A bug that BugBot parked and a person then moved is not human-first.
    parked = {"created": "2026-03-01T00:00:00Z", "events": [["2026-03-01T00:20:00Z", bot, "component", "Untriaged", "General"], ["2026-03-01T00:40:00Z", dev, "component", "General", "x"]]}
    assert not person_moved_first(parked, 1) and person_moved_first(parked | {"events": parked["events"][1:]}, 1)
    # What was known some days after filing: later events don't count.
    late = bug(*gtk, *tabs, close("FIXED"), resolution="FIXED")
    assert at_horizon(late, "2026-03-01T12:00:00Z")["resolution"] == "" and len(at_horizon(late, "2026-03-01T12:00:00Z")["events"]) == 2
    assert at_horizon(late, "2026-03-04T00:00:00Z") == late
    o = {"product": "Core", "component": "C", "moves": [["2026-01-01", dev, "component", "A", "B"], ["2026-03-01", dev, "component", "B", "C"]]}
    assert original_at(o, "2026-02-01")["component"] == "B" and original_at(o, "2026-04-01")["component"] == "C" and original_at(o, "2025-12-01")["component"] == "A"
    # Clusters: bugs that share a duplicate target, a chain or a reporter.
    assert clusters([1, 2, 3, 4, 5, 6], {1: 9, 2: 9, 3: 1}, ["a", "b", "c", "d", "e", "d"]).tolist() == [0, 0, 0, 1, 2, 1]
    # Same team: placeholder teams never match, exact matches always do.
    team = {"a": "T", "b": "T", "c": "Other", "d": "Other"}
    assert same_team("a", "b", team) and not same_team("c", "d", team) and same_team("x", "x", team) and not same_team("x", "y", team)
    # Matched coverage: the most confident eligible predictions; staying put and Firefox::General are never moves.
    p, c, f = np.array(["A", "B", FG, "U", "C"], dtype=object), np.array([.5, .9, .99, .98, .7]), np.array(["U"] * 5, dtype=object)
    every = [np.ones(5, bool)]
    assert pick(p, c, f, every, [2]).tolist() == [False, True, False, False, True] and pick(p, c, f, every, [9]).sum() == 3
    assert pick(p, c, f, every, [1], general_is_move=True).tolist() == [False, False, True, False, False]


# ---- Statistics -----------------------------------------------------------------------------------------------------
class Boot:
    """Percentile bootstrap over all evaluated bugs, resampled jointly, so every difference is paired. With `groups`
    (a number per bug), whole groups are drawn."""

    def __init__(self, n, groups=None):
        k = n if groups is None else int(groups.max()) + 1
        draws = np.random.default_rng(0).integers(0, k, size=(B, k))
        self.w = np.stack([np.bincount(d, minlength=k) for d in draws]).astype(np.float32)
        if groups is not None:
            self.w = self.w[:, groups]

    def ratio(self, num, den, num2=None, den2=None):
        """num/den, or the difference num/den - num2/den2, in percent."""
        every = np.ones((1, len(num)), np.float32)
        def value(w):
            with np.errstate(invalid="ignore", divide="ignore"):
                v = (w @ num.astype(np.float32)) / (w @ den.astype(np.float32))
                return 100 * (v if num2 is None else v - (w @ num2.astype(np.float32)) / (w @ den2.astype(np.float32)))
        point, v = float(value(every)[0]), value(self.w)
        if np.isnan(point):
            return None
        return {"acc" if num2 is None else "diff": point, "ci95": [float(np.nanpercentile(v, q)) for q in (2.5, 97.5)]}

    def mean(self, x, m):
        return self.ratio(x * m, m)

    def diff(self, a, b, m):
        return self.ratio(a * m, m, b * m, m)


def ece(conf, ok, bins=10):
    idx = np.clip((conf * bins).astype(int), 0, bins - 1)
    table = [[b / bins, int((idx == b).sum()), float(conf[idx == b].mean()), float(ok[idx == b].mean())] for b in range(bins) if (idx == b).any()]
    return 100 * sum(n / len(conf) * abs(c - a) for _, n, c, a in table), table


# ---- Data -----------------------------------------------------------------------------------------------------------
def load(path, model=None):
    p = pd.read_parquet(path)
    assert p.split.isin(DEV).all(), path
    p = p[p.model == model] if model else p
    assert p.model.nunique() == 1, path
    return p.set_index("id").sort_index()


def load_systems():
    full = [f"{D}/port/predictions.parquet"] + [f"{D}/base/predictions_s{s}.parquet" for s in range(1, 5)]
    simple = [f"{D}/simple/predictions_s{s}.parquet" for s in range(5)]
    systems = {
        "bugbug": [load(f"{D}/bugbug_biweekly/predictions.parquet")],
        "bugbug_svm": [load(f"{D}/bugbug-b300-paths/predictions.parquet")],
        "encoder": [load(f, "encoder") for f in full],
        "reranker": [load(f, "reranker") for f in full],
        "e2": [load(f"{D}/e2/predictions_s{s}.parquet", "reranker") for s in range(3)],
        "tfidf": [load(f, "tfidf") for f in simple],
        "recency": [load(f, "tfidf_recency") for f in simple],
        "metadata": [load(f"{D}/metadata/predictions_s{s}.parquet", "reranker") for s in range(5)],
        # Small fixes (small_fixes.py): the bundle is one system, an average of three encoder seeds. The others change one thing in e2.
        "bundle": [load(f"{D}/bundle/predictions_bundle.parquet", "reranker")],
        "rank_fix": [load(f"{D}/bundle/predictions_rank_s{s}.parquet", "reranker") for s in range(3)],
        "filed_tfidf": [load(f"{D}/bundle/predictions_filed_s{s}.parquet", "reranker") for s in range(3)],
        "seed_average": [load(f"{D}/bundle/predictions_seeds.parquet", "reranker")],
    }
    ref = systems["reranker"][0]
    for k, runs in systems.items():
        assert all(r.index.equals(ref.index) and (r.filed_label == ref.filed_label).all() for r in runs), k
    return ref, {k: [(np.array([dest(p) for p in r.pred], dtype=object), r.conf.to_numpy()) for r in runs] for k, runs in systems.items()}


def load_bugs(dataset=f"{D}/port/dataset.parquet", links=f"{D}/fair/validation_links.parquet", splits=DEV, start="2026-03-01", end=TEST_START, days=None):
    """Labels as known `days` after filing, or at the snapshot. Every bug of the splits filed in the desktop inbox, with its label. By default validation; bugs filed from `end` on are filtered while reading."""
    ds = pq.read_table(dataset, columns=["id", "split", "catch_all", "filed_label", "bugbot_label", "evaluate"],
                       filters=[("split", "in", splits)]).to_pandas()
    bugs = ds[ds.filed_label.isin(INBOX)].set_index("id")
    assert set(bugs.split) <= set(splits) and bugs.index.is_unique and bugs.catch_all.all()
    links = pd.read_parquet(links).set_index("id").loc[bugs.index]
    want = set(bugs.index)
    events, severity = {}, {}
    for path, keep in ((f"{D}/bugs_events_2024plus.jsonl", events), (f"{D}/bugs_sev_2025h2plus.jsonl", severity)):
        with open(path) as fh:
            for line in fh:
                b = json.loads(line)
                if b["id"] in want:  # validation bugs only; the last copy of a repeated bug wins
                    keep[b["id"]] = b
    assert set(events) == want and all(start <= b["created"] < end for b in events.values())

    dupes = links.dupe_of.dropna().astype(int)
    compact = pads.dataset(f"{D}/bugs_compact.parquet")
    before_test = pads.field("created") < pd.Timestamp(end, tz="UTC").to_pydatetime()
    orig = compact.to_table(columns=["id", "product", "component", "resolution", "creator", "moves"],
                            filter=before_test & pads.field("id").isin(dupes.unique().tolist())).to_pandas()
    orig = {o["id"]: o for o in orig.to_dict("records")}
    last_id = max(events)  # Bugzilla numbers bugs in filing order, so a larger number is a test-period bug
    horizon = {i: (parse(b["created"]) + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ") if days else None for i, b in events.items()}
    original = {i: original_component(original_at(orig[o], horizon[i]) if days else orig[o]) for i, o in dupes.items() if o in orig}

    rows = []
    for i, b in bugs.iterrows():
        e = events[i] | {"filed": b.filed_label}
        if days:
            e = at_horizon(e, horizon[i])
        label, grade, reason = label_bug(e, original.get(i), parse(horizon[i]) if days else None)
        o = links.dupe_of.get(i)
        rows.append({"id": i, "created_at": e["created"], "created": e["created"], "resolution": e["resolution"] or "", "label": label, "grade": grade, "reason": reason,
                     "creator": e["creator"], "dupe_of": o, "bot_reporter": is_bot(e["creator"]), "developer": is_developer(e["creator"], e["created"], links.reporter_first_fix.get(i)),
                     "eventual_developer": is_developer(e["creator"], e["created"], links.reporter_first_assigned.get(i)),
                     "original": "none" if e["resolution"] != "DUPLICATE" or pd.isna(o) else "usable" if original.get(i) else
                     "no valid label" if o in orig else "test period" if o > last_id else "not in the dump",
                     "own_label_if_ignored": label_bug(e | {"resolution": ""}, None)[0],
                     "severity": severity[i]["severity"] or "--",
                     "delay": next(((parse(x[0]) - parse(e["created"])).total_seconds() / 3600 for x in sorted(e["events"])
                                    if x[1] == "release-mgmt-account-bot@mozilla.tld" and x[2] in ("product", "component")), np.nan),
                     **{f"early_{h}": person_moved_first(e, h) for h in (0.25, 1, 2)}})
    bugs = bugs.join(pd.DataFrame(rows).set_index("id"))
    files = pads.dataset(f"{D}/label_study/commit_files.parquet").to_table(columns=["bug", "time"], filter=pads.field("bug").isin(bugs.index.tolist()))
    first = files.to_pandas().assign(time=lambda f: pd.to_datetime(f.time, utc=True)).groupby("bug").time.min()
    bugs["code"] = bugs.index.isin([i for i, t in first.items() if not days or t <= parse(horizon[i])])
    bugs["outside"] = ~bugs.developer & ~bugs.bot_reporter
    bugs["never_developer"] = ~bugs.eventual_developer & ~bugs.bot_reporter  # the rule until December 23; it used later fixes
    bugs["fixed"] = (bugs.grade == "confirmed") & (bugs.resolution == "FIXED") & bugs.code
    assert not bugs.label.dropna().str.startswith("Invalid Bugs").any() and not bugs.label.dropna().str.endswith(("::Untriaged", "::Foxfooding")).any()
    return bugs


# BugBug merges some components into one class. Group credit counts such a prediction as right for any member.
MERGED = {k: k for k in ("Core::Audio/Video", "Core::Graphics", "Core::IPC", "Core::Layout", "Core::Networking", "Core::WebRTC", "Toolkit::Password Manager")} | {
    "Core::DOM: Core & HTML": "Core::DOM", "Core::JavaScript Engine": "Core::JavaScript", "Core::Printing: Output": "Core::Print",
    "DevTools::General": "DevTools::", "WebExtensions::Untriaged": "WebExtensions::", "Firefox Build System::General": "Firefox Build System::",
    "External Software Affecting Firefox::Other": "External Software Affecting Firefox::"}


def main():
    ref, P = load_systems()
    inbox = load_bugs()
    n = len(ref)
    ids = ref.index
    X = inbox.reindex(ids)  # bugs filed elsewhere stay as empty rows, so the bootstrap resamples the same 2,426 bugs as before
    here = ids.isin(inbox.index)
    flag = lambda c: X[c].fillna(False).to_numpy(bool)
    label, filed, split = X.label.fillna("none").to_numpy(object), ref.filed_label.to_numpy(object), ref.split.to_numpy()
    grade, outside, developer = X.grade.fillna("").to_numpy(object), flag("outside"), flag("developer") & ~flag("bot_reporter")
    early = {h: flag(f"early_{h}") for h in (0.25, 1, 2)}
    bot = np.array([dest(x) for x in ref.bugbot_label], dtype=object)
    bot_any = ref.bugbot_label.notna().to_numpy()
    fixed, labeled = flag("fixed"), grade != ""
    sev = np.isin(X.severity.fillna("").to_numpy(object), ["S1", "S2"])
    confirmed, never_developer = grade == "confirmed", flag("never_developer")
    PROD, MODEL = outside & fixed & ~early[1], outside & labeled
    boot = Boot(n)

    team = {dest(f"{p['name']}::{c['name']}"): c.get("team_name") for p in json.load(open(TEAMS))["products"] for c in p["components"]}
    team[ANDROID] = ANDROID
    near = lambda p: np.array([same_team(a, y, team) for a, y in zip(p, label)])
    average = lambda runs, f: np.mean([f(p, c) for p, c in runs], 0)
    held = label == FG  # leaving a bug in the inbox is right only if it belongs in Firefox::General

    def outcome(moved, pred):
        return np.array([moved, moved & (pred == label), (moved & (pred == label)) | (~moved & held),
                         moved & near(pred), (moved & near(pred)) | (~moved & held)], float)

    def summary(o, m):
        moved, right, decision, team_right, team_decision = o * m
        s, k = m.sum(), moved.sum()
        r = lambda x, y: float(100 * x / y) if y else None
        return {"moved": float(k), "coverage": r(k, s), "precision": r(right.sum(), k), "decision_acc": r(decision.sum(), s),
                "correct_per_1k": float(1000 * right.sum() / s), "wrong_per_1k": float(1000 * (k - right.sum()) / s),
                "team_precision": r(team_right.sum(), k), "team_decision_acc": r(team_decision.sum(), s)}

    def delta(a, b, m):
        return {"precision": boot.ratio(a[1] * m, a[0] * m, b[1] * m, b[0] * m), "decision_acc": boot.diff(a[2], b[2], m),
                "correct_per_1k": {k: np.multiply(v, 10).tolist() for k, v in boot.diff(a[1], b[1], m).items()},
                "team_precision": boot.ratio(a[3] * m, a[0] * m, b[3] * m, b[0] * m), "team_decision_acc": boot.diff(a[4], b[4], m)}

    def operate(m, systems=("reranker",), general_is_move=False, report=None):
        """BugBot and `systems` at matched coverage within m; results are reported on `report`, a subset of m."""
        nonlocal held
        report = m if report is None else report
        keep, held = held, (label == filed if general_is_move else held)
        cells = [m & (split == s) for s in DEV]
        bm = bot_any & (general_is_move | (bot != FG))
        quota = [int((bm & c).sum()) for c in cells]
        ops = {"bot": outcome(bm, bot)}
        for k in systems:
            ops[k] = average(P[k], lambda p, c: outcome(pick(p, c, filed, cells, quota, general_is_move), p))
        held = keep
        out = {"n": int(report.sum()), "matched": {k: bool(abs((o[0] * m).sum() - sum(quota)) < 1e-6) for k, o in ops.items()}}
        assert out["matched"]["reranker"], "the proposed system cannot reach BugBot's coverage"
        out |= {k: summary(o, report) for k, o in ops.items()}
        out["diff"] = {k: delta(ops[k], ops["bot"], report) for k in systems}
        if "bugbug_svm" in systems:
            out["diff_from_retrained"] = {k: delta(ops["reranker"], ops[k], report) for k in ("bugbug_svm", "bugbug")}
        return out

    # ---- Populations: what the definition keeps, and what it loses ------------------------------------------------
    out_, lab_ = inbox[inbox.outside], inbox[inbox.outside & inbox.label.notna()]
    unscored = lab_[~lab_.index.isin(ids)]
    d = out_[out_.resolution == "DUPLICATE"]
    out = {"population": {
        "validation_catch_all_evaluated_before": n, "inbox": len(inbox), "bot_reporter": int(inbox.bot_reporter.sum()),
        "developer": int((inbox.developer & ~inbox.bot_reporter).sum()), "outside": len(out_), "outside_labeled": len(lab_),
        "dropped_not_real": {"n": int((dropped := out_.reason.str.startswith("INVALID, INCOMPLETE")).sum()), "moved_by_bugbot": int((dropped & out_.bugbot_label.notna() & (out_.bugbot_label != FG)).sum())},
        "outside_reasons": out_.reason.value_counts().to_dict(), "labeled_without_predictions": len(unscored),
        "labeled_without_predictions_by_resolution": unscored.resolution.replace("", "open").value_counts().to_dict(),
        "labeled_without_predictions_moved_by_bugbot": int(unscored.bugbot_label.notna().sum()),
        "fixed_without_predictions": int((unscored.fixed & ~unscored.early_1).sum()),
        "duplicates": {"n": len(d), "reasons": d.reason.value_counts().to_dict(), "original": d.original.value_counts().to_dict(),
                       "lost_to_test_period": int(((d.original == "test period") & d.label.isna() & d.own_label_if_ignored.notna()).sum()),
                       "original_overrides_own_component": int(((d.reason == "component of the original bug") & (d.label != d.own_label_if_ignored)).sum())},
        "model": {"n": int(MODEL.sum()), "confirmed": int((MODEL & confirmed).sum()), "weak": int((MODEL & (grade == "weak")).sum()),
                  "android": int((MODEL & (label == ANDROID)).sum()), "firefox_general": int((MODEL & held).sum()), "s1_s2": int((MODEL & sev).sum()),
                  "by_block": {s: int((MODEL & (split == s)).sum()) for s in DEV}, "reasons": X.reason[MODEL].value_counts().to_dict()},
        "production": {"n": int(PROD.sum()), "android": int((PROD & (label == ANDROID)).sum()), "firefox_general": int((PROD & held).sum()),
                       "s1_s2": int((PROD & sev).sum()), "by_block": {s: int((PROD & (split == s)).sum()) for s in DEV},
                       "human_first_excluded": int((outside & fixed & early[1]).sum()), "chosen_by_person": int((PROD & (X.reason == "chosen by a person").to_numpy()).sum()),
                       "bugbot_parked": int((PROD & bot_any & (bot == FG)).sum())}}}
    delays = X.delay[outside & bot_any].dropna()
    out["bugbot_delay"] = {"median_minutes": float(60 * delays.median()), "share_within_hour": float(100 * (delays <= 1).mean())}
    assert not (PROD & ~MODEL).any() and not (MODEL & ~here).any() and not (MODEL & developer).any()
    assert set(grade[PROD]) == {"confirmed"} and (X.reason[MODEL & (grade == "weak") & np.isin(X.resolution, NOT_REAL)] == "put in General by a person").all()
    assert np.isin(filed[MODEL], INBOX).all() and not (PROD & early[1]).any()

    # ---- Production comparison ------------------------------------------------------------------------------------
    out["production"] = operate(PROD, ("bugbug", "bugbug_svm", "encoder", "reranker", "e2"))
    # Threshold set on one block and applied to the other, as a deployment would. Coverage then differs.
    bm = bot_any & (bot != FG)
    def transferred(p, c, fit_on=PROD):
        moved = np.zeros(n, bool)
        for fit, use in (DEV, DEV[::-1]):
            top = pick(p, c, filed, [fit_on & (split == fit)], [int((bm & fit_on & (split == fit)).sum())])
            moved |= PROD & (split == use) & (p != filed) & (p != FG) & (c >= c[top].min())
        return outcome(moved, p)
    o, b = average(P["reranker"], transferred), outcome(bm, bot)
    out["threshold_from_other_block"] = {"n": int(PROD.sum()), "bot": summary(b, PROD), "reranker": summary(o, PROD), "diff": {"reranker": delta(o, b, PROD)}}
    # The same with a threshold that needs no knowledge of which bugs are fixed later.
    o = average(P["reranker"], lambda p, c: transferred(p, c, outside & ~early[1]))
    out["threshold_from_all_outside_bugs"] = {"n": int(PROD.sum()), "bot": summary(b, PROD), "reranker": summary(o, PROD), "diff": {"reranker": delta(o, b, PROD)}}

    # ---- Model comparison -----------------------------------------------------------------------------------------
    exact = {k: [(p == label).astype(float) for p, _ in runs] for k, runs in P.items()}
    team1 = {k: [near(p).astype(float) for p, _ in runs] for k, runs in P.items()}
    group = {k: [((p == label) | np.array([a in MERGED and y.startswith(MERGED[a]) for a, y in zip(p, label)])).astype(float) for p, _ in P[k]] for k in ("bugbug", "bugbug_svm")}
    mean = lambda v: np.mean(v, 0)
    SETS = {"all": MODEL, "confirmed": MODEL & confirmed, "weak": MODEL & (grade == "weak"), "s1_s2": MODEL & sev,
            "not_android": MODEL & (label != ANDROID), "devA": MODEL & (split == "devA"), "devB": MODEL & (split == "devB")}
    out["model"] = {s: {"n": int(m.sum()), "top1": {k: boot.mean(mean(v), m) for k, v in exact.items()}, "team_top1": {k: boot.mean(mean(v), m) for k, v in team1.items()},
                        "group_top1": {k: boot.mean(mean(v), m) for k, v in group.items()},
                        "diff": {k: boot.diff(mean(exact["reranker"]), mean(exact[k]), m) for k in ("bugbug", "bugbug_svm")},
                        "group_diff": {k: boot.diff(mean(exact["reranker"]), mean(group[k]), m) for k in group},
                        "team_diff": {k: boot.diff(mean(team1["reranker"]), mean(team1[k]), m) for k in ("bugbug", "bugbug_svm")}} for s, m in SETS.items()}
    sd = lambda k, m: float(np.std([100 * v[m].mean() for v in exact[k]], ddof=1))
    out["seeds"] = {k: {"n": len(v), "sd_top1": sd(k, MODEL) if len(v) > 1 else None} for k, v in exact.items()}
    # Ablations pair the runs by training seed.
    out["ablations"] = []
    for a, b in (("reranker", "encoder"), ("tfidf", "reranker"), ("recency", "tfidf"), ("metadata", "reranker"), ("e2", "reranker")):
        s = min(len(exact[a]), len(exact[b]))
        out["ablations"].append({"a": a, "b": b, "seeds": s} | boot.diff(mean(exact[a][:s]), mean(exact[b][:s]), MODEL))

    out["calibration"], out["curves"] = {}, {"model": {}, "production": {}}
    for k in ("reranker", "e2", "bugbug", "bugbug_svm"):
        v = [ece(c[MODEL], (p == label)[MODEL]) for p, c in P[k]]
        pooled = ece(np.concatenate([c[MODEL] for _, c in P[k]]), np.concatenate([(p == label)[MODEL] for p, _ in P[k]]))[1]
        out["calibration"][k] = {"ece": float(np.mean([e for e, _ in v])), "bins_pooled": pooled}
    for s, m in (("model", MODEL), ("production", PROD)):
        for k in ("bugbug", "bugbug_svm", "reranker"):
            cs = []
            for p, c in P[k]:
                cand = np.where(m & (p != filed) & (p != FG))[0]
                cand = cand[np.argsort(-c[cand], kind="stable")]
                cs.append((p[cand] == label[cand]).cumsum() / np.arange(1, len(cand) + 1))
            top = min(map(len, cs)) * 100 // m.sum()
            out["curves"][s][k] = [[g, float(100 * np.mean([c[max(round(g * m.sum() / 100), 1) - 1] for c in cs]))] for g in range(2, int(top) + 1)]

    # Retraining the encoder with a later cutoff (May 1 instead of March 1), on May bugs, paired by seed.
    may, out["later_cutoff"] = MODEL & (split == "devB"), {"n": int((MODEL & (split == "devB")).sum()), "seeds": 2}
    for arm in ("encoder", "tfidf"):
        new = [load(f"{D}/fresh/predictions_s{s}.parquet", arm).pred.reindex(ids) for s in range(2)]
        assert all(p[split == "devB"].notna().all() for p in new)
        new = mean([np.array([dest(x) for x in p], dtype=object) == label for p in new])
        out["later_cutoff"][arm] = boot.diff(new, mean(exact[arm][:2]), may)

    # How far the labels and the retrained models follow BugBot.
    moved_ = bm & MODEL
    right_ = moved_ & (bot == label)
    out["bugbot_and_labels"] = {"moved": int(moved_.sum()), "right": int(right_.sum()), "right_weak": int((right_ & (grade == "weak")).sum()),
                                "weak_moved": int((moved_ & (grade == "weak")).sum()),
                                "agreement": {k: float(100 * (P[k][0][0] == bot)[moved_].mean()) for k in ("bugbug", "bugbug_svm")}}
    ds = pq.read_table(f"{D}/port/dataset.parquet", columns=["split", "catch_all", "train", "train_label", "bugbot_label"], filters=[("split", "in", ["train"] + DEV)]).to_pandas()
    fit = ds[ds.train & ds.catch_all]
    out["dataset"] = {"train": int(ds.train.sum()), "components": int(ds.train_label[ds.train].nunique()), "reranker_train": len(fit),
                      "reranker_labels_equal_bugbot": float(100 * (fit.train_label == fit.bugbot_label).mean()), **{s: int((ds.split == s).sum()) for s in DEV}}
    logs = "".join(open(f"analysis_results/{x}.txt").read() for x in ("20261110_cpu_score_time", "20261111_reranker_cpu_cost"))
    out["latency_ms"] = {k: float(re.search(pattern + r".*?median ([\d.]+) ms", logs)[1]) for k, pattern in
                         {"encoder": "ettin68-kd", "modernbert_large": "mbert-large", "embedding": "mpnet encode", "embedding_search": "mpnet kNN", "tfidf": "TF-IDF transform"}.items()}

    # ---- Slices and checks ----------------------------------------------------------------------------------------
    wide = MODEL & ~early[1]
    out["s1_s2"] = {"production": operate(PROD, report=PROD & sev), "all_labeled": operate(wide, report=wide & sev)}
    a = lambda pred: {"sent": int(((pred == ANDROID) & MODEL).sum()), "right": int(((pred == ANDROID) & (label == ANDROID) & MODEL).sum())}
    out["android"] = {"n": int((MODEL & (label == ANDROID)).sum()), "bot": a(bot)} | {
        k: {x: float(np.mean([a(p)[x] for p, _ in P[k]])) for x in ("sent", "right")} for k in ("bugbug", "bugbug_svm", "reranker")}
    # Developer-filed bugs in the same two components: the confidence threshold that matches BugBot on outside bugs is
    # applied to them. A needless move is a move of a bug that belongs in Firefox::General.
    dev = developer & labeled & ~early[1]
    def as_deployed(p, c):
        moved = np.zeros(n, bool)
        for s in DEV:
            top = pick(p, c, filed, [wide & (split == s)], [int((bm & wide & (split == s)).sum())])
            moved |= dev & (split == s) & (p != filed) & (p != FG) & (c >= c[top].min())
        return outcome(moved, p)
    o = average(P["reranker"], as_deployed)
    stay = dev & held
    out["developer_filed"] = {"n_all_labeled": int((developer & labeled).sum()), "n": int(dev.sum()), "belongs_in_general": int(stay.sum()),
                              "bot": summary(b_ := outcome(bm, bot), dev), "reranker": summary(o, dev), "diff": delta(o, b_, dev),
                              "needless_moves": {"bot": float(b_[0][stay].sum()), "reranker": float(o[0][stay].sum()),
                                                 "diff_share": boot.diff(o[0], b_[0], stay)}}

    # ---- Small fixes: the bundle against the current system and BugBot, and each change alone against the 2-epoch system ----
    changes = {"bundle": ("reranker", "e2"), "e2": ("reranker",), "rank_fix": ("e2",), "filed_tfidf": ("e2",), "seed_average": ("e2",)}
    every_system = ("reranker", *changes)
    quota = [int((bm & PROD & (split == s)).sum()) for s in DEV]
    ops = {k: average(P[k], lambda p, c: outcome(pick(p, c, filed, [PROD & (split == s) for s in DEV], quota), p)) for k in every_system}
    moved_on_other = {k: average(P[k], transferred) for k in every_system}
    bot_ = outcome(bm, bot)
    out["bundle"] = {
        "n_production": int(PROD.sum()), "n_model": int(MODEL.sum()), "matched": {k: float((o[0] * PROD).sum()) for k, o in ops.items()} | {"quota": sum(quota)},
        "production": {k: summary(o, PROD) for k, o in ops.items()}, "vs_bugbot": {k: delta(o, bot_, PROD) for k, o in ops.items()},
        "vs_bugbot_threshold_from_other_block": {k: delta(moved_on_other[k], bot_, PROD) for k in ("reranker", "e2", "bundle")},
        "top1": {s: {k: boot.mean(mean(exact[k]), m) for k in every_system} for s, m in SETS.items()},
        "ece": {k: float(np.mean([ece(c[MODEL], (p == label)[MODEL])[0] for p, c in P[k]])) for k in every_system},
        "paired": {f"{a} - {b}": {"production": delta(ops[a], ops[b], PROD), "top1": {s: boot.diff(mean(exact[a]), mean(exact[b]), m) for s, m in SETS.items()}}
                   for a, others in changes.items() for b in others}}

    # ---- Robustness of the production comparison ------------------------------------------------------------------
    every = ("reranker",)
    R = {"human-first limit 15 minutes": operate(outside & fixed & ~early[0.25]), "human-first limit 2 hours": operate(outside & fixed & ~early[2]),
         "human-first bugs included": operate(outside & fixed), "BugBot's move to Firefox::General counted as a move": operate(PROD, every, True),
         "first validation block (March and April)": operate(PROD & (split == "devA")), "second validation block (May)": operate(PROD & (split == "devB")),
         "threshold set on the other block": out["threshold_from_other_block"],
         "threshold set on all outside bugs of the other block": out["threshold_from_all_outside_bugs"],
         "developer also if the fix came after the report": operate(never_developer & fixed & ~early[1]),
         "fixed, with or without a code change": operate(outside & confirmed & (X.resolution == "FIXED").to_numpy() & ~early[1]),
         "Android bugs left out": operate(PROD & (label != ANDROID)),
         "2-epoch encoder": {"n": out["production"]["n"], "bot": out["production"]["bot"], "reranker": out["production"]["e2"], "diff": {"reranker": out["production"]["diff"]["e2"]}},
         "all labeled bugs": operate(wide), "all labeled bugs, human-first included": operate(MODEL),
         "all labeled bugs, confirmed labels": operate(wide, report=wide & confirmed), "all labeled bugs, weak labels": operate(wide, report=wide & (grade == "weak"))}
    # What the rule for INVALID, INCOMPLETE and WORKSFORME does: give the dropped bugs the label they would have without it.
    dropped = outside & X.reason.fillna("").str.startswith("INVALID, INCOMPLETE").to_numpy()
    keep = label, held
    label = np.where(dropped, X.own_label_if_ignored.fillna("none").to_numpy(object), label)
    held = label == FG
    kept = MODEL | (dropped & (label != "none"))
    R["all labeled bugs, INVALID rule not applied"] = operate(kept & ~early[1])
    top = {k: mean([(p == label).astype(float) for p, _ in P[k]]) for k in ("reranker", "bugbug", "bugbug_svm")}
    out["without_not_real_rule"] = {"n": int(kept.sum()), "added": int((kept & ~MODEL).sum()), "added_right_for_bugbot": int((kept & ~MODEL & (bot == label)).sum()),
                                    "diff": {k: boot.diff(top["reranker"], top[k], kept) for k in ("bugbug", "bugbug_svm")}}
    label, held = keep
    out["robustness"] = R
    sign = lambda x: 0 if x["ci95"][0] <= 0 <= x["ci95"][1] else int(np.sign(x["diff"]))
    base = {m: sign(out["production"]["diff"]["reranker"][m]) for m in ("precision", "decision_acc")}
    out["conclusion"] = base | {"changes": {k: {m: sign(v["diff"]["reranker"][m]) for m in base} for k, v in R.items()
                                            if any(sign(v["diff"]["reranker"][m]) != base[m] for m in base)}}

    json.dump(out, open(sys.argv[1], "w"), indent=1)

    f = lambda x: f"{x['diff']:+.1f} [{x['ci95'][0]:.1f}, {x['ci95'][1]:.1f}]"
    print(json.dumps(out["population"], indent=1))
    line = lambda k, v: print(f"{k}: n={v['n']} coverage {v['bot']['coverage']:.0f}/{v['reranker']['coverage']:.0f} | precision {v['bot']['precision']:.1f} vs {v['reranker']['precision']:.1f} "
                              f"{f(v['diff']['reranker']['precision'])} | decision {v['bot']['decision_acc']:.1f} vs {v['reranker']['decision_acc']:.1f} {f(v['diff']['reranker']['decision_acc'])}"
                              f" | team {f(v['diff']['reranker']['team_precision'])}, {f(v['diff']['reranker']['team_decision_acc'])}")
    line("PRODUCTION", out["production"])
    for k, v in (R | {f"S1-S2 {k}": v for k, v in out["s1_s2"].items()}).items():
        line(k, v)
    print("conclusion", out["conclusion"], out["without_not_real_rule"])
    for s, v in out["model"].items():
        print("MODEL", s, v["n"], {k: round(x["acc"], 1) for k, x in v["top1"].items()}, {k: f(x) for k, x in v["diff"].items()}, "group", {k: f(x) for k, x in v["group_diff"].items()}, "team", {k: f(x) for k, x in v["team_diff"].items()})
    print("later cutoff", {k: f(v) for k, v in out["later_cutoff"].items() if isinstance(v, dict)}, out["bugbot_and_labels"], out["dataset"], out["latency_ms"], out["bugbot_delay"], out["seeds"])
    print("ablations", [(x["a"], x["b"], f(x)) for x in out["ablations"]])
    print({k: round(v["ece"], 1) for k, v in out["calibration"].items()}, out["android"])
    b = out["bundle"]
    print("SMALL FIXES", b["n_production"], b["n_model"], b["matched"], {k: round(v, 1) for k, v in b["ece"].items()})
    for k, v in b["production"].items():
        print(f"  {k}: precision {v['precision']:.1f}, decision {v['decision_acc']:.1f} | vs. BugBot {f(b['vs_bugbot'][k]['precision'])}, {f(b['vs_bugbot'][k]['decision_acc'])} | top-1", {s: round(t[k]["acc"], 1) for s, t in b["top1"].items()})
    print("  threshold from the other block, vs. BugBot", {k: (f(v["precision"]), f(v["decision_acc"])) for k, v in b["vs_bugbot_threshold_from_other_block"].items()})
    for k, v in b["paired"].items():
        print(f"  {k}: precision {f(v['production']['precision'])}, decision {f(v['production']['decision_acc'])} | top-1", {s: f(x) for s, x in v["top1"].items()})
    print("developer", {k: v for k, v in out["developer_filed"].items() if k != "diff"}, {k: f(v) for k, v in out["developer_filed"]["diff"].items() if k != "correct_per_1k"})


if __name__ == "__main__":
    check()
    if len(sys.argv) > 1:
        main()
    else:
        print("checks passed")
