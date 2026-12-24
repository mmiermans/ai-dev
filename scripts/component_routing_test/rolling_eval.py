"""Rolling evaluation, exactly as planned in docs/rolling-evaluation-plan.md. Validation bugs only; labels and rules from definition_eval.py.

  rolling_eval.py out.json     needs rolling/predictions_{DATE,recent}.parquet (rolling_rerank.py) and rolling/bugbug_{svm,xgb}/ (score_bugbug_saved.py)
"""
import glob, json, sys

import numpy as np
import pandas as pd

from definition_eval import ANDROID, DEV, FG, MERGED, TEAMS, Boot, D, dest, ece, load_bugs, pick, same_team

R = f"{D}/rolling"
DATES = ["2026-03-01", "2026-03-16", "2026-04-01", "2026-04-16", "2026-05-01", "2026-05-16"]
SEEDS = ("s0", "s1", "s2")


def in_use(created):
    """The retraining date of the model in use when each bug was filed."""
    day = created.dt.tz_convert("UTC").dt.strftime("%Y-%m-%d")
    return np.array([max(d for d in DATES if d <= x) for x in day])


def stitch(p, bugs):
    """One prediction per bug, from the model in use when it was filed."""
    p = p.set_index(["cutoff", "id"])
    assert p.index.is_unique
    p = p.loc[list(zip(in_use(bugs.created), bugs.index))].reset_index("cutoff")
    assert p.index.equals(bugs.index) and p.pred.notna().all()
    return np.array([dest(x) for x in p.pred], dtype=object), p.conf.to_numpy()


def threshold(p, c, filed, share):
    """Lowest confidence that is moved when the most confident `share` of these bugs is moved."""
    moved = pick(p, c, filed, [np.ones(len(p), bool)], [round(share * len(p))])
    return c[moved].min()


def threshold_at(t, end):
    """The bugs behind the threshold of a retraining date, BugBot's share of moves among them, and the threshold.
    Bugs of the last hour are left out: a person could still move them first."""
    w = t[t.ok & (t.created < end - pd.Timedelta(hours=1)) & (t.created >= end - pd.DateOffset(months=2))]
    share = (w.bot & (w.bot_at < end)).mean()  # only the moves BugBot had made by then
    return w, share, threshold(w.pred.to_numpy(object), w.conf.to_numpy(float), w.filed.to_numpy(object), share)


def check():
    b = pd.DataFrame({"created": pd.to_datetime(["2026-03-15T23:59:59Z", "2026-03-16T00:00:00Z", "2026-05-31T12:00:00Z"])})
    assert in_use(b.created).tolist() == ["2026-03-01", "2026-03-16", "2026-05-16"]
    p, c, f = np.array(["A", "B", FG, "U"], dtype=object), np.array([.5, .9, .99, .98]), np.array(["U"] * 4, dtype=object)
    assert threshold(p, c, f, 0.25) == .9 and threshold(p, c, f, 0.5) == .5


def main():
    check()
    bugs = load_bugs().sort_index()
    ours = pd.concat(pd.read_parquet(f"{R}/predictions_{d}.parquet") for d in DATES)
    assert ours.split.isin(DEV).all() and (pd.to_datetime(ours.cutoff, utc=True) <= ours.created).all()
    bugs["created"] = ours.drop_duplicates("id").set_index("id").created.reindex(bugs.index)
    n = len(bugs)

    P = {"rolling": stitch(ours[ours.system == "rolling"], bugs)} | {f"rolling_{s}": stitch(ours[ours.system == s], bugs) for s in SEEDS}
    kept = ours[ours.cutoff == DATES[0]]
    for k, s in (("march", "rolling"), *((f"march_{s}", s) for s in SEEDS)):
        x = kept[kept.system == s].set_index("id").loc[bugs.index]
        P[k] = np.array([dest(v) for v in x.pred], dtype=object), x.conf.to_numpy()
    for k in ("svm", "xgb"):
        P[k] = stitch(pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(f"{R}/bugbug_{k}/pred_*.parquet"))), bugs)

    label, filed, split = bugs.label.fillna("none").to_numpy(object), bugs.filed_label.to_numpy(object), bugs.split.to_numpy()
    grade, use = bugs.grade.fillna("").to_numpy(object), in_use(bugs.created)
    bot = np.array([dest(x) for x in bugs.bugbot_label], dtype=object)
    bot_moved = bugs.bugbot_label.notna().to_numpy() & (bot != FG)
    outside, fixed, early = (bugs[c].to_numpy(bool) for c in ("outside", "fixed", "early_1"))
    PROD, MODEL = outside & fixed & ~early, outside & (grade != "")
    scored_before = bugs.evaluate.to_numpy(bool)  # had predictions under the old label
    held = label == FG
    boot = Boot(n)

    def outcome(moved, pred):
        return np.array([moved, moved & (pred == label), (moved & (pred == label)) | (~moved & held)], float)

    def summary(o, m):
        moved, right, decision = o * m
        return {"moved": int(moved.sum()), "coverage": float(100 * moved.sum() / m.sum()), "precision": float(100 * right.sum() / moved.sum()), "decision_acc": float(100 * decision.sum() / m.sum())}

    def delta(a, b, m, seeds=None):
        """Paired difference; with `seeds` (pairs of outcomes, one per seed), seed variation is added to the interval."""
        out = {}
        for k, f in (("precision", lambda x, y: boot.ratio(x[1] * m, x[0] * m, y[1] * m, y[0] * m)), ("decision_acc", lambda x, y: boot.diff(x[2], y[2], m))):
            out[k] = with_seeds(f(a, b), [f(x, y)["diff"] for x, y in seeds] if seeds else None)
        return out

    def with_seeds(d, seed_diffs):
        if seed_diffs:
            se = np.hypot((d["ci95"][1] - d["ci95"][0]) / 3.92, np.std(seed_diffs, ddof=1) / 3 ** 0.5)
            d |= {"ci95_with_seeds": [d["diff"] - 1.96 * se, d["diff"] + 1.96 * se], "seeds": seed_diffs}
        return d

    def matched(m, general_is_move=False):
        cells = [m & (split == s) for s in DEV]
        quota = [int((bot_moved & c).sum()) for c in cells]
        ops = {k: outcome(pick(p, c, filed, cells, quota, general_is_move), p) for k, (p, c) in P.items()}
        assert (ops["rolling"][0] * m).sum() == sum(quota)
        return ops

    def compare(ops, m):
        b = outcome(bot_moved, bot)
        return {"n": int(m.sum()), "bot": summary(b, m)} | {k: summary(ops[k], m) for k in ops} | {"diff": {
            "rolling - bot": delta(ops["rolling"], b, m, [(ops[f"rolling_{s}"], b) for s in SEEDS]),
            "march - bot": delta(ops["march"], b, m, [(ops[f"march_{s}"], b) for s in SEEDS]),
            "rolling - march": delta(ops["rolling"], ops["march"], m, [(ops[f"rolling_{s}"], ops[f"march_{s}"]) for s in SEEDS]),
            **({f"rolling - {k}": delta(ops["rolling"], ops[k], m, [(ops[f"rolling_{s}"], ops[k]) for s in SEEDS]) for k in ("svm", "xgb") if k in ops})}}

    ops = matched(PROD)
    out = {"production": compare(ops, PROD)}
    # Also right if the predicted component belongs to the same team as the label.
    team = {dest(f"{p['name']}::{c['name']}"): c.get("team_name") for p in json.load(open(TEAMS))["products"] for c in p["components"]} | {ANDROID: ANDROID}
    near = lambda p: np.array([same_team(a, y, team) for a, y in zip(p, label)])
    sev = np.isin(bugs.severity.to_numpy(object), ["S1", "S2"])
    every = {"bot": (outcome(bot_moved, bot), bot)} | {k: (ops[k], P[k][0]) for k in ("rolling", "march", "svm", "xgb")}
    out["production"]["team_precision"] = {k: float(100 * (o[0] * near(p) * PROD).sum() / (o[0] * PROD).sum()) for k, (o, p) in every.items()}
    out["production"]["s1_s2"] = {"n": int((PROD & sev).sum())} | {k: {"moved": int((o[0] * (PROD & sev)).sum()), "right": int((o[1] * (PROD & sev)).sum())} for k, (o, _) in every.items()}

    # ---- Threshold rule: fixed at each retraining date on the previous two months ----
    recent = pd.read_parquet(f"{R}/predictions_recent.parquet")
    info = pd.read_parquet(f"{R}/recent.parquet").set_index("id")
    past = {}
    for k in ("rolling", *SEEDS):
        a = recent[recent.system == k].set_index("id").sort_index()
        i = info.loc[a.index]
        name = "rolling" if k == "rolling" else f"rolling_{k}"
        past[k] = pd.DataFrame({"created": np.r_[a.created, bugs.created], "filed": np.r_[a.filed_label, filed],
                                "ok": np.r_[(i.outside & ~i.early_1).to_numpy(bool), outside & ~early],
                                "bot": np.r_[(a.bugbot_label.notna() & (a.bugbot_label.map(dest) != FG)).to_numpy(bool), bot_moved],
                                "bot_at": np.r_[i.bot_at, bugs.created + pd.to_timedelta(bugs.delay, unit="h")],
                                "pred": np.r_[[dest(x) for x in a.pred], P[name][0]], "conf": np.r_[a.conf, P[name][1]]})
        past[k]["created"], past[k]["bot_at"] = pd.to_datetime(past[k].created, utc=True), pd.to_datetime(past[k].bot_at, utc=True)
        assert past[k].bot_at[past[k].bot].notna().all()
    rule, moved_by_rule = {}, {}
    for k, t in past.items():
        p, c = P["rolling" if k == "rolling" else f"rolling_{k}"]
        moved = np.zeros(n, bool)
        for d in DATES + ["2026-06-01"]:  # the last one is for the final model; no validation bug is that late
            end = pd.Timestamp(d, tz="UTC")
            w, share, cut = threshold_at(t, end)
            moved |= (use == d) & (p != filed) & (p != FG) & (c >= cut)
            if d not in DATES:
                if k == "rolling":
                    out["final_threshold"] = {"date": d, "bugs": len(w), "bugbot_share": float(100 * share), "threshold": float(cut)}
            elif k == "rolling":
                here = outside & ~early & (use == d)
                rule[d] = {"bugs": len(w), "bugbot_share": float(100 * share), "threshold": float(cut), "n_next": int(here.sum()),
                           "share_next": float(100 * moved[here].mean()), "bugbot_share_next": float(100 * bot_moved[here].mean())}
        moved_by_rule[k] = outcome(moved, p)
    b = outcome(bot_moved, bot)
    everyone = outside & ~early
    out["threshold_rule"] = {"by_date": rule, "n": int(PROD.sum()), "bot": summary(b, PROD), "rolling": summary(moved_by_rule["rolling"], PROD),
                             "diff": delta(moved_by_rule["rolling"], b, PROD, [(moved_by_rule[s], b) for s in SEEDS]),
                             "share_moved_all_outside": {"rolling": float(100 * moved_by_rule["rolling"][0][everyone].mean()), "bot": float(100 * bot_moved[everyone].mean())}}

    # ---- Model comparison ----
    ok = {k: (p == label).astype(float) for k, (p, _) in P.items()}
    # BugBug merges some components into one class. Group credit counts such a prediction as right for any member.
    group = {k: ((P[k][0] == label) | np.array([a in MERGED and y.startswith(MERGED[a]) for a, y in zip(P[k][0], label)])).astype(float) for k in ("svm", "xgb")}
    seeds_vs = lambda other, m: [100 * float((ok[f"rolling_{x}"] - other)[m].mean()) for x in SEEDS]
    out["group_credit"] = {k: {"top1": boot.mean(v, MODEL), "diff": with_seeds(boot.diff(ok["rolling"], v, MODEL), seeds_vs(v, MODEL))} for k, v in group.items()}
    later = MODEL & (use != DATES[0])
    out["retraining_after_march_15"] = {"n": int(later.sum())} | with_seeds(boot.diff(ok["rolling"], ok["march"], later), [100 * float((ok[f"rolling_{x}"] - ok[f"march_{x}"])[later].mean()) for x in SEEDS])
    sets = {"all": MODEL, "confirmed": MODEL & (grade == "confirmed"), "weak": MODEL & (grade == "weak"), "scored before": MODEL & scored_before, "added": MODEL & ~scored_before,
            "devA": MODEL & (split == "devA"), "devB": MODEL & (split == "devB"), "without Android": MODEL & (label != ANDROID), **{f"filed from {d}": MODEL & (use == d) for d in DATES}}
    out["model"] = {}
    for s, m in sets.items():
        diff = lambda a, c: with_seeds(boot.diff(ok[a], ok[c], m), [100 * float((ok[f"{a}_{x}"][m].mean() - ok[f"{c}_{x}" if c == "march" else c][m].mean())) for x in SEEDS])
        out["model"][s] = {"n": int(m.sum()), "top1": {k: boot.mean(v, m) for k, v in ok.items()}, "diff": {f"rolling - {c}": diff("rolling", c) for c in ("march", "svm", "xgb")}}

    # ---- For the reports: checks and slices, chosen after the main results were known ----
    delay = bugs.delay.to_numpy(float)
    wide, confirmed, bot_any = MODEL & ~early, grade == "confirmed", bugs.bugbot_label.notna().to_numpy()
    out["population"] = {"n": int(MODEL.sum()), "confirmed": int((MODEL & confirmed).sum()), "weak": int((MODEL & (grade == "weak")).sum()), "android": int((MODEL & (label == ANDROID)).sum()),
                         "firefox_general": int((MODEL & held).sum()), "production_by_block": {s: int((PROD & (split == s)).sum()) for s in DEV}, "by_block": {s: int((MODEL & (split == s)).sum()) for s in DEV},
                         "bugbot_median_delay_minutes": float(60 * np.nanmedian(delay[outside & bot_any])), "bugbot_parked": int((PROD & bot_any & (bot == FG)).sum()),
                         "human_first_excluded": int((outside & fixed & early).sum())}
    # Same-team scores with intervals.
    def team_outcome(o, p):
        moved = o[0].astype(bool)
        return np.array([moved, moved & near(p), (moved & near(p)) | (~moved & held)], float)
    T = {k: team_outcome(ops[k], P[k][0]) for k in P} | {"bot": team_outcome(b, bot)}
    out["team"] = {k: summary(T[k], PROD) for k in ("bot", "rolling", "march", "svm", "xgb")} | {"diff": {
        f"rolling - {k}": delta(T["rolling"], T[k], PROD, [(T[f"rolling_{s}"], T[k]) for s in SEEDS]) for k in ("bot", "svm", "xgb")}}
    # Bug by bug against BugBot, and the comparison with BugBug if its merged classes count as right for any member.
    x, y = ops["rolling"][1] * PROD > 0, b[1] * PROD > 0
    out["production"]["pairs"] = {"both": int((x & y).sum()), "rolling_only": int((x & ~y).sum()), "bot_only": int((~x & y).sum())}
    out["production_group_credit"] = {}
    for k in ("svm", "xgb"):
        o = np.array([ops[k][0], ops[k][0] * group[k], ops[k][0] * group[k] + (1 - ops[k][0]) * held], float)
        out["production_group_credit"][k] = delta(ops["rolling"], o, PROD, [(ops[f"rolling_{s}"], o) for s in SEEDS])
    # Bugs behind the first threshold that the reranker weights were fitted on.
    t = past["rolling"]
    fit = pd.read_parquet(f"{R}/{DATES[0]}/dataset.parquet", columns=["id", "train", "catch_all"])
    fit_ids = fit.id[fit.train & fit.catch_all]
    everything = np.r_[recent[recent.system == "rolling"].set_index("id").sort_index().index, bugs.index]
    for d in DATES:
        end = pd.Timestamp(d, tz="UTC")
        rule[d]["in_reranker_fit"] = int(np.isin(everything[(t.ok & (t.created < end) & (t.created >= end - pd.DateOffset(months=2))).to_numpy()], fit_ids).sum())
    invalid = everyone & (bugs.reason == "invalid product").to_numpy()
    out["threshold_rule"]["invalid_reports"] = {"n": int(invalid.sum()), "rolling": int(moved_by_rule["rolling"][0][invalid].sum()), "bot": int(bot_moved[invalid].sum())}
    # Intervals of each system's own scores (bugs only), for the charts.
    own = {k: (outcome(bot_moved, bot) if k == "bot" else ops[k]) for k in ("bot", "rolling", "march", "svm", "xgb")}
    out["production"]["ci95"] = {k: {"precision": boot.ratio(o[1] * PROD, o[0] * PROD)["ci95"], "decision_acc": boot.mean(o[2], PROD)["ci95"], "team_precision": boot.ratio(T[k][1] * PROD, T[k][0] * PROD)["ci95"]} for k, o in own.items()}
    team1 = {k: near(p).astype(float) for k, (p, _) in P.items()}
    out["team_top1"] = {k: boot.mean(team1[k], MODEL) for k in ("rolling", "march", "svm", "xgb")} | {"diff": {
        f"rolling - {k}": with_seeds(boot.diff(team1["rolling"], team1[k], MODEL), [100 * float((team1[f"rolling_{s}"] - team1[k])[MODEL].mean()) for s in SEEDS]) for k in ("svm", "xgb")}}

    def variant(m, report=None, general_is_move=False):
        return compare(matched(m, general_is_move), m if report is None else report)
    checks = {"human-first limit 15 minutes": variant(outside & fixed & ~bugs["early_0.25"].to_numpy(bool)), "human-first limit 2 hours": variant(outside & fixed & ~bugs.early_2.to_numpy(bool)),
              "human-first bugs included": variant(outside & fixed),
              "fixed, with or without a code change": variant(outside & confirmed & (bugs.resolution == "FIXED").to_numpy() & ~early),
              "March and April": variant(PROD & (split == "devA")), "May": variant(PROD & (split == "devB")), "Android bugs left out": variant(PROD & (label != ANDROID)),
              "all labeled bugs": variant(wide), "all labeled bugs, confirmed labels": variant(wide, wide & confirmed), "all labeled bugs, weak labels": variant(wide, wide & (grade == "weak")),
              "all labeled bugs, S1 and S2": variant(wide, wide & sev)}
    keep = held, bot_moved
    held, bot_moved = label == filed, bot_any
    checks["BugBot's move to Firefox::General counted as a move"] = variant(PROD, general_is_move=True)
    held, bot_moved = keep
    # Give the bugs dropped by the rule for INVALID, INCOMPLETE and WORKSFORME the label they would have without it.
    dropped = outside & bugs.reason.fillna("").str.startswith("INVALID, INCOMPLETE").to_numpy()
    keep = label, held
    label = np.where(dropped, bugs.own_label_if_ignored.fillna("none").to_numpy(object), label)
    held = label == FG
    restored = MODEL | (dropped & (label != "none"))
    checks["all labeled bugs, INVALID rule not applied"] = variant(restored & ~early)
    again = {k: (P[k][0] == label).astype(float) for k in P}
    out["without_not_real_rule"] = {"n": int(restored.sum()), "added": int((restored & ~MODEL & ~early).sum()), "added_right_for_bugbot": int((restored & ~MODEL & ~early & (bot == label)).sum()),
                                    "diff": {k: with_seeds(boot.diff(again["rolling"], again[k], restored), [100 * float((again[f"rolling_{s}"] - again[k])[restored].mean()) for s in SEEDS]) for k in ("svm", "xgb")}}
    label, held = keep
    out["robustness"] = {k: {a: v[a] for a in ("n", "bot", "rolling")} | {"diff": v["diff"]["rolling - bot"]} for k, v in checks.items()}

    out["calibration"], out["curves"] = {}, {}
    for k in ("rolling", "svm", "xgb"):
        p, c = P[k]
        e, table = ece(c[MODEL], (p == label)[MODEL])
        out["calibration"][k] = {"ece": float(e), "bins": table}
        cand = np.where(PROD & (p != filed) & (p != FG))[0]
        cand = cand[np.argsort(-c[cand], kind="stable")]
        right = (p[cand] == label[cand]).cumsum() / np.arange(1, len(cand) + 1)
        out["curves"][k] = [[float(100 * i / PROD.sum()), float(100 * right[i - 1])] for i in range(1, len(cand) + 1)]
    a = lambda pred: {"sent": int(((pred == ANDROID) & MODEL).sum()), "right": int(((pred == ANDROID) & (label == ANDROID) & MODEL).sum())}
    out["android"] = {"bot": a(bot)} | {k: a(P[k][0]) for k in ("rolling", "svm", "xgb")}
    moved_, right_ = bot_moved & MODEL, bot_moved & MODEL & (bot == label)
    out["bugbot_and_labels"] = {"moved": int(moved_.sum()), "right": int(right_.sum()), "right_weak": int((right_ & (grade == "weak")).sum()), "agreement": {k: float(100 * (P[k][0] == bot)[moved_].mean()) for k in ("svm", "xgb")}}
    # Developer-filed bugs that belong in Firefox::General: moved without need, with the thresholds of the rule.
    stay = bugs.developer.to_numpy(bool) & ~bugs.bot_reporter.to_numpy(bool) & ~early & (grade != "") & held
    out["developer_filed"] = {"belongs_in_general": int(stay.sum()), "bot": int((bot_moved & stay).sum()), "rolling": int(moved_by_rule["rolling"][0][stay].sum())}
    out["model"]["s1_s2"] = {"n": int((MODEL & sev).sum()), "top1": {k: boot.mean(ok[k], MODEL & sev) for k in ("rolling", "march", "svm", "xgb")}, "diff": {f"rolling - {k}": with_seeds(boot.diff(ok["rolling"], ok[k], MODEL & sev), seeds_vs(ok[k], MODEL & sev)) for k in ("svm", "xgb")}}
    json.dump(out, open(sys.argv[1], "w"), indent=1)

    f = lambda x: f"{x['diff']:+.1f} [{x['ci95'][0]:.1f}, {x['ci95'][1]:.1f}]" + (f" with seeds [{x['ci95_with_seeds'][0]:.1f}, {x['ci95_with_seeds'][1]:.1f}]" if "seeds" in x else "")
    v = out["production"]
    print("PRODUCTION n", v["n"], {k: {a: round(z, 1) for a, z in v[k].items()} for k in ("bot", "rolling", "march", "svm", "xgb")})
    for k, d in v["diff"].items():
        print("  ", k, "| precision", f(d["precision"]), "| decision", f(d["decision_acc"]))
    print("  same team", {k: round(x, 1) for k, x in v["team_precision"].items()}, "S1/S2", v["s1_s2"])
    print("GROUP CREDIT", {k: (round(x["top1"]["acc"], 1), f(x["diff"])) for k, x in out["group_credit"].items()}, "| rolling - march after March 15", f(out["retraining_after_march_15"]), out["retraining_after_march_15"]["n"])
    t = out["threshold_rule"]
    print("THRESHOLD RULE", {k: {a: round(z, 1) for a, z in t[k].items()} for k in ("bot", "rolling")}, "| precision", f(t["diff"]["precision"]), "| decision", f(t["diff"]["decision_acc"]), t["share_moved_all_outside"])
    for d, x in t["by_date"].items():
        print("  ", d, {k: round(z, 3) for k, z in x.items()})
    print("FINAL THRESHOLD", out["final_threshold"])
    for k, x in out["robustness"].items():
        print("CHECK", k, x["n"], f"coverage {x['bot']['coverage']:.1f}/{x['rolling']['coverage']:.1f} | precision", f(x["diff"]["precision"]), "| decision", f(x["diff"]["decision_acc"]))
    print("TEAM", {k: f(x[m]) for k, x in out["team"]["diff"].items() for m in ("precision",)}, "top-1", {k: f(x) for k, x in out["team_top1"]["diff"].items()})
    print("PAIRS", out["production"]["pairs"], "GROUP CREDIT, PRODUCTION", {k: (f(x["precision"]), f(x["decision_acc"])) for k, x in out["production_group_credit"].items()}, "IN FIT", {d: x["in_reranker_fit"] for d, x in rule.items()}, "INVALID", out["threshold_rule"]["invalid_reports"])
    print(out["population"], out["without_not_real_rule"], out["android"], out["bugbot_and_labels"], out["developer_filed"], {k: round(v["ece"], 1) for k, v in out["calibration"].items()}, out["calibration"]["rolling"])
    for s, m in out["model"].items():
        print("MODEL", s, m["n"], {k: round(x["acc"], 1) for k, x in m["top1"].items() if "_s" not in k}, {k: f(x) for k, x in m["diff"].items()})


if __name__ == "__main__":
    main()
