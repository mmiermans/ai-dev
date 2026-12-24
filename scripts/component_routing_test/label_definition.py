"""Reference implementation of the recommended component label (analysis_results/20261222_label_definition.md).

Purpose: name the team that should have seen the bug first, estimated by the component where the bug settled once
people had looked at it. Each label carries an evidence grade:

- confirmed:    a person other than the reporter chose that specific component, or the bug was fixed there
- unchallenged: such a person only acted on it there (closed it, set severity or priority, assigned it) or put it in a
                General component, or the component comes from the bug it duplicates
- None:         no label (the reason is returned instead)

Usage: python scripts/label_definition.py [timelines.parquet] [output.parquet]; without arguments it runs the checks.
"""

import json
import sys
from datetime import datetime, timedelta, timezone

PRODUCT_ALIASES = {"Fenix": "Firefox for Android"}
# ponytail: renames found in this dump; Bugzilla keeps no rename history, so extend it when a bug's last recorded
# component differs from its current one.
RENAMED = {
    "Core::Machine Learning": "Core::Machine Learning: General",
    "Core::Performance": "Core::Performance: General",
    "Core::DOM: Performance": "Core::DOM: Performance APIs",
    "Core::Dom: Web Serial": "Core::DOM: Web Serial",
    "Core::Core::Performance: Memory": "Core::Performance: Memory",
    "Firefox Enterprise::Client": "Enterprise Products::Firefox",
    "Release Engineering::Release Automation: Other": "Release Engineering::Release Automation",
    "Core::Storage": "Core::SQLite and Embedded Database Bindings",
    "Enterprise Products::Client": "Enterprise Products::Firefox",
    "Firefox::Tabbed Browser: Splitview": "Firefox::Tabbed Browser: Split View",
    "Firefox::Translation": "Firefox::Translations",
    "Firefox for Android::Pocket": "Firefox for Android::Stories",
    "Web Compatibility::Desktop": "Web Compatibility::Site Reports",
}
UNTRIAGED = ("::Untriaged", "::Foxfooding")
SETTLED = timedelta(days=14)


def parse(when):
    return datetime.fromisoformat(when.replace("Z", "+00:00"))


def is_bot(who):
    # Disabled accounts (u123@disabled.tld) and people with "bot" in their name are people.
    return who.endswith(("@mozilla.bugs", ".tld")) and not who.endswith("@disabled.tld")


def name(product, component):
    label = f"{PRODUCT_ALIASES.get(product, product)}::{component}"
    return RENAMED.get(label, label)


def is_home(label):
    return bool(label) and not label.endswith(UNTRIAGED) and not label.startswith("Invalid Bugs::")


def get_label(filed, creator, history, read_at, original=None):
    """Return (label, grade or None, reason). history: [when, who, field, removed, added], oldest first."""
    product, component = filed.split("::", 1)
    label, placed_by, placed_at, acted, resolution, fixed_in = name(product, component), None, None, False, "", None
    changes = {}
    for when, who, field, _, added in history:
        if parse(when) <= read_at:
            changes.setdefault((when, who), []).append((field, added))

    for (when, who), fields in changes.items():
        new = dict(fields)
        product, component = new.get("product", product), new.get("component", component)
        person = not is_bot(who) and who != creator
        if name(product, component) != label:
            label, placed_by, placed_at = name(product, component), who, parse(when)
            acted = False
        resolution = new.get("resolution", resolution)
        # Only a person's judgement counts, and only while the bug is in its current component.
        acted |= person and bool(
            new.get("resolution")
            or new.get("severity") in ("S1", "S2", "S3", "S4")
            or new.get("priority", "--") not in ("", "--")
            or new.get("assigned_to", "") not in ("", "nobody@mozilla.org")
        )
        if "resolution" in new:
            fixed_in = label if resolution == "FIXED" else None

    by_person = placed_by is not None and not is_bot(placed_by) and placed_by != creator
    chosen = by_person and not label.endswith("::General")  # General often means "not sure yet"
    if label.startswith("Invalid Bugs::"):
        return None, None, "invalid product"
    if resolution == "DUPLICATE" and not chosen and is_home(original):
        return original, "unchallenged", "component of the original bug"
    if not is_home(label):
        return None, None, "never triaged"
    if placed_at and placed_at + SETTLED > read_at:
        return None, None, "moved in the last 14 days"
    if chosen:
        return label, "confirmed", "chosen by a person"
    if fixed_in == label:
        return label, "confirmed", "fixed there"
    if label.endswith("::General"):
        return (label, "unchallenged", "put in General by a person") if by_person else (None, None, "left in General")
    if acted:
        return label, "unchallenged", "acted on without objection"
    return None, None, "nobody looked"


def check():
    end = datetime(2025, 12, 1, tzinfo=timezone.utc)
    bot, dev, rep = "release-mgmt-account-bot@mozilla.tld", "dev@example.com", "reporter@example.com"

    def move(day, who, product, component):
        when = f"2025-{day}T00:00:00Z"
        return [[when, who, "product", "", product], [when, who, "component", "", component]]

    def label(*events, filed="Firefox::Untriaged", original=None, read_at=end):
        return get_label(filed, rep, [e for group in events for e in group], read_at, original)[:2]

    def close(day, who, resolution):
        return [[f"2025-{day}T00:00:00Z", who, "resolution", "", resolution]]

    to_gtk, to_tabs = move("01-01", bot, "Core", "Widget: Gtk"), move("01-02", dev, "Firefox", "Tabbed Browser")
    severity = [["2025-01-03T00:00:00Z", dev, "severity", "--", "S3"]]
    assert label(to_gtk) == (None, None)  # nobody looked
    assert label(to_gtk, severity) == ("Core::Widget: Gtk", "unchallenged")
    assert label(to_gtk, close("01-03", rep, "WORKSFORME")) == (None, None)  # the reporter's own close is no review
    assert label(to_gtk, close("01-03", dev, "FIXED")) == ("Core::Widget: Gtk", "confirmed")
    assert label(to_gtk, to_tabs) == ("Firefox::Tabbed Browser", "confirmed")
    # A move after the fix wins over the component at the fix.
    assert label(to_gtk, close("01-01", dev, "FIXED"), to_tabs) == ("Firefox::Tabbed Browser", "confirmed")
    # Duplicate: the original's component, unless a person chose this bug's own component.
    dup = close("01-05", dev, "DUPLICATE")
    assert label(to_gtk, dup, original="Firefox::Sidebar") == ("Firefox::Sidebar", "unchallenged")
    assert label(to_gtk, to_tabs, dup, original="Firefox::Sidebar") == ("Firefox::Tabbed Browser", "confirmed")
    # General counts only if a person put the bug there or it was fixed there, and is weak unless fixed.
    assert label(move("01-02", dev, "Firefox", "General")) == ("Firefox::General", "unchallenged")
    assert label(severity, filed="Core::General") == (None, None)
    assert label(close("01-03", dev, "FIXED"), filed="DevTools::General") == ("DevTools::General", "confirmed")
    # Reading the bug earlier ignores later events.
    assert label(to_gtk, severity, move("11-01", dev, "Core", "Graphics"), read_at=parse("2025-03-01T00:00:00Z")) == (
        "Core::Widget: Gtk",
        "unchallenged",
    )
    assert label(move("01-02", dev, "Invalid Bugs", "General")) == (None, None)
    assert not is_bot("u1@disabled.tld") and not is_bot("talbot@example.com") and is_bot(bot)


def main():
    import pandas as pd

    bugs = pd.read_parquet(sys.argv[1])
    history = bugs.history.map(json.loads)
    dump_end = max(parse(h[-1][0]) for h in history if h)
    original = [name(*x.split("::", 1)) if isinstance(x, str) else None for x in bugs.dupe_label]
    labels = [
        get_label(filed, creator, h, dump_end, o)
        for filed, creator, h, o in zip(bugs.filed_label, bugs.creator, history, original)
    ]
    out = pd.DataFrame(labels, columns=["label", "grade", "reason"]).assign(id=bugs.id.values)
    print(out.groupby(["grade", "reason"], dropna=False).size().div(len(out)).round(3))
    if len(sys.argv) > 2:
        out.to_parquet(sys.argv[2])


if __name__ == "__main__":
    check()
    if len(sys.argv) > 1:
        main()
