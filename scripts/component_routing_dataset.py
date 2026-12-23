# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

"""Build the dataset for the component routing experiments.

Every bug gets the text it had when it was filed (the original title and
comment 0) and the product::component it was filed in. Two labels come from
the bug history:

- ``train_label``: the component as it stood at the training cutoff, so that
  training never sees moves made after the cutoff. BugBot parking a bug in
  Firefox::General doesn't count as a move.
- ``accepted_label``: for bugs filed in a catch-all component, the component at
  the first human acceptance (assigned, resolved, severity set or moved) after
  which the product and component stay unchanged for two weeks.

It also gets a line of metadata (type, OS, severity, keywords and so on) as
it was at filing time.

Bugs are split by filing date into train, devA, devB, test and fresh.
"""

import argparse
import hashlib
from bisect import bisect_left, bisect_right
from datetime import datetime, timedelta
from logging import INFO, basicConfig, getLogger
from urllib.parse import urlparse

import pandas as pd

from bugbug import bugzilla

basicConfig(level=INFO)
logger = getLogger(__name__)

PRODUCTS = {
    "Core",
    "DevTools",
    "Enterprise Products",
    "External Software Affecting Firefox",
    "Firefox",
    "Firefox Build System",
    "Firefox Enterprise",
    "Firefox for Android",
    "GeckoView",
    "NSS",
    "Remote Protocol",
    "Testing",
    "Toolkit",
    "Web Compatibility",
    "WebExtensions",
}
# Old product names, mapped to the current ones so that a component has one label.
PRODUCT_ALIASES = {"Fenix": "Firefox for Android"}
CATCH_ALL_COMPONENTS = {"Untriaged", "General", "Foxfooding"}
# Bugs in these components still need triage, so they are never a label.
UNTRIAGED_COMPONENTS = {"Untriaged", "Foxfooding"}
NOBODY = {"nobody@mozilla.org", ""}
BUGBOT = "release-mgmt-account-bot@mozilla.tld"
STABLE_PERIOD = timedelta(days=14)
MAX_COMMENT_LENGTH = 4000
MIN_TRAINING_BUGS = 5
FOLDS = 3
SPLITS = ("train", "devA", "devB", "test", "fresh")
# Fields shown to the model next to the text, with the values they had at filing time.
METADATA_FIELDS = {
    "type": "Type",
    "op_sys": "OS",
    "platform": "Platform",
    "severity": "Severity",
    "keywords": "Keywords",
    "cf_has_str": "Has STR",
    "url": "URL",
    "cf_crash_signature": "Crash signature",
}


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value)


def make_label(product: str, component: str) -> str:
    return f"{PRODUCT_ALIASES.get(product, product)}::{component}"


def is_bot(who: str) -> bool:
    return (
        who.endswith("@mozilla.bugs")
        or who.endswith(".tld")
        or "bot" in who.split("@")[0]
    )


def get_fold(bug_id: int) -> int:
    return int(hashlib.md5(str(bug_id).encode()).hexdigest(), 16) % FOLDS


class ComponentHistory:
    """The product and component of a bug over time, replayed from its history."""

    def __init__(self, bug: bugzilla.BugDict, moves: list[tuple]) -> None:
        product = self.filed_product = next(
            (m[3] for m in moves if m[2] == "product"), bug["product"]
        )
        component = self.filed_component = next(
            (m[3] for m in moves if m[2] == "component"), bug["component"]
        )
        self.times = [m[0] for m in moves]
        self.states = [(product, component)]
        for _, _, field, _, added in moves:
            if field == "product":
                product = added
            else:
                component = added
            self.states.append((product, component))

    def at(self, when: datetime, inclusive: bool = True) -> tuple[str, str]:
        bisect = bisect_right if inclusive else bisect_left
        return self.states[bisect(self.times, when)]

    def moved_between(self, start: datetime, end: datetime) -> bool:
        return bisect_right(self.times, end) > bisect_right(self.times, start)


def get_filed_metadata(bug: bugzilla.BugDict) -> str:
    """The metadata fields as they were when the bug was filed, as one line."""
    values = {field: bug.get(field) for field in METADATA_FIELDS}
    keywords = set(values["keywords"] or [])
    for h in reversed(bug["history"]):
        for c in h["changes"]:
            field = c["field_name"]
            if field == "keywords":
                keywords -= set(filter(None, c["added"].split(", ")))
                keywords |= set(filter(None, c["removed"].split(", ")))
            elif field in values:
                values[field] = c["removed"]
    values["keywords"] = ", ".join(sorted(keywords))
    if values["url"]:
        try:
            values["url"] = urlparse(values["url"]).hostname or ""
        except ValueError:  # Reporters can type anything in the URL field.
            values["url"] = ""

    return ". ".join(
        f"{name}: {values[field]}"
        for field, name in METADATA_FIELDS.items()
        if values[field] not in (None, "", "--", "---", "Unspecified")
    )


def get_accepted_label(
    bug: bugzilla.BugDict,
    events: list[tuple],
    history: ComponentHistory,
    snapshot_time: datetime,
) -> tuple[str | None, str | None]:
    for when, who, field, _, added in events:
        if is_bot(who):
            continue

        if field == "assigned_to" and added not in NOBODY:
            kind = "assigned"
        elif field == "status" and added in ("RESOLVED", "VERIFIED"):
            kind = "resolved"
        elif (
            field == "severity"
            and added in ("S1", "S2", "S3", "S4")
            and who != bug["creator"]
        ):
            kind = "severity"
        elif field in ("product", "component"):
            kind = "moved"
        else:
            continue

        product, component = history.at(when)
        if component in UNTRIAGED_COMPONENTS or when + STABLE_PERIOD > snapshot_time:
            continue
        if history.moved_between(when, when + STABLE_PERIOD):
            continue

        return make_label(product, component), kind

    return None, None


def get_train_label(
    bug: bugzilla.BugDict,
    history: ComponentHistory,
    moves: list[tuple],
    cutoff: datetime,
) -> str:
    """The component at the cutoff, or Firefox::Untriaged if BugBot only parked the bug.

    BugBot moves bugs that it can't place from Firefox::Untriaged to Firefox::General.
    That is only a label if the bug was then fixed there, or if a person made the last move.
    """
    last = bisect_left(history.times, cutoff)
    if (
        last
        and moves[last - 1][1] == BUGBOT
        and history.states[last - 1 : last + 1]
        == [("Firefox", "Untriaged"), ("Firefox", "General")]
    ):
        resolutions = [
            c["added"]
            for h in bug["history"]
            for c in h["changes"]
            if c["field_name"] == "resolution"
            and history.times[last - 1] <= parse_time(h["when"]) < cutoff
        ]
        if resolutions[-1:] != ["FIXED"]:
            last -= 1

    return make_label(*history.states[last])


def get_bugbot_label(history: ComponentHistory, moves: list[tuple]) -> str | None:
    when = next((m[0] for m in moves if m[1] == BUGBOT), None)
    if when is None:
        return None

    return make_label(*history.at(when))


def build_dataset(
    boundaries: list[datetime],
    max_comment_length: int = MAX_COMMENT_LENGTH,
    filed_before: datetime | None = None,
) -> pd.DataFrame:
    cutoff = boundaries[0]
    bugs = {}
    for bug in bugzilla.get_bugs(include_invalid=True, include_all_products=True):
        if bug["creator"] == "intermittent-bug-filer@mozilla.bugs":
            continue

        events = sorted(
            (
                (
                    parse_time(h["when"]),
                    h["who"],
                    c["field_name"],
                    c["removed"],
                    c["added"],
                )
                for h in bug["history"]
                for c in h["changes"]
                if c["field_name"]
                in ("product", "component", "assigned_to", "status", "severity")
            ),
            key=lambda event: event[0],
        )
        moves = [e for e in events if e[2] in ("product", "component")]
        products = {bug["product"]} | {m[3] for m in moves if m[2] == "product"}
        if not products & PRODUCTS:
            continue

        # The dump can hold more than one record for a bug; the last one wins.
        bugs[bug["id"]] = (bug, events, moves)

    # Labels have to be stable until the last change in the dump.
    snapshot_time = max(events[-1][0] for _, events, _ in bugs.values() if events)
    rows = []
    for bug, events, moves in bugs.values():
        created = parse_time(bug["creation_time"])
        if filed_before and created >= filed_before:
            continue

        history = ComponentHistory(bug, moves)
        catch_all = history.filed_component in CATCH_ALL_COMPONENTS
        accepted_label, acceptance = (
            get_accepted_label(bug, events, history, snapshot_time)
            if catch_all
            else (None, None)
        )
        title_changes = (
            c["removed"]
            for h in bug["history"]
            for c in h["changes"]
            if c["field_name"] == "summary"
        )
        comments = bug["comments"]
        comment0 = (comments[0]["text"] or "") if comments else ""
        rows.append(
            {
                "id": bug["id"],
                "created": created,
                "title": next(title_changes, bug["summary"]),
                "comment0": comment0[:max_comment_length],
                "metadata": get_filed_metadata(bug),
                "filed_label": make_label(
                    history.filed_product, history.filed_component
                ),
                "catch_all": catch_all,
                "train_label": get_train_label(bug, history, moves, cutoff),
                "accepted_label": accepted_label,
                "acceptance": acceptance,
                "bugbot_label": get_bugbot_label(history, moves),
                "split": SPLITS[bisect_right(boundaries, created)],
            }
        )

    dataset = pd.DataFrame(rows)
    component = dataset.train_label.str.split("::").str[1]
    train = (
        (dataset.split == "train")
        & ~component.isin(UNTRIAGED_COMPONENTS)
        & ~dataset.train_label.str.startswith("Invalid Bugs::")
    )
    counts = dataset.train_label[train].value_counts()
    dataset["train"] = train & (dataset.train_label.map(counts) >= MIN_TRAINING_BUGS)
    dataset["fold"] = dataset.id.map(get_fold).where(dataset.train, -1)
    # Every bug to route gets a prediction, whichever label it is evaluated on.
    dataset["evaluate"] = dataset.catch_all & (dataset.split != "train")

    logger.info(
        "%d bugs as of %s, %d training bugs in %d components",
        len(dataset),
        snapshot_time,
        dataset.train.sum(),
        dataset.train_label[dataset.train].nunique(),
    )
    for split, count in dataset[dataset.evaluate].split.value_counts().items():
        logger.info("%d %s bugs to score", count, split)

    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the dataset for the component routing experiments"
    )
    parser.add_argument("output", help="Path of the Parquet file to write.")
    parser.add_argument(
        "--boundaries",
        type=parse_time,
        nargs=len(SPLITS) - 1,
        default=[
            parse_time(f"{date}T00:00:00Z")
            for date in ("2026-03-01", "2026-05-01", "2026-06-01", "2026-09-01")
        ],
        help="Filing dates where devA, devB, test and fresh start. The first one is the training cutoff.",
    )
    parser.add_argument(
        "--max-comment-length",
        type=int,
        default=MAX_COMMENT_LENGTH,
        help="Characters of comment 0 to keep.",
    )
    parser.add_argument(
        "--filed-before",
        type=parse_time,
        help="Leave out bugs filed from this time on, such as a sealed test set.",
    )
    args = parser.parse_args()

    build_dataset(
        args.boundaries, args.max_comment_length, args.filed_before
    ).to_parquet(args.output)


if __name__ == "__main__":
    main()
