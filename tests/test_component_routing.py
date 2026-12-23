# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

import json

import numpy as np
import pandas as pd
import pytest

from scripts import (
    component_routing_dataset,
    component_routing_reranker,
    component_routing_tfidf,
)


def test_bugbot_parking_in_general_is_not_a_training_label():
    bugbot, person = component_routing_dataset.BUGBOT, "dev@example.com"

    def get_label(*events, cutoff="2026-06-01T00:00:00Z"):
        bug = {
            "product": "Firefox",
            "component": "General",
            "history": [
                {
                    "when": f"2026-05-{day:02d}T00:00:00Z",
                    "who": who,
                    "changes": [{"field_name": field, "removed": old, "added": new}],
                }
                for day, who, field, old, new in events
            ],
        }
        parse_time = component_routing_dataset.parse_time
        moves = [
            (parse_time(f"2026-05-{day:02d}T00:00:00Z"), who, field, old, new)
            for day, who, field, old, new in events
            if field == "component"
        ]
        history = component_routing_dataset.ComponentHistory(bug, moves)
        return component_routing_dataset.get_train_label(
            bug, history, moves, parse_time(cutoff)
        )

    parked = (2, bugbot, "component", "Untriaged", "General")
    fixed = (9, person, "resolution", "", "FIXED")
    # Bugs in Firefox::Untriaged are never training bugs.
    assert get_label(parked) == "Firefox::Untriaged"
    assert get_label(parked, (9, person, "resolution", "", "INVALID")) == (
        "Firefox::Untriaged"
    )
    # A fix there counts, but only from the moment it is known.
    assert get_label(parked, fixed) == "Firefox::General"
    assert get_label(parked, fixed, cutoff="2026-05-05T00:00:00Z") == (
        "Firefox::Untriaged"
    )
    # So does a person's move.
    assert get_label((2, person, *parked[2:])) == "Firefox::General"
    moved_back = (
        (3, person, "component", "General", "Theme"),
        (4, person, "component", "Theme", "General"),
    )
    assert get_label(parked, *moved_back) == "Firefox::General"
    assert get_label(parked, moved_back[0]) == "Firefox::Theme"
    # A move after the cutoff isn't known yet.
    assert get_label(parked, moved_back[0], cutoff="2026-05-02T12:00:00Z") == (
        "Firefox::Untriaged"
    )
    # Reopened, or fixed only before the parking.
    assert get_label(parked, fixed, (10, person, "resolution", "FIXED", "")) == (
        "Firefox::Untriaged"
    )
    assert get_label((1, person, "resolution", "", "FIXED"), parked) == (
        "Firefox::Untriaged"
    )
    # BugBot's other moves are labels.
    assert get_label((2, bugbot, "component", "Untriaged", "Theme")) == "Firefox::Theme"


def test_build_dataset_scores_every_catch_all_bug(monkeypatch):
    def get_bug(bug_id, created, component, product="Firefox"):
        return {
            "id": bug_id,
            "creator": "reporter@example.com",
            "creation_time": f"{created}T00:00:00Z",
            "product": product,
            "component": component,
            "summary": "title",
            "comments": [{"text": "comment"}],
            "history": [],
        }

    bugs = [get_bug(i, "2026-02-01", "Theme") for i in range(5)] + [
        get_bug(5, "2026-02-01", "Untriaged"),
        get_bug(6, "2026-03-02", "Untriaged"),
        get_bug(7, "2026-03-02", "Theme"),
        get_bug(8, "2026-06-01", "Untriaged"),
    ]
    # The date of the last change in the dump comes from the history.
    bugs[0]["history"] = [
        {
            "when": "2026-07-01T00:00:00Z",
            "who": "dev@example.com",
            "changes": [
                {"field_name": "status", "removed": "NEW", "added": "RESOLVED"}
            ],
        }
    ]
    monkeypatch.setattr(
        component_routing_dataset.bugzilla, "get_bugs", lambda **kwargs: iter(bugs)
    )
    dates = ("2026-03-01", "2026-05-01", "2026-06-01", "2026-09-01")
    boundaries = [
        component_routing_dataset.parse_time(f"{date}T00:00:00Z") for date in dates
    ]
    dataset = component_routing_dataset.build_dataset(
        boundaries, filed_before=boundaries[2]
    ).set_index("id")
    assert dataset.index[dataset.train].tolist() == [0, 1, 2, 3, 4]
    # Bug 6 has no accepted label, and bug 8 is left out.
    assert dataset.index[dataset.evaluate].tolist() == [6]
    assert 8 not in dataset.index


def test_tfidf_document_shows_only_catch_all_components():
    bugs = pd.DataFrame(
        {
            "catch_all": [True, False],
            "filed_label": ["Firefox::Untriaged", "Core::Graphics"],
            "title": ["title", "title"],
            "comment0": ["comment", "comment"],
        }
    )
    shown, hidden = component_routing_tfidf.get_document(bugs)
    assert shown == "Filed in: Firefox::Untriaged\ntitle\ntitle\ncomment"
    assert hidden == "Filed in: a specific component\ntitle\ntitle\ncomment"


def test_classifier_and_similar_bug_ranks_are_separate_features():
    features = component_routing_reranker.LEXICAL_FEATURES
    assert len(features) == len(set(features))

    # The classifier ranks A, B, C; the similar bugs rank B, A.
    log_probs = np.log(np.array([[0.6, 0.3, 0.1]]))
    votes = ({"B": 0.9, "A": 0.1}, {"B": 0.8, "A": 0.2})
    candidates = component_routing_reranker.get_candidates(
        pd.DataFrame({"filed_label": ["C"]}),
        pd.Series(["B"]),
        np.array(["A", "B", "C"]),
        log_probs,
        log_probs,
        [{"embedding": votes, "tfidf": votes}],
    ).set_index("candidate")
    assert set(features) <= set(candidates.columns)
    assert np.allclose(candidates.tfidf_log_rank[["A", "B", "C"]], np.log1p([0, 1, 2]))
    assert np.allclose(
        candidates.tfidf_vote_log_rank[["A", "B", "C"]],
        np.log1p([1, 0, component_routing_reranker.SIMILAR_BUGS]),
    )


def test_average_seeds():
    one, other = np.log([[0.5, 0.5]]), np.log([[0.1, 0.9]])
    average_seeds = component_routing_reranker.average_seeds
    assert average_seeds([one]) is one
    assert np.allclose(np.exp(average_seeds([one, other])), [[0.3, 0.7]])


def test_missing_scores_are_an_error(tmp_path):
    path = str(tmp_path / "scores.npz")
    np.savez(path, ids=[1, 2], classes=["A", "B"], log_probs=np.log([[0.9, 0.1]] * 2))
    load_scores = component_routing_reranker.load_scores
    classes = np.array(["A", "B", "C"])
    log_probs = load_scores([path], pd.DataFrame({"id": [2, 1]}), classes, -30)
    assert np.allclose(log_probs, [[*np.log([0.9, 0.1]), -30]] * 2)
    with pytest.raises(ValueError, match="1 bugs have no scores"):
        load_scores([path], pd.DataFrame({"id": [1, 3]}), classes, -30)


def test_report_skips_bugs_without_a_label(caplog):
    predictions = pd.DataFrame(
        {
            "split": "devA",
            "filed_label": "Firefox::Untriaged",
            "bugbot_label": None,
            "label": ["Firefox::Theme", None, "Invalid Bugs::General"],
            "pred": "Firefox::Theme",
            "conf": 0.9,
        }
    )
    with caplog.at_level("INFO"):
        component_routing_reranker.report(
            predictions, predictions, [(["devA"], ["devB"]), (["devB"], ["devA"])]
        )
    assert "devA top-1 accuracy 100.0%" in caplog.text


def test_similar_bugs_are_filed_earlier(tmp_path):
    path = str(tmp_path / "embeddings.npz")
    ids = np.arange(60)
    # The later bugs are the most similar ones.
    embeddings = np.where(ids[:, None] < 29, [1, 0], [1, 1])
    np.savez(path, ids=ids, embeddings=embeddings)
    bugs = pd.DataFrame(
        {
            "id": ids,
            "title": ["same title but older"] * 29 + ["same title"] * 31,
            "comment0": "same comment",
            "created": pd.date_range("2026-01-01", periods=60, tz="UTC"),
            "train_label": ["early"] * 29 + ["late"] * 31,
        }
    )
    similar = component_routing_reranker.SimilarBugs(bugs, path).find(bugs[29:31])
    for votes, _ in similar[0].values():
        assert votes == {"early": 1.0}


def test_saved_weights_give_the_same_predictions():
    rng = np.random.default_rng(0)
    candidates = pd.DataFrame(
        {
            "bug": np.repeat(np.arange(50), 3),
            "candidate": ["A", "B", "C"] * 50,
            "correct": [True, False, False] * 50,
            "feature": rng.normal(size=150),
        }
    )
    model = component_routing_reranker.ConditionalLogit(["feature"]).fit(candidates)
    saved = json.loads(json.dumps(model.to_dict()))
    loaded = component_routing_reranker.ConditionalLogit.from_dict(saved)
    pd.testing.assert_frame_equal(model.predict(candidates), loaded.predict(candidates))
