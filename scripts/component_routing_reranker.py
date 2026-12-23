# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

"""Rerank the encoder's component predictions and compare them with BugBot.

The candidates of a bug are the encoder's top 10 components, the TF-IDF
classifier's top 5, the top 5 components of similar past bugs (by embedding
and by TF-IDF similarity) and the component the bug was filed in. A
conditional logit model picks one of them from a few features per candidate.
It is fit on out-of-fold scores of the training bugs that were filed in a
catch-all component, which is the situation it is used in. --save-weights keeps
the fitted weights, and --weights applies them to the scores of a later
training cutoff, which then needs no out-of-fold scores.

Models are reported for the encoder features alone, plus the TF-IDF features,
and (with --embeddings) plus the similar-bug features; --recency adds one with
how common each candidate was in the months before the bug. Without
--embeddings there are no similar-bug candidates. Each is evaluated on the bugs
filed in a catch-all component after the training cutoff, against their
accepted labels and against the moves BugBot made on the same bugs.
"""

import argparse
import json
import os
from logging import INFO, basicConfig, getLogger

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer

basicConfig(level=INFO)
logger = getLogger(__name__)

ENCODER_TOP_K = 10
TFIDF_TOP_K = 5
SIMILAR_TOP_K = 5
SIMILAR_BUGS = 25
MAX_RANK = 50
ENCODER_FILL = -30.0
TFIDF_FILL = np.log(1e-6)
SOURCES = ("embedding", "tfidf")
ENCODER_FEATURES = ["encoder_log_prob", "encoder_log_rank", "encoder_top1", "filed"]
TFIDF_FEATURES = ENCODER_FEATURES + ["tfidf_log_prob", "tfidf_log_rank", "tfidf_top1"]
RECENCY_FEATURES = ["recent_log_share", "recent_lift"]
RECENCY_MONTHS = 6
LEXICAL_FEATURES = TFIDF_FEATURES + [
    *(
        f"{source}_{feature}"
        for source in SOURCES
        for feature in ("vote", "max_similarity", "vote_log_rank")
    ),
]
TARGET_PRECISIONS = (0.85, 0.90, 0.95)
# A threshold is only chosen if at least this many bugs would be moved.
MIN_THRESHOLD_MOVES = 20


def load_scores(
    paths: list[str], bugs: pd.DataFrame, classes: np.ndarray, fill: float
) -> np.ndarray:
    """Log probabilities of the bugs over the classes, from one or more score files."""
    log_probs = np.full((len(bugs), len(classes)), fill, dtype=np.float32)
    rows = pd.Series(np.arange(len(bugs)), index=bugs.id)
    missing = set(bugs.id)
    for path in paths:
        scores = np.load(path)
        found = np.isin(scores["ids"], bugs.id)
        missing -= set(scores["ids"][found].tolist())
        columns = np.searchsorted(classes, scores["classes"])
        assert (classes[columns] == scores["classes"]).all()
        log_probs[np.ix_(rows[scores["ids"][found]].to_numpy(), columns)] = scores[
            "log_probs"
        ][found]
    if missing:
        raise ValueError(f"{len(missing)} bugs have no scores in {', '.join(paths)}")
    return log_probs


def has_label(labels: pd.Series) -> pd.Series:
    return labels.notna() & ~labels.str.startswith("Invalid Bugs::", na=False)


def average_seeds(log_probs: list[np.ndarray]) -> np.ndarray:
    """Log of the mean probability over encoders trained with different seeds."""
    if len(log_probs) == 1:
        return log_probs[0]
    return np.logaddexp.reduce(log_probs) - np.float32(np.log(len(log_probs)))


def get_similarity_document(bugs: pd.DataFrame) -> pd.Series:
    return bugs.title + "\n" + bugs.title + "\n" + bugs.comment0.str[:3000]


class SimilarBugs:
    """Components of the most similar training bugs filed before a bug."""

    def __init__(self, training: pd.DataFrame, embeddings_path: str) -> None:
        embeddings = np.load(embeddings_path)
        self.positions = pd.Series(
            np.arange(len(embeddings["ids"])), index=embeddings["ids"]
        )
        self.embeddings = embeddings["embeddings"]
        self.labels = training.train_label.to_numpy()
        self.created = training.created.to_numpy()
        self.vectorizer = TfidfVectorizer(
            sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=300_000
        )
        self.pool = {
            "embedding": self.get_embeddings(training).T,
            "tfidf": self.vectorizer.fit_transform(get_similarity_document(training)).T,
        }

    def get_embeddings(self, bugs: pd.DataFrame) -> np.ndarray:
        return self.embeddings[self.positions[bugs.id].to_numpy()].astype(np.float32)

    def find(self, bugs: pd.DataFrame) -> list[dict[str, tuple[dict, dict]]]:
        """Return the vote share and max similarity of each component, per source."""
        queries = {
            "embedding": self.get_embeddings(bugs),
            "tfidf": self.vectorizer.transform(get_similarity_document(bugs)),
        }
        created = bugs.created.to_numpy()
        results: list[dict[str, tuple[dict, dict]]] = [{} for _ in range(len(bugs))]
        for source in SOURCES:
            for start in range(0, len(bugs), 512):
                similarity = queries[source][start : start + 512] @ self.pool[source]
                if source == "tfidf":
                    similarity = similarity.toarray()
                # Only bugs filed before the bug are known when it is filed.
                similarity = np.where(
                    self.created[None, :] < created[start : start + 512, None],
                    similarity,
                    -1.0,
                )
                top = np.argpartition(-similarity, SIMILAR_BUGS, axis=1)[
                    :, :SIMILAR_BUGS
                ]
                for i, neighbors in enumerate(top):
                    votes: dict[str, float] = {}
                    max_similarity: dict[str, float] = {}
                    for j in neighbors:
                        value = float(similarity[i, j])
                        label = self.labels[j]
                        votes[label] = votes.get(label, 0.0) + max(value, 0.0) ** 4
                        max_similarity[label] = max(
                            max_similarity.get(label, 0.0), value
                        )
                    total = sum(votes.values()) or 1.0
                    results[start + i][source] = (
                        {label: vote / total for label, vote in votes.items()},
                        max_similarity,
                    )
        return results


def get_candidates(
    bugs: pd.DataFrame,
    labels: pd.Series,
    classes: np.ndarray,
    encoder_log_probs: np.ndarray,
    tfidf_log_probs: np.ndarray,
    similar: list[dict[str, tuple[dict, dict]]],
) -> pd.DataFrame:
    class_index = {label: i for i, label in enumerate(classes)}
    encoder_order = np.argsort(-encoder_log_probs, 1)[:, :MAX_RANK]
    tfidf_order = np.argsort(-tfidf_log_probs, 1)[:, :MAX_RANK]
    rows = []
    for i, (filed, label) in enumerate(zip(bugs.filed_label, labels)):
        encoder_rank = {classes[j]: n for n, j in enumerate(encoder_order[i])}
        tfidf_rank = {classes[j]: n for n, j in enumerate(tfidf_order[i])}
        similar_rank = {
            source: {
                c: n
                for n, c in enumerate(
                    sorted(votes, key=votes.__getitem__, reverse=True)
                )
            }
            for source, (votes, _) in similar[i].items()
        }
        candidates = dict.fromkeys(
            [
                *(classes[j] for j in encoder_order[i, :ENCODER_TOP_K]),
                *(classes[j] for j in tfidf_order[i, :TFIDF_TOP_K]),
                *(
                    c
                    for ranks in similar_rank.values()
                    for c, n in ranks.items()
                    if n < SIMILAR_TOP_K
                ),
                filed,
            ]
        )
        for candidate in candidates:
            j = class_index.get(candidate)
            row = {
                "bug": i,
                "candidate": candidate,
                "correct": candidate == label,
                "encoder_log_prob": ENCODER_FILL
                if j is None
                else encoder_log_probs[i, j],
                "encoder_log_rank": np.log1p(encoder_rank.get(candidate, MAX_RANK)),
                "encoder_top1": encoder_rank.get(candidate) == 0,
                "filed": candidate == filed,
                "tfidf_log_prob": TFIDF_FILL if j is None else tfidf_log_probs[i, j],
                "tfidf_log_rank": np.log1p(tfidf_rank.get(candidate, MAX_RANK)),
                "tfidf_top1": tfidf_rank.get(candidate) == 0,
            }
            for source, (votes, max_similarity) in similar[i].items():
                row[f"{source}_vote"] = votes.get(candidate, 0.0)
                row[f"{source}_max_similarity"] = max_similarity.get(candidate, 0.0)
                row[f"{source}_vote_log_rank"] = np.log1p(
                    similar_rank[source].get(candidate, SIMILAR_BUGS)
                )
            rows.append(row)
    return pd.DataFrame(rows)


def add_recency(
    candidates: pd.DataFrame,
    bugs: pd.DataFrame,
    training: pd.DataFrame,
    classes: np.ndarray,
) -> pd.DataFrame:
    """Add how common each candidate was among training bugs filed in the months before the bug (or the cutoff).

    These are whole calendar months. The bug's own month is left out, so up to a month of
    precedents is ignored.
    """

    def month(created: pd.Series) -> np.ndarray:
        return (created.dt.year * 12 + created.dt.month).to_numpy()

    first = month(training.created).min()
    class_index = pd.Series(np.arange(len(classes)), index=classes)
    counts = np.zeros(
        (
            max(month(training.created).max(), month(bugs.created).max()) - first + 2,
            len(classes),
        )
    )
    np.add.at(
        counts,
        (
            month(training.created) - first + 1,
            class_index[training.train_label].to_numpy(),
        ),
        1,
    )
    # before[k] counts the training bugs filed in months before month first + k.
    before = counts.cumsum(0)
    # Bugs filed after the cutoff use the last months that have training bugs, so their window is as
    # full as a training bug's.
    k = np.minimum(month(bugs.created), month(training.created).max() + 1) - first
    all_time = before[np.clip(k, 0, None)]
    recent = all_time - before[np.clip(k - RECENCY_MONTHS, 0, None)]

    def log_share(c: np.ndarray) -> np.ndarray:
        return np.log((c + 0.1) / (c.sum(1, keepdims=True) + 0.1 * len(classes)))

    rows = candidates.bug.to_numpy()
    columns = class_index.reindex(candidates.candidate).to_numpy()
    known = ~np.isnan(columns)
    recent_log_share = np.full(len(candidates), np.log(1e-6))
    lift = np.zeros(len(candidates))
    recent_ls, all_ls = log_share(recent), log_share(all_time)
    columns = columns[known].astype(int)
    recent_log_share[known] = recent_ls[rows[known], columns]
    lift[known] = recent_ls[rows[known], columns] - all_ls[rows[known], columns]
    return candidates.assign(recent_log_share=recent_log_share, recent_lift=lift)


class ConditionalLogit:
    """Softmax over the candidates of a bug, linear in standardized features, with L2."""

    def __init__(self, features: list[str], l2: float = 1.0) -> None:
        self.features = features
        self.l2 = l2

    def fit(self, candidates: pd.DataFrame) -> "ConditionalLogit":
        # Bugs whose label is not a candidate carry no information about the weights.
        candidates = candidates[
            candidates.groupby("bug").correct.transform("max")
        ].sort_values("bug", kind="stable")
        x = candidates[self.features].to_numpy(float)
        self.mean, self.std = x.mean(0), x.std(0) + 1e-9
        x = (x - self.mean) / self.std
        correct = candidates.correct.to_numpy()
        bugs = candidates.bug.to_numpy()
        starts = np.r_[0, np.flatnonzero(np.diff(bugs)) + 1]
        sizes = np.diff(np.r_[starts, len(x)])

        def loss(weights):
            scores = x @ weights
            peak = np.maximum.reduceat(scores, starts)
            log_norm = (
                np.log(np.add.reduceat(np.exp(scores - np.repeat(peak, sizes)), starts))
                + peak
            )
            probs = np.exp(scores - np.repeat(log_norm, sizes))
            value = log_norm.sum() - scores[correct].sum() + self.l2 * weights @ weights
            return value, x.T @ (probs - correct) + 2 * self.l2 * weights

        self.weights = minimize(
            loss, np.zeros(len(self.features)), jac=True, method="L-BFGS-B"
        ).x
        logger.info(
            "Weights: %s",
            ", ".join(f"{f} {w:.2f}" for f, w in zip(self.features, self.weights)),
        )
        return self

    def to_dict(self) -> dict:
        return {
            "features": self.features,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "weights": self.weights.tolist(),
        }

    @classmethod
    def from_dict(cls, saved: dict) -> "ConditionalLogit":
        model = cls(saved["features"])
        for name in ("mean", "std", "weights"):
            setattr(model, name, np.array(saved[name]))
        return model

    def predict(self, candidates: pd.DataFrame) -> pd.DataFrame:
        """Return the top candidate of each bug and its probability."""
        x = (candidates[self.features].to_numpy(float) - self.mean) / self.std
        scores = pd.Series(x @ self.weights, index=candidates.index)
        probs = np.exp(scores - scores.groupby(candidates.bug).transform("max"))
        probs /= probs.groupby(candidates.bug).transform("sum")
        top = probs.groupby(candidates.bug).idxmax()
        return pd.DataFrame(
            {
                "pred": candidates.candidate.loc[top].to_numpy(),
                "conf": probs.loc[top].to_numpy(),
            },
            index=top.index,
        ).sort_index()


def get_threshold(predictions: pd.DataFrame, target: float) -> float:
    """Return the lowest confidence at which moves reach the target precision."""
    moves = predictions[predictions.pred != predictions.filed_label].sort_values(
        "conf", ascending=False
    )
    count = np.arange(1, len(moves) + 1)
    precision = (moves.pred == moves.label).cumsum().to_numpy() / count
    reached = np.flatnonzero((precision >= target) & (count >= MIN_THRESHOLD_MOVES))
    return moves.conf.iloc[reached[-1]] if len(reached) else np.inf


def report(
    predictions: pd.DataFrame,
    baseline: pd.DataFrame,
    threshold_splits: list[tuple[list[str], list[str]]],
) -> None:
    """Log accuracy, precision at BugBot's move rate and at frozen thresholds."""
    predictions = predictions[has_label(predictions.label)]
    evaluated = predictions[
        predictions.split.isin([s for _, splits in threshold_splits for s in splits])
    ]
    correct = evaluated.pred == evaluated.label
    for split, accuracy in correct.groupby(evaluated.split).mean().items():
        logger.info("  %s top-1 accuracy %.1f%%", split, 100 * accuracy)

    bugbot_moved = evaluated.bugbot_label.notna()
    move_rate = bugbot_moved.mean()
    moves = evaluated[evaluated.pred != evaluated.filed_label].nlargest(
        round(move_rate * len(evaluated)), "conf"
    )
    logger.info(
        "  At BugBot's move rate (%.1f%%): precision %.1f%% (BugBot %.1f%%), "
        "%d correct moves per 1,000 bugs (BugBot %d)",
        100 * move_rate,
        100 * (moves.pred == moves.label).mean(),
        100 * (evaluated.bugbot_label == evaluated.label)[bugbot_moved].mean(),
        1000 * (moves.pred == moves.label).sum() / len(evaluated),
        1000 * (evaluated.bugbot_label == evaluated.label).sum() / len(evaluated),
    )

    # Thresholds are chosen on one set of splits and frozen on the other.
    for target in TARGET_PRECISIONS:
        moved = pd.Series(False, index=predictions.index)
        for tune_splits, test_splits in threshold_splits:
            threshold = get_threshold(
                predictions[predictions.split.isin(tune_splits)], target
            )
            moved |= (
                predictions.split.isin(test_splits)
                & (predictions.pred != predictions.filed_label)
                & (predictions.conf >= threshold)
            )
        moved = moved[evaluated.index]
        logger.info(
            "  Target precision %.0f%%: moves %.1f%% of bugs at %.1f%% precision",
            100 * target,
            100 * moved.mean(),
            100 * correct[moved].mean() if moved.any() else float("nan"),
        )

    baseline_correct = (baseline.pred == baseline.label)[evaluated.index]
    gained = int((correct & ~baseline_correct).sum())
    lost = int((~correct & baseline_correct).sum())
    if gained + lost:
        logger.info(
            "  Against the encoder: %d gained, %d lost, McNemar p=%.4f",
            gained,
            lost,
            binomtest(gained, gained + lost).pvalue,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rerank component predictions and compare them with BugBot"
    )
    parser.add_argument("dataset", help="Dataset from component_routing_dataset.py.")
    parser.add_argument(
        "--encoder-oof",
        nargs="+",
        action="append",
        help="Encoder scores of each held-out fold of the training bugs. Repeat the "
        "option to average encoders trained with different seeds.",
    )
    parser.add_argument(
        "--weights",
        help="Use the weights from this file (see --save-weights) instead of fitting them.",
    )
    parser.add_argument(
        "--save-weights", help="Path of a JSON file to save the fitted weights to."
    )
    parser.add_argument(
        "--encoder-eval",
        nargs="+",
        required=True,
        help="Encoder scores of the evaluation bugs, from a model trained on all folds, "
        "one for each seed.",
    )
    parser.add_argument(
        "--tfidf-dir",
        required=True,
        help="Output directory of component_routing_tfidf.py.",
    )
    parser.add_argument(
        "--embeddings",
        help="Embeddings from component_routing_encoder.py embed. Without them, no similar-bug "
        "candidates or features are used and the full reranker is not fit.",
    )
    parser.add_argument(
        "--recency",
        action="store_true",
        help="Also fit a model with how common each candidate was in the last months.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Evaluate on the sealed test split, with thresholds chosen on devA and devB.",
    )
    parser.add_argument(
        "--output", help="Path of a Parquet file to save the predictions to."
    )
    args = parser.parse_args()
    if bool(args.weights) == bool(args.encoder_oof):
        parser.error("Pass either --encoder-oof or --weights")
    if args.weights and args.save_weights:
        parser.error("--save-weights needs --encoder-oof")
    if args.encoder_oof and len(args.encoder_oof) != len(args.encoder_eval):
        parser.error("--encoder-eval needs one path for each --encoder-oof")

    dataset = pd.read_parquet(args.dataset)
    training = dataset[dataset.train].reset_index(drop=True)
    classes = np.array(sorted(training.train_label.unique()))
    if args.test:
        threshold_splits = [(["devA", "devB"], ["test"])]
    else:
        threshold_splits = [(["devA"], ["devB"]), (["devB"], ["devA"])]
    splits = {s for tune, test in threshold_splits for s in tune + test}
    evaluation = dataset[dataset.evaluate & dataset.split.isin(splits)].reset_index(
        drop=True
    )

    if args.embeddings:
        find_similar = SimilarBugs(training, args.embeddings).find
    else:

        def find_similar(bugs: pd.DataFrame) -> list:
            return [{} for _ in range(len(bugs))]

    arms = [("encoder", ENCODER_FEATURES), ("tfidf", TFIDF_FEATURES)]
    if args.embeddings:
        arms.append(("reranker", LEXICAL_FEATURES))
    if args.recency:
        arms.append(("tfidf_recency", TFIDF_FEATURES + RECENCY_FEATURES))

    if args.weights:
        with open(args.weights) as f:
            saved = json.load(f)
        models = {name: ConditionalLogit.from_dict(saved[name]) for name, _ in arms}
    else:
        fit_bugs = training[training.catch_all].reset_index(drop=True)
        fit_candidates = get_candidates(
            fit_bugs,
            fit_bugs.train_label,
            classes,
            average_seeds(
                [
                    load_scores(paths, fit_bugs, classes, ENCODER_FILL)
                    for paths in args.encoder_oof
                ]
            ),
            load_scores(
                [os.path.join(args.tfidf_dir, "tfidf_oof.npz")],
                fit_bugs,
                classes,
                TFIDF_FILL,
            ),
            find_similar(fit_bugs),
        )
        if args.recency:
            fit_candidates = add_recency(fit_candidates, fit_bugs, training, classes)
        logger.info("Fitting on %d bugs", len(fit_bugs))
        models = {
            name: ConditionalLogit(features).fit(fit_candidates)
            for name, features in arms
        }
        if args.save_weights:
            with open(args.save_weights, "w") as f:
                json.dump({name: m.to_dict() for name, m in models.items()}, f)

    eval_candidates = get_candidates(
        evaluation,
        evaluation.accepted_label,
        classes,
        average_seeds(
            [
                load_scores([path], evaluation, classes, ENCODER_FILL)
                for path in args.encoder_eval
            ]
        ),
        load_scores(
            [os.path.join(args.tfidf_dir, "tfidf_eval.npz")],
            evaluation,
            classes,
            TFIDF_FILL,
        ),
        find_similar(evaluation),
    )
    if args.recency:
        eval_candidates = add_recency(eval_candidates, evaluation, training, classes)
    labeled = has_label(evaluation.accepted_label)
    logger.info(
        "Scoring %d bugs; the label is a candidate for %.1f%% of the %d with a label",
        len(evaluation),
        100 * eval_candidates.groupby("bug").correct.max()[labeled].mean(),
        labeled.sum(),
    )

    columns = evaluation[["id", "split", "filed_label", "bugbot_label"]].assign(
        label=evaluation.accepted_label
    )
    results = {
        name: columns.join(model.predict(eval_candidates)).assign(model=name)
        for name, model in models.items()
    }

    for name, predictions in results.items():
        logger.info("%s:", name)
        report(predictions, results["encoder"], threshold_splits)

    if args.output:
        pd.concat(results.values()).to_parquet(args.output)


if __name__ == "__main__":
    main()
