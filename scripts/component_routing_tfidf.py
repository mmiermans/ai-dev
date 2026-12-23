# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

"""Score bugs with a TF-IDF component classifier, for the component reranker.

Training bugs get out-of-fold scores (from models trained on the other folds)
and evaluation bugs get scores from a model trained on all training bugs, using
the folds of a dataset built by component_routing_dataset.py. Scores are saved
as log probabilities in ``tfidf_oof.npz`` and ``tfidf_eval.npz``.
"""

import argparse
import os
from logging import INFO, basicConfig, getLogger

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

basicConfig(level=INFO)
logger = getLogger(__name__)

MIN_PROBABILITY = 1e-6


def get_document(bugs: pd.DataFrame) -> pd.Series:
    # Same rule as the encoder's get_document: only a catch-all component is shown,
    # so that the model can't learn to copy a specific component the bug was filed in.
    filed = np.where(
        bugs.catch_all,
        "Filed in: " + bugs.filed_label,
        "Filed in: a specific component",
    )
    # The title is repeated to give it more weight than the description.
    return filed + "\n" + bugs.title + "\n" + bugs.title + "\n" + bugs.comment0


def fit_and_score(
    training: pd.DataFrame, scored: pd.DataFrame, classes: list[str]
) -> np.ndarray:
    vectorizer = TfidfVectorizer(
        sublinear_tf=True, ngram_range=(1, 2), min_df=3, max_features=400_000
    )
    classifier = SGDClassifier(
        loss="log_loss", alpha=2e-6, max_iter=20, tol=None, n_jobs=-1, random_state=0
    )
    classifier.fit(
        vectorizer.fit_transform(get_document(training)), training.train_label
    )
    probabilities = classifier.predict_proba(vectorizer.transform(get_document(scored)))

    # Components that are missing from this fold get the minimum probability.
    class_index = {label: i for i, label in enumerate(classes)}
    log_probs = np.full((len(scored), len(classes)), np.log(MIN_PROBABILITY))
    log_probs[:, [class_index[label] for label in classifier.classes_]] = np.log(
        np.clip(probabilities, MIN_PROBABILITY, 1)
    )
    return log_probs.astype(np.float16)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score bugs with a TF-IDF component classifier"
    )
    parser.add_argument("dataset", help="Dataset from component_routing_dataset.py.")
    parser.add_argument("output_dir", help="Where to save the scores.")
    parser.add_argument(
        "--skip-oof",
        action="store_true",
        help="Only score the evaluation bugs, for a reranker with saved weights.",
    )
    args = parser.parse_args()

    dataset = pd.read_parquet(args.dataset)
    training = dataset[dataset.train]
    evaluation = dataset[dataset.evaluate]
    classes = sorted(training.train_label.unique())

    if not args.skip_oof:
        log_probs = np.zeros((len(training), len(classes)), dtype=np.float16)
        for fold in sorted(training.fold.unique()):
            held_out = (training.fold == fold).to_numpy()
            log_probs[held_out] = fit_and_score(
                training[~held_out], training[held_out], classes
            )
            logger.info("Scored fold %d", fold)

        np.savez(
            os.path.join(args.output_dir, "tfidf_oof.npz"),
            ids=training.id.to_numpy(),
            classes=np.array(classes),
            log_probs=log_probs,
        )

    if evaluation.empty:
        logger.info("No evaluation bugs to score")
        return

    np.savez(
        os.path.join(args.output_dir, "tfidf_eval.npz"),
        ids=evaluation.id.to_numpy(),
        classes=np.array(classes),
        log_probs=fit_and_score(training, evaluation, classes),
    )


if __name__ == "__main__":
    main()
