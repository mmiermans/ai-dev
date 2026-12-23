# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

"""Fine-tune a text encoder as a component classifier, or embed bugs with one.

``train`` fine-tunes the encoder with a linear head on the training bugs of a
dataset built by component_routing_dataset.py. With ``--fold``, one fold of the
training bugs is held out and scored, which gives out-of-fold scores for the
reranker; otherwise the evaluation bugs are scored. Scores are saved as log
probabilities in ``scores.npz``, next to the model.

``score`` scores the evaluation bugs of a dataset with a saved model.

``embed`` writes mean-pooled, L2-normalized embeddings of the training and
evaluation bugs, which the reranker uses to find similar past bugs.
"""

import argparse
import math
import os
from logging import INFO, basicConfig, getLogger

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

basicConfig(level=INFO)
logger = getLogger(__name__)

WARMUP_STEPS = 300
AVERAGE_EVERY = 50
# Batches are sorted by length within chunks of this many batches, so that
# batches pad less but are still shuffled.
BUCKET_BATCHES = 100


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_document(bugs: pd.DataFrame, metadata: bool = False) -> pd.Series:
    # Only a catch-all component is shown, as at prediction time, so that the
    # model can't learn to copy a specific component the bug was filed in.
    filed = np.where(
        bugs.catch_all,
        "Filed in: " + bugs.filed_label,
        "Filed in: a specific component",
    )
    if metadata:
        filed = filed + "\n" + bugs.metadata
    return filed + "\n" + bugs.title + "\n" + bugs.comment0


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1)


class Classifier(torch.nn.Module):
    def __init__(self, model_name: str, num_classes: int) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, num_classes)

    def embed(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        hidden = self.encoder(**batch).last_hidden_state
        return mean_pool(hidden, batch["attention_mask"])

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.head(self.embed(batch))


def tokenize(tokenizer, documents: list[str], max_length: int) -> list[np.ndarray]:
    token_ids = tokenizer(documents, truncation=True, max_length=max_length)[
        "input_ids"
    ]
    return [np.asarray(ids, dtype=np.int32) for ids in token_ids]


def collate(
    sequences: list[np.ndarray], pad_token_id: int, device: torch.device
) -> dict[str, torch.Tensor]:
    length = max(len(sequence) for sequence in sequences)
    input_ids = np.full((len(sequences), length), pad_token_id, dtype=np.int64)
    attention_mask = np.zeros((len(sequences), length), dtype=np.int64)
    for i, sequence in enumerate(sequences):
        input_ids[i, : len(sequence)] = sequence
        attention_mask[i, : len(sequence)] = 1

    return {
        "input_ids": torch.from_numpy(input_ids).to(device),
        "attention_mask": torch.from_numpy(attention_mask).to(device),
    }


def get_batches(
    lengths: np.ndarray, batch_size: int, rng: np.random.Generator
) -> list[np.ndarray]:
    indices = rng.permutation(len(lengths))
    batches = []
    for start in range(0, len(indices), batch_size * BUCKET_BATCHES):
        chunk = indices[start : start + batch_size * BUCKET_BATCHES]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        batches += [chunk[i : i + batch_size] for i in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


@torch.inference_mode()
def run_encoder(
    encode,
    sequences: list[np.ndarray],
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    outputs = []
    order = np.argsort([len(sequence) for sequence in sequences])
    for start in range(0, len(order), batch_size):
        batch = collate(
            [sequences[i] for i in order[start : start + batch_size]],
            pad_token_id,
            device,
        )
        with torch.autocast(device.type, dtype=torch.bfloat16):
            outputs.append(encode(batch).float().cpu().numpy())

    result = np.empty_like(np.concatenate(outputs))
    result[order] = np.concatenate(outputs)
    return result


def score_bugs(
    model: Classifier,
    tokenizer,
    scored: pd.DataFrame,
    classes: list[str],
    args: argparse.Namespace,
    name: str,
) -> None:
    """Save the log probabilities of the bugs and log the accuracy on those with a label."""
    documents = get_document(scored, args.metadata).tolist()
    logits = run_encoder(
        model,
        tokenize(tokenizer, documents, args.max_length),
        tokenizer.pad_token_id,
        get_device(),
    )
    log_probs = torch.log_softmax(torch.from_numpy(logits), -1).numpy()
    np.savez(
        os.path.join(args.output_dir, name),
        ids=scored.id.to_numpy(),
        classes=np.array(classes),
        log_probs=log_probs.astype(np.float16),
    )

    # Held-out training bugs are compared with their training label. Of the evaluation
    # bugs only dev counts, so that the test bugs stay unseen until the final evaluation.
    expected = scored.train_label.where(scored.train, scored.accepted_label)
    reported = (
        scored.split.isin(["train", "devA", "devB"])
        & expected.notna()
        & ~expected.str.startswith("Invalid Bugs::", na=False)
    ).to_numpy()
    correct = np.array(classes)[log_probs.argmax(1)] == expected.to_numpy()
    logger.info(
        "%s: scored %d bugs, top-1 accuracy %.1f%% on %d of them",
        name,
        len(scored),
        100 * correct[reported].mean() if reported.any() else float("nan"),
        reported.sum(),
    )


def train(args: argparse.Namespace) -> None:
    dataset = pd.read_parquet(args.dataset)
    training = dataset[dataset.train]
    if args.fold is not None:
        scored = training[training.fold == args.fold]
        training = training[training.fold != args.fold]
    else:
        scored = dataset[dataset.evaluate]

    classes = sorted(training.train_label.unique())
    documents = get_document(training, args.metadata).tolist()
    labels = training.train_label.tolist()

    # Extra examples only add text to components that already have bugs.
    if args.extra_examples:
        extra = pd.read_parquet(args.extra_examples)
        extra = extra[extra.label.isin(classes)]
        documents += extra.doc.tolist()
        labels += extra.label.tolist()
        logger.info("Added %d extra examples", len(extra))

    # Each component card is added as five training examples, and the head
    # starts from the card embeddings.
    cards = pd.DataFrame(columns=["label", "card"])
    if args.cards:
        cards = pd.read_parquet(args.cards)
        cards = cards[cards.label.isin(classes)]
        documents += cards.card.tolist() * 5
        labels += cards.label.tolist() * 5
        logger.info("Added %d component cards", len(cards))

    device = get_device()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    sequences = tokenize(tokenizer, documents, args.max_length)
    lengths = np.array([len(sequence) for sequence in sequences])
    class_index = {label: i for i, label in enumerate(classes)}
    targets = np.array([class_index[label] for label in labels])

    model = Classifier(args.model, len(classes)).to(device)
    if len(cards):
        card_sequences = tokenize(tokenizer, cards.card.tolist(), args.max_length)
        embeddings = run_encoder(
            model.embed, card_sequences, tokenizer.pad_token_id, device
        )
        with torch.no_grad():
            rows = torch.tensor([class_index[label] for label in cards.label])
            model.head.weight[rows] = torch.nn.functional.normalize(
                torch.from_numpy(embeddings), dim=-1
            ).to(device)
            model.head.bias.zero_()

    steps_per_epoch = math.ceil(len(sequences) / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1, step / WARMUP_STEPS) * max(0.0, 1 - step / total_steps),
    )
    logger.info(
        "Training %s on %d examples in %d components for %d steps",
        args.model,
        len(sequences),
        len(classes),
        total_steps,
    )

    model.train()
    step = 0
    average, averaged = None, 0
    for epoch in range(args.epochs):
        for batch_rows in get_batches(lengths, args.batch_size, rng):
            optimizer.zero_grad()
            for start in range(0, len(batch_rows), args.micro_batch_size):
                rows = batch_rows[start : start + args.micro_batch_size]
                batch = collate(
                    [sequences[i] for i in rows], tokenizer.pad_token_id, device
                )
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    logits = model(batch).float()
                loss = torch.nn.functional.cross_entropy(
                    logits,
                    torch.from_numpy(targets[rows]).to(device),
                    label_smoothing=args.label_smoothing,
                )
                (loss * len(rows) / len(batch_rows)).backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1
            # Uniform average of the weights over the last part of training.
            if (
                args.average_last
                and step >= (1 - args.average_last) * total_steps
                and step % AVERAGE_EVERY == 0
            ):
                state = {k: v.detach().float() for k, v in model.state_dict().items()}
                if average is None:
                    average, averaged = {k: v.clone() for k, v in state.items()}, 1
                else:
                    averaged += 1
                    for k, v in state.items():
                        average[k] += (v - average[k]) / averaged
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"The loss is {loss.item()} at step {step}")
            if step % 100 == 0:
                logger.info(
                    "Epoch %d, step %d/%d, loss %.3f",
                    epoch,
                    step,
                    total_steps,
                    loss.item(),
                )

    model.eval()
    model_dir = os.path.join(args.output_dir, "model")
    model.encoder.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    torch.save(
        {"head": model.head.state_dict(), "classes": classes},
        os.path.join(model_dir, "head.pt"),
    )

    if scored.empty:
        logger.info("No evaluation bugs to score")
        return

    score_bugs(model, tokenizer, scored, classes, args, "scores.npz")
    # The saved model is the final one; the averaged weights are only scored.
    if average is not None:
        logger.info("Averaged %d checkpoints", averaged)
        model.load_state_dict(
            {k: v.to(model.state_dict()[k].dtype) for k, v in average.items()}
        )
        score_bugs(model, tokenizer, scored, classes, args, "scores_avg.npz")


def score(args: argparse.Namespace) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    dataset = pd.read_parquet(args.dataset)
    saved = torch.load(
        os.path.join(args.model, "head.pt"), map_location="cpu", weights_only=True
    )
    model = Classifier(args.model, len(saved["classes"]))
    model.head.load_state_dict(saved["head"])
    score_bugs(
        model.to(get_device()).eval(),
        AutoTokenizer.from_pretrained(args.model),
        dataset[dataset.evaluate],
        saved["classes"],
        args,
        "scores.npz",
    )


def embed(args: argparse.Namespace) -> None:
    dataset = pd.read_parquet(args.dataset)
    bugs = dataset[dataset.train | dataset.evaluate]
    documents = (bugs.title + "\n\n" + bugs.comment0).tolist()

    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    encoder = AutoModel.from_pretrained(args.model).to(device).eval()
    embeddings = run_encoder(
        lambda batch: mean_pool(
            encoder(**batch).last_hidden_state, batch["attention_mask"]
        ),
        tokenize(tokenizer, documents, args.max_length),
        tokenizer.pad_token_id,
        device,
    )
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    np.savez(
        args.output, ids=bugs.id.to_numpy(), embeddings=embeddings.astype(np.float16)
    )
    logger.info("Embedded %d bugs with %s", len(bugs), args.model)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune a component classifier or embed bugs"
    )
    subparsers = parser.add_subparsers(required=True)

    train_parser = subparsers.add_parser(
        "train", help="Fine-tune a component classifier."
    )
    train_parser.set_defaults(func=train)
    train_parser.add_argument(
        "dataset", help="Dataset from component_routing_dataset.py."
    )
    train_parser.add_argument("output_dir", help="Where to save the model and scores.")
    train_parser.add_argument("--model", default="jhu-clsp/ettin-encoder-68m")
    train_parser.add_argument(
        "--fold", type=int, help="Hold out and score this fold of the training bugs."
    )
    train_parser.add_argument(
        "--extra-examples",
        help="Parquet file of extra training examples, with doc and label columns.",
    )
    train_parser.add_argument(
        "--cards",
        help="Parquet file of component descriptions, with label and card columns.",
    )
    train_parser.add_argument("--epochs", type=int, default=2)
    train_parser.add_argument("--label-smoothing", type=float, default=0.0)
    train_parser.add_argument(
        "--average-last",
        type=float,
        default=0.0,
        help="Also score a uniform average of the weights over this last fraction of the steps (scores_avg.npz).",
    )
    train_parser.add_argument("--lr", type=float, default=1e-4)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=16,
        help="Split batches into micro-batches to save memory.",
    )
    train_parser.add_argument("--max-length", type=int, default=512)
    train_parser.add_argument(
        "--metadata",
        action="store_true",
        help="Show the metadata the bug was filed with before its text.",
    )
    train_parser.add_argument("--seed", type=int, default=0)

    score_parser = subparsers.add_parser(
        "score", help="Score the evaluation bugs with a saved model."
    )
    score_parser.set_defaults(func=score)
    score_parser.add_argument(
        "dataset", help="Dataset from component_routing_dataset.py."
    )
    score_parser.add_argument("output_dir", help="Where to save the scores.")
    score_parser.add_argument(
        "--model", required=True, help="Model directory saved by train."
    )
    score_parser.add_argument("--max-length", type=int, default=512)
    score_parser.add_argument(
        "--metadata", action="store_true", help="As the model was trained."
    )

    embed_parser = subparsers.add_parser(
        "embed", help="Embed bugs for similarity search."
    )
    embed_parser.set_defaults(func=embed)
    embed_parser.add_argument(
        "dataset", help="Dataset from component_routing_dataset.py."
    )
    embed_parser.add_argument("output", help="Path of the .npz file to write.")
    embed_parser.add_argument(
        "--model", default="sentence-transformers/all-mpnet-base-v2"
    )
    embed_parser.add_argument("--max-length", type=int, default=384)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
