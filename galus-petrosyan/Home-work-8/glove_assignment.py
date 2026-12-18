"""
GloVe vs Word2Vec vs FastText — Brown Corpus assignment
Trains GloVe on the NLTK Brown corpus plus optional manually-added sentences,
then runs the four experiments required by GloVe_Task_Assignment.pdf.

Run:
    python glove_assignment.py
Optional:
    python glove_assignment.py --extra-sentences extra_sentences.txt

Notes:
- Uses glove_python_binary (or glove_python), as required by the assignment.
- GloVe is a word-level model: it cannot create vectors for words outside its
  trained vocabulary.
- Exact Group 1–6 sentences from the previous assignment were not included in
  the uploaded files. Add them to extra_sentences.txt, one sentence per line.
"""

import argparse
import os
import re
import sys
import json
from pathlib import Path

import nltk
from nltk.corpus import brown

try:
    from glove import Corpus, Glove
except ImportError as exc:
    raise SystemExit(
        "Could not import glove. Install glove-python-binary (or glove-python). "
        "On some Python versions this legacy package may require Python 3.10/3.11.\n"
        f"Original error: {exc}"
    )

import numpy as np


VECTOR_SIZE = 100
WINDOW = 5
EPOCHS = 10
LEARNING_RATE = 0.05
MIN_COUNT = 1
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")


def clean_token(token):
    """Lowercase and keep alphabetic tokens plus internal apostrophes."""
    token = token.lower()
    token = re.sub(r"[^a-z']", "", token)
    return token.strip("'")


def prepare_sentences(extra_path=None):
    # Download the corpus only if it is not already installed.
    try:
        raw_sentences = brown.sents()
    except LookupError:
        nltk.download("brown")
        raw_sentences = brown.sents()

    sentences = []
    for sent in raw_sentences:
        tokens = [clean_token(t) for t in sent]
        tokens = [t for t in tokens if t]
        if tokens:
            sentences.append(tokens)

    if extra_path:
        p = Path(extra_path)
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                tokens = [clean_token(t) for t in nltk.word_tokenize(line)]
                tokens = [t for t in tokens if t]
                if tokens:
                    sentences.append(tokens)
        else:
            print(f"WARNING: {extra_path} not found; no extra sentences added.")

    return sentences


def train_glove(sentences):
    print(f"Preparing GloVe corpus from {len(sentences):,} sentences...")
    corpus = Corpus()
    corpus.fit(sentences, window=WINDOW)

    print("Training GloVe...")
    model = Glove(no_components=VECTOR_SIZE, learning_rate=LEARNING_RATE)
    model.fit(corpus.matrix, epochs=EPOCHS, no_threads=4, verbose=True)
    model.add_dictionary(corpus.dictionary)

    MODEL_DIR.mkdir(exist_ok=True)
    model_path = MODEL_DIR / "brown_glove.model"
    model.save(str(model_path))

    # Save a plain-text vector file as well, for inspection/reuse.
    vectors_path = MODEL_DIR / "brown_glove_vectors.txt"
    with vectors_path.open("w", encoding="utf-8") as f:
        f.write(f"{len(model.dictionary)} {VECTOR_SIZE}\n")
        for word, idx in model.dictionary.items():
            vec = model.word_vectors[idx]
            f.write(word + " " + " ".join(f"{x:.8f}" for x in vec) + "\n")

    print(f"Saved model: {model_path}")
    print(f"Saved vectors: {vectors_path}")
    return model


def get_vector(model, word):
    word = word.lower()
    idx = model.dictionary.get(word)
    if idx is None:
        return None
    return model.word_vectors[idx]


def cosine_similarity(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def most_similar(model, word, topn=5):
    vec = get_vector(model, word)
    if vec is None:
        return []
    scores = []
    for candidate, idx in model.dictionary.items():
        if candidate == word:
            continue
        score = cosine_similarity(vec, model.word_vectors[idx])
        scores.append((candidate, score))
    return sorted(scores, key=lambda x: x[1], reverse=True)[:topn]


def analogy(model, a, b, c, topn=5):
    """Solve a:b = c:? using vector(b) - vector(a) + vector(c)."""
    va, vb, vc = (get_vector(model, w) for w in (a, b, c))
    if any(v is None for v in (va, vb, vc)):
        missing = [w for w in (a, b, c) if get_vector(model, w) is None]
        return {"missing": missing, "results": []}
    target = vb - va + vc
    scores = []
    excluded = {a, b, c}
    for word, idx in model.dictionary.items():
        if word in excluded:
            continue
        scores.append((word, cosine_similarity(target, model.word_vectors[idx])))
    return {"missing": [], "results": sorted(scores, key=lambda x: x[1], reverse=True)[:topn]}


def run_experiments(model):
    RESULTS_DIR.mkdir(exist_ok=True)
    out = []

    # Experiment 1: OOV behavior
    oov_words = ["teachable", "unteacher", "supercomputer",
                 "miscomputation", "unnaturally"]
    out.append("EXPERIMENT 1 — OOV BEHAVIOR")
    for word in oov_words:
        available = get_vector(model, word) is not None
        out.append(f"{word}: {'VECTOR AVAILABLE' if available else 'OOV — NO VECTOR'}")
    out.append(
        "Interpretation: standard GloVe stores vectors for words observed in its "
        "training vocabulary. Unlike FastText, it does not compose vectors from "
        "character n-grams for unseen words."
    )

    # Experiment 2: Rare word similarities
    pairs = [("unteachable", "teacher"),
             ("recomputation", "computation"),
             ("unnaturalness", "natural")]
    out.append("\nEXPERIMENT 2 — RARE WORD SIMILARITY")
    for w1, w2 in pairs:
        v1, v2 = get_vector(model, w1), get_vector(model, w2)
        if v1 is None or v2 is None:
            missing = [w for w, v in ((w1, v1), (w2, v2)) if v is None]
            out.append(f"{w1} vs {w2}: NOT COMPUTED; missing vocabulary item(s): {', '.join(missing)}")
        else:
            out.append(f"{w1} vs {w2}: cosine similarity = {cosine_similarity(v1, v2):.6f}")

    # Experiment 3: Morphological relationships
    out.append("\nEXPERIMENT 3 — MORPHOLOGICAL RELATIONSHIPS")
    for word in ("teaching", "computation"):
        if get_vector(model, word) is None:
            out.append(f"Top 5 for {word}: word is not in vocabulary.")
        else:
            neighbors = most_similar(model, word, 5)
            out.append(f"Top 5 words similar to {word}:")
            out.extend([f"  {i}. {w}: {s:.6f}" for i, (w, s) in enumerate(neighbors, 1)])

    # Experiment 4: Morphological analogies
    out.append("\nEXPERIMENT 4 — MORPHOLOGICAL ANALOGIES")
    tasks = [
        ("teacher : teaching = computer : ?", "teacher", "teaching", "computer"),
        ("natural : naturally = quick : ?", "natural", "naturally", "quick"),
    ]
    for label, a, b, c in tasks:
        result = analogy(model, a, b, c)
        out.append(label)
        if result["missing"]:
            out.append("  Cannot calculate; missing: " + ", ".join(result["missing"]))
        else:
            out.extend([f"  {i}. {w}: {s:.6f}"
                        for i, (w, s) in enumerate(result["results"], 1)])

    text = "\n".join(out)
    (RESULTS_DIR / "glove_results.txt").write_text(text, encoding="utf-8")
    (RESULTS_DIR / "glove_results.json").write_text(
        json.dumps({"results_text": text}, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print("\n" + text)
    print(f"\nResults saved in {RESULTS_DIR}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra-sentences", default="extra_sentences.txt",
                        help="Text file containing previous assignment's Groups 1–6 sentences, one per line.")
    args = parser.parse_args()

    sentences = prepare_sentences(args.extra_sentences)
    if not sentences:
        raise SystemExit("No sentences found. Check the Brown corpus installation.")
    model = train_glove(sentences)
    run_experiments(model)


if __name__ == "__main__":
    main()
