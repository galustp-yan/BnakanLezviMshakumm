
#!/usr/bin/env python3
"""
Armenian Word2Vec (Skip-gram + Negative Sampling)

Assignment settings:
    architecture: Skip-gram
    vector_size: 300
    window: 5
    negative: 15
    epochs: 20
    min_count: 5

Usage:
    python armenian_word2vec.py --corpus "ilur-news-corpus (1).7z"

Install dependencies:
    pip install gensim py7zr numpy scipy
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import unicodedata

from collections import Counter
from pathlib import Path
from typing import Iterable

try:
    from gensim.models import Word2Vec
except ImportError as exc:
    raise SystemExit(
        "Gensim is not installed. Run: pip install gensim"
    ) from exc


# ---------------------------------------------------------
# Assignment parameters
# ---------------------------------------------------------

VECTOR_SIZE = 300
WINDOW_SIZE = 5
NEGATIVE_SAMPLES = 15
EPOCHS = 20
MIN_WORD_FREQUENCY = 5

WORKERS = max(1, (os.cpu_count() or 2) - 1)
SEED = 42


# ---------------------------------------------------------
# Armenian text processing
# ---------------------------------------------------------

ARMENIAN_LETTERS = r"\u0531-\u0556\u0561-\u0587"

WORD_PATTERN = re.compile(
    rf"[{ARMENIAN_LETTERS}]+(?:['’՚][{ARMENIAN_LETTERS}]+)*",
    flags=re.UNICODE,
)

SENTENCE_SPLIT_PATTERN = re.compile(
    r"(?<=[.!?։…])\s+|\n+"
)


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


# ---------------------------------------------------------
# Archive extraction
# ---------------------------------------------------------

def extract_7z(
    archive_path: Path,
    extraction_dir: Path
) -> Path:

    """Extract a .7z archive using py7zr or 7-Zip."""

    extraction_dir.mkdir(parents=True, exist_ok=True)

    try:
        import py7zr

        with py7zr.SevenZipFile(
            archive_path,
            mode="r"
        ) as archive:
            archive.extractall(path=extraction_dir)

        logging.info(
            "Archive extracted with py7zr into: %s",
            extraction_dir
        )

        return extraction_dir

    except ImportError:
        logging.info(
            "py7zr not found; checking for 7z executable."
        )

    except Exception as exc:
        logging.warning(
            "py7zr extraction failed: %s",
            exc
        )

    executable = next(
        (
            shutil.which(name)
            for name in ("7z", "7zz", "7za")
            if shutil.which(name)
        ),
        None
    )

    if executable:
        result = subprocess.run(
            [
                executable,
                "x",
                str(archive_path),
                f"-o{extraction_dir}",
                "-y",
            ],
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(
                "7z extraction failed:\n"
                + (result.stderr or result.stdout)
            )

        logging.info(
            "Archive extracted with %s into: %s",
            executable,
            extraction_dir
        )

        return extraction_dir

    raise RuntimeError(
        "Cannot extract the .7z archive. Install py7zr "
        "using: pip install py7zr"
    )


# ---------------------------------------------------------
# Find corpus files
# ---------------------------------------------------------

def find_text_files(
    corpus_path: Path,
    work_dir: Path
) -> list[Path]:

    """Accept an extracted directory or a .7z archive."""

    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus path does not exist: {corpus_path}"
        )

    if (
        corpus_path.is_file()
        and corpus_path.suffix.lower() == ".7z"
    ):
        root = extract_7z(
            corpus_path,
            work_dir / "extracted_corpus"
        )

    elif corpus_path.is_dir():
        root = corpus_path

    else:
        raise ValueError(
            "The corpus must be a directory or a .7z archive."
        )

    files = sorted(
        p for p in root.rglob("*.txt")
        if p.is_file() and p.stat().st_size > 0
    )

    if not files:
        raise RuntimeError(
            f"No non-empty .txt files were found under: {root}"
        )

    return files


# ---------------------------------------------------------
# Read and normalize text
# ---------------------------------------------------------

def read_text_file(path: Path) -> str:

    """Read UTF-8 text and tolerate malformed bytes."""

    return path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )


def normalize_text(text: str) -> str:

    """Normalize Armenian Unicode text."""

    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u00a0", " ")

    text = re.sub(r"\d+", " ", text)

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b",
        " ",
        text
    )

    text = re.sub(
        rf"[^{ARMENIAN_LETTERS}\s.!?։…՝՛՜՞՚’'-]",
        " ",
        text,
        flags=re.UNICODE
    )

    text = re.sub(
        r"[ \t\r\f\v]+",
        " ",
        text
    )

    return text.strip()


# ---------------------------------------------------------
# Sentence tokenization
# ---------------------------------------------------------

def tokenize_sentences(text: str) -> list[list[str]]:

    """Split text into sentences and tokenize Armenian words."""

    normalized = normalize_text(text)

    if not normalized:
        return []

    sentences = []

    for sentence in SENTENCE_SPLIT_PATTERN.split(normalized):

        tokens = [
            match.group(0).lower()
            for match in WORD_PATTERN.finditer(sentence)
        ]

        if tokens:
            sentences.append(tokens)

    return sentences


# ---------------------------------------------------------
# Load corpus
# ---------------------------------------------------------

def load_corpus(
    files: Iterable[Path]
) -> tuple[list[list[str]], Counter[str]]:

    """Read all files and calculate word frequencies."""

    all_sentences = []
    frequencies = Counter()

    file_list = list(files)

    for index, path in enumerate(file_list, start=1):

        text = read_text_file(path)
        sentences = tokenize_sentences(text)

        all_sentences.extend(sentences)

        for sentence in sentences:
            frequencies.update(sentence)

        if index % 500 == 0 or index == len(file_list):
            logging.info(
                "Read %d/%d files | sentences: %d | unique words: %d",
                index,
                len(file_list),
                len(all_sentences),
                len(frequencies)
            )

    return all_sentences, frequencies


# ---------------------------------------------------------
# Remove rare words
# ---------------------------------------------------------

def remove_rare_words(
    sentences: list[list[str]],
    frequencies: Counter[str],
    min_count: int
) -> tuple[list[list[str]], Counter[str]]:

    """Remove words occurring fewer than min_count times."""

    allowed = {
        word
        for word, count in frequencies.items()
        if count >= min_count
    }

    filtered = [
        [word for word in sentence if word in allowed]
        for sentence in sentences
    ]

    filtered = [
        sentence
        for sentence in filtered
        if sentence
    ]

    filtered_frequencies = Counter(
        word
        for sentence in filtered
        for word in sentence
    )

    return filtered, filtered_frequencies


# ---------------------------------------------------------
# Save training report
# ---------------------------------------------------------

def save_vocabulary_report(
    output_dir: Path,
    raw_sentences: list[list[str]],
    filtered_sentences: list[list[str]],
    raw_frequencies: Counter[str],
    filtered_frequencies: Counter[str],
    file_count: int,
    min_count: int
) -> None:

    report = {
        "source_files": file_count,
        "sentences_before_filtering": len(raw_sentences),
        "sentences_after_filtering": len(filtered_sentences),
        "tokens_before_filtering": sum(raw_frequencies.values()),
        "tokens_after_filtering": sum(filtered_frequencies.values()),
        "vocabulary_before_filtering": len(raw_frequencies),
        "vocabulary_after_filtering": len(filtered_frequencies),
        "minimum_word_frequency": min_count,
        "most_common_words": filtered_frequencies.most_common(30),
    }

    report_path = output_dir / "training_report.json"

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    logging.info(
        "Training report saved: %s",
        report_path
    )


# ---------------------------------------------------------
# Train Word2Vec
# ---------------------------------------------------------

def train_model(
    sentences: list[list[str]],
    output_dir: Path,
    min_count: int
) -> Word2Vec:

    """Train Skip-gram Word2Vec with negative sampling."""

    logging.info("Starting Word2Vec training...")

    model = Word2Vec(
        vector_size=VECTOR_SIZE,
        window=WINDOW_SIZE,
        min_count=min_count,
        workers=WORKERS,
        sg=1,
        negative=NEGATIVE_SAMPLES,
        hs=0,
        sample=1e-3,
        seed=SEED,
        sorted_vocab=1,
    )

    model.build_vocab(sentences)

    logging.info(
        "Vocabulary size: %d",
        len(model.wv)
    )

    model.train(
        sentences,
        total_examples=model.corpus_count,
        epochs=EPOCHS
    )

    model_path = output_dir / "armenian_word2vec.model"
    vectors_path = output_dir / "armenian_word_vectors.kv"
    text_vectors_path = output_dir / "armenian_word_vectors.txt"

    model.save(str(model_path))
    model.wv.save(str(vectors_path))

    model.wv.save_word2vec_format(
        str(text_vectors_path),
        binary=False
    )

    logging.info("Model saved: %s", model_path)
    logging.info("Word vectors saved: %s", vectors_path)
    logging.info("Text vectors saved: %s", text_vectors_path)

    return model


# ---------------------------------------------------------
# Interactive examples
# ---------------------------------------------------------

def interactive_examples(model: Word2Vec) -> None:

    """Print nearest Armenian word neighbors."""

    print("\n--- Example similar Armenian words ---")

    examples = [
        "Հայաստան",
        "տնտեսություն",
        "քաղաքականություն",
        "մարզիկ",
    ]

    for word in examples:

        if word in model.wv:

            print(f"\n{word}:")

            for neighbor, score in model.wv.most_similar(
                word,
                topn=5
            ):
                print(f"  {neighbor:25s} {score:.4f}")

        else:
            print(f"\n{word}: not in vocabulary")


# ---------------------------------------------------------
# Main function
# ---------------------------------------------------------

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Train an Armenian Skip-gram Word2Vec model."
    )

    parser.add_argument(
        "--corpus",
        type=Path,
        required=True,
        help="Path to the .7z archive or extracted corpus directory.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("word2vec_output"),
        help="Directory for the trained model and reports.",
    )

    parser.add_argument(
        "--min-count",
        type=int,
        default=MIN_WORD_FREQUENCY,
        help="Minimum word frequency (default: 5).",
    )

    args = parser.parse_args()

    if args.min_count < 1:
        parser.error("--min-count must be at least 1")

    setup_logging()

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    logging.info("=" * 60)
    logging.info("ARMENIAN WORD2VEC TRAINING")
    logging.info("=" * 60)

    logging.info("Vector size: %d", VECTOR_SIZE)
    logging.info("Window size: %d", WINDOW_SIZE)
    logging.info("Negative samples: %d", NEGATIVE_SAMPLES)
    logging.info("Epochs: %d", EPOCHS)
    logging.info("Minimum word frequency: %d", args.min_count)
    logging.info("Workers: %d", WORKERS)

    # Find corpus files.
    logging.info("Finding corpus text files...")

    text_files = find_text_files(
        args.corpus,
        args.output
    )

    logging.info(
        "Found %d text files.",
        len(text_files)
    )

    # Read and preprocess corpus.
    logging.info("Preprocessing Armenian news text...")

    sentences, raw_frequencies = load_corpus(text_files)

    if not sentences:
        raise RuntimeError(
            "No Armenian word tokens were found. "
            "Check corpus encoding and content."
        )

    # Remove rare words.
    logging.info(
        "Removing words occurring fewer than %d times...",
        args.min_count
    )

    filtered_sentences, filtered_frequencies = remove_rare_words(
        sentences,
        raw_frequencies,
        args.min_count
    )

    if not filtered_sentences:
        raise RuntimeError(
            "No sentences remain after rare-word filtering. "
            "Check the corpus or lower --min-count."
        )

    logging.info(
        "After filtering: %d sentences, %d unique words, %d tokens.",
        len(filtered_sentences),
        len(filtered_frequencies),
        sum(filtered_frequencies.values())
    )

    # Save vocabulary report.
    save_vocabulary_report(
        args.output,
        sentences,
        filtered_sentences,
        raw_frequencies,
        filtered_frequencies,
        len(text_files),
        args.min_count
    )

    # Train model.
    model = train_model(
        filtered_sentences,
        args.output,
        args.min_count
    )

    # Display examples.
    interactive_examples(model)

    # Final statistics.
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Source files:       {len(text_files)}")
    print(f"Sentences:          {len(filtered_sentences)}")
    print(f"Vocabulary size:    {len(model.wv)}")
    print(f"Vector dimensions:  {VECTOR_SIZE}")
    print(f"Training epochs:    {EPOCHS}")
    print(f"Window size:        {WINDOW_SIZE}")
    print(f"Negative samples:   {NEGATIVE_SAMPLES}")
    print(f"Minimum frequency:  {args.min_count}")

    print("\nSaved files:")

    print(
        f"Model:        {args.output / 'armenian_word2vec.model'}"
    )

    print(
        f"Word vectors: {args.output / 'armenian_word_vectors.kv'}"
    )

    print(
        f"Text vectors: {args.output / 'armenian_word_vectors.txt'}"
    )

    print(
        f"Report:       {args.output / 'training_report.json'}"
    )

    print("\nAll tasks completed successfully!")


# ---------------------------------------------------------
# Program entry point
# ---------------------------------------------------------

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")

    except Exception as exc:
        logging.exception(
            "An error occurred: %s",
            exc
        )
        sys.exit(1)
