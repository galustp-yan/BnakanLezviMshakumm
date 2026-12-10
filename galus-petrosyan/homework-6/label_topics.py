"""Part 2: Interactively assign human-readable names to the discovered topics."""
import json
import os

from gensim import corpora
from gensim.models import LdaModel

MODEL_DIR = "models"
LABELS_FILE = os.path.join(MODEL_DIR, "topic_labels.json")


def main():
    lda = LdaModel.load(os.path.join(MODEL_DIR, "lda_model"))
    corpora.Dictionary.load(os.path.join(MODEL_DIR, "dictionary.dict"))  # loaded per spec
    n = lda.num_topics

    print("=" * 70)
    print("DISCOVERED TOPICS (top 20 words)")
    print("=" * 70)
    for t in range(n):
        print(f"\nTopic {t}:")
        for word, prob in lda.show_topic(t, topn=20):
            print(f"  {word:<18} {prob:.4f}")

    print("\n" + "=" * 70)
    print("NAME THE TOPICS (press Enter to keep the default name)")
    print("=" * 70)
    labels = {}
    for t in range(n):
        top = ", ".join(w for w, _ in lda.show_topic(t, topn=8))
        print(f"\nTopic {t}: {top}")
        name = input(f"Name for Topic {t}: ").strip()
        labels[str(t)] = name if name else f"Topic {t}"

    with open(LABELS_FILE, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    print(f"\nSaved labels to {LABELS_FILE}")

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    for t in range(n):
        top = ", ".join(w for w, _ in lda.show_topic(t, topn=5))
        print(f"Topic {t}: {labels[str(t)]:<25} [{top}]")


if __name__ == "__main__":
    main()
