"""Part 3: Classify new documents with the trained LDA model."""
import json
import os

from gensim import corpora
from gensim.models import LdaModel
from gensim.parsing.preprocessing import STOPWORDS
from gensim.utils import simple_preprocess

MODEL_DIR = "models"

SAMPLES = [
    "The new graphics card delivers amazing performance for gaming. The GPU can handle 4K resolution easily with ray tracing enabled. Gamers will love the improved frame rates.",
    "Scientists discovered a new exoplanet orbiting a distant star in the habitable zone. The research team published their findings in Nature journal. This discovery could provide insights into planetary formation.",
    "The basketball team won the championship after an incredible final game. The players celebrated with fans in the stadium. It was the team's first title in twenty years.",
    "Congress passed a new bill regarding healthcare reform. The president is expected to sign the legislation next week. The policy will affect millions of citizens across the country.",
    "I love cooking Italian food at home. Pasta carbonara and margherita pizza are my favorite dishes to make. Fresh ingredients make all the difference in authentic recipes.",
]


def preprocess(text):
    """Same preprocessing as training."""
    tokens = simple_preprocess(text, deacc=True, min_len=3)
    return [t for t in tokens if t not in STOPWORDS and len(t) >= 3]


def load_resources():
    lda = LdaModel.load(os.path.join(MODEL_DIR, "lda_model"))
    dictionary = corpora.Dictionary.load(os.path.join(MODEL_DIR, "dictionary.dict"))
    labels_path = os.path.join(MODEL_DIR, "topic_labels.json")
    labels = {}
    if os.path.exists(labels_path):
        with open(labels_path, encoding="utf-8") as f:
            labels = json.load(f)
    return lda, dictionary, labels


def topic_name(labels, topic_id):
    return labels.get(str(topic_id), f"Topic {topic_id}")


def classify_document(text, lda, dictionary, top_n=3):
    """Return the top_n (topic_id, probability) pairs for a document."""
    bow = dictionary.doc2bow(preprocess(text))
    if not bow:  # no known words -> nothing to infer
        return []
    dist = lda.get_document_topics(bow, minimum_probability=0.0)
    return sorted(dist, key=lambda x: x[1], reverse=True)[:top_n]


def show_topic_summary(lda, labels):
    print("=" * 70)
    print("LOADED TOPICS")
    print("=" * 70)
    for t in range(lda.num_topics):
        words = ", ".join(w for w, _ in lda.show_topic(t, topn=5))
        print(f"Topic {t}: {topic_name(labels, t):<25} [{words}]")


def display_classification(text, lda, dictionary, labels):
    preview = text if len(text) <= 100 else text[:100] + "..."
    print(f"\nDocument: {preview}")
    results = classify_document(text, lda, dictionary)
    if not results:
        print("  No recognizable words in the vocabulary; cannot classify.")
        return
    print("Top topics:")
    for rank, (tid, prob) in enumerate(results, 1):
        words = ", ".join(w for w, _ in lda.show_topic(tid, topn=5))
        print(f"  {rank}. {topic_name(labels, tid)} (Topic {tid}) - {prob:.2%}")
        print(f"     Top words: {words}")


def main():
    lda, dictionary, labels = load_resources()
    show_topic_summary(lda, labels)

    print("\n" + "=" * 70)
    print("EXAMPLE CLASSIFICATIONS")
    print("=" * 70)
    for i, text in enumerate(SAMPLES, 1):
        print(f"\n--- Sample {i} ---", end="")
        display_classification(text, lda, dictionary, labels)


if __name__ == "__main__":
    main()
