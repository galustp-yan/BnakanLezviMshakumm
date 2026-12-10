"""Part 1: Train an LDA topic model on the first 1000 20 Newsgroups documents."""
import os

from gensim import corpora
from gensim.models import LdaModel
from gensim.parsing.preprocessing import STOPWORDS
from gensim.utils import simple_preprocess
from sklearn.datasets import fetch_20newsgroups

MODEL_DIR = "models"
NUM_TOPICS = 10
PASSES = 15
NUM_DOCS = 1000


def preprocess(text):
    """Tokenize, lowercase, drop stopwords, keep words with >= 3 characters."""
    tokens = simple_preprocess(text, deacc=True, min_len=3)  # tokenizes + lowercases
    return [t for t in tokens if t not in STOPWORDS and len(t) >= 3]


def main():
    # 1. Load data (first 1000 training docs, no headers/footers/quotes)
    data = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
    documents = data.data[:NUM_DOCS]
    print(f"Loaded {len(documents)} documents")

    # 2. Preprocess
    texts = [preprocess(doc) for doc in documents]

    # 3. Dictionary + filtering (rare: <5 docs, common: >50% of docs)
    dictionary = corpora.Dictionary(texts)
    print(f"Vocabulary before filtering: {len(dictionary)}")
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    print(f"Vocabulary after filtering:  {len(dictionary)}")

    # 4. Bag-of-Words corpus
    corpus = [dictionary.doc2bow(t) for t in texts]

    # 5. Train LDA
    lda = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=NUM_TOPICS,
        passes=PASSES,
        alpha="auto",
        eta="auto",
        random_state=42,
    )

    # 6. Save
    os.makedirs(MODEL_DIR, exist_ok=True)
    lda.save(os.path.join(MODEL_DIR, "lda_model"))
    dictionary.save(os.path.join(MODEL_DIR, "dictionary.dict"))
    print(f"Saved model and dictionary to '{MODEL_DIR}/'")

    # 7. Print topics
    print("\nDiscovered topics (top 15 words):")
    for topic_id in range(NUM_TOPICS):
        words = [w for w, _ in lda.show_topic(topic_id, topn=15)]
        print(f"Topic {topic_id}: {', '.join(words)}")


if __name__ == "__main__":
    main()
