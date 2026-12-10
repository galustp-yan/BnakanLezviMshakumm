from gensim.models import Word2Vec

# Load the trained model
model = Word2Vec.load(
    "word2vec_output/armenian_word2vec.model"
)

# Find the 10 most similar words
word = "մեծ"

if word in model.wv:
    print(f"\nWords most similar to '{word}':")

    for neighbor, score in model.wv.most_similar(
        word,
        topn=10
    ):
        print(f"{neighbor:25s} {score:.4f}")
else:
    print(f"'{word}' is not in the vocabulary.")