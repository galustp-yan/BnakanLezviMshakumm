import math

vectors = {
    'king': [0.9, 0.8],
    'queen': [0.9, 0.2],
    'man': [0.5, 0.9],
    'woman': [0.5, 0.3],
    'apple': [-0.7, 0.1],
}


def cosine_similarity(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def most_similar(word, k):
    if word not in vectors:
        raise KeyError(f"Word '{word}' not found in vectors.")

    target = vectors[word]
    scores = []

    for candidate, vec in vectors.items():
        if candidate == word:  # բացառում ենք մուտքային բառը
            continue
        sim = cosine_similarity(target, vec)
        scores.append((candidate, round(sim, 2)))

    scores.sort(key=lambda item: item[1], reverse=True)
    return scores[:k]


def analogy(a, b, c):
    for w in (a, b, c):
        if w not in vectors:
            raise KeyError(f"Word '{w}' not found in vectors.")

    # a : b = c : ?  =>  b - a + c
    target_vec = [
        vb - va + vc
        for va, vb, vc in zip(vectors[a], vectors[b], vectors[c])
    ]

    excluded = {a, b, c}  # բացառում ենք մուտքային բառերը
    best_word = None
    best_score = float("-inf")

    for candidate, vec in vectors.items():
        if candidate in excluded:
            continue
        sim = cosine_similarity(target_vec, vec)
        if sim > best_score:
            best_score = sim
            best_word = candidate

    return best_word


if __name__ == "__main__":
    print(most_similar('king', 2))
    print(analogy('man', 'king', 'woman'))
