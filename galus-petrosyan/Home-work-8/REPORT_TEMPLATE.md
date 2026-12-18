# GloVe vs Word2Vec vs FastText — Assignment Report

## 1. Objective
Train GloVe word embeddings on the Brown corpus and compare its behavior with the previously trained Word2Vec and FastText models.

## 2. Dataset and preprocessing
- Dataset: all sentences from the NLTK Brown corpus.
- Additional data: the same manually added test sentences from Groups 1–6 used in the previous assignment.
- Preprocessing: lowercase conversion, removal of non-alphabetic token characters, and sentence tokenization.
- GloVe parameters: vector size = 100; context window = 5; learning rate = 0.05; epochs = 10; minimum count = 1.

**Reproducibility note:** the exact Group 1–6 sentences must be copied into `extra_sentences.txt`. They were not included in the uploaded assignment PDFs.

## 3. Experiment 1 — OOV behavior
Test words: `teachable`, `unteacher`, `supercomputer`, `miscomputation`, `unnaturally`.

Insert the actual output from `results/glove_results.txt`.

Expected interpretation: standard GloVe does not build a vector from character n-grams. A word absent from the training vocabulary therefore has no vector. FastText differs because it represents words using character n-gram vectors.

## 4. Experiment 2 — Rare-word similarity
Pairs:
- (unteachable, teacher)
- (recomputation, computation)
- (unnaturalness, natural)

Insert the cosine similarity values or the reported missing-vocabulary status.

Cosine similarity is calculated as:

\[
\operatorname{cos}(u,v)=\frac{u\cdot v}{\|u\|\|v\|}
\]

## 5. Experiment 3 — Morphological relationships
Report the top five nearest words for:
- `teaching`
- `computation`

Insert the actual nearest-neighbor output.

## 6. Experiment 4 — Morphological analogies
Tasks:
- `teacher : teaching = computer : ?`
- `natural : naturally = quick : ?`

The script uses vector arithmetic:

\[
v_{answer}=v_{teaching}-v_{teacher}+v_{computer}
\]

and

\[
v_{answer}=v_{naturally}-v_{natural}+v_{quick}
\]

Insert the top five predictions for each task.

## 7. Comparison with Word2Vec and FastText
Use the previous assignment's actual Word2Vec and FastText outputs. Do not infer numerical values from the GloVe run.

| Criterion | Word2Vec | FastText | GloVe |
|---|---|---|---|
| Training principle | Predictive model using local context | Predictive model with character n-grams | Count-based global co-occurrence statistics |
| OOV words | No vector for unseen vocabulary items | Can compose a vector from subword n-grams | No vector for unseen vocabulary items |
| Rare words | Often weaker when occurrences are few | Can benefit from shared n-grams | Depends on co-occurrence evidence |
| Morphology | No explicit subword representation | Explicitly models character n-grams | No explicit character n-gram representation |
| Analogies | Evaluate using learned vectors | Evaluate using learned vectors | Evaluate using learned vectors |

## 8. Conclusion
GloVe learns dense word representations from global word-word co-occurrence statistics. It is useful for semantic and syntactic relationships and can perform analogy tasks. However, standard GloVe is vocabulary-based and does not generate vectors for unseen words. FastText has an advantage for OOV and morphologically related forms because it uses character n-grams. The final conclusion should be updated using the measured outputs from all three models.
