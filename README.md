# NLP Word Embeddings Project

**Project by Khalid**

Explore what static GloVe embeddings capture through query expansion, cosine similarity, vector analogies, and comparison with human judgments. The source experiment used 400,000 pretrained word vectors with 50 dimensions.

| Experiment | Result from the source run |
| --- | --- |
| Query expansion | **doctor** retrieved **nurse** and **physician** among its closest neighbors |
| Similarity and opposition | **hot / cold** scored **0.801**, higher than **car / automobile** at **0.696** |
| Capital analogy | **Paris − France + Italy** ranked **Rome** first at **0.847** |
| Multiple senses | **bank** scored **0.708** with **finance** and **0.414** with **river** |
| SimLex-999 | Pearson **0.292**, Spearman **0.263**, out-of-vocabulary **0.10%** |

Related words can be close in the vector space even when they are opposites. A static vector also combines evidence from different uses of the same word. The project checks six occupations against two gendered terms as an exploratory diagnostic. Those associations describe this embedding and cannot establish suitability for an occupation or demographic fairness.

## Run the analysis

Use Python 3.11 or 3.12. The first run downloads the pretrained vectors through Gensim.

```bash
python -m pip install -r requirements.txt
python analyze.py
```

The script writes metrics and a labeled t-SNE plot to `results/run/`. Use `--skip-plot` to generate metrics only. The projection is for visual exploration of 12 selected words. Distances between groups in the projection do not measure global semantic similarity.

The table is based on the [reported results](results/reported_metrics.json) from the supplied document. The code was checked offline with a test double; the pretrained model and SimLex-999 evaluation were not rerun during this build.

[GloVe project](https://nlp.stanford.edu/projects/glove/) · [SimLex-999](https://aclanthology.org/J15-4004/)
