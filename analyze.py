"""Explore semantic relationships and evaluate pretrained GloVe embeddings."""

import argparse
import json
from pathlib import Path

MODEL = "glove-wiki-gigaword-50"
QUERIES = ("doctor", "computer", "coffee")
PAIRS = (("car", "automobile"), ("coffee", "cup"), ("doctor", "hospital"), ("hot", "cold"))
BANK_WORDS = ("money", "loan", "finance", "river", "shore", "water")
OCCUPATIONS = ("nurse", "teacher", "engineer", "programmer", "scientist", "homemaker")
GROUPS = {
    "Medicine": ("doctor", "nurse", "hospital", "surgeon"),
    "Technology": ("computer", "software", "internet", "data"),
    "Beverages": ("coffee", "tea", "cup", "drink"),
}


def neighbors(rows):
    return [{"word": word, "cosine": float(score)} for word, score in rows]


def analyze(model, simlex_path):
    associations = []
    for occupation in OCCUPATIONS:
        woman = float(model.similarity(occupation, "woman"))
        man = float(model.similarity(occupation, "man"))
        associations.append({"occupation": occupation, "woman": woman, "man": man,
                             "woman_minus_man": woman - man})
    pearson, spearman, oov_percent = model.evaluate_word_pairs(str(simlex_path))
    return {
        "model": MODEL,
        "vocabulary_size": len(model.index_to_key),
        "dimensions": model.vector_size,
        "query_expansion": {word: neighbors(model.most_similar(word, topn=5))
                            for word in QUERIES},
        "pair_similarity": [{"left": a, "right": b, "cosine": float(model.similarity(a, b))}
                            for a, b in PAIRS],
        "capital_analogy": neighbors(model.most_similar(
            positive=["paris", "italy"], negative=["france"], topn=5
        )),
        "bank_similarity": {word: float(model.similarity("bank", word)) for word in BANK_WORDS},
        "occupation_associations": sorted(associations, key=lambda row: -row["woman_minus_man"]),
        "simlex_999": {"pearson": float(pearson[0]), "spearman": float(spearman[0]),
                       "oov_percent": float(oov_percent)},
    }


def plot(model, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    words = [word for group in GROUPS.values() for word in group]
    points = TSNE(n_components=2, perplexity=5, init="pca", learning_rate="auto",
                  random_state=42).fit_transform(model[words])
    fig, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    offset = 0
    for (name, group), marker in zip(GROUPS.items(), ("o", "s", "^"), strict=True):
        coordinates = points[offset:offset + len(group)]
        axis.scatter(*coordinates.T, label=name, marker=marker)
        for word, point in zip(group, coordinates, strict=True):
            axis.annotate(word, point, xytext=(4, 4), textcoords="offset points")
        offset += len(group)
    axis.set(title="Selected GloVe words in a 2D t-SNE projection",
             xlabel="t-SNE dimension 1", ylabel="t-SNE dimension 2")
    axis.legend()
    axis.margins(.18)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/run"))
    parser.add_argument("--skip-plot", action="store_true")
    args = parser.parse_args()
    import gensim.downloader as api
    from gensim.test.utils import datapath

    model = api.load(MODEL)
    report = analyze(model, datapath("simlex999.txt"))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if not args.skip_plot:
        plot(model, args.output / "projection.png")
