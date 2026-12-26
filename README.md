# MMSiR: Multimodal music retrieval (MMSR 2026)

Retrieval systems and evaluation on Music4All-Onion: random baseline, unimodal (lyrics, audio, video), NN-based and early/late fusion.
Main RQ plus RQ1*: how different relevance definitions change the accuracy metrics.

## Setup

```
pip install -r requirements.txt
```

Download the course data (same links as in the slides) and keep its folders as they are under `data/` (gitignored):

- [retrieval](https://cloud.cp.jku.at/index.php/s/TCdziGkxCL3CDHD): 4,148 tracks, the dataset for all retrieval systems and evaluation
- [binary_classification](https://cloud.cp.jku.at/index.php/s/ZwY8eWLHr5yzN8S): 1,000 other tracks, training data for the neural network
- [NN_pretrained_models_and_features](https://cloud.cp.jku.at/index.php/s/TAr8mJeW8ienXHa): pre-trained two-branch models + 128-d embeddings of the retrieval tracks

```
data/
  retrieval/
  binary_classification/
  NN_pretrained_models_and_features/
```

`data/` is found relative to the repository, so code also works from notebooks in a subfolder.

NN systems `nn_lyrics`, `nn_audio`, `nn_video` use the same-modality models (e.g. `vgg19_vgg19_padding`). Embeddings of the cross-modal models: `nn_feature_path(f1, f2, branch)` in `src/mmsr/data.py`.

Scripts read `data/retrieval` by default (`--data-dir` to change it). Feature files: lyrics = `id_lyrics_bert_mmsr.tsv`, audio = `id_mfcc_bow_mmsr.tsv`, video = `id_vgg19_mmsr.tsv`. Genres for relevance: `id_genres_mmsr.tsv`.

## Run

```
python scripts/run_retrieval.py              # saves results/<system>.npz (top-200 per query)
python scripts/evaluate.py --k 10 20 50      # saves results/metrics/*.csv and results/summary.csv
python scripts/search.py --song "Chasing Ghosts" --system audio --k 10   # similar songs for one song, needs run_retrieval.py first
pytest
```

## Shared contract

- **Track order**: `load_tracks()` returns tracks sorted by id. Every feature matrix and every results file uses this row order; indices in results are row positions in it.
- **Features**: `load_features(name, ids)` returns an `(n_tracks, dim)` float32 matrix. New feature sets (NN embeddings, fused features) are added to `FEATURE_FILES` in `src/mmsr/data.py` or built in code as a matrix in the same order.
- **Retrieval**: `cosine_topk(features, n)` returns `(indices, scores)`, each `(n_tracks, n)`, the query itself excluded. Late fusion produces the same shape and saves through `save_results()`.
- **Results**: `results/<system>.npz` with `indices`, `scores`, `ids`. The file name is the system name used in all tables.
- **Relevance**: `src/mmsr/relevance.py` maps the genre matrix to an `(n_tracks, n_tracks)` gain matrix per definition (`shared1`, `shared2`, `jaccard_thr`, `jaccard_graded`, `idf`).
- **Metrics**: `evaluate(indices, gains, popularity, k)` returns one row per query: precision, recall, mrr, ndcg, pop, n_relevant. Coverage@k is per system (`coverage_at_k`).

## Workflow

- Work on your own branch and merge into `main` through a pull request.
- Never commit `data/` or `results/`: everyone downloads the data and runs the scripts themselves.
- A new system only needs to save `results/<system>.npz` through `save_results()`; `evaluate.py` then picks it up automatically.
- Run `pytest` before opening a pull request.

## Layout

```
src/mmsr/      data.py, retrieval.py, relevance.py, metrics.py
scripts/       run_retrieval.py, evaluate.py, search.py
tests/         unit tests on hand-made examples
```
