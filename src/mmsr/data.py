import ast
from pathlib import Path

import numpy as np
import pandas as pd

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"
RETRIEVAL_DIR = DATA_ROOT / "retrieval"
BINARY_CLASSIFICATION_DIR = DATA_ROOT / "binary_classification"
NN_DIR = DATA_ROOT / "NN_pretrained_models_and_features"


def nn_feature_path(f1, f2, branch="f1"):
    # Both branch files are named after f1 (f2_lyrics_bert.tsv in the lyrics/mfcc model is the mfcc branch).
    # In same-modality models f1 and f2 share weights, so both files are identical.
    return NN_DIR / f"{f1}_{f2}_padding" / f"f1_{f1}_f2_{f2}_padding" / f"{branch}_{f1}.tsv"


FEATURE_FILES = {
    "lyrics": RETRIEVAL_DIR / "id_lyrics_bert_mmsr.tsv",
    "audio": RETRIEVAL_DIR / "id_mfcc_bow_mmsr.tsv",
    "video": RETRIEVAL_DIR / "id_vgg19_mmsr.tsv",
    "nn_lyrics": nn_feature_path("lyrics_bert", "lyrics_bert"),
    "nn_audio": nn_feature_path("mfcc_bow", "mfcc_bow"),
    "nn_video": nn_feature_path("vgg19", "vgg19"),
}

INFORMATION_FILE = "id_information_mmsr.tsv"
METADATA_FILE = "id_metadata_mmsr.tsv"
URL_FILE = "id_url_mmsr.tsv"
LISTENS_FILE = "id_total_listens.tsv"
GENRES_FILE = "id_genres_mmsr.tsv"


def read_tsv(path, **kwargs):
    return pd.read_csv(path, sep="\t", index_col="id", **kwargs)


def load_tracks(data_dir=RETRIEVAL_DIR):
    data_dir = Path(data_dir)
    info = read_tsv(data_dir / INFORMATION_FILE)
    metadata = read_tsv(data_dir / METADATA_FILE)
    url = read_tsv(data_dir / URL_FILE)
    listens = read_tsv(data_dir / LISTENS_FILE)
    return info.join([metadata, url, listens], how="inner").sort_index()


def load_genres(ids, data_dir=RETRIEVAL_DIR):
    genres = read_tsv(Path(data_dir) / GENRES_FILE)["genre"]
    return genres.reindex(ids).map(lambda value: set(ast.literal_eval(value)))


def load_features(name, ids):
    features = read_tsv(FEATURE_FILES[name])
    return features.reindex(ids).to_numpy(dtype=np.float32)


def genre_matrix(genre_sets):
    genres = sorted(set().union(*genre_sets))
    column = {g: i for i, g in enumerate(genres)}
    matrix = np.zeros((len(genre_sets), len(genres)), dtype=np.float32)
    for row, track_genres in enumerate(genre_sets):
        matrix[row, [column[g] for g in track_genres]] = 1
    return matrix, genres
