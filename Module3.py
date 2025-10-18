# === Movie Similarity with Blend + Min-Ratings Filter + Visuals (MovieLens small) ===
# Expects: movies.csv, ratings.csv, tags.csv in current directory
# Outputs: CSVs + PNGs + HTML tables in outputs/
# Queries: Toy Story (1995), The Matrix (1999), Frozen (2013)

import os
import re
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from difflib import get_close_matches

# -----------------------------
# Config
# -----------------------------
DATA_DIR = "."
ALPHA = 0.60        # weight for content similarity in blended score (rest is collaborative)
MIN_RATINGS = 10    # exclude neighbors with < MIN_RATINGS ratings from final ranking
TOP_N = 10
QUERIES = [
    "Toy Story (1995)",
    "The Matrix (1999)",
    "Frozen (2013)",
]
MODE = "blended"    # one of {"content", "collab", "blended"}

# -----------------------------
# 1) Load data
# -----------------------------
movies = pd.read_csv(os.path.join(DATA_DIR, "movies.csv"))
ratings = pd.read_csv(os.path.join(DATA_DIR, "ratings.csv"))
tags    = pd.read_csv(os.path.join(DATA_DIR, "tags.csv"))

movies["genres"] = movies["genres"].fillna("(no genres listed)")

# Extract year from "Title (YYYY)"
def extract_year(t):
    m = re.search(r"\((\d{4})\)\s*$", str(t))
    return int(m.group(1)) if m else np.nan

movies["year"] = movies["title"].apply(extract_year)
movies["year"] = movies["year"].fillna(movies["year"].median())

# -----------------------------
# 2) CONTENT FEATURES
#    genres (one-hot) + tags (TF-IDF) + year (scaled)
# -----------------------------
# Genres one-hot
genre_lists = movies["genres"].apply(lambda s: s.split("|") if pd.notna(s) else [])
mlb = MultiLabelBinarizer()
genres_oh = mlb.fit_transform(genre_lists)
genres_oh = csr_matrix(genres_oh)

# Tags TF-IDF (aggregate tags per movie)
tags["tag"] = tags["tag"].astype(str).str.lower()
movie_tags = tags.groupby("movieId")["tag"].apply(lambda x: " ".join(x)).reindex(movies["movieId"]).fillna("")
tfidf = TfidfVectorizer(min_df=2)  # keep tags appearing in >=2 movies to reduce noise
tags_tfidf = tfidf.fit_transform(movie_tags)

# Year scaled to [0,1]
scaler = MinMaxScaler()
year_scaled = scaler.fit_transform(movies[["year"]].values.astype(float))
year_sparse = csr_matrix(year_scaled)

# Combine: genres + tags + year
content_matrix = hstack([genres_oh, tags_tfidf, year_sparse], format="csr")
content_sim = cosine_similarity(content_matrix, dense_output=False)

# -----------------------------
# 3) COLLABORATIVE (item–item from ratings)
# -----------------------------
# Build movie x user matrix aligned to movies DataFrame order
user_item = ratings.pivot_table(index="movieId", columns="userId", values="rating", aggfunc="mean")
user_item = user_item.reindex(movies["movieId"]).fillna(0.0)

# Center by user mean on non-zero entries
ui = user_item.values.copy()
with np.errstate(invalid='ignore', divide='ignore'):
    col_means = np.true_divide(ui.sum(axis=0), (ui != 0).sum(axis=0))
col_means = np.nan_to_num(col_means, nan=0.0)
mask = (ui != 0)
ui_centered = ui - (mask * col_means)

item_user_matrix = csr_matrix(ui_centered)
collab_sim = cosine_similarity(item_user_matrix, dense_output=False)

# -----------------------------
# 4) BLEND
# -----------------------------
blended_sim = (content_sim * ALPHA) + (collab_sim * (1.0 - ALPHA))

# -----------------------------
# 5) Lookup helpers and metadata
# -----------------------------
title_to_index = pd.Series(movies.index, index=movies["title"]).drop_duplicates()
movie_rating_counts = ratings.groupby("movieId")["rating"].count().reindex(movies["movieId"]).fillna(0).astype(int)
movie_rating_means  = ratings.groupby("movieId")["rating"].mean().reindex(movies["movieId"]).fillna(0.0)

# Mask to exclude low-signal neighbors from final ranking
valid_mask = (movie_rating_counts.values >= MIN_RATINGS)

def resolve_title(title: str):
    if title in title_to_index:
        return title, int(title_to_index[title])
    cand = get_close_matches(title, title_to_index.index.tolist(), n=5, cutoff=0.6)
    if cand:
        return cand[0], int(title_to_index[cand[0]])
    raise ValueError(f"Title '{title}' not found. Try exact MovieLens format like 'Toy Story (1995)'.")

def top_similar(title: str, n: int = 10, mode: str = "blended"):
    """
    Returns DataFrame with Rank, Title, Year, Genres, Score, ContentScore, CollabScore, RatingCount, RatingMean
    Applies MIN_RATINGS mask to neighbors to avoid low-signal items in final ranking.
    """
    resolved, idx = resolve_title(title)
    if mode == "content":
        S = content_sim
    elif mode == "collab":
        S = collab_sim
    else:
        S = blended_sim

    # Similarities from query to all items
    sims = S.getrow(idx).toarray().ravel()
    c_sims = content_sim.getrow(idx).toarray().ravel()
    k_sims = collab_sim.getrow(idx).toarray().ravel()

    # Exclude self
    sims[idx] = -1.0
    c_sims[idx] = -1.0
    k_sims[idx] = -1.0

    # Apply min-ratings filter to NEIGHBORS
    sims_f  = np.where(valid_mask, sims, -1.0)
    c_sims_f = np.where(valid_mask, c_sims, -1.0)
    k_sims_f = np.where(valid_mask, k_sims, -1.0)

    # Pick top candidates and tie-break by rating count then mean
    candidates = np.argsort(-sims_f)[: max(n*4, n+20)]
    rows = []
    for i in candidates:
        rows.append((
            i,
            float(sims_f[i]),
            float(c_sims_f[i]),
            float(k_sims_f[i]),
            int(movie_rating_counts.iloc[i]),
            float(movie_rating_means.iloc[i])
        ))
    rows = [r for r in rows if r[1] >= 0]  # drop masked entries
    rows = sorted(rows, key=lambda x: (x[1], x[4], x[5]), reverse=True)[:n]

    out = []
    for rank, (i, score, cscore, kscore, rcount, rmean) in enumerate(rows, start=1):
        out.append({
            "Rank": rank,
            "Title": movies.loc[i, "title"],
            "Year": int(movies.loc[i, "year"]),
            "Genres": movies.loc[i, "genres"],
            "Score": round(score, 3),
            "ContentScore": round(cscore, 3),
            "CollabScore": round(kscore, 3),
            "RatingCount": rcount,
            "RatingMean": round(rmean, 2)
        })
    return resolved, pd.DataFrame(out, columns=[
        "Rank","Title","Year","Genres","Score","ContentScore","CollabScore","RatingCount","RatingMean"
    ])

# -----------------------------
# 6) Run, collect results, & save CSVs
# -----------------------------
os.makedirs("outputs", exist_ok=True)

results = {}  # {query_title: df}

for q in QUERIES:
    resolved, df = top_similar(q, n=TOP_N, mode=MODE)
    results[resolved] = df
    print(f"\nTop {TOP_N} most similar ({MODE}, MIN_RATINGS={MIN_RATINGS}) to: {resolved}")
    print(df.to_string(index=False))
    safe = resolved.replace(" ", "_").replace("/", "-")
    outp = os.path.join("outputs", f"top{TOP_N}_{MODE}_min{MIN_RATINGS}_{safe}.csv")
    df.to_csv(outp, index=False)
    print(f"Saved: {outp}")

# -----------------------------
# 7) Visuals: charts + HTML tables
# -----------------------------
import matplotlib.pyplot as plt
import textwrap

def plot_top10_bar(df, query_title, out_dir):
    labels = [textwrap.shorten(t, width=40, placeholder="…") for t in df["Title"]]
    scores = df["Score"].values
    y = list(range(len(labels)))[::-1]

    plt.figure(figsize=(10, 6))
    plt.barh(y, scores)               # do not set custom colors/styles
    plt.yticks(y, labels)
    plt.xlabel("Similarity Score")
    plt.title(f"Top 10 Similar to {query_title}")
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"viz_top10_bar_{query_title.replace(' ', '_').replace('/', '-')}.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved figure: {out_path}")

for query_title, df in results.items():
    plot_top10_bar(df, query_title, "outputs")