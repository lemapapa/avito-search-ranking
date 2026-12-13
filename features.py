import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def add_history(df):
    keys = ["day", "item_id", "user_known", "user_views_7d"]
    repeats = df[df.duplicated(keys, keep=False)]
    ordered = repeats.sort_values("item_age_days")
    groups = ordered.groupby(keys, sort=False, dropna=False)

    df["prev_shows"] = groups.cumcount()
    df["prev_shows"] = df["prev_shows"].fillna(0)
    df["minutes_since"] = groups["item_age_days"].diff() * 1440
    df["pctr_change"] = groups["pctr"].diff()
    seen = df["prev_shows"] > 0
    df["shown_share"] = seen.groupby(df["search_id"]).transform("mean")


def load_data(path):
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    add_history(df)
    if "target" in df:
        active = df.groupby("search_id")["target"].transform("max") > 0
        df = df[active].copy()

    df["query"] = df["query"].fillna("").map(clean_text)
    df["title"] = df["title"].fillna("").map(clean_text)
    return df.sort_values(["search_id", "item_id"]).reset_index(drop=True)


def numeric_features(df):
    columns = [
        "pctr", "price", "item_age_days", "category", "user_views_7d",
        "user_item_views_7d", "user_item_hours_since_view", "user_logcat_view_share_7d",
        "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d"
    ]
    X = df[columns].copy()
    groups = df.groupby("search_id")
    pctr = groups["pctr"]

    X["group_size"] = pctr.transform("size")
    X["pctr_rank"] = pctr.rank(ascending=False)
    X["pctr_mean"] = pctr.transform("mean")
    X["pctr_std"] = pctr.transform("std")
    X["pctr_diff"] = df["pctr"] - X["pctr_mean"]
    X["pctr_gap"] = pctr.transform("max") - df["pctr"]
    X["pctr_zscore"] = X["pctr_diff"] / (X["pctr_std"] + 1e-6)

    X["age_rank"] = groups["item_age_days"].rank(pct=True)
    X["price_rank"] = groups["price"].rank(pct=True)
    X["price_median"] = groups["price"].transform("median")
    X["price_diff"] = np.log1p(df["price"]) - np.log1p(X["price_median"])
    X["price_distance"] = X["price_diff"].abs()

    distance = df["price_vs_user_logcat_median_7d"].abs()
    by_search = distance.groupby(df["search_id"])
    X["user_price_distance"] = distance
    X["user_price_rank"] = by_search.rank(method="min")
    X["price_user_diff"] = distance - by_search.transform("median")

    for col in ["price", "item_age_days"]:
        values = np.log1p(df[col])
        group = values.groupby(df["search_id"])
        X[col + "_z"] = (values - group.transform("mean")) / (group.transform("std") + 1e-5)

    age = df.sort_values("item_age_days").groupby("search_id")["item_age_days"]
    gaps = pd.concat([age.diff(), -age.diff(-1)], axis=1)
    X["nearest_age_gap"] = gaps.min(axis=1)
    return X


def clean_text(text):
    text = text.lower().replace("ё", "е").replace("[скрыто]", " ")
    return " ".join(re.findall(r"[а-яa-z]+|\d+", text))


def prefixes(text):
    return {word[:4] for word in text.split()}


def word_features(query, titles):
    query_words = set(query.split())
    query_parts = prefixes(query)
    counts = Counter()
    for title in titles:
        counts.update(prefixes(title))

    rows = []
    for title in titles:
        title_words = set(title.split())
        title_parts = prefixes(title)
        common = query_words & title_words
        matches = query_parts & title_parts
        frequencies = [counts[word] for word in sorted(matches)]
        total = sum(counts[word] for word in title_parts)
        idf = 0
        for count in frequencies:
            idf += np.log((len(titles) + 1) / (count + 1))

        rows.append({
            "title_len": len(title),
            "query_coverage": len(common) / max(len(query_words), 1),
            "title_coverage": len(common) / max(len(title_words), 1),
            "prefix_coverage": len(matches) / max(len(query_parts), 1),
            "idf": idf,
            "min_frequency": min(frequencies, default=0) / len(titles),
            "word_frequency": total / max(len(title_parts), 1) / len(titles)
        })
    return rows


def text_similarity(texts):
    if not any(texts):
        return np.zeros((len(texts), len(texts)))
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), binary=True)
    vectors = vectorizer.fit_transform(texts)
    return cosine_similarity(vectors)


def text_features(df):
    word_rows = []
    similarity_rows = []
    for _, group in df.groupby("search_id", sort=False):
        query = group["query"].iloc[0]
        titles = group["title"].tolist()
        word_rows.extend(word_features(query, titles))

        similarity = text_similarity([query] + titles)
        neighbors = similarity[1:, 1:]
        np.fill_diagonal(neighbors, 0)
        weights = neighbors ** 3
        total = weights.sum(axis=1)
        total[total == 0] = np.nan

        price = np.log1p(group["price"].to_numpy())
        pctr = group["pctr"].to_numpy()
        similar_price = weights.dot(price) / total
        similar_pctr = weights.dot(pctr) / total

        for i, score in enumerate(similarity[0, 1:]):
            price_diff = price[i] - similar_price[i]
            similarity_rows.append({
                "tfidf": score,
                "avg_sim": neighbors[i].mean(),
                "max_sim": neighbors[i].max(),
                "price_neighbor": price_diff,
                "abs_neighbor": abs(price_diff),
                "pctr_neighbor": pctr[i] - similar_pctr[i]
            })

    words = pd.DataFrame(word_rows, dtype="float32")
    scores = pd.DataFrame(similarity_rows)
    X = pd.concat([words, scores], axis=1)
    for col in ["query_coverage", "prefix_coverage", "idf", "tfidf"]:
        X[col + "_diff"] = X[col] - X[col].groupby(df["search_id"]).transform("mean")
    for col in ["idf", "tfidf"]:
        X[col + "_rank"] = X[col].groupby(df["search_id"]).rank(ascending=False, method="min")
    return X


def make_features(df):
    history = df[["prev_shows", "minutes_since", "pctr_change", "shown_share"]]
    X = pd.concat([numeric_features(df), history, text_features(df)], axis=1)
    price = np.log1p(df["price"])
    top = {
        "popular": X["pctr_rank"] <= 8,
        "matching": X["idf_rank"] <= 5,
        "text": X["tfidf_rank"] <= 8
    }
    for name, mask in top.items():
        median = price.where(mask).groupby(df["search_id"]).transform("median")
        mean = df["pctr"].where(mask).groupby(df["search_id"]).transform("mean")
        X[name + "_price_diff"] = price - median
        X[name + "_distance"] = (price - median).abs()
        X[name + "_pctr_diff"] = df["pctr"] - mean
    return X.astype("float32")
