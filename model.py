import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMRegressor


def dcg_at_10(df, scores):
    ranking = df[["search_id", "item_id", "target"]].copy()
    ranking["score"] = scores
    ranking = ranking.sort_values(
        ["search_id", "score", "item_id"], ascending=[True, False, True]
    )
    top = ranking.groupby("search_id").head(10)
    position = top.groupby("search_id").cumcount() + 1
    points = top["target"] / np.log2(position + 1)
    return points.groupby(top["search_id"]).sum()


def ndcg_at_10(df, scores):
    ideal = dcg_at_10(df, df["target"])
    actual = dcg_at_10(df, scores)
    return (actual / ideal).mean()


def train_models(X, y):
    cat = CatBoostClassifier(
        loss_function="CrossEntropy",
        iterations=280, depth=6,
        learning_rate=0.11, l2_leaf_reg=4,
        random_seed=42, thread_count=4,
        allow_writing_files=False, verbose=False
    )
    cat.fit(X, y)

    lgb = LGBMRegressor(
        objective="cross_entropy",
        n_estimators=260, learning_rate=0.065,
        num_leaves=15, min_child_samples=500,
        reg_lambda=12, colsample_bytree=0.65,
        random_state=42, n_jobs=4, verbosity=-1
    )
    lgb.fit(X, y)
    return cat, lgb


def predict(cat, lgb, X):
    cat_scores = cat.predict_proba(X)[:, 1]
    lgb_scores = lgb.predict(X)
    return (cat_scores + lgb_scores) / 2
