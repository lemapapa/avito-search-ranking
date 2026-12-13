import numpy as np
import pandas as pd

from features import load_data, make_features
from model import dcg_at_10, ndcg_at_10, train_models, predict


def validate(train, X, y, day):
    train_mask = train["day"] < day
    valid_mask = train["day"] == day
    valid = train[valid_mask]

    cat, lgb = train_models(X[train_mask], y[train_mask])
    scores = predict(cat, lgb, X[valid_mask])
    print("День", day)
    print("NDCG@10 по pctr", round(ndcg_at_10(valid, valid["pctr"]), 6))
    print("NDCG@10 модели", round(ndcg_at_10(valid, scores), 6))


def main():
    print("Подготовка обучающей выборки")
    train = load_data("data/train.csv.gz")
    X = make_features(train)
    ideal = dcg_at_10(train, train["target"])
    y = train["target"] / train["search_id"].map(ideal)

    validate(train, X, y, day=4)

    print("Обучение на всех днях")
    cat, lgb = train_models(X, y)

    print("Подготовка тестовой выборки")
    test = load_data("data/test.csv.gz")
    X_test = make_features(test)

    keys = ["search_id", "item_id"]
    result = test[keys].copy()
    result["score"] = predict(cat, lgb, X_test)

    sample = pd.read_csv("data/sample_submission.csv", usecols=keys, dtype=str)
    submission = sample.merge(result, on=keys, how="left", validate="one_to_one")
    assert len(submission) == len(test)
    assert np.isfinite(submission["score"]).all()
    submission.to_csv("submission.csv", index=False)
    print("Сохранено прогнозов", len(submission))


if __name__ == "__main__":
    main()
