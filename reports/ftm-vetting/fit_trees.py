"""Tutorial 18.8: the forest on the features of `fit_forest.py`, against single numbers
and a straight line, in scenes that it never saw."""

import numpy as np
import pandas as pd
from candidates import HERE, save
from fit_shape import auc
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WHERE = read_settings(HERE / "fit_forest.py")
SIGN = {
    "strange": -1
}  # gas is put into ground of every kind, false finds lie on strange ground
NOT = ("kind", "rate", "scene")


def forest(seed, bag=False):
    """A random forest with the settings of the page; `bag` keeps what each tree says
    about the candidates that it didn't draw."""
    return RandomForestClassifier(
        n_estimators=CONFIG["trees"],
        min_samples_leaf=CONFIG["leaf"],
        class_weight="balanced",
        oob_score=bag,
        random_state=seed,
        n_jobs=2,
    )


def scored(table, score):
    """How well a score ranks leaks and published plumes above the false finds of the
    same scene, and what it keeps if one false find in ten may pass."""
    out = {}
    for scene, part in table.assign(score=score).groupby("scene"):
        false = part.score[part.kind == "false"].to_numpy()
        out[scene] = {}
        for kind in ("leak", "published"):
            good = part.score[part.kind == kind].to_numpy()
            if len(good) and len(false):
                cut = np.sort(false)[::-1][int(CONFIG["at"] * len(false))]
                out[scene][kind] = [
                    auc(good, false),
                    float((good > cut).mean()),
                    len(good),
                ]
        out[scene]["false"] = len(false)
    return out


if __name__ == "__main__":
    table = pd.read_csv(HERE / "fits/features.csv")
    table = table[table.kind != "unknown"]
    names = [c for c in table if c not in NOT]
    learn = table[table.scene.isin(WHERE["learn"])]
    test = table[table.scene.isin(WHERE["test"])]
    is_gas = learn.kind == "leak"

    trees = forest(CONFIG["seed"], bag=True).fit(learn[names], is_gas)
    line = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000),
    ).fit(learn[names], is_gas)
    small = forest(CONFIG["seed"]).fit(learn[list(CONFIG["plain"])], is_gas)
    results = {
        "forest": scored(test, trees.predict_proba(test[names])[:, 1]),
        "forest, plain numbers": scored(
            test, small.predict_proba(test[list(CONFIG["plain"])])[:, 1]
        ),
        "straight line": scored(test, line.predict_proba(test[names])[:, 1]),
    } | {
        one: scored(test, SIGN.get(one, 1) * test[one].to_numpy())
        for one in CONFIG["single"]
    }
    again = [
        scored(
            test, forest(s).fit(learn[names], is_gas).predict_proba(test[names])[:, 1]
        )
        for s in CONFIG["others"]
    ]

    # What the forest says about ground that it learned from, and about ground that it
    # didn't: one scene is left out at a time
    within = roc_auc_score(is_gas, trees.predict_proba(learn[names])[:, 1])
    bag = roc_auc_score(is_gas, trees.oob_decision_function_[:, 1])
    left = {}
    for scene in WHERE["learn"]:
        rest = learn.scene != scene
        if (learn.kind[~rest] == "false").sum() < CONFIG["least"]:
            continue
        one = forest(CONFIG["seed"]).fit(learn[rest][names], is_gas[rest])
        left[scene] = float(
            roc_auc_score(is_gas[~rest], one.predict_proba(learn[~rest][names])[:, 1])
        )

    own = test[test.kind.isin(["leak", "false"])]
    shuffled = permutation_importance(
        trees,
        own[names],
        own.kind == "leak",
        scoring="roc_auc",
        n_repeats=CONFIG["shuffles"],
        random_state=CONFIG["seed"],
    )
    save(
        "forest",
        dict(
            names=names,
            learn={k: int((learn.kind == k).sum()) for k in ("leak", "false")},
            test={
                k: int((test.kind == k).sum()) for k in ("leak", "false", "published")
            },
            results=results,
            again=again,
            within=float(within),
            bag=float(bag),
            left=left,
            matters=dict(zip(names, shuffled.importances_mean.tolist(), strict=True)),
            matters_std=dict(
                zip(names, shuffled.importances_std.tolist(), strict=True)
            ),
            sample=[
                dict(
                    scene=r.scene,
                    kind=r.kind,
                    pixels=int(r.pixels),
                    top=float(r.top),
                    score=float(s),
                )
                for r, s in zip(
                    test.itertuples(),
                    trees.predict_proba(test[names])[:, 1],
                    strict=True,
                )
            ],
        ),
    )
    for k, v in results.items():
        print(
            k,
            {
                s: {a: np.round(b, 2).tolist() for a, b in r.items()}
                for s, r in v.items()
            },
        )
    print(within, bag, left)
    print(sorted(zip(shuffled.importances_mean.round(3), names, strict=True))[::-1][:8])
