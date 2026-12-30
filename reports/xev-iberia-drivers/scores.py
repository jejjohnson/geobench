"""How well a law that follows covariates foresees years that its fit didn't see."""

import jax
import numpy as np
from laws import foreseen, posteriors, shift


def hidden_years(key, y, columns, folds, *, prior, law=shift, **more):
    """The log-score of one record with each of many sets of covariates, a sum over the years: (set,).

    Every `folds`-th year is hidden at the same time, and scored by the fit that didn't see it.

    Args:
        key: Of the random numbers.
        y: The maxima. (year,)
        columns: The covariates. (set, year, covariate)
        folds: How many fits there are for each set.
        prior: The settings of the priors.
        law: How the covariates move the GEV.
        **more: Passed on to `posteriors`, such as `many`.
    """
    n, years = len(columns), np.arange(len(y))
    part = years % folds
    seen = (part[None] != np.arange(folds)[:, None]).astype(float)
    v, _ = posteriors(
        jax.random.split(key, n * folds),
        np.tile(y, (n * folds, 1)),
        np.repeat(columns, folds, 0),
        np.tile(seen, (n, 1)),
        prior=prior,
        law=law,
        **more,
    )
    v = v.reshape(n, folds, *v.shape[1:])
    return np.array(
        [
            np.stack([foreseen(u, y, x, law) for u in fits])[part, years].sum()
            for fits, x in zip(v, columns, strict=True)
        ]
    )
