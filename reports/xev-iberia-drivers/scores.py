"""How well a law that follows covariates foresees years that its fit didn't see."""

import jax
import numpy as np
from laws import each, foreseen, posteriors, shift
from scipy.stats import rankdata


def hidden_years(
    key, y, columns, folds, *, prior, year=None, law=shift, terms=each, least=0, **more
):
    """The log-score of one record with each of many sets of covariates, a sum over the years: (set,).

    Every `folds`-th year is hidden at the same time, and scored by the fit that didn't see it.

    Args:
        key: Of the random numbers.
        y: The maxima. (year,)
        columns: The covariates. (set, year, covariate)
        folds: How many fits there are for each set.
        prior: The settings of the priors.
        year: The number of the year of each value, from 0, if a year has more than one.
        law: How the covariates move the GEV.
        terms: The log-likelihood of each value, as in `laws.draw`.
        least: How many independent draws each fit must be worth.
        **more: Passed on to `posteriors`, such as `many`.

    Raises:
        RuntimeError: If the draws of a fit are worth fewer than `least`.
    """
    n, every = len(columns), np.arange(len(y))
    part = (every if year is None else year) % folds
    seen = (part[None] != np.arange(folds)[:, None]).astype(float)
    v, worth = posteriors(
        jax.random.split(key, n * folds),
        np.tile(y, (n * folds, 1)),
        np.repeat(columns, folds, 0),
        np.tile(seen, (n, 1)),
        prior=prior,
        law=law,
        terms=terms,
        **more,
    )
    if not (np.asarray(worth) >= least).all():
        raise RuntimeError("The draws of a fit are worth too little.")
    v = v.reshape(n, folds, *v.shape[1:])
    return np.array(
        [
            np.stack([foreseen(u, y, x, law, terms) for u in fits])[part, every].sum()
            for fits, x in zip(v, columns, strict=True)
        ]
    )


def standard_ranks(values):
    """Ranks along the years, with mean 0 and spread 1."""
    r = rankdata(values, axis=0)
    return (r - r.mean(0)) / r.std(0)
