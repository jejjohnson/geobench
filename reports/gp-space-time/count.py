"""Count the entries of the precision and of its factor for different orders of the nodes: `fits/entries.csv`.

Only the pattern matters, so the settings are the fitted ones and no reading is used but its place and day.
"Multiplications" is the sum of the squared column lengths of the factor, as in a sparse Cholesky.
"""

import json

import numpy as np
import pandas as pd
import scipy.sparse as sp
from model import HERE, NT, NX, NY, STEP, H, laplacian, nodes, readings
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import splu


def lattice(nx, ny, kappa):
    a = sp.kron(sp.csr_matrix(laplacian(nx)), sp.eye(ny)) + sp.kron(
        sp.eye(nx), sp.csr_matrix(laplacian(ny))
    )
    a = kappa**2 * sp.eye(nx * ny) + a / H**2
    return (a @ a).tocsc()


def in_time(rho):
    middle = np.r_[1.0, np.full(NT - 2, 1 + rho**2), 1.0]
    return sp.diags(
        [np.full(NT - 1, -rho), middle, np.full(NT - 1, -rho)], [-1, 0, 1]
    ) / (1 - rho**2)


def factor(A, band):
    """Entries and multiplications of the factor, in the order given or in a narrow band (reverse Cuthill-McKee)."""
    if band:
        order = reverse_cuthill_mckee(A.tocsr(), symmetric_mode=True)
        A = A.tocsr()[order][:, order]
    long = np.diff(
        splu(
            A.tocsc(),
            permc_spec="NATURAL",
            diag_pivot_thresh=0,
            options=dict(SymmetricMode=True),
        ).L.indptr
    )
    return int(long.sum()), int((long.astype(float) ** 2).sum())


def with_offsets(Q, s):
    """The posterior precision of the sea and the offsets, stacked."""
    table = readings()
    place, t, row = (
        nodes(table["x"], table["z"]),
        table["day"].to_numpy() / STEP,
        np.arange(len(table)),
    )
    before = np.minimum(t.astype(int), NT - 2)
    late = t - before
    steps = sp.csr_matrix(
        (np.r_[1 - late, late], (np.r_[row, row], np.r_[before, before + 1])),
        shape=(len(t), NT),
    )
    A = sp.csr_matrix(
        steps[:, np.repeat(np.arange(NT), NX * NY)].multiply(
            sp.hstack([place] * NT).tocsr()
        )
    )
    of = sp.csr_matrix((np.ones(len(t)), (row, table["pass"])))
    noise = s["noise"] ** 2
    return sp.bmat(
        [
            [Q + A.T @ A / noise, A.T @ of / noise],
            [
                of.T @ A / noise,
                of.T @ of / noise + sp.eye(of.shape[1]) / s["offset"] ** 2,
            ],
        ]
    )


if __name__ == "__main__":
    s = json.loads((HERE / "fits/settings.json").read_text())["settings"]
    kappa = np.sqrt(8) / s["range"]
    Q = sp.kron(in_time(np.exp(-STEP / s["memory"])), lattice(NX, NY, kappa)).tocsc()
    cases = {
        ("one map of 122 x 121", "band"): lattice(122, 121, kappa),
        ("the sea", "step by step"): Q,
        ("the sea", "band"): Q,
        ("the sea and the offsets", "band"): with_offsets(Q, s).tocsc(),
    }
    rows = [
        dict(
            matrix=name,
            order=order,
            nodes=A.shape[0],
            entries=A.nnz,
            in_a_row=int(np.diff(A.indptr).max()),
        )
        | dict(
            zip(("factor", "multiplications"), factor(A, order == "band"), strict=True)
        )
        for (name, order), A in cases.items()
    ]
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "fits/entries.csv", index=False)
    print(table.to_string())
