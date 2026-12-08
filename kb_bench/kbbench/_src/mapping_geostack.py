"""The sea level mapping step, run by kernellib and gaussx in place of NumPy.

GeoStack has no interpolation limited to the nearest observations, so the local
form is assembled here from what it does have: the Matérn kernel of kernellib
for the covariance, and the Gaussian conditional of gaussx for each cell. The
neighbour search stays with SciPy; kernellib's ``nearest_neighbors`` finds the
neighbours of a set among itself, not of a cell among the observations.

Both libraries are imported inside the function. Install them with the
``geostack`` extra. They compute in JAX, which is switched to 64-bit floats for
the process, so the comparison with NumPy is like for like.
"""

from __future__ import annotations

import numpy as np
from jaxtyping import Float
from scipy import spatial


def local_optimal_interpolation(
    obs_values: Float[np.ndarray, obs],
    obs_locations: Float[np.ndarray, "obs coord"],
    grid_locations: Float[np.ndarray, "cell coord"],
    length_scale: float,
    prior_variance: float,
    noise_variance: float,
    neighbours: int,
) -> tuple[Float[np.ndarray, cell], Float[np.ndarray, cell]]:
    """Optimal interpolation of each cell from its nearest observations, in GeoStack.

    For each cell g with nearest observations X′: the pair (x_g, y′) is jointly
    Gaussian with zero mean and covariance

        Σ = K_SS + diag(0, σ_ε², …, σ_ε²),  S = (g, X′),

    and the answer is the conditional of its first entry on the rest:

        x̂_g = Σ_gX′ Σ_X′X′⁻¹ y′,  v_g = Σ_gg − Σ_gX′ Σ_X′X′⁻¹ Σ_X′g.

    Algorithm:
        1. Find the m observations nearest to each cell.
        2. K_SS by ``kernellib.Matern`` with ν = 3/2 on the cell and its neighbours.
        3. Add σ_ε² to the diagonal entries of the observations.
        4. Condition on the observations with ``gaussx.conditional``.
        5. Map steps 2 to 4 over the cells with ``jax.vmap``.

    Args:
        obs_values: y   [value].
        obs_locations: Positions of the observations   [m].
        grid_locations: Positions of the cells   [m].
        length_scale: ℓ   [m].
        prior_variance: σ²   [value²].
        noise_variance: σ_ε²   [value²].
        neighbours: m, the number of observations used per cell.

    Returns:
        x̂   [value] and v   [value²] for every cell.
    """
    import gaussx
    import jax
    import jax.numpy as jnp
    import kernellib as kl
    import lineax as lx

    jax.config.update("jax_enable_x64", True)

    tree = spatial.cKDTree(obs_locations)
    used = min(neighbours, obs_values.shape[0])
    _, nearest = tree.query(grid_locations, k=used)
    kernel = kl.Matern(lengthscale=length_scale, variance=prior_variance, nu=1.5)
    # σ_ε² on the observations, none on the cell itself
    noise_diagonal = jnp.concatenate([jnp.zeros(1), jnp.full(used, noise_variance)])
    observed = jnp.arange(1, used + 1)

    def one_cell(cell_location, neighbour_locations, neighbour_values):
        # S = (g, X′)
        points = jnp.concatenate([cell_location[None], neighbour_locations])
        # Σ = K_SS + diag(0, σ_ε², …)
        joint_covariance = kernel.gram(points) + jnp.diag(noise_diagonal)
        operator = lx.MatrixLinearOperator(
            joint_covariance, lx.positive_semidefinite_tag
        )
        # x̂_g and v_g: the conditional of entry 0 on entries 1 … m
        mean, covariance = gaussx.conditional(
            jnp.zeros(used + 1), operator, observed, neighbour_values
        )
        return mean[0], covariance.as_matrix()[0, 0]

    neighbour_locations = obs_locations[nearest]
    neighbour_values = obs_values[nearest]
    mean, variance = jax.vmap(one_cell)(
        jnp.asarray(grid_locations),
        jnp.asarray(neighbour_locations),
        jnp.asarray(neighbour_values),
    )
    return np.asarray(mean), np.asarray(variance)
