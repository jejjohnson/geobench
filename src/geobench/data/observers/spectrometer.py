"""A simulated imaging spectrometer: the radiance of a scene whose only signal is
methane.
"""

from __future__ import annotations

import einx
import numpy as np
from jaxtyping import Float


def simulate_scene(
    column_ppm_m: Float[np.ndarray, " cell"],
    channels: int,
    retrieval_noise: float,
    brightness_variation: float,
    rng: np.random.Generator,
) -> tuple[Float[np.ndarray, "cell channel"], Float[np.ndarray, " channel"]]:
    """Radiance of a scene whose only signal is a linear methane absorption.

    y = b μ + α t + ε,  b ∼ 𝒩(1, s_b²),  ε ∼ 𝒩(0, I),

    where μ is the mean spectrum, α the column and t the unit absorption spectrum.
    t is scaled so that a matched filter on the noise alone has the asked standard
    deviation: (tᵀ t)^(−1/2) = σ_α.

    Args:
        column_ppm_m: α   [ppm m].
        channels: Number of spectral channels.
        retrieval_noise: σ_α   [ppm m].
        brightness_variation: s_b, pixel-to-pixel change of surface brightness   [1].
        rng: Random generator.

    Returns:
        The radiance y and the unit absorption spectrum t, in arbitrary radiance units.
    """
    cells = column_ppm_m.shape[0]
    mean_spectrum = 50.0 + 10.0 * np.sin(np.linspace(0.0, 3.0, channels))
    # Absorption lines in a third of the channels, none elsewhere.
    line_depth = np.where(np.arange(channels) % 3 == 0, 1.0, 0.0)
    absorption_shape = -line_depth * mean_spectrum
    # t = shape / (‖shape‖ σ_α), so that (tᵀ t)^(−1/2) = σ_α
    target = absorption_shape / (np.linalg.norm(absorption_shape) * retrieval_noise)
    # b ∼ 𝒩(1, s_b²)
    brightness = 1.0 + brightness_variation * rng.standard_normal(cells)
    # b μ
    surface = einx.multiply("cell, channel -> cell channel", brightness, mean_spectrum)
    # α t
    absorption = einx.multiply("cell, channel -> cell channel", column_ppm_m, target)
    # ε ∼ 𝒩(0, I)
    noise = rng.standard_normal((cells, channels))
    radiance = surface + absorption + noise
    return radiance, target
