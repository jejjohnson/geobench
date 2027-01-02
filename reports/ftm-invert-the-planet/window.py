"""The whole year as one window: from a flux in every box and month to every reading,
and all the way back. Shared by `run_window.py` and `run_footprints.py`."""

import jax.numpy as jnp
import numpy as np
from eyes import means
from straight import air, backward, forward
from world import DAYS, HERE, MONTHS, PPB, TG, load, losses, weather

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


class Year:
    """The linear model of one year with its measurements."""

    def __init__(self, sees="low"):
        self.winds = load()
        self.loss = sum(losses(*weather()))
        e = np.load(HERE / "fits/eyes.npz")
        self.day, self.box = e["sat_day"], e["sat_box"]
        self.sees = e["sat_sees_low" if sees == "low" else "sat_sees"]
        self.keys, self.at, _ = means(self.day, self.box, self.day)
        self.share = 1 / np.bincount(self.at)[self.at]  # of a look in its month's mean
        self.on = [np.flatnonzero(self.day == d) for d in range(365)]
        self.flask, self.month = e["flask_at"].T, e["flask_month"]
        self.now = [np.flatnonzero(self.month == m) for m in range(12)]

    def day_of(self, d, count):
        gone = jnp.asarray(self.loss[MONTHS[d]], jnp.float32)
        gone = jnp.broadcast_to(gone, (count, *gone.shape))
        return air.day_of(self.winds, d, jnp.float32), gone

    def there(self, flux):
        """From fluxes   [Tg a month], (case, 12, 46, 72), to what they do to the
        satellite's monthly means and to the flasks   [ppb]."""
        n = len(flux)
        sat = np.zeros((n, len(self.keys)))
        ground = np.zeros((n, len(self.month)))
        rate = flux * (TG * PPB / (DAYS * 86400))[:, None, None]
        x = jnp.zeros((n, 29, 46, 72), jnp.float32)
        for d in range(365):
            m, here = MONTHS[d], self.on[d]
            tap = np.zeros(x.shape, np.float32)
            tap[:, 0] = rate[:, m]
            today, gone = self.day_of(d, n)
            x, mean = forward(x, today, jnp.asarray(tap), gone)
            mean = np.asarray(mean)
            look = mean.reshape(n, 29, -1)[:, :, self.box[here]]
            seen = np.einsum("glo,ol->go", look, self.sees[here]) * self.share[here]
            np.add.at(sat.T, self.at[here], seen.T)
            now = self.now[m]
            ground[:, now] += mean[:, *self.flask[:, now]] / DAYS[m]
        return sat, ground

    def back(self, sat, ground, last=364):
        """The transpose: from a weight for each measurement to the slope of their
        weighted sum with every flux   [per Tg], (case, 12, 46, 72). Nothing was
        measured after the day `last`."""
        n = len(sat)
        out = np.zeros((n, 12, 46, 72))
        end = jnp.zeros((n, 29, 46, 72), jnp.float32)
        for d in range(last, -1, -1):
            m, here = MONTHS[d], self.on[d]
            push = np.zeros((n, 29, 46 * 72), np.float32)
            look = (sat[:, self.at[here]] * self.share[here])[:, None] * self.sees[
                here
            ].T
            np.add.at(push.transpose(2, 0, 1), self.box[here], look.transpose(2, 0, 1))
            push = push.reshape(n, 29, 46, 72)
            layer, row, place = self.flask[:, self.now[m]]
            np.add.at(
                push.transpose(1, 2, 3, 0),
                (layer, row, place),
                (ground[:, self.now[m]] / DAYS[m]).T,
            )
            today, gone = self.day_of(d, n)
            end, more = backward(end, jnp.asarray(push), today, gone)
            out[:, m] += np.asarray(more[:, 0])
        return out * (TG * PPB / (DAYS * 86400))[:, None, None]
