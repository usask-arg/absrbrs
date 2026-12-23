"""The bands, the atmospheric conditions and the settings every code is run with."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CUTOFF = 25.0
"""The cutoff width of every code, cm^-1."""


@dataclass(frozen=True)
class Band:
    """One molecule's lines in one spectral window, at one volume mixing ratio."""

    molecule: str
    low: float
    high: float
    vmr: float

    @property
    def title(self) -> str:
        subscripts = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
        return f"{self.molecule.translate(subscripts)} {self.low:.0f}–{self.high:.0f}"

    def grid(self, points: int) -> np.ndarray:
        """A uniform grid, cm^-1.

        HITRAN gives line centres to 1e-6 cm^-1. The offset keeps every point off the ends of
        the lines' windows, where HAPI's cutoff rule differs (see :mod:`.direct`).
        """
        return np.linspace(self.low, self.high, points) + 3.7e-7


BANDS = (
    Band("O2", 12_950.0, 13_170.0, 0.2095),  # the A band
    Band("CO2", 6_170.0, 6_400.0, 4e-4),  # the 1.6 µm bands
    Band("H2O", 7_180.0, 7_220.0, 0.02),  # part of the 1.4 µm band: strong self broadening
)

# From the surface to the lower thermosphere: Lorentzian lines to Doppler lines.
TEMPERATURE = np.array([296.0, 230.0, 220.0, 250.0, 200.0])  # K
PRESSURE = np.array([101_325.0, 30_000.0, 5_000.0, 100.0, 0.1])  # Pa
