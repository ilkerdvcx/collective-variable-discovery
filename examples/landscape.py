"""Regenerate the README figure from the synthetic two-state model."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cvdiscovery.data import free_energy
from cvdiscovery.toy import projected_mass, trajectory


def draw(x, bins=46, slope=0.65):
    """Compare the observed joint landscape and a projected population profile."""
    ink, teal, coral = "#112e44", "#007d77", "#c3492c"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.22, h_pad=0.18, wspace=0.06)
    energy, edges = free_energy(x, bins)
    image = left.pcolormesh(
        *edges, (energy - energy.min()).T, cmap="viridis_r", vmin=0, vmax=5
    )
    fig.colorbar(
        image, ax=left, label="Relative free energy  /  kBT", extend="max", shrink=0.85
    )
    left.plot([-3, 3], np.array([-3, 3]) * slope, "--", color=ink, lw=1.4)
    left.set(
        xlabel="Descriptor x",
        ylabel="Descriptor y",
        xlim=(-3, 3),
        ylim=(-3, 3),
        aspect="equal",
    )
    q = x @ [1, slope] / np.hypot(1, slope)
    sampled, (bounds,) = free_energy(q[:, None], bins)
    theory = -np.log(projected_mass(bounds, slope))
    centers = (bounds[1:] + bounds[:-1]) / 2
    right.plot(
        centers, theory - theory.min(), color=teal, lw=2.5, label="Exact mixture"
    )
    right.scatter(
        centers,
        sampled - sampled.min(),
        s=26,
        color=coral,
        edgecolor="white",
        lw=0.6,
        zorder=3,
        label="Sample",
    )
    right.set(xlabel="Projected coordinate q", ylabel="Relative free energy  /  kBT")
    right.grid(axis="y", alpha=0.2)
    right.legend(frameon=False, loc="upper center")
    for ax, title in zip(
        (left, right),
        ("01   Two-state landscape", "02   Projection along the dashed line"),
        strict=True,
    ):
        ax.set_title(title, loc="left", color=ink, weight="bold", pad=14, fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
    return fig


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[1] / "docs/figures/landscape.png"
    draw(trajectory()).savefig(output, dpi=165)
