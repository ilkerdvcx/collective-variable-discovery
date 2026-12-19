"""Optional visualization with no interactive side effects."""


def profile(result):
    """Return a Matplotlib figure of dimensionless binned free energy."""
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots()
    ax.plot(-np.log(result.probability), marker="o")
    ax.set(xlabel="Reaction coordinate bin", ylabel="−ln P (kBT units)")
    return fig
