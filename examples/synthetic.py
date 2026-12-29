"""Compare a deterministic SGOOP grid with the synthetic emission axis."""

import numpy as np

from cvdiscovery.optimize import scan_angles
from cvdiscovery.toy import MEAN, trajectory


def main():
    result = scan_angles(trajectory())
    print("Synthetic gap:", result.gap)
    print(
        "Grid direction (degrees):", np.degrees(np.arctan2(*result.coefficients[::-1]))
    )
    print("Geometric reference (degrees):", np.degrees(np.arctan2(*MEAN[::-1])))
    print("Rejected directions:", result.rejected)


if __name__ == "__main__":
    main()
