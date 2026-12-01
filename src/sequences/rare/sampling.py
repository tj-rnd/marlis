"""Phase-encode ordering and shot assignment for Cartesian RARE."""
import numpy as np


def rare_sampling(n_ph1, n_ph2, etl, order="in-out", elliptical=False,
                 partial_fourier=(1.0, 1.0), custom_mask=None):
    """Mask axes: (ph2, ph1). Plan entries: (ph2 index, ph1 index); -1 is unused."""
    if any(not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)) or n < 1 for n in (n_ph1, n_ph2, etl)):
        raise ValueError("Matrix dimensions and ETL must be positive integers.")
    pf = np.asarray(partial_fourier, dtype=float)
    if pf.shape != (2,) or not np.all((pf >= 0.5) & (pf <= 1)):
        raise ValueError("Partial Fourier fractions (ph1, ph2) must lie in [0.5, 1].")
    k1 = np.arange(n_ph1)-(n_ph1-1)/2
    k2 = np.arange(n_ph2)-(n_ph2-1)/2
    q1, q2 = np.meshgrid(k1, k2)
    mask = np.ones((n_ph2, n_ph1), dtype=bool)
    if elliptical:
        mask &= (q1/max((n_ph1-1)/2, 1))**2 + (q2/max((n_ph2-1)/2, 1))**2 <= 1
    if n_ph1 > 1:
        mask &= q1 >= n_ph1/2-pf[0]*n_ph1
    if n_ph2 > 1:
        mask &= q2 >= n_ph2/2-pf[1]*n_ph2
    if custom_mask is not None:
        custom = np.asarray(custom_mask)
        if custom.shape != mask.shape or not np.all((custom == 0) | (custom == 1)):
            raise ValueError("Custom mask must be binary with shape (n_ph2, n_ph1).")
    if order in ("in-out-ph1", "linear-ph1"):
        if custom_mask is not None:
            mask &= custom.astype(bool)
        if n_ph1 == 1:
            indices = np.array([0])
        elif order == "linear-ph1":
            if n_ph1 % etl:
                raise ValueError("linear-ph1 requires n_ph1 divisible by ETL.")
            indices = np.array([i+e*(n_ph1//etl) for i in range(n_ph1//etl)
                                for e in range(etl)])[::-1]
        elif etl == n_ph1 and n_ph1 % 2 == 0:
            indices = np.column_stack((np.arange(n_ph1//2, n_ph1),
                                       np.arange(n_ph1//2-1, -1, -1))).ravel()
        else:
            if n_ph1 % (2*etl):
                raise ValueError("in-out-ph1 requires n_ph1 divisible by 2*ETL, or even n_ph1=ETL.")
            step = n_ph1//(2*etl)
            indices = np.array([v for i in range(step) for train in
                                (n_ph1//2+i+np.arange(etl)*step,
                                 n_ph1//2-i-1-np.arange(etl)*step) for v in train])
        trains = []
        for i2 in range(n_ph2):
            for start in range(0, len(indices), etl):
                i1 = indices[start:start+etl]
                i1 = i1[mask[i2, i1]]
                if len(i1):
                    train = np.full((etl, 2), -1, dtype=int)
                    train[:len(i1)] = np.column_stack((np.full(len(i1), i2), i1))
                    trains.append(train)
        if not trains:
            raise ValueError("The combined mask contains no acquired lines.")
        return mask, np.asarray(trains)
    points = np.argwhere(mask)
    if len(points) == 0:
        raise ValueError("The combined mask contains no acquired lines.")
    radius = q1[mask]**2 + q2[mask]**2
    points = points[np.argsort(radius, kind="stable")]
    if order == "out-in":
        points = points[::-1]
    elif order == "linear":
        # Redistribute radial ranks around the middle of the ordered list.
        rank = np.arange(len(points))
        positions = len(points)//2 + np.where(rank % 2, -(rank+1)//2, rank//2)
        shifted = np.empty_like(points)
        shifted[positions] = points
        points = shifted
    elif order != "in-out":
        raise ValueError("Order must be in-out, out-in, linear, in-out-ph1 or linear-ph1.")
    if custom_mask is not None:
        # Apply the imported mask after ordering the ellipse/PF selection.
        points = points[custom[points[:, 0], points[:, 1]].astype(bool)]
        mask &= custom.astype(bool)
    if len(points) == 0:
        raise ValueError("The combined mask contains no acquired lines.")
    n_shots = (len(points)+etl-1)//etl
    plan = np.full((n_shots, etl, 2), -1, dtype=int)
    for shot in range(n_shots):
        train = points[shot::n_shots]
        plan[shot, :len(train)] = train
    return mask, plan
