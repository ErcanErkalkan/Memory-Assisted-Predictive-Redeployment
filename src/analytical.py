"""Offline D30 analytical witnesses, with validation of the reference construction."""

import numpy as np

if __package__:
    from . import v0_dynamic_prr_core as v
else:
    import v0_dynamic_prr_core as v


def witness(s, t, P):
    """Invert f1 minus f2 along the known efficient set, then evaluate the objectives."""
    tau = t / 9
    r0 = v.app_shift(s, tau)
    n = len(P)
    if s == "APP-RESOURCE":
        r = np.linspace(r0 - 0.08, r0 + 0.08, 29)
        price = 0.50 + 0.35 * (0.5 + 0.5 * np.sin(2 * np.pi * tau + 0.7))

        def trial(a):
            # lambda = weight on f1 / weight on f2. The bound 32 saturates all decision variables at zero.
            lam = 32 * (1 - a[:, None])
            u = np.clip(1 - 0.35 * lam / 2, 0, 1)
            c = (3.6 * r - 0.55 * price * lam) / (3.6 + 0.20 * lam)
            k = 0.20 * lam / (3.6 + 0.20 * lam)
            m = np.zeros_like(lam)
            for _ in range(75):
                z = np.clip(c + k * m, 0, r)
                mm = z.mean(axis=1, keepdims=True)
                if np.max(np.abs(mm - m)) < 2.0e-15:
                    break
                m = mm
            return np.hstack([u, z])
    else:
        r = r0 + 0.1 * np.sin(np.arange(1, 30) * np.pi * tau)

        def trial(a):
            return np.c_[np.maximum(2 * a - 1, 0), np.minimum(2 * a[:, None], 1) * r]

    lo = np.zeros(n)
    hi = np.ones(n)
    for _ in range(55):
        a = (lo + hi) * 0.5
        X = trial(a)
        Q = v.eval_objectives(X, s, t, 10, count=False)
        left = Q[:, 0] - Q[:, 1] < P[:, 0] - P[:, 1]
        lo[left] = a[left]
        hi[~left] = a[~left]
    assert np.isfinite(X).all() and np.min(X) >= 0 and np.max(X) <= 1
    assert np.max(abs((P - Q)[:, 0] - (P - Q)[:, 1])) < 1e-12
    return X, Q


def analytical_front(s, t):
    """Get primary decisions and objectives, secondary decisions and objectives, and residual.

    Primary samples are uniform in f1 minus f2, including both endpoints.
    The optional comparison grid uses uniform weights for RESOURCE and uniform
    parameters on each of the two SCHEDULING pieces. The comparison grid retains
    repeated endpoint images on RESOURCE.
    """
    if s not in {"APP-RESOURCE", "APP-SCHEDULING"} or t not in range(10):
        raise ValueError("Expected a D30 APP scenario and a state from 0 through 9")
    tau = t / 9
    u = np.linspace(0, 1, 1001)
    alt = np.zeros((len(u), 30))
    a0 = v.app_shift(s, tau)
    if s == "APP-RESOURCE":
        r = np.linspace(a0 - 0.08, a0 + 0.08, 29)
        price = 0.50 + 0.35 * (0.5 + 0.5 * np.sin(2 * np.pi * tau + 0.7))
        a = u[:, None]
        b = 1 - a
        z = np.broadcast_to(r, (1001, 29)).copy()
        for _ in range(500):
            zn = np.clip(
                (3.6 * b * r - 0.55 * price * a + 0.20 * a * z.mean(1, keepdims=True))
                / (3.6 * b + 0.20 * a),
                0,
                r,
            )
            if np.max(abs(zn - z)) < 1e-14:
                z = zn
                break
            z = zn
        alt[:, 0] = np.clip(1 - 0.35 * u / (2 * np.maximum(1 - u, 1e-300)), 0, 1)
        alt[:, 1:] = z
        alt[-1] = 0
    else:
        r = a0 + 0.1 * np.sin(np.arange(1, 30) * np.pi * tau)
        alt[:501, 1:] = np.linspace(0, 1, 501)[:, None] * r
        alt[501:, 0] = np.linspace(0, 1, 501)[1:]
        alt[501:, 1:] = r
    ends = np.stack((np.zeros(30), np.r_[1.0, r]))
    left, right = v.eval_objectives(ends, s, t, 10, count=False)
    X, Q = witness(s, t, np.linspace(left, right, 1001))
    X[[0, -1]] = ends
    Q = v.eval_objectives(X, s, t, 10, count=False)
    assert len(Q) == 1001 and (np.diff(Q[:, 0]) > 0).all() and (np.diff(Q[:, 1]) < 0).all()
    d = Q[:, 0] - Q[:, 1]
    np.testing.assert_allclose(d, np.linspace(d[0], d[-1], 1001), atol=1.0e-12, rtol=0)
    if s == "APP-RESOURCE":
        # Independent first-order optimality check. Recover weight ratio from u,
        # or from a free z coordinate when u is at its lower bound.
        x = X[1:-1]
        z = x[:, 1:]
        m = z.mean(1, keepdims=True)
        j = z.argmax(1)
        idx = np.arange(len(z))
        lam = np.where(
            x[:, 0] > 0,
            (1 - x[:, 0]) * 2 / 0.35,
            3.6 * (r[j] - z[idx, j]) / (0.55 * price + 0.20 * (z[idx, j] - m[:, 0])),
        )[:, None]
        assert (lam > 0).all()
        g = np.c_[
            np.clip(1 - 0.35 * lam / 2, 0, 1),
            np.clip((3.6 * r - 0.55 * price * lam + 0.20 * lam * m) / (3.6 + 0.20 * lam), 0, r),
        ]
        residual = np.max(abs(g - x))
    else:
        a = r.mean()
        u = X[:, 0]
        z = X[:, 1:].mean(axis=1)
        check = np.c_[0.12 * z + 0.45 * u, (1 - u) ** 1.5 + 1.35 * (a - z)]
        residual = max(np.max(abs(Q - check)), np.max(np.minimum(u, abs(z - a))))
    assert residual < 2e-12
    altf = v.eval_objectives(alt, s, t, 10, count=False)
    return X, Q, alt, altf, residual
