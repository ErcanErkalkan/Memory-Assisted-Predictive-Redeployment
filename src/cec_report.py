"""Objective-equation transcription of Jiang et al., CEC 2018, §§3.1–3.14.

The official MATLAB and C++ distributions remain separate implementations.
DF14 interprets the typeset 'xy1' in f2 as y1, consistently with f3.
"""
import numpy as np


def state_time(generation, change_interval, severity):
    if generation < 0 or change_interval <= 0 or severity <= 0:
        raise ValueError("Expected nonnegative generation and positive schedule parameters")
    return (generation // change_interval) / severity


def bounds(case, dimension):
    if not 1 <= case <= 14 or dimension < 3:
        raise ValueError("Expected DF1–DF14 and at least three variables")
    lo, hi = np.zeros(dimension), np.ones(dimension)
    if case == 3:
        lo[1:], hi[1:] = -1, 2
    if case == 4:
        lo[:], hi[:] = -2, 2
    if case in (5, 6, 8, 9):
        lo[1:] = -1
    if case == 7:
        lo[0], hi[0] = 1, 4
    if case in (10, 12, 13, 14):
        lo[2:] = -1
    return lo, hi


def square_error(x, target, offset=1):
    return ((x[:, offset:] - target) ** 2).sum(axis=1)


def shapes(case, x, t):
    u = x[:, 0]
    s = np.sin(np.pi * t / 2)
    if case == 1:
        g = 1 + square_error(x, abs(s))
        return g, np.c_[u / g, 1 - (u / g) ** (0.75 * s + 1.25)]
    if case == 2:
        r = int(np.floor((x.shape[1] - 1) * abs(s)))
        g = 1 + ((np.delete(x, r, axis=1) - abs(s)) ** 2).sum(axis=1)
        return g, np.c_[x[:, r] / g, 1 - np.sqrt(x[:, r] / g)]
    if case == 3:
        h = 1.5 + s
        g = 1 + square_error(x, (s + u ** h)[:, None])
        return g, np.c_[u / g, 1 - (u / g) ** h]
    if case == 4:
        b = 1 + abs(np.cos(np.pi * t / 2))
        g = 1 + square_error(x, s * u[:, None] ** 2 / np.arange(2, x.shape[1] + 1))
        return g, abs(np.c_[u - s, u - s - b]) ** (1.5 + s)
    if case == 5:
        ripple = 0.02 * np.sin(np.floor(10 * s) * np.pi * u)
        return 1 + square_error(x, s), np.c_[u + ripple, 1 - u + ripple]
    if case == 6:
        y = x[:, 1:] - s
        g = 1 + (abs(s) * y ** 2 + 20 * np.sin(np.pi * y) ** 2).sum(axis=1)
        ripple = 0.1 * np.sin(3 * np.pi * u)
        return g, np.maximum(0.0, np.c_[u + ripple, 1 - u + ripple]) ** (0.2 + 2.8 * abs(s))
    if case == 7:
        target = 1 / (1 + np.exp(5 * np.cos(np.pi * t / 2) * (u - 2.5)))
        return 1 + square_error(x, target[:, None]), np.c_[(1 + t) / u, u / (1 + t)]
    if case == 8:
        target = s * np.sin(4 * np.pi * u ** (100 * s ** 2)) / (1 + abs(s))
        ripple = 0.1 * np.sin(3 * np.pi * u)
        return 1 + square_error(x, target[:, None]), np.c_[u + ripple, (1 - u + ripple) ** (2.25 + 2 * np.cos(2 * np.pi * t))]
    if case == 9:
        n = 1 + np.floor(10 * abs(s))
        target = np.cos(4 * t + u[:, None] + x[:, :-1])
        ripple = np.maximum(0, (1 / (2 * n) + 0.1) * np.sin(2 * n * np.pi * u))
        return 1 + square_error(x, target), np.c_[u + ripple, 1 - u + ripple]
    a = x[:, :2] * np.pi / 2
    s1, s2 = np.sin(a).T
    c1, c2 = np.cos(a).T
    if case == 10:
        target = np.sin(2 * np.pi * x[:, :2].sum(axis=1)) / (1 + abs(s))
        return 1 + square_error(x, target[:, None], 2), np.c_[s1, s2 * c1, c2 * c1] ** (2.25 + 2 * np.cos(np.pi * t / 2))
    if case == 11:
        a = np.pi * abs(s) / 6 + (np.pi / 2 - np.pi * abs(s) / 3) * x[:, :2]
        s1, s2 = np.sin(a).T
        c1, c2 = np.cos(a).T
        return 1 + abs(s) + square_error(x, (0.5 * abs(s) * u)[:, None], 2), np.c_[s1, s2 * c1, c2 * c1]
    if case == 12:
        # The trigonometric product is exactly zero if either floor index is even.
        k = np.floor(10 * np.sin(np.pi * t) * (2 * x[:, :2] - 1))
        holes = (np.remainder(k, 2) != 0).all(axis=1)
        return 1 + square_error(x, np.sin(t * u)[:, None], 2) + holes, np.c_[c1 * c2, c1 * s2, s1]
    if case == 13:
        wave = np.cos(np.floor(6 * s) * np.pi * x[:, :2]) ** 2
        return 1 + square_error(x, s, 2), np.c_[c1 ** 2, c2 ** 2, s1 ** 2 + s2 ** 2 + wave[:, 0] * s1 + wave[:, 1] * s2]
    y = 0.5 + s * (u - 0.5)
    r = 0.05 * np.sin(6 * np.pi * y)
    w = x[:, 1]
    v = 0.05 * np.sin(6 * np.pi * w)
    return 1 + square_error(x, s, 2), np.c_[1 - y + r, (1 - w + v) * (y + r), (w + v) * (y + r)]


def objectives(case, x, t):
    g, f = shapes(case, x, t)
    out = g[:, None] * f
    if case <= 3:
        out[:, 0] = x[:, int(np.floor((x.shape[1] - 1) * abs(np.sin(np.pi*t/2)))) if case == 2 else 0]
    return out


def witnesses(case, n, t):
    lo, hi = bounds(case, n)
    u = np.linspace(lo[0], hi[0], 1001 if case < 10 else 31)
    s = np.sin(np.pi*t/2)
    if case == 4:
        u = np.linspace(s, min(2, s + 1 + abs(np.cos(np.pi*t/2))), len(u))
    if case >= 10:
        u, w = (a.ravel() for a in np.meshgrid(u, np.linspace(0, 1, 31)))
    x = np.zeros((len(u), n))
    x[:, 0] = u
    if case in (1, 2):
        x[:, 1:] = abs(s)
        if case == 2:
            x[:, 0] = abs(s)
            x[:, int(np.floor((n-1) * abs(s)))] = u
    elif case == 3:
        x[:, 1:] = (s + u ** (1.5 + s))[:, None]
    elif case == 4:
        x[:, 1:] = s * u[:, None] ** 2 / np.arange(2, n+1)
    elif case in (5, 6):
        x[:, 1:] = s
    elif case == 7:
        x[:, 1:] = (1 / (1 + np.exp(5 * np.cos(np.pi*t/2) * (u - 2.5))))[:, None]
    elif case == 8:
        x[:, 1:] = (s * np.sin(4 * np.pi * u ** (100 * s**2)) / (1 + abs(s)))[:, None]
    elif case == 9:
        for i in range(1, n):
            x[:, i] = np.cos(4 * t + u + x[:, i-1])
    elif case == 10:
        x[:, 2:] = (np.sin(2*np.pi*(u+w))/(1+abs(s)))[:, None]
    elif case == 11:
        x[:, 2:] = (0.5 * abs(s) * u)[:, None]
    elif case == 12:
        kt = 10 * np.sin(np.pi*t)
        x[:, 2:] = np.sin(t*u)[:, None]
    else:
        x[:, 2:] = s
    if case >= 10:
        x[:, 1] = w
    if case == 12:
        keep = (~(np.floor(kt*(2*x[:, :2]-1)) % 2 != 0).all(axis=1))
        x = x[keep]
    assert (x >= lo).all() and (x <= hi).all()
    return x
