"""Validate the report-equation transcription and identify its scope."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

import cec_report as c


def independent(case, x, t):
    """Scalar cross-check using the functions as printed in the PDF."""
    u, w, *tail = list(x)
    G = math.sin(math.pi * t / 2)
    def sq(target, offset=1):
        return sum((a-b)**2 for a,b in zip(x[offset:], np.broadcast_to(target,(len(x)-offset,))))
    if case in (1, 2, 3):
        if case == 1:
            g, p = 1+sq(abs(G)), 0.75*G+1.25
        elif case == 2:
            i = math.floor((len(x)-1)*abs(G))
            g, p = 1+sum((a-abs(G))**2 for j,a in enumerate(x) if j != i), 0.5
            u = x[i]
        else:
            p = 1.5+G
            g = 1+sq(G+u**p)
        return u, g-g*(u/g)**p
    if case == 4:
        g = 1+sq([G*u*u/i for i in range(2,len(x)+1)])
        p = 1.5+G
        return g*abs(u-G)**p, g*abs(u-G-1-abs(math.cos(math.pi*t/2)))**p
    if case == 5:
        g = 1+sq(G)
        r = 0.02*math.sin(math.floor(10*G)*math.pi*u)
        return g*(u+r), g*(1-u+r)
    if case == 6:
        g = 1+sum(abs(G)*(a-G)**2-10*math.cos(2*math.pi*(a-G))+10 for a in x[1:])
        r, p = 0.1*math.sin(3*math.pi*u), 0.2+2.8*abs(G)
        return g*(u+r)**p, g*(1-u+r)**p
    if case == 7:
        g = 1+sq(1/(1+math.exp(5*math.cos(math.pi*t/2)*(u-2.5))))
        return (1+t)*g/u, g*u/(1+t)
    if case == 8:
        g = 1+sq(G*math.sin(4*math.pi*u**(100*G*G))/(1+abs(G)))
        r = 0.1*math.sin(3*math.pi*u)
        return g*(u+r), g*(1-u+r)**(2.25+2*math.cos(2*math.pi*t))
    if case == 9:
        g = 1+sq([math.cos(4*t+u+a) for a in x[:-1]])
        n = 1+math.floor(10*abs(G))
        r = max(0,(1/(2*n)+0.1)*math.sin(2*n*math.pi*u))
        return g*(u+r), g*(1-u+r)
    a, b = math.pi*u/2, math.pi*w/2
    if case == 10:
        g = 1+sq(math.sin(2*math.pi*(u+w))/(1+abs(G)), 2)
        h = 2.25+2*math.cos(math.pi*t/2)
        return tuple(g*z**h for z in [math.sin(a), math.sin(b)*math.cos(a), math.cos(a)*math.cos(b)])
    if case == 11:
        g = 1+abs(G)+sq(abs(G)*u/2, 2)
        a = math.pi*abs(G)/6+(math.pi/2-math.pi*abs(G)/3)*u
        b = math.pi*abs(G)/6+(math.pi/2-math.pi*abs(G)/3)*w
        return g*math.sin(a), g*math.cos(a)*math.sin(b), g*math.cos(a)*math.cos(b)
    if case == 12:
        k = 10*math.sin(math.pi*t)
        holes = abs(math.prod(math.sin(math.pi*math.floor(k*(2*z-1))/2) for z in [u,w]))
        g = 1+sq(math.sin(t*u), 2)+holes
        return g*math.cos(a)*math.cos(b), g*math.cos(a)*math.sin(b), g*math.sin(a)
    if case == 13:
        g = 1+sq(G, 2)
        p = math.floor(6*G)*math.pi
        mixed = sum(math.sin(math.pi*z/2)*(math.sin(math.pi*z/2)+math.cos(p*z)**2) for z in [u,w])
        return g*math.cos(a)**2, g*math.cos(b)**2, g*mixed
    g = 1+sq(G, 2)
    y = 0.5+G*(u-0.5)
    ripple = lambda z: 0.05*math.sin(6*math.pi*z)
    return g*(1-y+ripple(y)), g*(1-w+ripple(w))*(y+ripple(y)), g*(w+ripple(w))*(y+ripple(y))


def main(directory):
    rng = np.random.default_rng(1989464)
    rows = []
    for case in range(1, 15):
        for n in (10, 30):
            lo, hi = c.bounds(case,n)
            max_error = max_pf_error = 0.
            total = witnesses = 0
            for j in range(21):
                t = c.state_time(j*10,10,10)
                assert c.state_time(j*10+9,10,10) == t
                x = np.vstack((lo,hi,rng.uniform(lo,hi,size=(256,n))))
                f = c.objectives(case,x,t)
                np.testing.assert_equal(f.shape,(len(x),2 if case < 10 else 3))
                expected = np.asarray([independent(case,a,t) for a in x])
                np.testing.assert_allclose(f,expected,rtol=2e-12,atol=3e-12)
                max_error = max(max_error,float(np.max(abs(f-expected))))
                total += len(f)
                w = c.witnesses(case,n,t)
                g,_ = c.shapes(case,w,t)
                radius = 1+abs(np.sin(np.pi*t/2)) if case == 11 else 1.
                np.testing.assert_allclose(g,radius,rtol=0,atol=3e-12)
                front = c.objectives(case,w,t)
                if case == 7:
                    residual = abs(np.prod(front,axis=1)-1)
                elif case == 10:
                    residual = abs((front**(2/(2.25+2*np.cos(np.pi*t/2)))).sum(axis=1)-1)
                elif case in (11,12):
                    residual = abs(np.linalg.norm(front,axis=1)-radius)
                else:
                    residual = abs(g-radius)
                max_pf_error = max(max_pf_error,float(max(residual)))
                assert max_pf_error < 3e-12
                witnesses += len(front)
            rows.append(dict(case=f"DF{case}",dimension=n,objective_vectors=total,
                             minimum_penalty_witnesses=witnesses,max_objective_error=max_error,
                             max_geometry_error=max_pf_error,
                             model="report objective transcription; no executable C++/MATLAB parity"))
    with (directory/"benchmark_validation.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(sum(r["objective_vectors"] for r in rows), "objective vector cross-checks")
    print(sum(r["minimum_penalty_witnesses"] for r in rows), "feasible minimum penalty witnesses")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
