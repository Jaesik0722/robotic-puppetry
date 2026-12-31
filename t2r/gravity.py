"""Estimated worst-case gravity load per joint, as a starting point for config/teleop.json.

    .venv/bin/python t2r/gravity.py

The URDF masses are 1000x too small (density 1 kg/m3 instead of 1000), so printed parts are scaled
by 1000 (solid plastic, no infill/screws/cables) and the motors use their catalogue mass.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robot import Robot
from retarget import Retargeter

MASS_SCALE, X540_KG, XM430_KG = 1000.0, 0.165, 0.082
KT = {'head': 1.783, 'other': 1.449}  # Nm/A at stall, 12 V (XM430-W350 / XH540-W150)


class Gravity:
    def __init__(self, robot):
        self.r = r = robot
        self.m, self.c = {}, {}
        for l, e in r.links.items():
            i = e.find('inertial')
            if i is None:
                continue
            self.m[l] = X540_KG if l.startswith('dc13_x540') else XM430_KG if l.startswith('dummy_dc12') else \
                float(i.find('mass').get('value')) * MASS_SCALE
            self.c[l] = np.array([float(v) for v in i.find('origin').get('xyz').split()])
        kids = {}
        for d in r.joints.values():
            kids.setdefault(d['parent'], []).append(d['child'])
        sub = lambda l: [l] + [x for k in kids.get(l, []) for x in sub(k)]
        self.sub = {n: [l for l in sub(r.joints[n]['child']) if l in self.m] for n in r.dof}

    def torque(self, q):
        """Gravity torque about every joint axis (Nm), base standing upright."""
        T = self.r.fk(q)
        P = {l: T[l][:3, :3] @ c + T[l][:3, 3] for l, c in self.c.items()}
        out = []
        for n in self.r.dof:
            p, a = self.r.joint_axis_world(n, T)
            F = np.array([[0, 0, -9.81 * self.m[l]] for l in self.sub[n]])
            out.append(a @ np.cross(np.array([P[l] for l in self.sub[n]]) - p, F).sum(0))
        return np.array(out)


if __name__ == '__main__':
    r = Robot(); g = Gravity(r); rt = Retargeter(r)
    q = np.random.default_rng(0).uniform(rt.lb, rt.ub, (6000, len(r.dof)))
    free = np.abs([g.torque(x) for x in q]).max(0)
    q[:, :5] = 0
    up = np.abs([g.torque(x) for x in q]).max(0)
    print(f'{"joint":26s} trunk upright: Nm    mA   | trunk anywhere: Nm    mA')
    for i, n in enumerate(r.dof):
        kt = KT['head' if n.startswith('head') else 'other']
        print(f'{n:26s} {up[i]:17.2f} {up[i] / kt * 1000:5.0f}   | {free[i]:18.2f} {free[i] / kt * 1000:5.0f}')
