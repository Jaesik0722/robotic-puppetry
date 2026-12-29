"""Self-collision check of a robot trajectory (mesh vs mesh, FCL).

Links joined by fixed joints form rigid bodies; bodies directly connected by one joint, and
pairs already touching at the zero pose, are ignored.

    .venv/bin/python t2r/collision.py outputs/*/
"""
import os, sys, itertools
import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robot import Robot
from render import low_poly


class SelfCollision:
    def __init__(self, robot=None, faces=1500):
        self.r = r = robot or Robot()
        # rigid bodies: union of links over fixed joints
        body = {l: l for l in r.links}
        def find(l):
            while body[l] != l:
                l = body[l]
            return l
        for d in r.joints.values():
            if d['type'] == 'fixed':
                body[find(d['child'])] = find(d['parent'])
        self.body = {l: find(l) for l in r.links}
        self.mgr = trimesh.collision.CollisionManager()
        self.items = []  # (name, link, local T)
        for i, (link, path, Tv, _) in enumerate(r.visuals()):
            v, f = low_poly(path, faces)
            name = f'{link}#{i}'
            self.mgr.add_object(name, trimesh.Trimesh(v, f, process=False))
            self.items.append((name, link, Tv))
        adj = {frozenset((self.body[d['parent']], self.body[d['child']]))
               for d in r.joints.values() if d['type'] != 'fixed'}
        self.ignore = set(adj)
        self.ignore |= {frozenset((a, b)) for a, b in self._pairs(np.zeros(len(r.dof)))}  # touching at rest

    def _pairs(self, q):
        T = self.r.fk(q)
        for name, link, Tv in self.items:
            self.mgr.set_transform(name, T[link] @ Tv)
        _, names = self.mgr.in_collision_internal(return_names=True)
        out = set()
        for a, b in names:
            ba, bb = self.body[a.split('#')[0]], self.body[b.split('#')[0]]
            if ba != bb:
                out.add(tuple(sorted((ba, bb))))
        return out

    def check(self, q):
        return {p for p in self._pairs(q) if frozenset(p) not in self.ignore}

    def check_traj(self, Q, step=1):
        hits = {}
        for t in range(0, len(Q), step):
            for p in self.check(Q[t]):
                hits.setdefault(p, []).append(t)
        return hits


if __name__ == '__main__':
    sc = SelfCollision()
    for d in sys.argv[1:]:
        tr = np.load(os.path.join(d, 'robot_traj.npz'))
        Q = tr['q']
        hits = sc.check_traj(Q, step=2)
        frames = sorted({t for v in hits.values() for t in v})
        name = os.path.basename(d.rstrip('/'))
        print(f'{name}: colliding frames {len(frames)}/{len(range(0, len(Q), 2))}')
        for p, ts in sorted(hits.items(), key=lambda kv: -len(kv[1]))[:4]:
            print(f'    {p[0]} <-> {p[1]}: {len(ts)} frames (t={ts[0]}..{ts[-1]})')
