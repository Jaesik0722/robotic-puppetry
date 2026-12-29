"""Offline preview: human skeleton (left) next to the retargeted robot (right).

    .venv/bin/python t2r/render.py outputs/<motion>/ [--frames 0,10,20 --out grid.png] [--mp4]
"""
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robot import Robot
from retarget import to_robot

CHAINS = [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]
CHAIN_COLORS = ['#888', '#888', '#333', '#d62728', '#1f77b4']  # right = red, left = blue
_mesh_cache = {}


def low_poly(path, faces=400):
    if path not in _mesh_cache:
        import trimesh, fast_simplification
        m = trimesh.load(path, force='mesh')
        if len(m.faces) > faces:
            v, f = fast_simplification.simplify(m.vertices, m.faces, target_reduction=1 - faces / len(m.faces))
        else:
            v, f = m.vertices, m.faces
        _mesh_cache[path] = (np.asarray(v), np.asarray(f))
    return _mesh_cache[path]


def robot_polys(robot, q):
    T = robot.fk(q)
    polys, cols = [], []
    for link, path, Tv, rgba in robot.visuals():
        v, f = low_poly(path)
        G = T[link] @ Tv
        V = v @ G[:3, :3].T + G[:3, 3]
        side = link.endswith('_R'), link.endswith('_L')
        c = np.array(rgba[:3]) * 0.8 + (np.array([0.25, 0, 0]) if side[0] else np.array([0, 0, 0.25]) if side[1] else 0)
        polys.append(V[f]); cols += [np.clip(c, 0, 1)] * len(f)
    return np.concatenate(polys), np.array(cols), T


def setup(ax, center, half):
    ax.set_xlim(center[0] - half, center[0] + half); ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.view_init(elev=12, azim=-70)  # robot faces -y: look from the front-left
    ax.set_box_aspect((1, 1, 1)); ax.set_axis_off()


def draw(fig, robot, J, q, t, title=''):
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    Jr = to_robot(J)
    c = Jr[0, 0].copy(); c[2] = Jr[0, :, 2].min() + 0.9
    segs = [[(Jr[t, a]), (Jr[t, b])] for ch in CHAINS for a, b in zip(ch[:-1], ch[1:])]
    cols = [CHAIN_COLORS[i] for i, ch in enumerate(CHAINS) for _ in ch[:-1]]
    ax1.add_collection3d(Line3DCollection(segs, colors=cols, linewidths=3))
    ax1.scatter(*Jr[t].T, s=8, c='k')
    setup(ax1, c, 0.9)
    ax1.set_title(f'human  t={t}', fontsize=9)
    P, C, _ = robot_polys(robot, q[t])
    pc = Poly3DCollection(P, facecolors=C, edgecolors='none', linewidths=0)
    ax2.add_collection3d(pc)
    setup(ax2, np.array([0.19, 0.20, 0.30]), 0.45)
    ax2.set_title('robot', fontsize=9)
    fig.suptitle(title, fontsize=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('motion_dir')
    ap.add_argument('--frames', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--mp4', action='store_true')
    ap.add_argument('--step', type=int, default=1)
    a = ap.parse_args()
    robot = Robot()
    J = np.load(os.path.join(a.motion_dir, 'joints.npy'))
    tr = np.load(os.path.join(a.motion_dir, 'robot_traj.npz'))
    q, fps = tr['q'], int(tr['fps'])
    prompt = json.load(open(os.path.join(a.motion_dir, 'meta.json')))['prompt']
    if a.mp4:
        import imageio.v2 as imageio
        out = a.out or os.path.join(a.motion_dir, 'preview.mp4')
        w = imageio.get_writer(out, fps=fps / a.step, macro_block_size=1)
        fig = plt.figure(figsize=(9, 4.5), dpi=100)  # 900x450: even size for H.264
        for t in range(0, len(q), a.step):
            fig.clf(); draw(fig, robot, J, q, t, prompt)
            fig.canvas.draw(); w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        w.close(); print('wrote', out)
    else:
        frames = [int(x) for x in a.frames.split(',')] if a.frames else list(np.linspace(0, len(q) - 1, 4).astype(int))
        fig = plt.figure(figsize=(8, 4 * len(frames)), dpi=80)
        subs = fig.subfigures(len(frames), 1)
        for sf, t in zip(np.atleast_1d(subs), frames):
            draw(sf, robot, J, q, t, prompt if t == frames[0] else '')
        out = a.out or os.path.join(a.motion_dir, 'frames.png')
        fig.savefig(out); print('wrote', out)


if __name__ == '__main__':
    main()
