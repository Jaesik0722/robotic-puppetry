"""Retarget HumanML3D joints (T, 22, 3) onto the robot upper body ("vector IK").

    .venv/bin/python t2r/retarget.py outputs/<motion>/   [--yaw-follow 1.0]
writes outputs/<motion>/robot_traj.npz  (q: (T, 20) rad, joint_names, fps, errors_deg)

Targets are directions/orientations relative to the parent body part, so no scaling between
human and robot is needed. Clavicle, head and trunk match the change from a neutral standing
pose (human_rest.json); arms match absolute directions in the chest frame.
"""
import argparse, json, os, sys
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robot import Robot, ROOT

# HumanML3D / SMPL joint indices
PELVIS, L_HIP, R_HIP, SPINE1, SPINE2, SPINE3, NECK, HEAD = 0, 1, 2, 3, 6, 9, 12, 15
L_COLLAR, R_COLLAR, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 13, 14, 16, 17, 18, 19, 20, 21
SIDES = {'_L': (L_COLLAR, L_SHO, L_ELB, L_WRI), '_R': (R_COLLAR, R_SHO, R_ELB, R_WRI)}

# HumanML3D: y up, faces +z, left = +x  ->  robot: z up, faces -y, left = +x
H2R = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
REST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'human_rest.json')

W = dict(bust=1.0, trunk=0.7, upper=1.0, fore=1.0, clav=0.6, head=0.6, smooth=0.25, neutral=0.03,
         hands=2.0)  # hands: relative hand position, only when the human's hands are close
HANDS_SIGMA = 0.25  # m (human): hand term weight = exp(-(d/sigma)^2)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def min_rot(a, b):
    """Smallest rotation taking unit vector a to unit vector b."""
    v = np.cross(a, b); c = a @ b
    if c < -0.999999:
        p = unit(np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0]))
        return Rot.from_rotvec(np.pi * p).as_matrix()
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def to_robot(J):
    return J @ H2R.T


def chest_frame(J):
    """Columns: left, back, up (robot convention)."""
    z = unit(J[..., NECK, :] - J[..., SPINE1, :])
    x = J[..., L_COLLAR, :] - J[..., R_COLLAR, :]
    x = unit(x - (x * z).sum(-1, keepdims=True) * z)
    y = np.cross(z, x)
    return np.stack([x, y, z], -1)


def heading(J):
    l = J[..., L_HIP, :] - J[..., R_HIP, :]
    return np.unwrap(np.arctan2(l[..., 1], l[..., 0]))


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# ----------------------------------------------------------------------------
def human_features(J):
    """Per-frame human vectors in robot convention, heading NOT removed."""
    C = chest_frame(J)
    f = dict(C=C, heading=heading(J), trunk=unit(J[:, SPINE3] - J[:, PELVIS]))
    to_chest = lambda v: np.einsum('tji,tj->ti', C, unit(v))  # C^T v
    f['head'] = to_chest(J[:, HEAD] - J[:, NECK])
    for s, (col, sho, elb, wri) in SIDES.items():
        f['clav' + s] = to_chest(J[:, sho] - J[:, col])
        f['upper' + s] = to_chest(J[:, elb] - J[:, sho])
        f['fore' + s] = to_chest(J[:, wri] - J[:, elb])
    f['hands'] = np.einsum('tji,tj->ti', C, J[:, L_WRI] - J[:, R_WRI])  # chest coords, metres
    f['arm_len'] = np.mean([np.linalg.norm(J[:, e] - J[:, s_], axis=-1).mean() + np.linalg.norm(J[:, w] - J[:, e], axis=-1).mean()
                            for _, s_, e, w in SIDES.values()])
    return f


def calibrate(joints_npy):
    """Neutral-pose reference from a 'standing still' motion."""
    J = to_robot(np.load(joints_npy))
    # keep the calmest 25% of frames (generated "standing" motions still fidget)
    speed = np.linalg.norm(np.diff(J - J[:, :1], axis=0), axis=-1).sum(-1)
    calm = np.argsort(np.r_[speed[0], speed])[:max(10, len(J) // 4)]
    J = J[np.sort(calm)]
    f = human_features(J)
    Rref = np.stack([Rz(-h) for h in f['heading']])
    C0 = Rot.from_matrix(np.einsum('tij,tjk->tik', Rref, f['C'])).mean().as_matrix()
    rest = {'C0': C0.tolist(), 'trunk': unit(np.einsum('tij,tj->ti', Rref, f['trunk']).mean(0)).tolist()}
    for k in ['head', 'clav_L', 'clav_R']:
        rest[k] = unit(f[k].mean(0)).tolist()
    json.dump(rest, open(REST_FILE, 'w'), indent=1)
    return rest


# ----------------------------------------------------------------------------
class Retargeter:
    def __init__(self, robot=None, yaw_follow=1.0):
        self.r = robot or Robot()
        self.yaw_follow = yaw_follow
        self.rest = {k: np.array(v) for k, v in json.load(open(REST_FILE)).items()}
        r = self.r
        T0 = r.fk(np.zeros(len(r.dof)))
        P = lambda k, T=T0: r.point_world(r.points[k], T)
        self.R_bust0 = T0['bust'][:3, :3]
        # robot rest directions in its canonical bust frame (== world at zero pose)
        self.rob_rest = {'trunk': unit(P('waist_center') - P('base_center')),
                         'head': unit(P('head_top') - P('neck_center'))}
        for s in SIDES:
            self.rob_rest['clav' + s] = unit(P('shoulder' + s) - P('clav' + s))
        self.links = tuple(sorted({'bust'} | {l for l, _ in r.points.values()}))
        self.lb, self.ub = self._bounds()
        self.rob_arm_len = np.mean([np.linalg.norm(P('elbow' + s) - P('shoulder' + s)) + np.linalg.norm(P('hand' + s) - P('elbow' + s))
                                    for s in SIDES])

    def _bounds(self):
        r = self.r
        n = len(r.dof)
        # URDF joints are continuous; until the real limits are known allow +-1.5 turn-halves so the
        # solver is not stuck at an artificial +-180 deg wall
        lb, ub = np.full(n, -1.5 * np.pi), np.full(n, 1.5 * np.pi)
        lb[r.dof_index['base_yaw_joint']], ub[r.dof_index['base_yaw_joint']] = -4 * np.pi, 4 * np.pi
        # elbow: from straight to ~150 deg flexion, in the anatomical direction
        for s in SIDES:
            i = r.dof_index['elbow_pitch_joint' + s]
            qs = np.linspace(-np.pi, np.pi, 721)
            ang = []
            for qe in qs:
                q = np.zeros(n); q[i] = qe
                T = r.fk(q)
                u = unit(r.point_world(r.points['elbow' + s], T) - r.point_world(r.points['shoulder' + s], T))
                f = unit(r.point_world(r.points['hand' + s], T) - r.point_world(r.points['elbow' + s], T))
                ang.append(np.arccos(np.clip(u @ f, -1, 1)))
            ang = np.array(ang)
            q_straight = qs[np.argmin(ang)]
            # flexion direction: the side of "straight" where the hand ends up more forward (-y)
            hand_y = []
            for d in (+1, -1):
                q = np.zeros(n); q[i] = q_straight + d * 0.5
                hand_y.append(r.point_world(r.points['hand' + s], r.fk(q))[1])
            sgn = 1 if hand_y[0] < hand_y[1] else -1
            lo, hi = sorted([q_straight - sgn * 0.05, q_straight + sgn * np.radians(150)])
            lb[i], ub[i] = lo, hi
            self.elbow_info = getattr(self, 'elbow_info', {}) | {s: (q_straight, sgn)}
        # real motor ranges (config/robot_map.json from make_motor_map.py / calibration)
        map_path = os.path.join(ROOT, 'config', 'robot_map.json')
        self.motor_limited = os.path.exists(map_path)
        if self.motor_limited:
            tpr = 4096 / (2 * np.pi)
            for m in json.load(open(map_path))['motors']:
                if m['joint'] not in r.dof_index:
                    continue
                i = r.dof_index[m['joint']]
                lo, hi = sorted(((tick - m['zero_tick']) / (m['sign'] * tpr)) for tick in (m['min'] + 15, m['max'] - 15))
                lb[i], ub[i] = max(lb[i], lo), min(ub[i], hi)
                if lb[i] >= ub[i]:  # the anatomical elbow range and the motor range do not overlap
                    lb[i], ub[i] = lo, hi
        return lb, ub

    # ------------------------------------------------------------------
    def targets(self, J):
        f = human_features(J)
        h = f['heading']
        yaw = -(h[0] + (1 - self.yaw_follow) * (h - h[0]))
        Rref = np.stack([Rz(a) for a in yaw])
        C = np.einsum('tij,tjk->tik', Rref, f['C'])
        tg = {'K': np.einsum('tij,kj->tik', C, self.rest['C0'])}  # bust rotation from rest (world)
        trunk = np.einsum('tij,tj->ti', Rref, f['trunk'])
        tg['trunk'] = np.stack([min_rot(self.rest['trunk'], unit(d)) @ self.rob_rest['trunk'] for d in trunk])
        for k in ['head', 'clav_L', 'clav_R']:
            tg[k] = np.stack([min_rot(self.rest[k], d) @ self.rob_rest[k] for d in f[k]])  # bust-canonical
        for s in SIDES:
            tg['upper' + s], tg['fore' + s] = f['upper' + s], f['fore' + s]   # chest coords
        tg['hands'] = f['hands'] * (self.rob_arm_len / f['arm_len'])            # chest coords, robot scale
        tg['hands_w'] = np.exp(-(np.linalg.norm(f['hands'], axis=-1) / HANDS_SIGMA) ** 2)
        return tg

    def residual(self, q, tg, t, q_prev):
        r = self.r
        T = r.fk(q, self.links)
        P = lambda k: r.point_world(r.points[k], T)
        Kc = T['bust'][:3, :3] @ self.R_bust0.T
        res = [W['bust'] * Rot.from_matrix(tg['K'][t].T @ Kc).as_rotvec(),
               W['trunk'] * (unit(P('waist_center') - P('base_center')) - tg['trunk'][t]),
               W['head'] * (unit(P('head_top') - P('neck_center')) - Kc @ tg['head'][t])]
        for s in SIDES:
            res += [W['clav'] * (unit(P('shoulder' + s) - P('clav' + s)) - Kc @ tg['clav' + s][t]),
                    W['upper'] * (unit(P('elbow' + s) - P('shoulder' + s)) - Kc @ tg['upper' + s][t]),
                    W['fore'] * (unit(P('hand' + s) - P('elbow' + s)) - Kc @ tg['fore' + s][t])]
        res.append(W['hands'] * tg['hands_w'][t] * (P('hand_L') - P('hand_R') - Kc @ tg['hands'][t]) / 0.1)
        res += [W['smooth'] * (q - q_prev), W['neutral'] * q]
        return np.concatenate(res)

    def errors_deg(self, q, tg, t):
        """Angle error per target (deg)."""
        r = self.r
        T = r.fk(q, self.links)
        P = lambda k: r.point_world(r.points[k], T)
        Kc = T['bust'][:3, :3] @ self.R_bust0.T
        ang = lambda a, b: np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1)))
        e = {'bust': np.degrees(np.linalg.norm(Rot.from_matrix(tg['K'][t].T @ Kc).as_rotvec())),
             'trunk': ang(P('waist_center') - P('base_center'), tg['trunk'][t]),
             'head': ang(P('head_top') - P('neck_center'), Kc @ tg['head'][t])}
        for s in SIDES:
            e['clav' + s] = ang(P('shoulder' + s) - P('clav' + s), Kc @ tg['clav' + s][t])
            e['upper' + s] = ang(P('elbow' + s) - P('shoulder' + s), Kc @ tg['upper' + s][t])
            e['fore' + s] = ang(P('hand' + s) - P('elbow' + s), Kc @ tg['fore' + s][t])
        e['hands_cm'] = 100 * tg['hands_w'][t] * np.linalg.norm(P('hand_L') - P('hand_R') - Kc @ tg['hands'][t])
        return e

    def _ls(self, q0, tg, t, q_prev, nfev=100):
        q0 = np.clip(q0, self.lb + 1e-6, self.ub - 1e-6)
        return least_squares(self.residual, q0, bounds=(self.lb, self.ub), args=(tg, t, q_prev), max_nfev=nfev)

    def _arm_err(self, q, tg, t):
        e = self.errors_deg(q, tg, t)
        return max(v for k, v in e.items() if k.startswith(('upper', 'fore')) and tg['hands_w'][t] < 0.3)\
            if tg['hands_w'][t] < 0.3 else e['hands_cm']

    def solve(self, J_human, restarts0=40, restarts=12, retry_deg=8.0, seed=0):
        J = to_robot(J_human)
        tg = self.targets(J)
        n, Tn = len(self.r.dof), len(J)
        rng = np.random.default_rng(seed)
        lo, hi = np.maximum(self.lb, -np.pi), np.minimum(self.ub, np.pi)
        # frame 0: multi-start, the "previous" pose is the candidate itself (no smoothness pull)
        best = None
        for k in range(restarts0):
            q0 = np.zeros(n) if k == 0 else rng.uniform(lo, hi)
            sol = self._ls(q0, tg, 0, np.clip(q0, self.lb, self.ub), nfev=300)
            sol = self._ls(sol.x, tg, 0, sol.x, nfev=100)
            if best is None or sol.cost < best.cost:
                best = sol
        q = best.x
        arm_idx = [i for i, nm in enumerate(self.r.dof) if nm.startswith(('shoulder', 'elbow'))]
        Q, E = np.zeros((Tn, n)), []
        for t in range(Tn):
            q_prev = q.copy()
            sol = self._ls(q, tg, t, q_prev)
            if self._arm_err(sol.x, tg, t) > retry_deg:  # stuck in a bad branch: perturb the arms
                for _ in range(restarts):
                    q0 = sol.x.copy()
                    q0[arm_idx] += rng.normal(0, 0.8, len(arm_idx))
                    cand = self._ls(q0, tg, t, q_prev)
                    if cand.cost < sol.cost:
                        sol = cand
            q = sol.x
            Q[t] = q
            E.append(self.errors_deg(q, tg, t))
        errs = {k: np.array([e[k] for e in E]) for k in E[0]}
        return Q, errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('motion_dirs', nargs='+')
    ap.add_argument('--yaw-follow', type=float, default=1.0, help='1: base yaw follows the human turning, 0: ignore')
    ap.add_argument('--calibrate', help='joints.npy of a neutral standing motion -> human_rest.json')
    a = ap.parse_args()
    if a.calibrate:
        calibrate(a.calibrate)
        print('wrote', REST_FILE)
    rt = Retargeter(yaw_follow=a.yaw_follow)
    for d in a.motion_dirs:
        J = np.load(os.path.join(d, 'joints.npy'))
        fps = json.load(open(os.path.join(d, 'meta.json')))['fps']
        Q, errs = rt.solve(J)
        np.savez(os.path.join(d, 'robot_traj.npz'), q=Q, joint_names=np.array(rt.r.dof), fps=fps,
                 **{'err_' + k: v for k, v in errs.items()})
        summary = '  '.join(f'{k}:{v.mean():.0f}/{v.max():.0f}' for k, v in errs.items())
        vmax = np.degrees(np.abs(np.diff(Q, axis=0)).max() * fps)
        print(f'{os.path.basename(d.rstrip("/"))}: T={len(Q)} maxvel={vmax:.0f}deg/s | err mean/max deg: {summary}')


if __name__ == '__main__':
    main()
