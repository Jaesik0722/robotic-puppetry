"""Build config/robot_map.json (URDF joint <-> Dynamixel motor) from config/motors.txt.

    .venv/bin/python t2r/make_motor_map.py

- Motor id, range and the meaning of the range ends come from motors.txt.
- sign: from the labels ("... ~ 3072(body turn right)" means ticks go up when the body turns
  right); the URDF tells which joint direction produces that motion.
- zero_tick (tick at URDF angle 0): tick 2048 on every motor = "reference pose" (torso + head
  upright, shoulders level, arms hanging straight down, elbows straight). Confirmed by the user
  on 2026-12-15. `robot_play.py --calibrate` (robot held in that pose) can fine-tune the
  offsets for assembly tolerances.
"""
import json, os, re, sys
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robot import Robot, ROOT

MOTORS_TXT = os.path.join(ROOT, 'config', 'motors.txt')
MAP_JSON = os.path.join(ROOT, 'config', 'robot_map.json')
TPR = 4096 / (2 * np.pi)  # ticks per radian

# motor name -> URDF joint, and what "moving toward the max-tick label" means, as a metric that
# must INCREASE. Metrics are evaluated at the URDF zero pose (see metric()).
SPEC = {
    'lower_body_yaw': ('base_yaw_joint', 'turn_right'),
    'lower_body_pitch': ('base_pitch_joint', 'head_front'),
    'lower_body_roll': ('base_roll_joint', 'head_left'),
    'upper_body_roll': ('waist_roll_joint', 'head_left'),
    'upper_body_pitch': ('waist_pitch_joint', 'head_front'),
    'head_yaw': ('head_yaw_joint', 'look_right'),
    'head_roll': ('head_roll_joint', 'headtop_right'),
    'headd_pitch': ('head_pitch_joint', 'headtop_front'),
    'head_pitch': ('head_pitch_joint', 'headtop_front'),
}
for side, S in (('right', '_R'), ('left', '_L')):
    SPEC[f'{side}_collar_roll'] = (f'shoulder_yaw_joint{S}', None)       # back ~ front
    SPEC[f'{side}_collar_pitch'] = (f'shoulder_roll_joint_1{S}', None)    # up ~ down
    SPEC[f'{side}_shoulder_pitch'] = (f'shoulder_roll_joint{S}', None)    # right ~ left (sideways)
    SPEC[f'{side}_shoulder_roll'] = (f'shoulder_pitch_joint{S}', None)    # front ~ back
    SPEC[f'{side}_elbow_yaw'] = (f'elbow_yaw_joint{S}', None)             # left ~ right (twist)
    SPEC[f'{side}_elbow_pitch'] = (f'elbow_pitch_joint{S}', None)         # center ~ front

MODEL_OF = lambda name: 'XM430' if name.startswith('head') else 'XM540'
MAX_SPEED_DEG = {'XM540': 120.0, 'XM430': 200.0}  # conservative command caps (deg/s); bus has XH540-W150 + XM430-W350


def parse_motors(path=MOTORS_TXT):
    out = []
    for line in open(path):
        m = re.match(r'\s*(\d+)\s*:\s*(\w+)\s+(\d+)\s*\(([^)]*)\)\s*~\s*(\d+)\s*\(([^)]*)\)', line)
        if m:
            i, name, lo, lo_lab, hi, hi_lab = m.groups()
            out.append(dict(id=int(i), name=name, min=int(lo), min_label=lo_lab.strip(),
                            max=int(hi), max_label=hi_lab.strip()))
    return out


def direction_metric(robot, joint, label, side):
    """Scalar that increases when the robot moves toward `label` (text from motors.txt)."""
    r = robot
    lab = label.lower()
    T0 = r.fk(np.zeros(len(r.dof)))
    Rh0, Rb0 = T0['head'][:3, :3], T0['bust'][:3, :3]
    P = lambda k, T: r.point_world(r.points[k], T)

    def m(T):
        head_top = P('head_top', T); neck = P('neck_center', T)
        bust_fwd = T['bust'][:3, :3] @ Rb0.T @ np.array([0, -1, 0])
        head_fwd = T['head'][:3, :3] @ Rh0.T @ np.array([0, -1, 0])
        sh = P('shoulder' + side, T) if side else None
        el = P('elbow' + side, T) if side else None
        hand = P('hand' + side, T) if side else None
        if joint == 'base_yaw_joint':
            return {'right': -bust_fwd[0], 'left': bust_fwd[0]}[_lr(lab)]
        if joint in ('base_pitch_joint', 'waist_pitch_joint'):
            return {'front': -head_top[1], 'back': head_top[1]}[_fb(lab)]
        if joint in ('base_roll_joint', 'waist_roll_joint'):
            return {'left': head_top[0], 'right': -head_top[0]}[_lr(lab)]
        if joint == 'head_yaw_joint':
            return {'right': -head_fwd[0], 'left': head_fwd[0]}[_lr(lab)]
        if joint == 'head_roll_joint':
            return {'right': -(head_top - neck)[0], 'left': (head_top - neck)[0]}[_lr(lab)]
        if joint == 'head_pitch_joint':
            return {'front': -(head_top - neck)[1], 'back': (head_top - neck)[1]}[_fb(lab)]
        if joint.startswith('shoulder_yaw'):      # collar roll: shoulder forward/back
            return {'front': -sh[1], 'back': sh[1]}[_fb(lab)]
        if joint.startswith('shoulder_roll_joint_1'):  # collar pitch: shoulder up/down
            return {'up': sh[2], 'down': -sh[2]}[_ud(lab)]
        if joint.startswith('shoulder_roll_joint'):    # arm sideways
            return {'left': el[0], 'right': -el[0]}[_lr(lab)]
        if joint.startswith('shoulder_pitch'):         # arm forward/back
            return {'front': -el[1], 'back': el[1]}[_fb(lab)]
        if joint.startswith('elbow_yaw'):              # twist: hand sideways (forearm bent at zero pose)
            return {'left': hand[0], 'right': -hand[0]}[_lr(lab)]
        if joint.startswith('elbow_pitch'):            # flexion angle
            u, f = el - sh, hand - el
            flex = np.arccos(np.clip(u @ f / np.linalg.norm(u) / np.linalg.norm(f), -1, 1))
            return {'front': flex, 'center': -flex}[_fc(lab)]
        raise KeyError(joint)
    return m


def _lr(l): return 'right' if 'right' in l else 'left' if 'left' in l else _bad(l)
def _fb(l): return 'front' if 'front' in l else 'back' if 'back' in l else _bad(l)
def _ud(l): return 'up' if 'up' in l else 'down' if 'down' in l else _bad(l)
def _fc(l): return 'front' if 'front' in l else 'center' if 'center' in l else _bad(l)
def _bad(l): raise ValueError(f'cannot interpret label "{l}"')


def joint_sign(robot, joint, label, side):
    """+1 if increasing the URDF angle moves toward `label`."""
    f = direction_metric(robot, joint, label, side)
    i = robot.dof_index[joint]
    q = np.zeros(len(robot.dof)); dq = 0.05
    q[i] = dq; a = f(robot.fk(q)); q[i] = -dq; b = f(robot.fk(q))
    assert abs(a - b) > 1e-5, f'{joint}: label "{label}" not observable at the zero pose'
    return 1 if a > b else -1


def reference_pose(robot):
    """URDF angles of the reference pose: upright, shoulders level, arms straight down,
    elbow hinge horizontal and bending forward. Non-arm joints = 0."""
    r = robot
    q = np.zeros(len(r.dof))
    for s in ('_R', '_L'):
        idx = [r.dof_index[j + s] for j in ('shoulder_roll_joint', 'shoulder_pitch_joint', 'elbow_yaw_joint', 'elbow_pitch_joint')]
        best = None
        for start in np.random.default_rng(0).uniform(-np.pi, np.pi, (30, 4)):
            def res(x):
                qq = q.copy(); qq[idx] = x
                T = r.fk(qq)
                S, E, H = (r.point_world(r.points[k + s], T) for k in ('shoulder', 'elbow', 'hand'))
                _, hinge = r.joint_axis_world('elbow_pitch_joint' + s, T)
                down = np.array([0, 0, -1.])
                return np.r_[(E - S) / np.linalg.norm(E - S) - down, (H - E) / np.linalg.norm(H - E) - down,
                             hinge[1], hinge[2]]
            sol = least_squares(res, start)
            if sol.cost > 1e-8:
                continue
            # keep the solution where flexing the elbow moves the hand forward (-y)
            qq = q.copy(); qq[idx] = sol.x
            i = r.dof_index['elbow_pitch_joint' + s]
            hy = []
            for d in (0.3, -0.3):
                q2 = qq.copy(); q2[i] += d
                hy.append(r.point_world(r.points['hand' + s], r.fk(q2))[1])
            # flexion = the direction of the anatomical range found by the retargeter (toward the bent zero pose)
            x = (sol.x + np.pi) % (2 * np.pi) - np.pi
            if best is None or np.abs(x).sum() < np.abs(best).sum():
                best = x if min(hy) < r.point_world(r.points['hand' + s], r.fk(qq))[1] else best
        assert best is not None, f'no hanging-arm solution for {s}'
        q[idx] = best
    return q


def build(write=True):
    robot = Robot()
    motors = parse_motors()
    q_ref = reference_pose(robot)
    entries = []
    # keep manual direction fixes (robot_play.py --flip / viewer "Invert") across rebuilds
    old = {}
    if os.path.exists(MAP_JSON):
        old = {e['name']: e.get('flipped', False) for e in json.load(open(MAP_JSON))['motors']}
    for m in motors:
        joint, _ = SPEC[m['name']]
        side = '_R' if joint.endswith('_R') else '_L' if joint.endswith('_L') else ''
        sign = joint_sign(robot, joint, m['max_label'], side)
        # consistency: the min label must give the opposite sign
        sign_min = joint_sign(robot, joint, m['min_label'], side)
        assert sign_min == -sign, f"{m['name']}: labels '{m['min_label']}' / '{m['max_label']}' point the same way"
        qref = q_ref[robot.dof_index[joint]]
        flipped = old.get(m['name'], False)
        if flipped:  # the label in motors.txt is the other way round on the real robot
            sign = -sign
        zero = 2048 - sign * qref * TPR  # tick at URDF angle 0, if tick 2048 == reference pose
        model = MODEL_OF(m['name'])
        entries.append(dict(id=m['id'], name=m['name'], joint=joint, model=model, sign=sign, flipped=flipped,
                            zero_tick=round(float(zero), 1), min=m['min'], max=m['max'],
                            min_label=m['min_label'], max_label=m['max_label'],
                            max_speed_deg=MAX_SPEED_DEG[model], ref_pose_deg=round(float(np.degrees(qref)), 2)))
    cfg = {'_doc': 'URDF joint <-> Dynamixel. tick = zero_tick + sign * q_rad * 4096/(2 pi). '
                   'zero_tick from: every motor at 2048 = reference pose (upright, arms hanging straight '
                   'down, elbows straight), confirmed by the user. `robot_play.py --calibrate` fine-tunes it.',
           'calibrated': False, 'zero_confirmed': True, 'motors': entries}
    if write:
        json.dump(cfg, open(MAP_JSON, 'w'), indent=1)
    return cfg


if __name__ == '__main__':
    cfg = build()
    print(f'wrote {MAP_JSON}')
    print(f"{'id':>3} {'motor':22s} {'URDF joint':24s} sign zero_tick  range        ticks-up means       ref pose")
    for e in cfg['motors']:
        print(f"{e['id']:3d} {e['name']:22s} {e['joint']:24s} {e['sign']:+d}  {e['zero_tick']:8.1f}  {e['min']:4d}-{e['max']:<4d}  "
              f"{e['max_label']:20s} {e['ref_pose_deg']:7.1f} deg")
