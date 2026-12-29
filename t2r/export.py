"""Turn a retargeted trajectory into a motor command stream.

    .venv/bin/python t2r/export.py outputs/<motion>/ [--limits t2r/robot_limits.json]
writes outputs/<motion>/robot_cmd.csv  (time_s + one column per joint, motor degrees)
       outputs/<motion>/robot_cmd.npz

Steps: low-pass (Savitzky-Golay) -> resample to rate_hz (cubic) -> position limits ->
per-joint velocity limit (clamped step by step) -> motor sign/offset.
Prints the joints that hit a limit, so you can see what the real robot cannot follow.
"""
import argparse, json, os, sys
import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))


def export(motion_dir, limits_path=os.path.join(HERE, 'robot_limits.json'), quiet=False):
    cfg = json.load(open(limits_path))
    tr = np.load(os.path.join(motion_dir, 'robot_traj.npz'))
    q, names, fps = np.degrees(tr['q']), [str(n) for n in tr['joint_names']], float(tr['fps'])
    per = [{**cfg['default'], **{k: v for k, v in cfg['joints'].get(n, {}).items()}} for n in names]

    win = int(round(cfg['smooth_window_s'] * fps)) | 1
    if win >= 5 and len(q) > win:
        q = savgol_filter(q, win, 3, axis=0)
    t_src = np.arange(len(q)) / fps
    rate = cfg['rate_hz']
    t = np.arange(0, t_src[-1] + 1e-9, 1 / rate)
    q = CubicSpline(t_src, q, axis=0)(t)

    report = {}
    for i, p in enumerate(per):
        lo, hi = p['min'], p['max']
        if lo is not None or hi is not None:
            clipped = np.clip(q[:, i], lo if lo is not None else -np.inf, hi if hi is not None else np.inf)
            if np.any(clipped != q[:, i]):
                report.setdefault(names[i], []).append(f'position limit on {np.mean(clipped != q[:, i]) * 100:.0f}% of samples')
            q[:, i] = clipped
        if p['max_vel']:
            step = p['max_vel'] / rate
            hit = 0
            for k in range(1, len(q)):
                d = q[k, i] - q[k - 1, i]
                if abs(d) > step:
                    q[k, i] = q[k - 1, i] + np.sign(d) * step; hit += 1
            if hit:
                report.setdefault(names[i], []).append(f'velocity limit on {hit / len(q) * 100:.0f}% of samples')
    motor = np.stack([p['sign'] * q[:, i] + p['offset'] for i, p in enumerate(per)], 1)

    np.savez(os.path.join(motion_dir, 'robot_cmd.npz'), t=t, q_motor_deg=motor, joint_names=np.array(names), rate_hz=rate)
    hdr = 'time_s,' + ','.join(names)
    np.savetxt(os.path.join(motion_dir, 'robot_cmd.csv'), np.c_[t, motor], delimiter=',', header=hdr, comments='', fmt='%.4f')
    if not quiet:
        vel = np.abs(np.diff(q, axis=0)).max(0) * rate
        print(f'{os.path.basename(motion_dir.rstrip("/"))}: {len(t)} samples @ {rate} Hz, peak joint speed {vel.max():.0f} deg/s ({names[vel.argmax()]})')
        for n, msgs in report.items():
            print(f'    {n}: ' + '; '.join(msgs))
    return t, motor


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('motion_dirs', nargs='+')
    ap.add_argument('--limits', default=os.path.join(HERE, 'robot_limits.json'))
    a = ap.parse_args()
    for d in a.motion_dirs:
        export(d, a.limits)
