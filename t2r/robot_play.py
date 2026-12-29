"""Play a generated motion on the real robot (Dynamixel), or read / calibrate it.

    # 0. find the bus (baud rate + ids)
    .venv/bin/python t2r/robot_play.py --scan --port /dev/ttyUSB0
    # 1. check the plan without hardware (clipping / speed caps per motor)
    .venv/bin/python t2r/robot_play.py outputs/<motion>/ --dry-run
    # 2. live joint angles, torque OFF (move the robot by hand)
    .venv/bin/python t2r/robot_play.py --read --port /dev/ttyUSB0 --baud 1000000
    # 3. measure the zero offsets: hold the robot in the reference pose (torso + head upright,
    #    shoulders level, arms hanging straight down, elbows straight), torque OFF
    .venv/bin/python t2r/robot_play.py --calibrate --port /dev/ttyUSB0 --baud 1000000
    # 4. play (start slow!)
    .venv/bin/python t2r/robot_play.py outputs/<motion>/ --port /dev/ttyUSB0 --baud 1000000 --speed 0.5
    # everything also works with --fake (simulated motors)

Ctrl+C during playback stops and holds the current pose.
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robot import Robot
from hardware import MotorMap, DxlBus, FakeBus, Player, prepare, scan, TPR
from make_motor_map import reference_pose


def open_bus(a, mmap):
    if a.fake:
        return FakeBus(mmap.ids)
    return DxlBus(a.port, a.baud, mmap.ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('motion_dir', nargs='?')
    ap.add_argument('--port', default='/dev/ttyUSB0')
    ap.add_argument('--baud', type=int, default=1_000_000)
    ap.add_argument('--fake', action='store_true', help='simulated motors')
    ap.add_argument('--speed', type=float, default=1.0, help='playback speed (0.5 = half speed)')
    ap.add_argument('--rate', type=float, default=50.0, help='command rate (Hz)')
    ap.add_argument('--end', choices=['hold', 'ref'], default='hold', help='after the motion: hold, or go back to the reference pose')
    ap.add_argument('--max-err', type=float, default=25.0, help='abort if a joint lags more than this (deg)')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--read', action='store_true', help='print live joint angles (torque off)')
    ap.add_argument('--calibrate', action='store_true', help='measure zero offsets in the reference pose')
    ap.add_argument('--scan', action='store_true')
    ap.add_argument('--init', action='store_true', help='torque on and move slowly to the init pose (all motors 2048)')
    ap.add_argument('--init-speed', type=float, default=20.0, help='deg/s for --init')
    ap.add_argument('--flip', nargs='+', metavar='ID_OR_NAME', help='invert motor direction(s) in config/robot_map.json')
    ap.add_argument('--write-limits', action='store_true', help='write motors.txt ranges to the motor EEPROM limits')
    a = ap.parse_args()

    if a.scan:
        for b, ids in scan(a.port).items():
            print(f'baud {b}: ids {ids}')
        return

    robot, mmap = Robot(), MotorMap()
    if a.flip:
        for k in a.flip:
            m = mmap.flip(k)
            print(f"flipped {m['id']} {m['name']}: sign {m['sign']:+d}, zero_tick {m['zero_tick']}, "
                  f"{'INVERTED vs motors.txt' if m['flipped'] else 'back to motors.txt direction'}")
        print('re-run retarget.py on the motions you want to play (joint limits depend on the signs)')
        return
    if not (mmap.cfg.get('calibrated') or mmap.cfg.get('zero_confirmed')):
        print('NOTE: config/robot_map.json zero offsets are not confirmed. Run --calibrate first.')

    if a.init:
        bus = open_bus(a, mmap)
        player = Player(bus, mmap, robot.dof, rate=a.rate, max_err_deg=a.max_err)
        try:
            player.go_init(a.init_speed)
        except KeyboardInterrupt:
            player.stop(); player._hold()
        finally:
            bus.close()
        return

    if a.read or a.calibrate:
        bus = open_bus(a, mmap)
        missing = bus.ping_all()
        if missing:
            sys.exit(f'motors not answering: {missing} (check --baud / power; try --scan)')
        bus.torque(False)
        if a.calibrate:
            input('Hold the robot in the REFERENCE POSE (upright, shoulders level, arms hanging straight down,\n'
                  'elbows straight), then press Enter ...')
            ticks = {i: np.median([bus.read_positions()[i] for _ in range(10)]) for i in mmap.ids}
            q_ref = reference_pose(robot)
            print(f"{'motor':22s} {'measured':>8s} {'assumed 2048 ->':>16s} new zero_tick")
            for m in mmap.motors:
                qr = q_ref[robot.dof_index[m['joint']]]
                new = ticks[m['id']] - m['sign'] * qr * TPR
                flag = '   <-- check this one' if abs(ticks[m['id']] - 2048) > 300 else ''
                print(f"{m['name']:22s} {ticks[m['id']]:8.0f} {ticks[m['id']] - 2048:+16.0f} {new:10.1f}{flag}")
                m['zero_tick'] = round(float(new), 1)
            mmap.cfg['calibrated'] = True
            mmap.cfg['calibrated_at'] = time.strftime('%Y-%m-%d %H:%M')
            mmap.save()
            print(f'saved {mmap.path}')
            return
        print('torque OFF - move the robot by hand, Ctrl+C to quit')
        try:
            while True:
                t = bus.read_positions()
                q = np.degrees(mmap.ticks_to_q(t, robot.dof))
                line = '  '.join(f"{m['id']}:{t.get(m['id'], -1):4d}/{q[robot.dof_index[m['joint']]]:+5.0f}°" for m in mmap.motors)
                print('\r' + line, end='', flush=True)
                time.sleep(0.1)
        except KeyboardInterrupt:
            print()
        return

    if not a.motion_dir:
        ap.error('motion_dir required')
    tr = np.load(os.path.join(a.motion_dir, 'robot_traj.npz'))
    names = [str(n) for n in tr['joint_names']]
    assert names == robot.dof, 'trajectory joint order differs from the URDF'
    ticks, rep = prepare(tr['q'], float(tr['fps']), robot.dof, mmap, speed=a.speed, rate=a.rate)
    print(f"{rep['samples']} samples, {rep['duration_s']:.1f} s at {a.rate:.0f} Hz (speed x{a.speed})")
    for k, v in rep['clipped_pct'].items():
        print(f'   range limit   {k:22s} {v:3d}% of samples')
    for k, v in rep['speed_capped_pct'].items():
        print(f'   speed cap     {k:22s} {v:3d}% of samples')
    if a.write_limits and not a.dry_run:
        bus = open_bus(a, mmap)
        bus.write_position_limits({m['id']: (m['min'], m['max']) for m in mmap.motors})
        print('wrote EEPROM position limits')
    if a.dry_run:
        return

    bus = open_bus(a, mmap)
    player = Player(bus, mmap, robot.dof, rate=a.rate, max_err_deg=a.max_err)
    try:
        player.play(ticks, end=a.end)
    except KeyboardInterrupt:
        player.stop(); player._hold()
    finally:
        if player.record:
            out = os.path.join(a.motion_dir, 'robot_run.npz')
            ids = mmap.ids
            np.savez(out, t=np.array([r[0] for r in player.record]),
                     cmd=np.array([[r[1][i] for i in ids] for r in player.record]),
                     meas=np.array([[r[2].get(i, np.nan) for i in ids] for r in player.record]), ids=np.array(ids))
            err = np.abs(np.load(out)['cmd'] - np.load(out)['meas']) / TPR * 180 / np.pi
            worst = np.nanmax(err, 0)
            print(f'saved {out}; tracking error per motor (max deg): ' +
                  ' '.join(f"{m['id']}:{w:.0f}" for m, w in zip(mmap.motors, worst)))
        bus.close()


if __name__ == '__main__':
    main()
