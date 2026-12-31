"""Teleoperation: move the leader robot by hand, an identical follower robot copies it.

    .venv/bin/python t2r/teleop.py --list                # adapters, to fill in config/teleop.json
    .venv/bin/python t2r/teleop.py --measure             # leader only: hold it and log the current per motor
    .venv/bin/python t2r/teleop.py --leader-only         # tune the leader feel, follower not opened
    .venv/bin/python t2r/teleop.py                       # teleoperation

Both robots use the same motor ids, so each needs its own U2D2. All motors must already be in
current-based position mode (5).

Leader: each motor holds its pose with at most `leader_ma` (Goal Current). When the hand (or gravity)
exceeds it, the current saturates and the held position slides along with the joint, so it stays
where it is left. Below the gravity load of a joint the joint SINKS: keep a hand on the robot when
lowering values. config/teleop.json is re-read while running.

Start: both robots move from where they are to the base pose (all motors 2048) in `home_s` seconds.
Follower: then moves slowly to the leader pose if that differs, and follows with the per-motor speed caps.
Ctrl+C: both robots hold their pose, torque stays ON.
"""
import argparse, glob, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hardware import MotorMap, DxlBus, FakeBus, ROOT, TPR, INIT_TICK, home_time

CONFIG = os.path.join(ROOT, 'config', 'teleop.json')
DEG = TPR * np.pi / 180      # ticks per degree
SATURATED = 0.9              # share of leader_ma that counts as "the hand is pushing"
SYNC_DONE_DEG = 3.0
MAX_FAILS = 5                # consecutive bus errors before stopping
WATCHDOG_MS = 200


def load_config(path=CONFIG):
    cfg = json.load(open(path))
    cfg['by_id'] = {m['id']: m for m in cfg['motors']}
    cfg.setdefault('home_s', 3)
    for m in cfg['motors']:
        if m['leader'] not in ('guide', 'hold') or not m['leader_ma'] > 0:
            raise ValueError(f"{path}: motor {m['id']}: leader must be guide/hold and leader_ma > 0")
    return cfg


def save_config(cfg, path=CONFIG):
    """Atomic (teleop may be re-reading it), one motor per line so it stays easy to edit."""
    head = {k: v for k, v in cfg.items() if k not in ('by_id', 'motors')}
    txt = '{\n' + ''.join(f' {json.dumps(k)}: {json.dumps(v)},\n' for k, v in head.items()) + ' "motors": [\n' + \
        ',\n'.join('  ' + json.dumps(m) for m in cfg['motors']) + '\n ]\n}\n'
    with open(path + '.tmp', 'w') as f:
        f.write(txt)
    os.replace(path + '.tmp', path)


class SimRobotBus(FakeBus):
    """Simulated robot for the viewer. hand=True: 5 s after power-on (base pose reached) the arms and head move by themselves,
    as if somebody was guiding them. No gravity or current model (see test_teleop.py for that)."""

    def __init__(self, mmap, hand=False):
        super().__init__(mmap.ids)
        self.hand, self.t_on = hand, None
        self.amp = {m['id']: 0.4 * max(m['max'] - 2048, m['min'] - 2048, key=abs) for m in mmap.motors}

    def torque(self, on, ids=None):
        super().torque(on, ids)
        self.t_on = time.time() if on else None

    def _step(self):
        super()._step()
        if self.hand and self.on:
            t = max(0, time.time() - self.t_on - 5)
            for i in self.ids:
                if i >= 6:
                    self.pos[i] = 2048 + self.amp[i] * (1 - np.cos(t * (0.8 + 0.02 * i))) / 2

    def read_modes(self): return {i: 5 for i in self.ids}
    def set_goal_current(self, ma): pass
    def set_watchdog(self, ms): pass
    def read_state(self): return self.read_positions(), {i: 0.0 for i in self.ids}


class Side:
    """One robot: bus + map + the goal we last sent."""

    def __init__(self, name, bus, mmap):
        self.name, self.bus, self.mmap = name, bus, mmap
        self.lim = {m['id']: (m['min'], m['max']) for m in mmap.motors}
        self.goal = self.pos = self.cur = None

    def clamp(self, i, t):
        return float(min(max(t, self.lim[i][0]), self.lim[i][1]))

    def check(self):
        missing = self.bus.ping_all()
        if missing:
            raise RuntimeError(f'{self.name}: motors not answering: {missing}')
        wrong = {i: m for i, m in self.bus.read_modes().items() if m != 5}
        if wrong:
            raise RuntimeError(f'{self.name}: not in current-based position mode (id: mode): {wrong}')
        bad = {i: s for i, s in self.bus.read_status().items() if s[0] is None or s[0] > 70 or s[1]}
        if bad:
            raise RuntimeError(f'{self.name}: temperature/hardware error (id: (C, error bits)): {bad}')

    def read(self):
        self.pos, self.cur = self.bus.read_state()

    def write(self):
        self.bus.write_goals({i: int(round(t)) for i, t in self.goal.items()})

    def engage(self, currents, speed_deg_s):
        """Torque on at the measured pose. Limits are written before torque."""
        self.bus.set_watchdog(0)
        if currents:
            self.bus.set_goal_current(currents)
        self.bus.set_profile({i: v * DEG for i, v in speed_deg_s.items()})
        self.read()
        self.goal = {i: self.clamp(i, t) for i, t in self.pos.items()}
        # motors found outside their range come back once powered: that much lag is expected
        self.excess = {i: abs(self.pos[i] - self.goal[i]) / DEG for i in self.goal}
        self.write()
        self.bus.torque(True)
        self.write()   # enabling torque may reset the goal


class Teleop:
    def __init__(self, leader, follower, cfg, log=print):
        self.L, self.F, self.cfg, self.log = leader, follower, cfg, log
        self.synced = False
        self.home = None      # {'t', 'dur', 'path': {side: (start, target)}} while moving to the base pose
        self.slip = {}        # id -> position error (ticks) at which the leader motor saturated
        self.lag_since = None
        self.fails = 0
        self.pool = ThreadPoolExecutor(2)

    def leader_ma(self):
        return {i: self.cfg['by_id'][i]['leader_ma'] for i in self.L.mmap.ids}

    def start(self):
        sides = [s for s in (self.L, self.F) if s]
        for s in sides:       # check both robots before powering either
            s.check()
        self.L.engage(self.leader_ma(), {m['id']: m['max_speed_deg'] for m in self.L.mmap.motors})
        if self.F:
            cur = {i: m['follower_ma'] for i, m in self.cfg['by_id'].items() if m['follower_ma']}
            self.F.engage(cur, {m['id']: 1.5 * self.cfg['sync_deg_s'] for m in self.F.mmap.motors})
            self.F.bus.set_watchdog(WATCHDOG_MS)

        if self.cfg['home_s'] > 0:
            path = {s: (np.array([s.goal[i] for i in s.mmap.ids]),
                        np.array([s.clamp(i, INIT_TICK) for i in s.mmap.ids])) for s in sides}
            dist = max(np.abs(b - a).max() for a, b in path.values()) / DEG
            dur, peak = home_time(dist, self.cfg['home_s'])
            for s in sides:
                s.bus.set_profile({i: 1.3 * max(peak, 10.0) * DEG for i in s.mmap.ids})
            self.home = {'t': 0.0, 'dur': dur, 'path': path}
            self.log(f'moving to the base pose ({dur:.1f} s), hands off')
        else:
            self.home_done()

    def home_done(self):
        self.home = None
        self.L.bus.set_profile(self.L.mmap.max_speed_ticks())
        if self.F:
            self.F.bus.set_profile({i: 1.5 * self.cfg['sync_deg_s'] * DEG for i in self.F.mmap.ids})
            self.log('follower: moving slowly to the leader pose, keep the leader still')
        else:
            self.log('leader is free to move')

    def home_step(self, dt):
        h = self.home
        h['t'] = min(h['t'] + dt, h['dur'])
        s = h['t'] / h['dur']
        s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        for side, (a, b) in h['path'].items():
            side.goal = dict(zip(side.mmap.ids, (a + (b - a) * s).tolist()))
            side.write()
        if h['t'] >= h['dur']:
            self.home_done()

    def leader_step(self):
        L = self.L
        for i in L.mmap.ids:
            m = self.cfg['by_id'][i]
            err = L.goal[i] - L.pos[i]
            if m['leader'] == 'guide' and abs(L.cur[i]) >= SATURATED * m['leader_ma']:
                keep = self.slip.setdefault(i, abs(err))
                L.goal[i] = L.clamp(i, L.pos[i] + np.sign(err) * min(abs(err), keep))
            else:
                self.slip.pop(i, None)
        L.write()

    def follower_step(self, dt):
        """Returns the largest distance (deg) between follower command and leader pose."""
        F, dof = self.F, self.dof
        want, _ = F.mmap.q_to_ticks(self.L.mmap.ticks_to_q(self.L.pos, dof), dof)
        for m in F.mmap.motors:
            i = m['id']
            step = (m['max_speed_deg'] if self.synced else self.cfg['sync_deg_s']) * DEG * dt
            F.goal[i] += float(np.clip(want[i] - F.goal[i], -step, step))
        F.write()
        return max(abs(want[i] - F.goal[i]) for i in want) / DEG

    def step(self, dt):
        """One control cycle. Raises on a persistent bus failure or a blocked follower."""
        try:
            for f in [self.pool.submit(s.read) for s in (self.L, self.F) if s]:
                f.result()
            homing = self.home is not None
            gap = 1e9
            if homing:
                self.home_step(dt)
            else:
                self.leader_step()
                gap = self.follower_step(dt) if self.F else 0
            self.fails = 0
        except IOError as e:
            self.fails += 1
            if self.fails >= MAX_FAILS:
                raise RuntimeError(f'bus failure: {e}')
            return
        if not self.F:
            return
        lag = {i: abs(self.F.goal[i] - self.F.pos[i]) / DEG - (0 if self.synced else self.F.excess[i])
               for i in self.F.goal}
        worst = max(lag, key=lag.get)
        if lag[worst] > self.cfg['max_lag_deg']:
            self.lag_since = self.lag_since or time.time()
            if time.time() - self.lag_since > 0.3:
                raise RuntimeError(f"follower {self.cfg['by_id'][worst]['name']} is {lag[worst]:.0f} deg behind "
                                   '(blocked? collision?)')
        else:
            self.lag_since = None
        if not self.synced and gap < SYNC_DONE_DEG and lag[worst] < SYNC_DONE_DEG * 2:
            self.F.bus.set_profile(self.F.mmap.max_speed_ticks())
            self.synced = True
            self.log('synced: follower is live')

    def reload(self, path=CONFIG):
        """Apply edited leader_ma / leader values. Ignores a broken file."""
        try:
            new = load_config(path)
            changed = {i: m['leader_ma'] for i, m in new['by_id'].items() if m['leader_ma'] != self.cfg['by_id'][i]['leader_ma']}
            if changed:
                self.L.bus.set_goal_current(changed)
        except (ValueError, KeyError, IOError) as e:
            self.log(f'config not applied: {e}')
            return
        self.cfg['by_id'] = new['by_id']
        self.log(f'config applied, new leader_ma: {changed}')

    def hold(self):
        """Freeze both robots where they are; torque stays on."""
        for s in (self.L, self.F):
            if s is None or s.goal is None:
                continue
            try:
                s.bus.set_watchdog(0)
                s.read()
                if s is self.F:   # the leader keeps its goal: resetting it to the measured pose would sag
                    s.goal = {i: s.clamp(i, t) for i, t in s.pos.items()}
                s.write()
            except IOError as e:
                self.log(f'{s.name}: could not hold ({e})')

    def run(self, path=CONFIG, stop=None, info=None):
        """Loop until `stop` (threading.Event) is set. info(hz, [(motor, share of leader_ma)]) once a second."""
        info = info or (lambda hz, top: print(f'\r{hz:3.0f} Hz | leader load: ' + ', '.join(
            f'{n} {u * 100:.0f}%' for n, u in top) + ' ' * 10, end='', flush=True))
        period, mtime = 1 / self.cfg['rate_hz'], os.path.getmtime(path)
        last = t_info = time.time(); n = 0
        while not (stop and stop.is_set()):
            t = time.time()
            self.step(min(t - last, 3 * period))
            last = t; n += 1
            if t - t_info >= 1.0:
                use = {i: abs(self.L.cur[i]) / self.cfg['by_id'][i]['leader_ma'] for i in self.L.cur}
                top = sorted(use, key=use.get)[-3:][::-1]
                info(n / (t - t_info), [(self.cfg['by_id'][i]['name'], use[i]) for i in top])
                t_info, n = t, 0
                if os.path.getmtime(path) != mtime:
                    mtime = os.path.getmtime(path)
                    self.reload(path)
            time.sleep(max(0, t + period - time.time()))


def measure(side, cfg):
    """Read only: average and peak current per motor until Ctrl+C."""
    peak, tot, n = {i: 0. for i in side.mmap.ids}, {i: 0. for i in side.mmap.ids}, 0
    print('logging present current (torque state unchanged), Ctrl+C to finish')
    try:
        while True:
            side.read(); n += 1
            for i, c in side.cur.items():
                peak[i] = max(peak[i], abs(c)); tot[i] += abs(c)
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    print(f"\n{'id':>3} {'motor':22s} {'mean mA':>8} {'peak mA':>8} {'leader_ma':>10}")
    for i in side.mmap.ids:
        m = cfg['by_id'][i]
        print(f"{i:3d} {m['name']:22s} {tot[i] / max(n, 1):8.0f} {peak[i]:8.0f} {m['leader_ma']:10.0f}")


def open_side(name, cfg):
    s = cfg[name]
    if not s['port']:
        sys.exit(f'{name}: set its port in {CONFIG} (see --list)')
    mmap = MotorMap(os.path.join(ROOT, s['map']))
    return Side(name, DxlBus(s['port'], cfg['baud'], mmap.ids), mmap)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--measure', action='store_true')
    ap.add_argument('--leader-only', action='store_true')
    a = ap.parse_args()
    if a.list:
        ports = sorted(glob.glob('/dev/serial/by-id/*'))
        for p in ports:
            print(p, '->', os.path.realpath(p))
        if not ports:
            print('no serial adapters found')
        return
    from robot import Robot
    cfg = load_config()
    if not (a.measure or a.leader_only) and cfg['leader']['port'] and \
            os.path.realpath(cfg['leader']['port']) == os.path.realpath(cfg['follower']['port']):
        sys.exit('leader and follower have the same port')
    leader = open_side('leader', cfg)
    if a.measure:
        measure(leader, cfg)
        leader.bus.close()
        return
    follower = None if a.leader_only else open_side('follower', cfg)
    tele = Teleop(leader, follower, cfg)
    tele.dof = Robot().dof
    try:
        tele.start()
        tele.run()
    except KeyboardInterrupt:
        print('\nstopped')
    except Exception as e:
        print(f'\nSTOPPED: {e}')
    finally:
        tele.hold()
        for s in (leader, follower):
            if s:
                s.bus.close()
        print('torque was left as it is: robots that were powered keep holding')


if __name__ == '__main__':
    main()
