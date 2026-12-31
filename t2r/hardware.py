"""Dynamixel (Protocol 2.0, X-series: XM540 / XM430) bus, URDF<->tick mapping, safe trajectory player.

Used by robot_play.py (command line) and viewer.py (Robot panel + ghost).
FakeBus simulates the motors (speed-limited, lagging) so everything can be tested without hardware.
"""
import json, os, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAP_JSON = os.path.join(ROOT, 'config', 'robot_map.json')
TPR = 4096 / (2 * np.pi)

# X-series control table (Protocol 2.0)
ADDR = dict(operating_mode=11, cur_limit=38, watchdog=98, goal_cur=102, max_pos=48, min_pos=52, torque=64, hw_error=70, profile_acc=108,
            profile_vel=112, goal_pos=116, present_cur=126, present_vel=128, present_pos=132, temperature=146)
RPM_UNIT = 0.229  # profile velocity unit (rev/min)
MA_UNIT = 2.69    # current unit (mA)


# ----------------------------------------------------------------------------- mapping
class MotorMap:
    def __init__(self, path=MAP_JSON, margin=15):
        cfg = json.load(open(path))
        self.path, self.cfg, self.margin = path, cfg, margin
        self.motors = cfg['motors']
        self.ids = [m['id'] for m in self.motors]
        self.by_joint = {m['joint']: m for m in self.motors}

    def q_to_ticks(self, q, dof):
        """URDF joint vector (robot.dof order) -> {id: tick}, clipped to the motor ranges.
        Returns (ticks, clipped_names)."""
        out, clipped = {}, []
        for m in self.motors:
            t = m['zero_tick'] + m['sign'] * q[dof.index(m['joint'])] * TPR
            lo, hi = m['min'] + self.margin, m['max'] - self.margin
            if t < lo or t > hi:
                clipped.append(m['name'])
            out[m['id']] = int(round(min(max(t, lo), hi)))
        return out, clipped

    def ticks_to_q(self, ticks, dof):
        q = np.zeros(len(dof))
        for m in self.motors:
            if m['id'] in ticks:
                q[dof.index(m['joint'])] = (ticks[m['id']] - m['zero_tick']) / (m['sign'] * TPR)
        return q

    def max_speed_ticks(self):
        return {m['id']: np.radians(m['max_speed_deg']) * TPR for m in self.motors}

    def save(self):
        json.dump(self.cfg, open(self.path, 'w'), indent=1)

    def find(self, key):
        """Motor entry by id (int or digit string) or name."""
        for m in self.motors:
            if str(m['id']) == str(key) or m['name'] == key:
                return m
        raise KeyError(f'no motor {key!r}')

    def flip(self, key, save=True):
        """Invert one motor's direction. The tick of the reference pose is kept, so
        zero_tick is recomputed: ref_tick = zero + sign*q_ref*TPR stays the same."""
        m = self.find(key)
        q_ref = np.radians(m.get('ref_pose_deg', 0.0))
        ref_tick = m['zero_tick'] + m['sign'] * q_ref * TPR
        m['sign'] = -m['sign']
        m['zero_tick'] = round(float(ref_tick - m['sign'] * q_ref * TPR), 1)
        m['flipped'] = not m.get('flipped', False)
        if save:
            self.save()
        return m


# ----------------------------------------------------------------------------- buses
class DxlBus:
    """Real bus through a U2D2 / USB adapter."""

    def __init__(self, port='/dev/ttyUSB0', baud=1_000_000, ids=()):
        import dynamixel_sdk as sdk
        self.sdk, self.ids = sdk, list(ids)
        self.port = sdk.PortHandler(port)
        self.ph = sdk.PacketHandler(2.0)
        if not self.port.openPort():
            raise IOError(f'cannot open {port} (adapter plugged in? user in the dialout group?)')
        if not self.port.setBaudRate(baud):
            raise IOError(f'cannot set baud rate {baud}')
        self.lock = threading.Lock()
        self._sw = sdk.GroupSyncWrite(self.port, self.ph, ADDR['goal_pos'], 4)
        self._sr = sdk.GroupSyncRead(self.port, self.ph, ADDR['present_pos'], 4)
        for i in self.ids:
            self._sr.addParam(i)

    def ping_all(self):
        missing = []
        with self.lock:
            for i in self.ids:
                _, res, _ = self.ph.ping(self.port, i)
                if res != self.sdk.COMM_SUCCESS:
                    missing.append(i)
        return missing

    def _write(self, n, i, addr, val):
        f = {1: self.ph.write1ByteTxRx, 2: self.ph.write2ByteTxRx, 4: self.ph.write4ByteTxRx}[n]
        res, err = f(self.port, i, addr, int(val))[:2]
        if res != self.sdk.COMM_SUCCESS:
            raise IOError(f'id {i}: write @{addr} failed: {self.ph.getTxRxResult(res)}')

    def _read(self, n, i, addr):
        f = {1: self.ph.read1ByteTxRx, 2: self.ph.read2ByteTxRx, 4: self.ph.read4ByteTxRx}[n]
        val, res, err = f(self.port, i, addr)
        if res != self.sdk.COMM_SUCCESS:
            raise IOError(f'id {i}: read @{addr} failed: {self.ph.getTxRxResult(res)}')
        return val

    def torque(self, on, ids=None):
        with self.lock:
            for i in ids or self.ids:
                self._write(1, i, ADDR['torque'], 1 if on else 0)

    def ensure_position_mode(self):
        """Check that every motor is in a position mode (3 position, 4 extended, 5 current-based
        position). Never changes the mode: that is the user's motor configuration."""
        with self.lock:
            bad = {i: m for i in self.ids if (m := self._read(1, i, ADDR['operating_mode'])) not in (3, 4, 5)}
        if bad:
            raise RuntimeError(f'motors not in a position mode (id: mode): {bad}')

    def read_torque(self):
        """{id: True/False} torque enable state."""
        with self.lock:
            return {i: bool(self._read(1, i, ADDR['torque'])) for i in self.ids}

    def write_position_limits(self, limits):
        """EEPROM Min/Max Position Limit (torque must be off). limits: {id: (min, max)}"""
        with self.lock:
            for i, (lo, hi) in limits.items():
                self._write(1, i, ADDR['torque'], 0)
                self._write(4, i, ADDR['min_pos'], lo)
                self._write(4, i, ADDR['max_pos'], hi)

    def set_profile(self, vel_ticks_s, acc_raw=0):
        """Hardware speed cap per motor: vel_ticks_s {id: ticks/s}."""
        with self.lock:
            for i, v in vel_ticks_s.items():
                rpm = v / 4096 * 60
                self._write(4, i, ADDR['profile_vel'], max(1, int(rpm / RPM_UNIT)))
                self._write(4, i, ADDR['profile_acc'], acc_raw)

    def write_goals(self, ticks):
        with self.lock:
            self._sw.clearParam()
            for i, t in ticks.items():
                t = int(t)
                self._sw.addParam(i, [t & 0xFF, (t >> 8) & 0xFF, (t >> 16) & 0xFF, (t >> 24) & 0xFF])
            res = self._sw.txPacket()
        if res != self.sdk.COMM_SUCCESS:
            raise IOError(f'sync write failed: {self.ph.getTxRxResult(res)}')

    def read_positions(self):
        with self.lock:
            res = self._sr.txRxPacket()
            if res != self.sdk.COMM_SUCCESS:
                raise IOError(f'sync read failed: {self.ph.getTxRxResult(res)}')
            out = {}
            for i in self.ids:
                if self._sr.isAvailable(i, ADDR['present_pos'], 4):
                    v = self._sr.getData(i, ADDR['present_pos'], 4)
                    out[i] = v - (1 << 32) if v >= (1 << 31) else v
        return out

    def read_modes(self):
        with self.lock:
            return {i: self._read(1, i, ADDR['operating_mode']) for i in self.ids}

    def set_goal_current(self, ma):
        """Current limit in current-based position mode. ma: {id: mA}. Read back, because a motor
        silently rejects a value above its own Current Limit (EEPROM)."""
        with self.lock:
            for i, v in ma.items():
                raw = int(round(v / MA_UNIT))
                cap = self._read(2, i, ADDR['cur_limit'])
                if not 0 < raw <= cap:
                    raise ValueError(f'id {i}: goal current {v} mA outside (0, {cap * MA_UNIT:.0f}] mA')
                self._write(2, i, ADDR['goal_cur'], raw)
                got = self._read(2, i, ADDR['goal_cur'])
                if got != raw:
                    raise IOError(f'id {i}: goal current not accepted (wrote {raw}, reads {got})')

    def set_watchdog(self, ms):
        """Motors stop by themselves when the bus is silent for `ms` (0 = off / clear the error)."""
        with self.lock:
            for i in self.ids:
                self._write(1, i, ADDR['watchdog'], 0)
                if ms:
                    self._write(1, i, ADDR['watchdog'], min(127, max(1, round(ms / 20))))

    def read_state(self):
        """({id: tick}, {id: mA}) in one sync read (present current .. present position)."""
        with self.lock:
            if not hasattr(self, '_sr_state'):
                self._sr_state = self.sdk.GroupSyncRead(self.port, self.ph, ADDR['present_cur'], 10)
                for i in self.ids:
                    self._sr_state.addParam(i)
            sr = self._sr_state
            res = sr.txRxPacket()
            if res != self.sdk.COMM_SUCCESS:
                raise IOError(f'sync read failed: {self.ph.getTxRxResult(res)}')
            pos, cur = {}, {}
            for i in self.ids:
                c, p = sr.getData(i, ADDR['present_cur'], 2), sr.getData(i, ADDR['present_pos'], 4)
                cur[i] = (c - (1 << 16) if c >= (1 << 15) else c) * MA_UNIT
                pos[i] = p - (1 << 32) if p >= (1 << 31) else p
        return pos, cur

    def read_status(self):
        """{id: (temperature C, hardware error bits)}"""
        out = {}
        with self.lock:
            for i in self.ids:
                try:
                    out[i] = (self._read(1, i, ADDR['temperature']), self._read(1, i, ADDR['hw_error']))
                except IOError:
                    out[i] = (None, None)
        return out

    def close(self):
        self.port.closePort()


class FakeBus:
    """Simulated motors: follow the goal with the profile speed cap and a small lag (+ noise)."""

    def __init__(self, ids, start=None, lag=0.06):
        self.ids = list(ids)
        self.pos = {i: float((start or {}).get(i, 2048)) for i in self.ids}
        self.goal = dict(self.pos)
        self.vmax = {i: 600.0 for i in self.ids}
        self.on, self.lag, self.t = False, lag, time.time()
        self.lock = threading.Lock()

    def _step(self):
        now = time.time(); dt = now - self.t; self.t = now
        if not self.on:
            return
        for i in self.ids:
            d = self.goal[i] - self.pos[i]
            v = np.clip(d / max(self.lag, 1e-3), -self.vmax[i], self.vmax[i])
            self.pos[i] += v * dt

    def ping_all(self): return []
    def ensure_position_mode(self): pass
    def write_position_limits(self, limits): pass
    def torque(self, on, ids=None):
        with self.lock:
            self._step(); self.on = on
    def set_profile(self, vel_ticks_s, acc_raw=0):
        self.vmax.update({i: float(v) for i, v in vel_ticks_s.items()})
    def write_goals(self, ticks):
        with self.lock:
            self._step(); self.goal.update({i: float(t) for i, t in ticks.items()})
    def read_positions(self):
        with self.lock:
            self._step()
            return {i: int(round(p + np.random.normal(0, 1.0))) for i, p in self.pos.items()}
    def read_status(self): return {i: (35, 0) for i in self.ids}
    def read_torque(self): return {i: self.on for i in self.ids}
    def close(self): pass


def scan(port, bauds=(57600, 1_000_000, 2_000_000, 3_000_000, 4_000_000, 115200), ids=range(0, 30)):
    import dynamixel_sdk as sdk
    ph, found = sdk.PacketHandler(2.0), {}
    p = sdk.PortHandler(port)
    if not p.openPort():
        raise IOError(f'cannot open {port}')
    for b in bauds:
        p.setBaudRate(b)
        hit = [i for i in ids if ph.ping(p, i)[1] == sdk.COMM_SUCCESS]
        if hit:
            found[b] = hit
    p.closePort()
    return found


# ----------------------------------------------------------------------------- trajectory prep
INIT_TICK = 2048            # base pose: upright, arms hanging straight down
HOME_MAX_DEG_S = 60.0       # a timed move to the base pose is stretched rather than exceed this


def home_time(dist_deg, seconds):
    """(duration, peak speed deg/s) of a min-jerk move that should take `seconds`."""
    dur = max(seconds, 1.875 * dist_deg / HOME_MAX_DEG_S)  # min-jerk peak = 1.875 x average
    return dur, 1.875 * dist_deg / dur


def min_jerk(a, b, n):
    s = np.linspace(0, 1, n)[:, None]
    return a + (b - a) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)


def prepare(q, fps, dof, mmap, speed=1.0, rate=50.0):
    """URDF trajectory (T, n) -> tick stream at `rate` Hz, time-stretched by 1/speed, clipped to the
    motor ranges and speed caps. Returns (ticks (N, M) in mmap.ids order, report)."""
    t_src = np.arange(len(q)) / fps / speed
    t = np.arange(0, t_src[-1] + 1e-9, 1 / rate)
    qi = np.stack([np.interp(t, t_src, q[:, k]) for k in range(q.shape[1])], 1)
    ticks = np.zeros((len(t), len(mmap.ids)))
    clipped = {}
    for k in range(len(t)):
        d, c = mmap.q_to_ticks(qi[k], dof)
        ticks[k] = [d[i] for i in mmap.ids]
        for n in c:
            clipped[n] = clipped.get(n, 0) + 1
    vcap = mmap.max_speed_ticks()
    slowed = {}
    for j, i in enumerate(mmap.ids):
        step = vcap[i] / rate
        for k in range(1, len(t)):
            d = ticks[k, j] - ticks[k - 1, j]
            if abs(d) > step:
                ticks[k, j] = ticks[k - 1, j] + np.sign(d) * step
                slowed[i] = slowed.get(i, 0) + 1
    names = {m['id']: m['name'] for m in mmap.motors}
    report = {'samples': len(t), 'duration_s': float(t[-1]), 'rate_hz': rate,
              'clipped_pct': {n: round(100 * c / len(t)) for n, c in clipped.items()},
              'speed_capped_pct': {names[i]: round(100 * c / len(t)) for i, c in slowed.items()}}
    return ticks, report


# ----------------------------------------------------------------------------- player
class Player:
    """Streams a tick trajectory with safety checks; keeps the latest feedback for the viewer.

    Safety: ping all motors, ramp from the current pose to the first frame (min-jerk, ramp_s),
    hardware speed cap (profile velocity), abort if a joint lags > max_err_deg for > 0.3 s,
    temperature/hardware-error check before starting. Stop -> hold the measured pose.
    """

    def __init__(self, bus, mmap, dof, rate=50.0, ramp_s=3.0, max_err_deg=25.0, log=print):
        self.bus, self.mmap, self.dof, self.rate = bus, mmap, dof, rate
        self.ramp_s, self.max_err_deg, self.log = ramp_s, max_err_deg, log
        self.stop_flag = threading.Event()
        self.lock = threading.Lock()
        self.measured_ticks, self.commanded_ticks = None, None
        self.progress = None   # (k, N) during play
        self.phase = 'idle'    # idle | ramp | play | return
        self.speed = 1.0       # set by the caller, for display sync
        self.running = False
        self.record = []       # (t, commanded ticks, measured ticks)
        self.torque_on = False

    # feedback --------------------------------------------------------
    def read(self):
        m = self.bus.read_positions()
        with self.lock:
            self.measured_ticks = m
        return m

    def measured_q(self):
        with self.lock:
            m = self.measured_ticks
        return None if m is None else self.mmap.ticks_to_q(m, self.dof)

    def errors_deg(self):
        with self.lock:
            m, c = self.measured_ticks, self.commanded_ticks
        if m is None or c is None:
            return {}
        names = {x['id']: x['name'] for x in self.mmap.motors}
        return {names[i]: abs(m[i] - c[i]) / TPR * 180 / np.pi for i in c if i in m}

    # checks ------------------------------------------------------------
    def preflight(self):
        missing = self.bus.ping_all()
        if missing:
            raise RuntimeError(f'motors not answering: {missing}')
        bad = {i: s for i, s in self.bus.read_status().items() if s[0] is not None and (s[0] > 70 or s[1])}
        if bad:
            raise RuntimeError(f'motor temperature/hardware error: {bad}  (id: (C, error bits))')
        self.bus.ensure_position_mode()
        self.bus.set_profile(self.mmap.max_speed_ticks())
        oor = self.out_of_range()
        if oor:
            self.log('outside range (will be brought back slowly by the start ramp): ' +
                     ', '.join(f'{n} {t[0]} [{t[1]}-{t[2]}]' for n, t in oor.items()))

    # motion ------------------------------------------------------------
    def _stream(self, ticks, check=True, max_err_deg=None):
        ids = self.mmap.ids
        period, t0, lag_since = 1.0 / self.rate, time.time(), None
        for k in range(len(ticks)):
            if self.stop_flag.is_set():
                return False
            goal = {i: int(ticks[k, j]) for j, i in enumerate(ids)}
            self.bus.write_goals(goal)
            with self.lock:
                self.commanded_ticks, self.progress = goal, (k, len(ticks))
            meas = self.read()
            self.record.append((time.time() - t0, goal, meas))
            if check:
                worst = max(abs(meas[i] - goal[i]) for i in goal if i in meas) / TPR * 180 / np.pi
                if worst > (max_err_deg or self.max_err_deg):
                    lag_since = lag_since or time.time()
                    if time.time() - lag_since > 0.3:
                        e = self.errors_deg()
                        n = max(e, key=e.get)
                        self.log(f'ABORT: {n} is {e[n]:.0f} deg away from its command (blocked? collision?)')
                        return False
                else:
                    lag_since = None
            sleep = t0 + (k + 1) * period - time.time()
            if sleep > 0:
                time.sleep(sleep)
        return True

    def play(self, ticks, end='hold'):
        """ticks: (N, M) in mmap.ids order. end: 'hold' | 'ref' (ramp back to the reference pose)."""
        self.stop_flag.clear(); self.running = True; self.record = []
        try:
            self.preflight()
            cur = self.read()
            lim = {m['id']: (m['min'], m['max']) for m in self.mmap.motors}
            start = np.array([min(max(cur[i], lim[i][0]), lim[i][1]) for i in self.mmap.ids], float)
            # slow profile for the ramp, so out-of-range motors do not snap back
            self.bus.set_profile({i: np.radians(30.0) * TPR for i in self.mmap.ids})
            ramp = min_jerk(start, ticks[0].astype(float), max(2, int(self.ramp_s * self.rate)))
            self.bus.write_goals({i: int(start[j]) for j, i in enumerate(self.mmap.ids)})
            self.bus.torque(True)
            self.torque_on = True
            self.phase = 'ramp'
            self.log(f'ramping to the start pose ({self.ramp_s:.0f} s) ...')
            if not self._stream(ramp, check=False):
                return self._hold()
            self.bus.set_profile(self.mmap.max_speed_ticks())
            self.phase = 'play'
            self.log(f'playing {len(ticks) / self.rate:.1f} s ...')
            ok = self._stream(ticks)
            if not ok:
                return self._hold()
            if end == 'ref':
                self.phase = 'return'
                ref = np.array([self.ref_tick(i) for i in self.mmap.ids], float)
                self._stream(min_jerk(ticks[-1].astype(float), ref, int(self.ramp_s * self.rate)), check=False)
            self.log('done (torque still on, holding)')
            return True
        finally:
            self.running = False
            self.phase = 'idle'
            with self.lock:
                self.progress = None

    def go_init(self, speed_deg_s=20.0, init_tick=INIT_TICK, seconds=None):
        """Torque on where the robot is, then move SLOWLY (min-jerk, peak speed_deg_s) to the init
        pose: every motor at init_tick (2048 = upright, arms hanging straight down).
        seconds: take this long instead (longer only if a joint would exceed HOME_MAX_DEG_S)."""
        self.stop_flag.clear(); self.running = True; self.record = []
        try:
            self.preflight()
            cur = self.read()
            lim = {m['id']: (m['min'], m['max']) for m in self.mmap.motors}
            start = np.array([min(max(cur[i], lim[i][0]), lim[i][1]) for i in self.mmap.ids], float)
            target = np.array([min(max(init_tick, lim[i][0]), lim[i][1]) for i in self.mmap.ids], float)
            dist = np.abs(target - start).max() / TPR * 180 / np.pi
            # min-jerk peak velocity = 1.875 x average
            dur = max(2.0, 1.875 * dist / speed_deg_s)
            if seconds:
                dur, peak = home_time(dist, seconds)
                speed_deg_s = max(peak, 10.0)
            # motors outside their range only get back once torque is on: allow that much lag
            excess = max([max(lim[i][0] - cur[i], cur[i] - lim[i][1], 0) for i in self.mmap.ids]) / TPR * 180 / np.pi
            self.bus.set_profile({i: np.radians(1.2 * speed_deg_s) * TPR for i in self.mmap.ids})
            self.bus.write_goals({i: int(start[j]) for j, i in enumerate(self.mmap.ids)})
            self.bus.torque(True)
            self.torque_on = True
            self.phase = 'init'
            self.log(f'moving to the init pose: {dist:.0f} deg max, {dur:.1f} s')
            ok = self._stream(min_jerk(start, target, max(2, int(dur * self.rate))), check=True,
                              max_err_deg=self.max_err_deg + excess)
            if not ok:
                return self._hold()
            self.log('at the init pose (torque on, holding)')
            return True
        finally:
            self.bus.set_profile(self.mmap.max_speed_ticks()) if self.torque_on else None
            self.running = False
            self.phase = 'idle'
            with self.lock:
                self.progress = None

    def ref_tick(self, i):
        return 2048 if not self.mmap.cfg.get('calibrated') else next(
            m['zero_tick'] + m['sign'] * np.radians(m['ref_pose_deg']) * TPR for m in self.mmap.motors if m['id'] == i)

    def _hold(self):
        try:
            m = self.read()
            self.bus.write_goals(m)
            self.log('stopped: holding the current pose')
        except IOError as e:
            self.log(f'stop: could not read positions ({e}); turning torque off')
            self.bus.torque(False)
            self.torque_on = False
        return False

    def stop(self):
        self.stop_flag.set()

    def out_of_range(self, ticks=None):
        """{name: (tick, min, max)} for motors outside their motors.txt range."""
        t = ticks or self.read()
        return {m['name']: (t[m['id']], m['min'], m['max']) for m in self.mmap.motors
                if m['id'] in t and not m['min'] <= t[m['id']] <= m['max']}

    def set_torque(self, on, slow_deg_s=20.0):
        """Torque on WITHOUT jumping: goal = measured pose, clamped into the motor range, with a
        SLOW profile velocity, so motors that are outside their range come back gently."""
        if on:
            m = self.read()
            goal = {}
            for x in self.mmap.motors:
                i = x['id']
                goal[i] = int(min(max(m[i], x['min']), x['max']))
            self.bus.set_profile({i: np.radians(slow_deg_s) * TPR for i in goal})
            self.bus.write_goals(goal)
            with self.lock:
                self.commanded_ticks = dict(goal)
        self.bus.torque(on)
        self.torque_on = on
