"""Teleop logic against simulated motors with current limits, gravity and a pushing hand.
    .venv/bin/python t2r/test_teleop.py"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hardware import MotorMap
from robot import Robot
import teleop
from teleop import Side, Teleop, load_config, DEG

DT = 0.02


class SimBus:
    """Mode-5 motors in current units: I = clip(kp*err, +-limit); friction; speed cap."""
    def __init__(self, ids, start=2048):
        self.ids = list(ids); self.pos = {i: float(start) for i in ids}; self.goal = dict(self.pos)
        self.lim = {i: 5000. for i in ids}; self.v = {i: 1e9 for i in ids}
        self.load = {i: 0. for i in ids}   # external mA (gravity + hand)
        self.on = False; self.dead = False; self.blocked = set(); self.mode = 5; self.I = {i: 0. for i in ids}
    def advance(self):
        for i in self.ids:
            for _ in range(10):
                self.I[i] = float(np.clip(12 * (self.goal[i] - self.pos[i]), -self.lim[i], self.lim[i])) if self.on else 0.
                net = self.I[i] + self.load[i]
                net = np.sign(net) * max(0, abs(net) - 30)
                if i not in self.blocked:
                    self.pos[i] += float(np.clip(net * 2, -self.v[i], self.v[i])) * DT / 10
    def ping_all(self): return []
    def read_modes(self): return {i: self.mode for i in self.ids}
    def read_status(self): return {i: (35, 0) for i in self.ids}
    def set_watchdog(self, ms): pass
    def set_goal_current(self, ma): self.lim.update(ma)
    def set_profile(self, v): self.v.update(v)
    def torque(self, on): self.on = on
    def write_goals(self, g):
        if self.dead: raise IOError('dead')
        self.goal.update({i: float(t) for i, t in g.items()})
    def read_state(self):
        if self.dead: raise IOError('dead')
        return {i: int(round(p)) for i, p in self.pos.items()}, dict(self.I)


def make(fstart=2048, home_s=0):
    mm = MotorMap()
    t = Teleop(Side('leader', SimBus(mm.ids), mm), Side('follower', SimBus(mm.ids, fstart), MotorMap()), load_config(), log=lambda *_: None)
    t.dof = DOF
    t.cfg['home_s'] = home_s
    return t

def run(t, sec):
    for _ in range(int(sec / DT)):
        t.L.bus.advance(); t.F.bus.advance(); t.step(DT)

DOF = Robot().dof
MID = 15   # right_elbow_yaw, guide

def test_sync_is_slow_then_live():
    t = make(fstart=2300); t.start()
    p0 = t.F.bus.pos[MID]; run(t, 0.5)
    assert abs(t.F.bus.pos[MID] - p0) / DEG <= 0.5 * 20 + 1 and not t.synced
    run(t, 3); assert t.synced

def test_home_takes_3s_then_live():
    t = make(fstart=2300, home_s=3); t.L.bus.pos[MID] = 1800.; t.F.bus.pos[22] = 3172.   # 22: outside its range
    t.start(); run(t, 1.0)
    assert abs(t.F.bus.pos[MID] - 2300) > 5 and t.home     # moving, not there yet
    assert abs(t.F.bus.pos[MID] - 2048) > 100
    run(t, 2.2)
    for b in (t.L.bus, t.F.bus):
        assert max(abs(b.pos[i] - 2048) for i in b.ids if i != 22) < 1.5 * DEG
    run(t, 1); assert t.synced

def test_hand_moves_leader_and_follower_and_stays():
    t = make(); t.start(); run(t, 1)
    lim = t.cfg['by_id'][MID]['leader_ma']
    t.L.bus.load[MID] = lim * 1.3; run(t, 1); moved = t.L.bus.pos[MID]
    assert moved - 2048 > 10 * DEG, moved
    t.L.bus.load[MID] = 0; run(t, 1)
    assert abs(t.L.bus.pos[MID] - moved) < 5 * DEG          # stays where it was left
    assert abs(t.L.bus.pos[MID] - t.F.bus.pos[MID]) < 2 * DEG

def test_threshold_vs_gravity():
    for i in (12, 13, 14, 16):
        t = make(); g = t.cfg['by_id'][i]['gravity_ma']; s = 2500 if i == 16 else 2048
        t.L.bus.pos[i] = s; t.start()
        t.L.bus.load[i] = g; run(t, 4)
        a = t.L.bus.pos[i]; run(t, 4)
        assert abs(t.L.bus.pos[i] - a) < 1 * DEG, i          # configured value holds, no creep
        t.L.bus.set_goal_current({i: g * 0.6}); t.cfg['by_id'][i]['leader_ma'] = g * 0.6
        run(t, 1); assert abs(t.L.bus.pos[i] - a) > 5 * DEG, i   # too low: sinks

def test_hold_joint_springs_back():
    t = make(); t.start(); run(t, 1)
    t.L.bus.load[1] = 1200; run(t, .3); t.L.bus.load[1] = 0; run(t, 2)
    assert abs(t.L.bus.pos[1] - 2048) < 2 * DEG

def test_stops():
    t = make(); t.start(); run(t, 1); t.L.bus.dead = True
    try: run(t, 1); assert False
    except RuntimeError as e: assert 'bus failure' in str(e)
    t = make(); t.start(); run(t, 1); t.F.bus.blocked = {MID}; t.L.bus.load[MID] = 600
    try:
        for _ in range(200): run(t, DT); time.sleep(0.005)
        assert False
    except RuntimeError as e: assert 'behind' in str(e)
    t = make(); t.F.bus.mode = 3
    try: t.start(); assert False
    except RuntimeError as e: assert 'mode' in str(e)
    assert not t.L.bus.on      # nothing powered when one robot is wrong

if __name__ == '__main__':
    for n, f in list(globals().items()):
        if n.startswith('test_'):
            f(); print('ok', n)
