"""Teleop mode of viewer.py: leader and follower side by side, both drawn from their measured pose."""
import glob, os, threading, time
import numpy as np
import viser

from hardware import MotorMap, DxlBus, ROOT
from teleop import CONFIG, SimRobotBus, Side, Teleop, load_config, save_config

SIM = 'simulated'
X_OFFSET = {'leader': -0.55, 'follower': 0.55}
TITLE = {'leader': 'LEADER (moved by hand)', 'follower': 'FOLLOWER (copies)'}


class TeleopPanel:
    def __init__(self, server, robot, add_robot, pose_frames):
        self.server, self.robot, self.pose_frames = server, robot, pose_frames
        self.cfg = load_config()
        self.sides, self.tele, self.thread = {}, None, None
        self.stop_event = threading.Event()
        self.op = threading.Lock()      # one connect/start/torque action at a time
        self.active, self.lines, self.load_txt = False, [], ''
        self.release_armed = {}

        self.root = server.scene.add_frame('/teleop', show_axes=False, visible=False)
        self.frames = {}
        for name, x in X_OFFSET.items():
            server.scene.add_frame(f'/teleop/{name}', show_axes=False, position=(x, 0, 0))
            self.frames[name] = add_robot(f'/teleop/{name}')
            pose_frames(self.frames[name], np.zeros(len(robot.dof)))
            server.scene.add_label(f'/teleop/{name}/label', TITLE[name], position=(0.19, 0.2, 0.62), anchor='bottom-center')
        self._gui()
        threading.Thread(target=self._display_loop, daemon=True).start()

    # ---------------------------------------------------------------- GUI
    def _ports(self):
        found = sorted(glob.glob('/dev/serial/by-id/*')) or sorted(glob.glob('/dev/ttyUSB*'))
        saved = [self.cfg[n]['port'] for n in X_OFFSET if self.cfg[n]['port']]
        return list(dict.fromkeys(saved + found + [SIM]))

    def _gui(self):
        g = self.server.gui
        self.folders = [g.add_folder('Teleop: two robots', visible=False)]
        with self.folders[0]:
            self.status = g.add_markdown('not connected')
            ports = self._ports()
            self.port_dd = {n: g.add_dropdown(f'{n.capitalize()} port', ports, initial_value=self.cfg[n]['port'] or SIM)
                            for n in X_OFFSET}
            refresh = g.add_button('Refresh ports', icon=viser.Icon.REFRESH)
            self.connect_btn = g.add_button('Connect both (read only)', icon=viser.Icon.PLUG,
                                            hint='Does not change the torque. Move a joint by hand to see which robot is which.')
            self.leader_only = g.add_checkbox('Leader only (tune thresholds)', False)
            self.start_btn = g.add_button('START teleop (torque ON)', color='green', icon=viser.Icon.PLAYER_PLAY,
                                          hint='Both robots move from the current pose to the base pose in 3 s, then teleoperation starts')
            self.stop_btn = g.add_button('STOP (both hold)', color='red', icon=viser.Icon.PLAYER_STOP)
            self.off_btn = {n: g.add_button(f'{n.capitalize()} torque OFF', color='gray', icon=viser.Icon.POWER) for n in X_OFFSET}
        self.folders.append(g.add_folder('Leader thresholds (mA)', expand_by_default=False, visible=False))
        with self.folders[1]:
            g.add_markdown('Current each leader motor may use to hold its pose. **Below the gravity load the joint sinks: '
                           'support the robot when lowering.** Saved to config/teleop.json; applied within 1 s while teleop runs.')
            self.ma = {}
            for m in self.cfg['motors']:
                self.ma[m['id']] = g.add_number(f"{m['id']} {m['name']}" + (' [fixed]' if m['leader'] == 'hold' else ''),
                                                m['leader_ma'], min=10, max=3200 if 'head' in m['name'] else 5500, step=10,
                                                hint=f"estimated gravity load: {m['gravity_ma']} mA")
        self._refresh_buttons()

        @refresh.on_click
        def _(_):
            for n, d in self.port_dd.items():
                keep = d.value
                d.options = self._ports()
                if keep in d.options:
                    d.value = keep

        self.connect_btn.on_click(lambda _: self._do(self.connect))
        self.start_btn.on_click(lambda _: self._do(self.start))
        self.stop_btn.on_click(lambda _: self.stop())
        for n, b in self.off_btn.items():
            b.on_click(lambda _, n=n: self._do(lambda: self.torque_off(n)))
        for i, box in self.ma.items():
            box.on_update(lambda _, i=i, box=box: self._set_ma(i, box.value))

    def log(self, msg):
        self.lines = (self.lines + [time.strftime('%H:%M:%S ') + msg])[-5:]

    def _do(self, f):
        """Run a button action; ignore clicks while another one is running."""
        if not self.op.acquire(blocking=False):
            return
        try:
            f()
        except Exception as e:
            self.log(f'ERROR: {e}')
        finally:
            self.op.release()
            self._refresh_buttons()

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def _refresh_buttons(self):
        on, run = bool(self.sides), self.running()
        self.connect_btn.disabled = run
        self.start_btn.disabled = not on or run
        self.stop_btn.disabled = not run
        self.leader_only.disabled = run
        for d in self.port_dd.values():
            d.disabled = run
        for n, b in self.off_btn.items():
            b.disabled = not on or run
            armed = time.time() - self.release_armed.get(n, 0) < 4
            b.label = f'{n.capitalize()}: CLICK AGAIN, it will drop!' if armed else f'{n.capitalize()} torque OFF'
            b.color = 'orange' if armed else 'gray'

    def _set_ma(self, i, value):
        cfg = load_config()
        if value and cfg['by_id'][i]['leader_ma'] != value:
            cfg['by_id'][i]['leader_ma'] = value
            save_config(cfg)
            self.log(f"{cfg['by_id'][i]['name']}: leader threshold {value:.0f} mA saved")

    # ------------------------------------------------------------ actions
    def connect(self):
        """Open both buses without touching torque."""
        self.disconnect()
        cfg = load_config()
        for n in X_OFFSET:
            cfg[n]['port'] = '' if self.port_dd[n].value == SIM else self.port_dd[n].value
        real = [os.path.realpath(cfg[n]['port']) for n in X_OFFSET if cfg[n]['port']]
        if len(real) == 2 and real[0] == real[1]:
            raise RuntimeError('leader and follower have the same port')
        sides = {}
        try:
            for n in X_OFFSET:
                mmap = MotorMap(os.path.join(ROOT, cfg[n]['map']))
                bus = DxlBus(cfg[n]['port'], cfg['baud'], mmap.ids) if cfg[n]['port'] else \
                    SimRobotBus(mmap, hand=(n == 'leader'))
                sides[n] = Side(n, bus, mmap)
                missing = bus.ping_all()
                if missing:
                    raise RuntimeError(f'{n}: motors not answering: {missing} (power on?)')
                on = sum(bus.read_torque().values())
                self.log(f'{n}: connected, torque ' + ('OFF' if not on else f'ON on {on}/{len(mmap.ids)} motors (left as found)'))
        except Exception:
            for s in sides.values():
                s.bus.close()
            raise
        save_config(cfg)
        self.cfg, self.sides = cfg, sides

    def start(self):
        if not self.sides or self.running():
            return
        self.cfg = load_config()
        self.stop_event.clear()
        self.tele = Teleop(self.sides['leader'], None if self.leader_only.value else self.sides['follower'], self.cfg, log=self.log)
        self.tele.dof = self.robot.dof
        self.thread = threading.Thread(target=self._job, args=(self.tele,), daemon=True)
        self.thread.start()

    def _job(self, tele):
        try:
            tele.start()
            tele.run(stop=self.stop_event, info=self._info)
            self.log('stopped: holding, torque still on')
        except Exception as e:
            self.log(f'STOPPED: {e}')
        finally:
            tele.hold()
            self.load_txt = ''

    def _info(self, hz, top):
        self.load_txt = f'{hz:.0f} Hz · leader load: ' + ', '.join(f'{n} {u * 100:.0f}%' for n, u in top)

    def stop(self):
        self.stop_event.set()

    def torque_off(self, n):
        if self.running() or n not in self.sides:
            return
        if time.time() - self.release_armed.get(n, 0) > 4:
            self.release_armed[n] = time.time()
            return
        self.release_armed.pop(n)
        self.sides[n].bus.torque(False)
        self.log(f'{n}: torque OFF')

    def disconnect(self):
        """Close the buses. Torque is left as it is."""
        self.stop()
        if self.thread:
            self.thread.join(5)
            if self.thread.is_alive():
                raise RuntimeError('teleop did not stop')
        sides, self.sides = self.sides, {}
        for s in sides.values():
            s.bus.close()

    def show(self, on):
        self.active = on
        self.root.visible = on
        for f in self.folders:
            f.visible = on
        if not on:
            self.disconnect()
        self._refresh_buttons()

    # ------------------------------------------------------------ display
    def _display_loop(self):
        fails = 0
        while True:
            time.sleep(0.04)
            if not self.active:
                continue
            tele, run = self.tele, self.running()
            try:
                for n, s in list(self.sides.items()):
                    if not (run and s in (tele.L, tele.F)):   # the control loop reads the ones it uses
                        s.read()
                    if s.pos:
                        self.pose_frames(self.frames[n], s.mmap.ticks_to_q(s.pos, self.robot.dof))
                fails = 0
            except Exception as e:
                fails += 1
                if fails == 10 and self.sides and not run:
                    self.log(f'lost a robot ({e}); press Connect')
                    self._do(self.disconnect)
                    fails = 0
            state = '⬜ not connected' if not self.sides else '🟦 connected (reading)' if not run else \
                '🟨 both moving to the base pose' if tele.home else '🟧 LEADER ONLY' if tele.F is None else '🟩 LIVE' if tele.synced else '🟨 follower moving to the leader pose'
            self.status.content = f'**{state}**  \n{self.load_txt}  \n' + '  \n'.join(self.lines)
            self._refresh_buttons()
