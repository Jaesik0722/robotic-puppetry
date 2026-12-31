"""Interactive browser viewer: robot (from the URDF) + human skeleton, synced playback,
a text box to generate new motions (MoMask / HY-Motion), and optionally the REAL robot:
a transparent "ghost" URDF driven by the motors' position feedback, a torque ON/OFF button
(OFF at start: read-only), and play-on-robot.

Mode selector (top): "Diffusion" shows one robot as described above, "Teleop" shows the leader and
the follower robot (teleop_panel.py, config/teleop.json).

    .venv/bin/python t2r/viewer.py                                       # simulation only
    .venv/bin/python t2r/viewer.py --robot /dev/ttyUSB0 --baud 1000000   # + real robot
    .venv/bin/python t2r/viewer.py --robot fake                          # + simulated motors
    .venv/bin/python t2r/viewer.py --teleop                              # start in teleop mode
    -> open http://localhost:8080
"""
import glob, json, os, subprocess, sys, threading, time
import numpy as np
import viser
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robot import Robot, ROOT
from retarget import Retargeter, to_robot
from render import low_poly, CHAINS
from hardware import MotorMap, INIT_TICK
from teleop_panel import TeleopPanel

OUT = os.path.join(ROOT, 'outputs')
DIFFUSION, TELEOP = 'Diffusion (1 robot)', 'Teleop (2 robots)'
BACKENDS = {  # name -> (python of its conda env, script)
    'MoMask (fast)': (os.path.expanduser('~/anaconda3/envs/momask/bin/python'), 'gen_momask.py'),
    'HY-Motion Lite': (os.path.expanduser('~/anaconda3/envs/hymotion/bin/python'), 'gen_hymotion.py'),
}
HUMAN_SCALE, HUMAN_OFFSET = 0.3, np.array([0.75, 0.0, 0.0])


def wxyz(R):
    x, y, z, w = Rot.from_matrix(R).as_quat()
    return (w, x, y, z)


def main(port=8080, robot_port=None, baud=1_000_000, start_teleop=False):
    robot = Robot()
    rt = Retargeter(robot)
    server = viser.ViserServer(port=port, label='text -> robot')
    server.scene.set_up_direction('+z')
    server.scene.add_grid('/grid', width=2, height=2, cell_size=0.1, position=(0.4, 0.2, 0))

    meshes = {}  # prefix -> [(mesh handle, normal robot colour)]

    def add_robot(prefix, ghost=False):
        """Robot meshes parented to per-link frames. ghost: transparent, single colour."""
        fr = {}
        meshes[prefix] = []
        for i, (link, path, Tv, rgba) in enumerate(robot.visuals()):
            if link not in fr:
                fr[link] = server.scene.add_frame(f'{prefix}/{link}', show_axes=False)
            v, f = low_poly(path, faces=1500 if ghost else 3000)
            normal = np.array(rgba[:3]) * 0.7 + (np.array([0.3, 0.05, 0.05]) if link.endswith('_R') else
                                                 np.array([0.05, 0.05, 0.3]) if link.endswith('_L') else 0.1)
            if ghost:
                col, opacity = np.array([0.1, 0.85, 0.75]), 0.35
            else:
                col, opacity = normal, None
            h = server.scene.add_mesh_simple(f'{prefix}/{link}/v{i}', v, f, color=tuple((np.clip(col, 0, 1) * 255).astype(int)),
                                         wxyz=wxyz(Tv[:3, :3]), position=Tv[:3, 3], opacity=opacity,
                                         cast_shadow=not ghost)
            meshes[prefix].append((h, tuple((np.clip(normal, 0, 1) * 255).astype(int))))
        return fr

    def pose_frames(fr, q):
        T = robot.fk(q)
        with server.atomic():
            for link, h in fr.items():
                h.wxyz, h.position = wxyz(T[link][:3, :3]), T[link][:3, 3]

    # everything of the diffusion mode hangs under /diffusion, so one switch hides it
    diffusion_root = server.scene.add_frame('/diffusion', show_axes=False)
    frames = add_robot('/diffusion/robot')
    mm = MotorMap()
    pose_frames(frames, mm.ticks_to_q({i: INIT_TICK for i in mm.ids}, robot.dof))  # base pose until a motion is loaded
    seg_cols = np.array([[(150, 150, 150)] * 2 if c < 2 else [(40, 40, 40)] * 2 if c == 2 else
                         [(214, 39, 40)] * 2 if c == 3 else [(31, 119, 180)] * 2
                         for c, ch in enumerate(CHAINS) for _ in ch[:-1]])

    state = dict(J=None, q=None, fps=20, t=0)

    def set_pose(t):
        if state['q'] is None:
            return
        t = int(np.clip(t, 0, len(state['q']) - 1))
        T = robot.fk(state['q'][t])
        with server.atomic():
            for link, h in frames.items():
                h.wxyz, h.position = wxyz(T[link][:3, :3]), T[link][:3, 3]
            J = state['Jr'][t]
            segs = np.array([[J[a], J[b]] for ch in CHAINS for a, b in zip(ch[:-1], ch[1:])])
            server.scene.add_line_segments('/diffusion/human', segs, seg_cols, thickness=0.012)

    def motions():
        return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(OUT, '*', 'joints.npy')))

    def load(name):
        d = os.path.join(OUT, name)
        J = np.load(os.path.join(d, 'joints.npy'))
        fps = json.load(open(os.path.join(d, 'meta.json')))['fps']
        trp = os.path.join(d, 'robot_traj.npz')
        if not os.path.exists(trp):
            status.content = f'retargeting **{name}** ...'
            Q, errs = rt.solve(J)
            np.savez(trp, q=Q, joint_names=np.array(robot.dof), fps=fps, **{'err_' + k: v for k, v in errs.items()})
        tr = np.load(trp)
        Jr = to_robot(J)
        Jr = (Jr - Jr[0, 0] * np.array([1, 1, 0])) * HUMAN_SCALE + HUMAN_OFFSET + np.array([0.19, 0.22, 0])
        state.update(J=J, Jr=Jr, q=tr['q'], fps=fps, t=0)
        slider.max = len(tr['q']) - 1
        slider.value = 0
        errs = {k[4:]: tr[k] for k in tr.files if k.startswith('err_')}
        worst = max(errs, key=lambda k: errs[k].mean())
        vmax = np.degrees(np.abs(np.diff(tr['q'], axis=0)).max() * fps)
        status.content = (f'**{json.load(open(os.path.join(d, "meta.json")))["prompt"]}**  \n'
                          f'{len(tr["q"])} frames @ {fps} fps · worst mean error {worst} {errs[worst].mean():.1f}° · '
                          f'max joint speed {vmax:.0f}°/s')
        set_pose(0)
        state['tf'] = 0.0
        speed_info()

    # ---------------- generation panel (top of the sidebar) ----------------
    mode = server.gui.add_dropdown('Mode', [DIFFUSION, TELEOP], initial_value=DIFFUSION)
    mode_md = server.gui.add_markdown('')
    gen_folder = server.gui.add_folder('Text → robot')
    with gen_folder:
        server.gui.add_markdown('Describe a motion, pick a model, press **Generate**.')
        prompt = server.gui.add_text('Prompt', 'a person waves with both hands', multiline=True)
        backend = server.gui.add_dropdown('Model', list(BACKENDS), initial_value='HY-Motion Lite')
        length = server.gui.add_number('Seconds', 5.0, min=0.0, max=12.0, step=0.5,
                                       hint='MoMask: max 9.8 s (0 = let it decide). HY-Motion: max 12 s.')
        seed = server.gui.add_number('Seed (0 = random)', 0, min=0, max=99999, step=1)
        gen_btn = server.gui.add_button('Generate', color='green', icon=viser.Icon.PLAYER_PLAY)
        status = server.gui.add_markdown('')

    playback_folder = server.gui.add_folder('Playback')
    with playback_folder:
        dd = server.gui.add_dropdown('Motion', motions() or ['(none)'])
        play = server.gui.add_checkbox('Play', True)
        pspeed = server.gui.add_slider('Playback speed', 0.05, 1.0, 0.05, 0.5,
                                       hint='Used for the preview AND for playing on the real robot')
        slider = server.gui.add_slider('Frame', 0, 1, 1, 0)
        speed_md = server.gui.add_markdown('')

    def speed_info():
        """Duration and peak joint speed of the selected motion at the chosen playback speed."""
        if state['q'] is None:
            return
        v = np.degrees(np.abs(np.diff(state['q'], axis=0)).max(0) * state['fps']) * pspeed.value
        dur = len(state['q']) / state['fps'] / pspeed.value
        j = int(np.argmax(v))
        speed_md.content = (f'x{pspeed.value:.2f}: **{dur:.1f} s**, peak joint speed **{v[j]:.0f}°/s** '
                            f"({robot.dof[j].replace('_joint', '')})")
        if hw and hw.get('speed_report'):
            hw['speed_report']()

    @pspeed.on_update
    def _(_):
        speed_info()

    state['busy'] = False
    hw = setup_robot_panel(server, robot, state, add_robot, pose_frames, slider, play, robot_port, baud,
                           frames, meshes, pspeed, rt) if robot_port else None
    teleop = TeleopPanel(server, robot, add_robot, pose_frames)
    current = {'mode': DIFFUSION}

    def set_mode(new):
        """Switch what is shown. The other mode's buses are closed first (they may be the same port);
        torque is never changed by switching."""
        if new == current['mode']:
            return
        if new == TELEOP and hw and hw['player'] is not None and hw['player'].running:
            mode_md.content = '⚠️ Stop the robot playback before switching.'
            mode.value = current['mode']
            return
        mode_md.content = ''
        current['mode'] = new
        tele = new == TELEOP
        if tele and hw:
            hw['disconnect']()
        teleop.show(tele)
        diffusion_root.visible = not tele
        for f in [gen_folder, playback_folder] + (hw['folders'] if hw else []):
            f.visible = not tele
        for c in server.get_clients().values():
            aim(c)
        if not tele and hw:
            hw['connect']()

    def aim(client):
        """Look at the front of the robot(s): they face -y."""
        x, dist = (0.19, 2.3) if current['mode'] == TELEOP else (0.45, 1.6)
        client.camera.position, client.camera.look_at = (x, -dist, 0.7), (x, 0.2, 0.3)

    server.on_client_connect(aim)

    @mode.on_update
    def _(_):
        try:
            set_mode(mode.value)
        except Exception as e:
            mode_md.content = f'❌ {type(e).__name__}: {e}'

    @slider.on_update
    def _(_):
        state['t'] = slider.value
        set_pose(slider.value)

    @dd.on_update
    def _(_):
        if not state['busy'] and dd.value in motions():
            load(dd.value)

    @gen_btn.on_click
    def _(_):
        if state['busy']:
            return
        text = ' '.join(prompt.value.split())
        if not text:
            status.content = 'Type a prompt first.'
            return

        def job():
            state['busy'] = True
            gen_btn.disabled = True
            t0 = time.time()
            try:
                py, script = BACKENDS[backend.value]
                sd = int(seed.value) or int(time.time() * 1000) % 100000
                tag = ('hy' if 'hymotion' in script else 'mm') + f'_s{sd}'
                cmd = [py, os.path.join(ROOT, 't2r', script), text, '--seed', str(sd), '--tag', tag]
                if length.value > 0:
                    cmd += ['--length', str(min(length.value, 9.8 if script == 'gen_momask.py' else 12.0))]
                elif 'hymotion' in script:
                    cmd += ['--length', '5']
                status.content = (f'⏳ generating with **{backend.value}** (seed {sd}) ...  \n'
                                  f'_HY-Motion takes ~20-30 s (loads the text encoder), MoMask ~10 s._')
                p = subprocess.run(cmd, capture_output=True, text=True)
                lines = [l for l in p.stdout.splitlines() if l.startswith(OUT)]
                if p.returncode or not lines:
                    status.content = '❌ generation failed:\n```\n' + (p.stderr or p.stdout)[-1500:] + '\n```'
                    return
                name = os.path.basename(lines[-1].split()[0])
                status.content = f'⏳ retargeting onto the robot ... ({time.time() - t0:.0f} s so far)'
                load(name)
                dd.options = sorted(motions(), key=lambda m: -os.path.getmtime(os.path.join(OUT, m, 'joints.npy')))
                dd.value = name
                status.content = f'✅ done in {time.time() - t0:.0f} s  \n' + status.content
            except Exception as e:  # keep the viewer alive
                status.content = f'❌ {type(e).__name__}: {e}'
            finally:
                gen_btn.disabled = False
                state['busy'] = False
        threading.Thread(target=job, daemon=True).start()

    if motions():
        dd.options = sorted(motions(), key=lambda m: -os.path.getmtime(os.path.join(OUT, m, 'joints.npy')))
        dd.value = dd.options[0]
        load(dd.value)
    if start_teleop:
        mode.value = TELEOP
        set_mode(TELEOP)
    print(f'viewer on http://localhost:{port}')
    while True:
        if current['mode'] == TELEOP:
            time.sleep(0.1)
            continue
        pl = hw['player'] if hw else None
        if pl is not None and pl.phase == 'play' and pl.progress and state['q'] is not None:
            k, _ = pl.progress  # follow the real robot's playback
            slider.value = int(min(k / pl.rate * pl.speed * state['fps'], len(state['q']) - 1))
            time.sleep(0.03)
            continue
        if play.value and state['q'] is not None:
            tf = state.get('tf', 0.0)
            if int(tf) != slider.value:  # the user dragged the frame slider
                tf = float(slider.value)
            tf = (tf + pspeed.value) % len(state['q'])
            state['tf'] = tf
            slider.value = int(tf)
        time.sleep(1 / state['fps'])


def setup_robot_panel(server, robot, state, add_robot, pose_frames, slider, play, robot_port, baud,
                      sim_frames, meshes, speed, rt):
    """Real-robot panel: ghost from feedback, torque toggle (OFF at start), play/stop on the robot,
    per-motor direction fix, and (re)connect when the adapter / power was unplugged."""
    from hardware import MotorMap, DxlBus, FakeBus, Player, prepare
    mmap = MotorMap()
    hw = {'player': None, 'thread': None}
    robot_folder = server.gui.add_folder('Real robot', expand_by_default=True)
    with robot_folder:
        rstatus = server.gui.add_markdown('connecting ...')
        connect_btn = server.gui.add_button('Connect', icon=viser.Icon.PLUG, hint=f'{robot_port} @ {baud} baud')
        torque_btn = server.gui.add_button('Torque OFF (reading only)', color='gray', icon=viser.Icon.POWER,
                                           hint='Click to power the motors: they move from the current pose to the base pose in 3 s.')
        show_ghost = server.gui.add_checkbox('Show measured pose (ghost)', True)
        real_only = server.gui.add_checkbox('Hide generated motion robot', False,
                                            hint='Hide the playback robot and draw the real robot (feedback) opaque')
        robot_speed_md = server.gui.add_markdown('')
        init_btn = server.gui.add_button('Go to init pose (slow)', color='blue', icon=viser.Icon.HOME,
                                         hint='Turns torque ON, then moves slowly to all motors = 2048')
        play_btn = server.gui.add_button('Play selected motion on robot', color='orange', icon=viser.Icon.ROBOT)
        stop_btn = server.gui.add_button('STOP (hold pose)', color='red', icon=viser.Icon.PLAYER_STOP)
        errs_md = server.gui.add_markdown('')
    flip_folder = server.gui.add_folder('Motor directions (invert)', expand_by_default=False)
    with flip_folder:
        server.gui.add_markdown('Torque OFF, move a joint by hand: if the ghost moves the other way, tick it. '
                                'Saved to config/robot_map.json.')
        flip_boxes = {m['id']: server.gui.add_checkbox(f"{m['id']} {m['name']}", bool(m.get('flipped', False)))
                      for m in mmap.motors}
    ghost = add_robot('/diffusion/ghost', ghost=True)
    log_lines = []

    def log(msg):
        log_lines.append(time.strftime('%H:%M:%S ') + msg)
        del log_lines[:-4]

    def set_connected(ok):
        connect_btn.visible = not ok
        for b in (torque_btn, init_btn, play_btn, stop_btn):
            b.disabled = not ok
        for h in ghost.values():
            h.visible = ok and show_ghost.value

    def connect():
        """Open the bus read-only (torque OFF). Safe to call again after an unplug."""
        old = hw['player']
        hw['player'] = None
        if old is not None:
            try:
                old.bus.close()
            except Exception:
                pass
        try:
            bus = FakeBus(mmap.ids) if robot_port == 'fake' else DxlBus(robot_port, baud, mmap.ids)
            missing = bus.ping_all()
            if missing:
                bus.close()
                raise IOError(f'motors not answering: {missing} (power on? baud?)')
            player = Player(bus, mmap, robot.dof, log=log)
            # never turn torque ON by ourselves; if the motors are already holding, keep them
            # holding (switching off here would drop the arms) and show the real state
            on = bus.read_torque()
            player.torque_on = any(on.values())
            hw['player'] = player
            state_txt = 'OFF' if not player.torque_on else (
                'ON (left as found)' if all(on.values()) else f'ON on {sum(on.values())}/{len(on)} motors (left as found)')
            log(f'connected to {robot_port} ({len(mmap.ids)} motors), torque {state_txt}')
            if not (mmap.cfg.get('calibrated') or mmap.cfg.get('zero_confirmed')):
                log('zero offsets NOT confirmed yet (robot_play.py --calibrate)')
            set_connected(True)
        except Exception as e:
            log(f'not connected: {e}')
            set_connected(False)
        refresh_torque_btn()

    def refresh_torque_btn():
        p = hw['player']
        if p is not None and p.torque_on:
            torque_btn.label, torque_btn.color = 'Torque ON (click to release)', 'red'
        else:
            torque_btn.label, torque_btn.color = 'Torque OFF (reading only)', 'gray'

    @connect_btn.on_click
    def _(_):
        log('connecting ...')
        connect()

    @torque_btn.on_click
    def _(_):
        p = hw['player']
        if p is None:
            return
        if p.running:
            log('stop the playback first')
            return
        if not p.torque_on:
            go_init(seconds=3.0)
            return
        try:
            p.set_torque(False)
            log('torque OFF: reading only')
        except Exception as e:
            log(f'torque: {e}')
        refresh_torque_btn()

    for mid, box in flip_boxes.items():
        def on_flip(_, mid=mid, box=box):
            m = mmap.find(mid)
            if box.value == bool(m.get('flipped', False)):
                return
            p = hw['player']
            if p is not None and (p.running or p.torque_on):
                box.value = bool(m.get('flipped', False))
                log('turn torque OFF before changing directions')
                return
            mmap.flip(mid)
            rt.lb, rt.ub = rt._bounds()  # the joint limits depend on the direction
            log(f"{m['name']}: direction {'INVERTED' if m['flipped'] else 'restored'} (saved). "
                'Re-generate/retarget motions before playing.')
        box.on_update(on_flip)

    @real_only.on_update
    def _(_):
        on = real_only.value
        for h in sim_frames.values():
            h.visible = not on
        for h, normal in meshes['/diffusion/ghost']:
            h.opacity = None if on else 0.35
            h.color = normal if on else (26, 217, 191)
        if on and not show_ghost.value:
            show_ghost.value = True

    @show_ghost.on_update
    def _(_):
        for h in ghost.values():
            h.visible = show_ghost.value and hw['player'] is not None

    @play_btn.on_click
    def _(_):
        p = hw['player']
        if p is None or p.running or state['q'] is None:
            return
        ticks, rep = prepare(state['q'], state['fps'], robot.dof, mmap, speed=speed.value, rate=p.rate)
        capped = {k: v for k, v in rep['speed_capped_pct'].items() if v >= 5}
        if capped:
            log('speed-capped (lower the speed?): ' + ', '.join(f'{k} {v}%' for k, v in capped.items()))
        p.speed = speed.value
        play.value = False

        def job():
            play_btn.disabled = True
            try:
                p.play(ticks, end='hold')
            except Exception as e:
                log(f'ERROR: {e}')
                try:
                    p._hold()
                except Exception:
                    pass
            finally:
                play_btn.disabled = False
                refresh_torque_btn()
        hw['thread'] = threading.Thread(target=job, daemon=True)
        hw['thread'].start()
        refresh_torque_btn()

    def go_init(**kw):
        """Torque on (if needed) and move to the base pose, in the background."""
        p = hw['player']
        if p is None or p.running:
            return
        play.value = False

        def job():
            init_btn.disabled = play_btn.disabled = True
            try:
                p.go_init(**kw)
            except Exception as e:
                log(f'ERROR: {e}')
                try:
                    p._hold()
                except Exception:
                    pass
            finally:
                init_btn.disabled = play_btn.disabled = False
                refresh_torque_btn()
        threading.Thread(target=job, daemon=True).start()

    init_btn.on_click(lambda _: go_init(speed_deg_s=20.0))

    def speed_report():
        """Which motors would still be slowed by their speed cap at this playback speed."""
        if state['q'] is None:
            return
        _, rep = prepare(state['q'], state['fps'], robot.dof, mmap, speed=speed.value, rate=50.0)
        capped = {k: v for k, v in rep['speed_capped_pct'].items() if v >= 1}
        robot_speed_md.content = (f"Robot playback at **x{speed.value:.2f}** (Playback speed): " +
                                  ('no motor hits its speed cap ✅' if not capped else
                                   '⚠️ speed-capped: ' + ', '.join(f'{k} {v}%' for k, v in capped.items())))
    hw['speed_report'] = speed_report

    @stop_btn.on_click
    def _(_):
        p = hw['player']
        if p is None:
            return
        p.stop()
        if not p.running and p.torque_on:
            p._hold()

    def feedback_loop():
        fails = 0
        while True:
            p = hw['player']
            if p is None:
                rstatus.content = '🔌 not connected  \n' + '  \n'.join(log_lines)
                time.sleep(0.3)
                continue
            try:
                if not p.running:  # while playing, the player reads every cycle itself
                    p.read()
                q = p.measured_q()
                if q is not None and show_ghost.value:
                    pose_frames(ghost, q)
                fails = 0
                if state['q'] is not None and q is not None:
                    ref = state['q'][int(np.clip(slider.value, 0, len(state['q']) - 1))]
                    diff = np.degrees(np.abs(q - ref))
                    top = np.argsort(-diff)[:4]
                    what = 'tracking error' if p.phase == 'play' else 'measured vs shown frame'
                    errs_md.content = (f'**{what}** (deg): ' + ', '.join(
                        f"{'⚠️' if diff[i] > 15 else ''}{robot.dof[i].replace('_joint', '')} {diff[i]:.0f}" for i in top))
                ph = {'idle': '', 'ramp': ' · ramping to start', 'play': ' · PLAYING', 'return': ' · returning',
                      'init': ' · moving to init pose'}.get(p.phase, '')
                rstatus.content = (f"{'🟥 torque ON' if p.torque_on else '⬜ torque OFF'}{ph}  \n" +
                                   '  \n'.join(log_lines))
                refresh_torque_btn()
            except Exception as e:
                fails += 1
                rstatus.content = f'⚠️ feedback error ({fails}): {e}  \n' + '  \n'.join(log_lines)
                if fails >= 10 and not p.running:  # unplugged / powered off
                    log(f'lost the robot ({e}); plug it back in and press Connect')
                    try:
                        p.bus.close()
                    except Exception:
                        pass
                    hw['player'] = None
                    set_connected(False)
                    refresh_torque_btn()
                time.sleep(min(1.0, 0.1 * fails))
            time.sleep(0.04)

    def disconnect():
        """Release the port (torque unchanged), e.g. for the teleop mode."""
        p, hw['player'] = hw['player'], None
        if p is not None:
            p.bus.close()
        set_connected(False)

    hw.update(connect=connect, disconnect=disconnect, folders=[robot_folder, flip_folder])
    connect()
    threading.Thread(target=feedback_loop, daemon=True).start()
    return hw

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('port', nargs='?', type=int, default=8080, help='web port')
    ap.add_argument('--robot', default=None, help='serial port of the Dynamixel bus (e.g. /dev/ttyUSB0), or "fake"')
    ap.add_argument('--baud', type=int, default=1_000_000)
    ap.add_argument('--teleop', action='store_true', help='start in teleop mode (two robots)')
    a = ap.parse_args()
    main(a.port, a.robot, a.baud, a.teleop)
