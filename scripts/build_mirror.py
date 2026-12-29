"""Build a two-arm URDF from the single-arm Onshape export.

1. Re-root the kinematic tree at `base` (world poses at zero config are preserved).
2. Mirror the arm subtree (ARM_ROOT and everything below it) across the
   miror_plane (normal = its local z), attaching the copy to the same parent.
   Original arm links/joints get suffix _R, mirrored ones _L.
3. Mirrored meshes are written as <stem>_mirror.stl (reflected local y, winding flipped).

usage: python build_mirror.py <src_asset_dir> <dst_asset_dir>
"""
import sys, os, shutil, struct, copy
import numpy as np
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as Rot

SRC, DST = sys.argv[1], sys.argv[2]
URDF = 'assembly_1.urdf'
NEW_ROOT = 'base'
ARM_ROOT = 'clamp_2'          # bust-side shoulder clamp; arm = this + subtree
PLANE_LINK = 'miror_plane'
M = np.diag([1.0, -1.0, 1.0, 1.0])  # local reflection used for mirrored link frames


def to_T(o):
    T = np.eye(4)
    if o is None:
        return T
    T[:3, :3] = Rot.from_euler('xyz', [float(v) for v in o.get('rpy', '0 0 0').split()]).as_matrix()
    T[:3, 3] = [float(v) for v in o.get('xyz', '0 0 0').split()]
    return T


def fmt(v):
    return ' '.join(f'{x:.9g}' if abs(x) > 1e-12 else '0' for x in v)


def set_origin(el, T):
    o = el.find('origin')
    if o is None:
        o = ET.SubElement(el, 'origin')
        el.remove(o); el.insert(0, o)
    o.set('xyz', fmt(T[:3, 3]))
    o.set('rpy', fmt(Rot.from_matrix(T[:3, :3]).as_euler('xyz')))


tree = ET.parse(os.path.join(SRC, 'urdf', URDF))
robot = tree.getroot()
links = {l.get('name'): l for l in robot.findall('link')}
joints = robot.findall('joint')

# ---- zero-config world poses -------------------------------------------
by_child = {j.find('child').get('link'): j for j in joints}
W = {}
def world(l):
    if l not in W:
        j = by_child.get(l)
        W[l] = np.eye(4) if j is None else world(j.find('parent').get('link')) @ to_T(j.find('origin'))
    return W[l]
for l in links:
    world(l)

# ---- re-root at NEW_ROOT -------------------------------------------------
adj = {}
for j in joints:
    p, c = j.find('parent').get('link'), j.find('child').get('link')
    if p == 'root' or c == 'root':
        continue  # drop the old Onshape hanging joint
    adj.setdefault(p, []).append((j, c, False))
    adj.setdefault(c, []).append((j, p, True))

F = {NEW_ROOT: W[NEW_ROOT]}     # new link frames (world, zero config)
new_joints = []                  # (joint_el, parent, child, axis_in_child)
order = [NEW_ROOT]
seen = {NEW_ROOT}
for a in order:
    for j, b, reversed_ in adj.get(a, []):
        if b in seen:
            continue
        seen.add(b); order.append(b)
        ax_el = j.find('axis')
        axis = np.array([float(v) for v in ax_el.get('xyz').split()]) if ax_el is not None else np.array([1., 0, 0])
        if not reversed_:
            F[b] = W[b]
        else:
            # old: W_child = W_parent O R(a,q); now old parent hangs below old child.
            # new frame of old parent = old child's frame (lies on the joint axis), axis -a
            F[b] = W[a]
            axis = -axis
        new_joints.append((j, a, b, axis))
assert seen == set(links) - {'root'}, set(links) - seen

# ---- arm subtree -----------------------------------------------------------
children = {}
for j, a, b, ax in new_joints:
    children.setdefault(a, []).append(b)
arm = []
stack = [ARM_ROOT]
while stack:
    l = stack.pop(); arm.append(l); stack += children.get(l, [])
arm_set = set(arm)
arm_joints = {j.get('name') for j, a, b, ax in new_joints if b in arm_set}

# ---- mirror plane ----------------------------------------------------------
Pw = W[PLANE_LINK]
n, c = Pw[:3, 2], Pw[:3, 3]
S = np.eye(4); S[:3, :3] -= 2 * np.outer(n, n); S[:3, 3] = 2 * np.dot(n, c) * n

# ---- output --------------------------------------------------------------
os.makedirs(os.path.join(DST, 'urdf'), exist_ok=True)
os.makedirs(os.path.join(DST, 'meshes'), exist_ok=True)
for f in os.listdir(os.path.join(SRC, 'meshes')):
    shutil.copy2(os.path.join(SRC, 'meshes', f), os.path.join(DST, 'meshes', f))


def mirror_stl(src_rel):
    stem = os.path.splitext(os.path.basename(src_rel))[0]
    dst_rel = f'../meshes/{stem}_mirror.stl'
    dst = os.path.join(DST, 'urdf', dst_rel)
    if not os.path.exists(dst):
        d = open(os.path.join(SRC, 'urdf', src_rel), 'rb').read()
        nt = struct.unpack('<I', d[80:84])[0]
        rec = np.frombuffer(d[84:84 + 50 * nt], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])).copy()
        rec['n'][:, 1] *= -1
        rec['v'][:, :, 1] *= -1
        rec['v'] = rec['v'][:, ::-1, :]  # flip winding
        with open(dst, 'wb') as fh:
            fh.write(b'mirrored copy'.ljust(80, b' ')); fh.write(struct.pack('<I', nt)); fh.write(rec.tobytes())
    return dst_rel


def rebuild_link(name, new_name, Fnew, mirror):
    src = links[name]
    el = ET.Element('link', name=new_name)
    corr = np.linalg.inv(Fnew) @ (S if mirror else np.eye(4)) @ W[name]  # maps old local -> new local (improper if mirror)
    for child in src:
        e = copy.deepcopy(child)
        if child.tag == 'inertial':
            Ti = corr @ to_T(child.find('origin'))
            In = e.find('inertia')
            I = np.array([[float(In.get(k)) for k in r_] for r_ in
                          (('ixx', 'ixy', 'ixz'), ('ixy', 'iyy', 'iyz'), ('ixz', 'iyz', 'izz'))])
            Il = Ti[:3, :3] @ I @ Ti[:3, :3].T
            T0 = np.eye(4); T0[:3, 3] = Ti[:3, 3]
            set_origin(e, T0)
            for k, (a_, b_) in {'ixx': (0, 0), 'ixy': (0, 1), 'ixz': (0, 2), 'iyy': (1, 1), 'iyz': (1, 2), 'izz': (2, 2)}.items():
                In.set(k, f'{Il[a_, b_]:.9g}')
        elif child.tag in ('visual', 'collision'):
            Tv = corr @ to_T(child.find('origin'))
            if mirror:
                Tv = Tv @ M          # Tv is improper; mesh absorbs the reflection
                mesh = e.find('geometry/mesh')
                mesh.set('filename', mirror_stl(mesh.get('filename')))
            set_origin(e, Tv)
        el.append(e)
    return el


out = ET.Element('robot', name=robot.get('name'))
sfx = lambda nm, side: nm + side
# keep materials etc. that live at robot level
for e in robot:
    if e.tag not in ('link', 'joint'):
        out.append(copy.deepcopy(e))

out.append(ET.Element('link', name='root'))
jr = ET.SubElement(out, 'joint', name='root_to_base', type='fixed')
set_origin(jr, F[NEW_ROOT])
ET.SubElement(jr, 'parent', link='root'); ET.SubElement(jr, 'child', link=NEW_ROOT)

Fm = {}
for l in order:
    if l in arm_set:
        out.append(rebuild_link(l, sfx(l, '_R'), F[l], False))
        Fm[l] = S @ F[l] @ M
        out.append(rebuild_link(l, sfx(l, '_L'), Fm[l], True))
    else:
        out.append(rebuild_link(l, l, F[l], False))


def emit_joint(j, a, b, axis, side):
    e = ET.Element('joint', name=j.get('name') + (side or ''), type=j.get('type'))
    Fa = (Fm if side == '_L' and a in arm_set else F)[a]
    Fb = (Fm if side == '_L' else F)[b]
    set_origin(e, np.linalg.inv(Fa) @ Fb)
    ET.SubElement(e, 'parent', link=a + (side if a in arm_set else ''))
    ET.SubElement(e, 'child', link=b + (side or ''))
    if j.get('type') != 'fixed':
        ax = -(M[:3, :3] @ axis) if side == '_L' else axis  # equal q -> mirror-symmetric pose
        ET.SubElement(e, 'axis', xyz=fmt(ax / np.linalg.norm(ax)))
    for k in j:
        if k.tag not in ('origin', 'parent', 'child', 'axis', 'mimic'):
            e.append(copy.deepcopy(k))
    out.append(e)


for j, a, b, axis in new_joints:
    if b in arm_set:
        emit_joint(j, a, b, axis, '_R')
        emit_joint(j, a, b, axis, '_L')
    else:
        emit_joint(j, a, b, axis, None)

ET.indent(out, '    ')
with open(os.path.join(DST, 'urdf', URDF), 'w') as fh:
    fh.write('<?xml version="1.0"?>\n<!-- two-arm URDF built from the single-arm Onshape export; left arm mirrored across miror_plane -->\n')
    fh.write(ET.tostring(out, encoding='unicode'))
print('arm links', len(arm), 'arm joints', len(arm_joints), 'links', len(out.findall('link')), 'joints', len(out.findall('joint')))
