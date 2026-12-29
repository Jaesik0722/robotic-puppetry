"""URDF kinematics for the robot: parsing, forward kinematics, key points, meshes."""
import os
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_URDF = os.path.join(ROOT, 'asset_fixed_miror', 'urdf', 'assembly_1.urdf')


def origin_T(o):
    T = np.eye(4)
    if o is not None:
        T[:3, :3] = Rot.from_euler('xyz', [float(v) for v in o.get('rpy', '0 0 0').split()]).as_matrix()
        T[:3, 3] = [float(v) for v in o.get('xyz', '0 0 0').split()]
    return T


def axis_angle(a, q):
    """Rodrigues rotation matrix about unit axis a."""
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * (K @ K)


def line_intersection(p1, d1, p2, d2):
    """Midpoint of the closest points of two lines (world)."""
    w = p1 - p2
    b = d1 @ d2
    den = 1 - b * b
    s = (b * (d2 @ w) - (d1 @ w)) / den
    t = ((d2 @ w) - b * (d1 @ w)) / den
    return (p1 + s * d1 + p2 + t * d2) / 2


class Robot:
    def __init__(self, urdf=DEFAULT_URDF):
        self.urdf = urdf
        r = ET.parse(urdf).getroot()
        self.links = {l.get('name'): l for l in r.findall('link')}
        self.joint_of_child = {}
        self.joints = {}
        for j in r.findall('joint'):
            d = dict(name=j.get('name'), type=j.get('type'), parent=j.find('parent').get('link'),
                     child=j.find('child').get('link'), T=origin_T(j.find('origin')))
            ax = j.find('axis')
            d['axis'] = np.array([float(v) for v in ax.get('xyz').split()]) if ax is not None else np.array([1., 0, 0])
            d['axis'] /= np.linalg.norm(d['axis'])
            self.joints[d['name']] = d
            self.joint_of_child[d['child']] = d
        # topological order of links
        roots = [l for l in self.links if l not in self.joint_of_child]
        assert len(roots) == 1, roots
        self.root = roots[0]
        kids = {}
        for d in self.joints.values():
            kids.setdefault(d['parent'], []).append(d['child'])
        self.order, stack = [], [self.root]
        while stack:
            l = stack.pop(); self.order.append(l); stack += kids.get(l, [])
        self.dof = [d['name'] for d in sorted(self.joints.values(), key=lambda d: self.order.index(d['child']))
                    if d['type'] != 'fixed']
        self.dof_index = {n: i for i, n in enumerate(self.dof)}
        self._T0 = self.fk(np.zeros(len(self.dof)))
        self.points = self._key_points()

    # ------------------------------------------------------------------
    def fk(self, q, links=None):
        """World transforms of all links (or of `links` and their ancestors) for joint vector q."""
        T = {self.root: np.eye(4)}
        order = self.order if links is None else self._sub_order(tuple(links))
        for l in order:
            if l == self.root:
                continue
            d = self.joint_of_child[l]
            A = T[d['parent']] @ d['T']
            if d['type'] != 'fixed':
                A = A.copy()
                A[:3, :3] = A[:3, :3] @ axis_angle(d['axis'], q[self.dof_index[d['name']]])
            T[l] = A
        return T

    _sub_cache = {}

    def _sub_order(self, links):
        if links not in self._sub_cache:
            need = set()
            for l in links:
                while l not in need:
                    need.add(l)
                    if l == self.root:
                        break
                    l = self.joint_of_child[l]['parent']
            self._sub_cache[links] = [l for l in self.order if l in need]
        return self._sub_cache[links]

    def joint_axis_world(self, name, T):
        d = self.joints[name]
        Tc = T[d['child']]
        return Tc[:3, 3], Tc[:3, :3] @ d['axis']

    # ------------------------------------------------------------------
    def _key_points(self):
        """Key points as (link, local xyz), derived from joint-axis intersections at zero pose."""
        T = self._T0
        pts = {}

        def inter(j1, j2, attach_link):
            p = line_intersection(*self.joint_axis_world(j1, T), *self.joint_axis_world(j2, T))
            Ti = np.linalg.inv(T[attach_link])
            return attach_link, Ti[:3, :3] @ p + Ti[:3, 3]

        J = self.joints
        pts['base_center'] = inter('base_yaw_joint', 'base_pitch_joint', 'base')
        pts['waist_center'] = inter('waist_roll_joint', 'waist_pitch_joint', J['waist_roll_joint']['parent'])
        pts['neck_center'] = inter('head_yaw_joint', 'head_pitch_joint', 'bust')
        head_mesh_c = self.mesh_centroid('head')
        Ti = np.linalg.inv(T['head'])
        pts['head_top'] = ('head', Ti[:3, :3] @ head_mesh_c + Ti[:3, 3])
        for s in ('_R', '_L'):
            pts['clav' + s] = inter('shoulder_yaw_joint' + s, 'shoulder_roll_joint_1' + s, 'bust')
            pts['shoulder' + s] = inter('shoulder_roll_joint' + s, 'shoulder_pitch_joint' + s,
                                        J['shoulder_roll_joint' + s]['parent'])
            pts['elbow' + s] = inter('elbow_yaw_joint' + s, 'elbow_pitch_joint' + s,
                                     J['elbow_pitch_joint' + s]['parent'])
            # hand: tip of the end effector along the forearm (elbow -> mesh centroid direction),
            # kept in the plane through the elbow normal to the hinge
            ee = J['elbow_pitch_joint' + s]['child']
            pe = self.point_world(pts['elbow' + s], T)
            _, a = self.joint_axis_world('elbow_pitch_joint' + s, T)
            V = self.mesh_vertices_world(ee)
            u = V.mean(0) - pe
            u = u - (u @ a) * a
            u /= np.linalg.norm(u)
            c = pe + u * np.percentile((V - pe) @ u, 99)
            Ti = np.linalg.inv(T[ee])
            pts['hand' + s] = (ee, Ti[:3, :3] @ c + Ti[:3, 3])
        return pts

    def point_world(self, pt, T):
        link, p = pt
        return T[link][:3, :3] @ p + T[link][:3, 3]

    # ------------------------------------------------------------------
    def visuals(self):
        """[(link, mesh_path, local 4x4, rgba)]"""
        out = []
        base = os.path.dirname(self.urdf)
        for name, l in self.links.items():
            for v in l.findall('visual'):
                m = v.find('geometry/mesh')
                if m is None:
                    continue
                c = v.find('material/color')
                rgba = [float(x) for x in c.get('rgba').split()] if c is not None else [0.7, 0.7, 0.7, 1]
                out.append((name, os.path.normpath(os.path.join(base, m.get('filename'))), origin_T(v.find('origin')), rgba))
        return out

    def mesh_vertices_world(self, link):
        """Visual mesh vertices of `link` at the zero pose (world)."""
        import trimesh
        pts = []
        for name, path, Tv, _ in self.visuals():
            if name == link:
                V = trimesh.load(path, force='mesh').vertices
                pts.append((Tv[:3, :3] @ V.T).T + Tv[:3, 3])
        P = np.vstack(pts)
        T = self._T0[link]
        return P @ T[:3, :3].T + T[:3, 3]

    def mesh_centroid(self, link):
        return self.mesh_vertices_world(link).mean(0)


if __name__ == '__main__':
    r = Robot()
    print('dof', len(r.dof), r.dof)
    T = r.fk(np.zeros(len(r.dof)))
    for k, pt in r.points.items():
        print(f'{k:14s} {np.round(r.point_world(pt, T), 4)}')
