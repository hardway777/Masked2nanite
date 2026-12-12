# Masked2Nanite v2.5 - vector cutting of alpha-masked card meshes inside Blender.
# Open this file in the Text Editor and press Run Script. Panel: N > Masked2Nanite.
#
# Highlights:
# - Modal operator: the queue is processed in timer ticks, the UI stays responsive,
#   a progress bar under the button shows the current piece, Cancel is available.
# - Deduplication: the alpha field of an image is read once; cards that share one
#   image and one UV rectangle get their silhouette traced only once.
# - Vectorization: marching squares over the alpha field at the threshold level
#   (sub-pixel contour, no pixel staircase) -> Chaikin smoothing ->
#   Douglas-Peucker simplification (cm) -> outline resampling at a given step (cm).
# - Every closed contour is tessellated in its own call, so touching or
#   crossing blade contours are never stitched into a web; holes stay holes.
# - Generated triangles are kept only where the card had geometry and the
#   alpha is solid - no black filler over transparent gaps.
# - "Plane angle": maximum normal deviation inside one island.
# - Nanite-friendly output: no wasted transparent geometry around the silhouette.

bl_info = {
    "name": "Masked2Nanite",
    "author": "Ksyusha",
    "version": (2, 5),
    "blender": (4, 0, 0),
    "location": "View3D > N-Panel > Masked2Nanite",
    "description": "Cut alpha-masked card meshes into tight low-poly silhouettes ready for Unreal Nanite",
    "category": "Mesh",
}

import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
import time
from math import radians
from collections import defaultdict

# ---------------------------------------------------------------- geometry --


def marching_squares(field, level):
    """Sub-pixel contours of `field` at `level`. Returns closed loops (Nx2, cell coords)."""
    h, w = field.shape
    if h < 2 or w < 2:
        return []
    ge = field >= level
    cases = (ge[:-1, :-1].astype(np.uint8)
             | (ge[:-1, 1:].astype(np.uint8) << 1)
             | (ge[1:, 1:].astype(np.uint8) << 2)
             | (ge[1:, :-1].astype(np.uint8) << 3))
    rs, cs = np.nonzero((cases != 0) & (cases != 15))
    segs = []

    def lerp(a, b):
        return (level - a) / (b - a) if b != a else 0.5

    for r, c in zip(rs, cs):
        v = int(cases[r, c])
        f_tl = field[r, c]; f_tr = field[r, c + 1]
        f_br = field[r + 1, c + 1]; f_bl = field[r + 1, c]
        T = (c + lerp(f_tl, f_tr), float(r))
        R = (float(c + 1), r + lerp(f_tr, f_br))
        B = (c + lerp(f_bl, f_br), float(r + 1))
        L = (float(c), r + lerp(f_tl, f_bl))
        # every segment is wound inside-on-left, so chains close into clean loops
        table = {
            1: [(L, T)], 2: [(T, R)], 4: [(R, B)], 8: [(B, L)],
            3: [(L, R)], 6: [(T, B)], 12: [(R, L)], 9: [(B, T)],
            7: [(L, B)], 14: [(T, L)], 13: [(R, T)], 11: [(B, R)],
        }
        if v == 5:
            center = (f_tl + f_tr + f_br + f_bl) * 0.25
            if center >= level:
                segs += [(R, T), (L, B)]
            else:
                segs += [(L, T), (R, B)]
        elif v == 10:
            center = (f_tl + f_tr + f_br + f_bl) * 0.25
            if center >= level:
                segs += [(T, L), (B, R)]
            else:
                segs += [(T, R), (B, L)]
        else:
            segs += table.get(v, [])

    def key(p):
        return (int(round(p[0] * 512)), int(round(p[1] * 512)))

    by_start = defaultdict(list)
    for i, (a, b) in enumerate(segs):
        by_start[key(a)].append(i)
    used = [False] * len(segs)
    loops = []
    for i in range(len(segs)):
        if used[i]:
            continue
        loop = [segs[i][0]]
        cur = i
        start_key = key(segs[i][0])
        while True:
            used[cur] = True
            b = segs[cur][1]
            if key(b) == start_key:
                break
            cand = [j for j in by_start.get(key(b), []) if not used[j]]
            if not cand:
                break
            cur = cand[0]
            loop.append(segs[cur][0])
        if len(loop) >= 3:
            loops.append(np.array(loop, dtype=np.float64))
    return loops


def simplify_dp(loop, tol):
    """Douglas-Peucker on a closed loop (N x 2)."""
    if len(loop) <= 4 or tol <= 0:
        return loop
    start = int(np.argmax(((loop - loop[0]) ** 2).sum(1)))
    pts = np.concatenate([loop[start:], loop[:start + 1]], axis=0)
    keep = np.zeros(len(pts), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = pts[i], pts[j]
        ab = b - a
        L2 = float(ab @ ab)
        seg = pts[i + 1:j]
        if L2 == 0:
            d = np.linalg.norm(seg - a, axis=1)
        else:
            t = np.clip(((seg - a) @ ab) / L2, 0.0, 1.0)
            d = np.linalg.norm(seg - (a + t[:, None] * ab), axis=1)
        k = int(np.argmax(d))
        if d[k] > tol:
            m = i + 1 + k
            keep[m] = True
            stack.append((i, m))
            stack.append((m, j))
    res = pts[keep]
    return res[:-1] if len(res) > 3 else loop


def chaikin(loop, iters):
    for _ in range(iters):
        nxt = np.roll(loop, -1, axis=0)
        a = 0.75 * loop + 0.25 * nxt
        b = 0.25 * loop + 0.75 * nxt
        loop = np.empty((len(loop) * 2, 2))
        loop[0::2] = a
        loop[1::2] = b
    return loop


def resample(loop, step):
    closed = np.concatenate([loop, loop[:1]], axis=0)
    d = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    # closed has N+1 points; prepend 0.0 so xp/fp lengths match for np.interp
    L = np.concatenate(([0.0], np.cumsum(d)))
    total = float(L[-1])
    if total <= 0:
        return loop
    n = max(int(round(total / step)), 3)
    t = np.linspace(0.0, total, n, endpoint=False)
    return np.stack([np.interp(t, L, closed[:, 0]), np.interp(t, L, closed[:, 1])], axis=1)


def dedupe_loop(loop):
    """Drop consecutive duplicate points from a closed loop."""
    out = [loop[0]]
    for p in loop[1:]:
        if np.linalg.norm(p - out[-1]) > 1e-12:
            out.append(p)
    if len(out) > 1 and np.linalg.norm(out[0] - out[-1]) <= 1e-12:
        out.pop()
    return np.asarray(out, dtype=np.float64)


# ------------------------------------------------------------ island logic --


def detect_islands(bm, uvlay, angle_rad):
    """Split mesh faces into flat islands (BFS over shared edges with
    normals closer than angle_rad). Returns list of dicts."""
    bm.normal_update()
    faces = list(bm.faces)
    idx = {id(f): i for i, f in enumerate(faces)}
    parent = list(range(len(faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cos_lim = np.cos(angle_rad)
    for e in bm.edges:
        fs = e.link_faces
        if len(fs) < 2:
            continue
        for a in range(len(fs) - 1):
            for b in range(a + 1, len(fs)):
                fa, fb = fs[a], fs[b]
                if float(fa.normal.dot(fb.normal)) < cos_lim:
                    continue
                ra, rb = find(idx[id(fa)]), find(idx[id(fb)])
                if ra != rb:
                    parent[ra] = rb
    groups = defaultdict(list)
    for i, f in enumerate(faces):
        groups[find(i)].append(f)
    islands = []
    for fs in groups.values():
        if not fs:
            continue
        us, vs = [], []
        n = np.zeros(3)
        for f in fs:
            for l in f.loops:
                us.append(l[uvlay].uv.x)
                vs.append(l[uvlay].uv.y)
            n += f.normal
        if np.linalg.norm(n) == 0 or len(fs) < 1:
            continue
        n /= np.linalg.norm(n)
        islands.append({
            'faces': fs,
            'rect': (float(min(us)), float(min(vs)), float(max(us)), float(max(vs))),
            'normal': Vector(n),
            'mat': fs[0].material_index,
        })
    return islands


def island_sig(isl, img_name, thr):
    u0, v0, u1, v1 = isl['rect']
    return (img_name, round(u0, 3), round(v0, 3), round(u1, 3), round(v1, 3), round(thr, 4))


def affine_from_island(isl, uvlay):
    """Least-squares UV -> local XYZ for a flat island.
    Returns 3x3: row0 = U vector, row1 = V vector, row2 = origin."""
    pts_uv = []
    pts_xyz = []
    for f in isl['faces']:
        for l in f.loops:
            pts_uv.append((l[uvlay].uv.x, l[uvlay].uv.y))
            pts_xyz.append((l.vert.co.x, l.vert.co.y, l.vert.co.z))
    uv = np.array(pts_uv)
    xyz = np.array(pts_xyz)
    m = np.concatenate([uv, np.ones((len(uv), 1))], axis=1)
    if np.linalg.matrix_rank(m) < 3:
        return None
    coef, *_ = np.linalg.lstsq(m, xyz, rcond=None)
    return coef  # rows: U, V, origin


def image_for_object(obj, mask_name):
    """Return the image that provides the cut mask for `obj` (None if no image)."""
    first = None
    for slot in obj.material_slots:
        m = slot.material
        if not m or not m.use_nodes:
            continue
        for node in m.node_tree.nodes:
            if node.type == 'TEX_IMAGE' and node.image:
                im = node.image
                if first is None:
                    first = im
                if mask_name and mask_name != 'DIFFUSE':
                    if im.name == mask_name:
                        return im
                elif im.channels >= 4:
                    return im
    return first


# ---------------------------------------------------------------- operator --


class M2N_OT_cut(bpy.types.Operator):
    """Cut alpha-masked card meshes into clean low-poly silhouettes (background job)."""
    bl_idname = 'm2n.cut'
    bl_label = 'Cut Cards'
    bl_description = ('Trace flat island silhouettes from the image alpha and rebuild '
                      'them as clean low-poly cutouts, ready for Nanite. Runs in the '
                      'background with a progress bar; Cancel stops after the current '
                      'island and Ctrl+Z undoes everything')
    bl_options = {'REGISTER', 'UNDO'}

    _timer = None
    _phase = 'vector'
    _sigs = []
    _sig_i = 0
    _objs = []
    _obj_i = 0
    _cache = {}
    _img_cache = {}
    _params = {}
    _unique_total = 0
    _tris = 0

    @classmethod
    def poll(cls, context):
        act = context.active_object
        return (act is not None and act.type == 'MESH'
                and not context.window_manager.get('m2n_running', False))

    def invoke(self, context, event):
        wm = context.window_manager
        wm.m2n_cancel = False
        wm.m2n_running = True
        try:
            plan = self._inventory(context, wm)
        except Exception as e:
            wm.m2n_running = False
            self.report({'ERROR'}, 'Inventory: %s' % e)
            return {'CANCELLED'}
        self._objs = plan['objects']
        self._sigs = plan['sigs']
        self._cache = plan['cache']
        self._params = plan['params']
        self._img_cache = {}
        self._sig_i = 0
        self._obj_i = 0
        self._phase = 'vector'
        self._tris = 0
        self._unique_total = len(self._sigs)
        if not self._sigs:
            wm.m2n_running = False
            self.report({'WARNING'}, 'No cards with a texture and alpha found')
            return {'CANCELLED'}
        wm.m2n_progress = 0.0
        wm.m2n_status = 'Silhouette 0/%d' % self._unique_total
        wm.modal_handler_add(self)
        self._timer = wm.event_timer_add(0.05, window=context.window)
        return {'RUNNING_MODAL'}

    def _inventory(self, context, wm):
        objs = [o for o in context.selected_objects if o.type == 'MESH']
        if not objs:
            objs = [context.active_object]
        thr = wm.m2n_threshold
        angle = radians(wm.m2n_plane_angle)
        mask_name = wm.m2n_mask
        sigs = []
        seen = set()
        cache = {}
        objects = []
        for obj in objs:
            img = image_for_object(obj, mask_name)
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            uvlay = bm.loops.layers.uv.active
            islands = []
            if uvlay is not None and img is not None and img.channels >= 4:
                for isl in detect_islands(bm, uvlay, angle):
                    sig = island_sig(isl, img.name, thr)
                    if sig not in seen:
                        seen.add(sig)
                        sigs.append(sig)
                        cache[sig] = {'image': img.name}
                    islands.append({'sig': sig})
            bm.free()
            objects.append({'obj': obj, 'islands': islands,
                            'image': img.name if img else None,
                            'has_alpha': bool(uvlay is not None and img is not None and img.channels >= 4)})
        return {'objects': objects, 'sigs': sigs, 'cache': cache,
                'params': {'thr': thr, 'mask': mask_name,
                           'smooth': int(wm.m2n_smooth),
                           'step_cm': float(wm.m2n_step),
                           'simplify_cm': float(wm.m2n_simplify),
                           'angle': angle}}

    def _alpha_field(self, img_name):
        if img_name in self._img_cache:
            return self._img_cache[img_name]
        img = bpy.data.images.get(img_name)
        if img is None or img.channels < 4:
            self._img_cache[img_name] = None
            return None
        w, h = img.size
        buf = np.empty(w * h * img.channels, dtype=np.float32)
        img.pixels.foreach_get(buf)
        field = buf.reshape(h, w, img.channels)[:, :, 3]
        self._img_cache[img_name] = (field, w, h)
        return self._img_cache[img_name]

    def _vectorize(self, sig):
        img_name, u0, v0, u1, v1, thr = sig
        af = self._alpha_field(img_name)
        if af is None:
            self._cache[sig]['loops'] = []
            return
        field, w, h = af
        x0 = max(int(u0 * w) - 2, 0); x1 = min(int(u1 * w) + 3, w)
        y0 = max(int(v0 * h) - 2, 0); y1 = min(int(v1 * h) + 3, h)
        crop = field[y0:y1, x0:x1]
        loops = marching_squares(crop, thr)
        loops = [np.stack([(L[:, 0] + x0) / w, (L[:, 1] + y0) / h], axis=1) for L in loops]
        # contours stay separate: merging them into one self-touching polygon
        # lets smoothing pull the bridge paths apart and the fill cover gaps
        loops = [chaikin(L, self._params['smooth']) for L in loops if len(L) >= 3]
        self._cache[sig]['loops'] = loops

    def _apply_obj(self, context, entry):
        obj = entry['obj']
        thr = self._params['thr']
        step_cm = self._params['step_cm']
        simplify_cm = self._params['simplify_cm']
        angle = self._params['angle']
        af = self._alpha_field(entry.get('image') or '')
        if af is None:
            entry['report'] = 'skipped (alpha image unavailable)'
            return
        field, w, h = af
        m3 = obj.matrix_world.to_3x3()
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        uvlay = bm.loops.layers.uv.verify()
        islands = detect_islands(bm, uvlay, angle)
        new_faces = []
        tris_local = 0
        skipped = 0
        for isl in islands:
            u0, v0, u1, v1 = isl['rect']
            if u1 - u0 <= 0 or v1 - v0 <= 0:
                continue
            img = bpy.data.images.get(entry.get('image') or '')
            if img is None or img.channels < 4:
                continue
            sig = island_sig(isl, img.name, thr)
            cached = self._cache.get(sig)
            if cached is None:
                continue
            cached_loops = cached.get('loops')
            if cached_loops is None or len(cached_loops) == 0:
                continue
            affine = affine_from_island(isl, uvlay)
            if affine is None:
                skipped += 1
                continue
            # mathutils Matrix cannot `@` a numpy.ndarray, so wrap affine rows in Vector.
            u_row = Vector(affine[0])
            v_row = Vector(affine[1])
            origin = Vector(affine[2])
            world_U = m3 @ u_row
            world_V = m3 @ v_row
            lu = world_U.length
            lv = world_V.length
            if lu <= 1e-9 or lv <= 1e-9:
                skipped += 1
                continue
            step_uv = (step_cm / 100.0) / min(lu, lv)
            tol_uv = (simplify_cm / 100.0) / ((lu + lv) * 0.5)

            loops2d = []
            for raw_loop in cached_loops:
                poly = dedupe_loop(np.asarray(raw_loop, dtype=np.float64))
                if len(poly) < 3:
                    continue
                poly = resample(poly, step_uv)
                poly = simplify_dp(poly, tol_uv)
                if len(poly) >= 3:
                    loops2d.append(poly)
            if not loops2d:
                continue

            # original island triangles in UV space: the cut must never leave
            # this footprint
            orig_uv_tris = []
            for f in isl['faces']:
                f_uvs = [Vector((l[uvlay].uv.x, l[uvlay].uv.y)) for l in f.loops]
                for k in range(1, len(f_uvs) - 1):
                    orig_uv_tris.append((f_uvs[0], f_uvs[k], f_uvs[k + 1]))

            def _pt_in_tri(p, a, b, c):
                v0 = c - a
                v1 = b - a
                v2 = p - a
                d00 = v0.dot(v0)
                d01 = v0.dot(v1)
                d11 = v1.dot(v1)
                d20 = v2.dot(v0)
                d21 = v2.dot(v1)
                denom = d00 * d11 - d01 * d01
                if abs(denom) < 1e-12:
                    return False
                inv = 1.0 / denom
                u = (d11 * d20 - d01 * d21) * inv
                v = (d00 * d21 - d01 * d20) * inv
                return u >= -1e-4 and v >= -1e-4 and u + v <= 1.0 + 1e-4

            def _in_island_uv(pt):
                for a, b, c in orig_uv_tris:
                    if _pt_in_tri(pt, a, b, c):
                        return True
                return False

            rings = []
            vert_uv = {}
            for poly in loops2d:
                uv_ring = []
                ring_verts = []
                for p in poly:
                    u_val, v_val = float(p[0]), float(p[1])
                    co = u_row * u_val + v_row * v_val + origin
                    v = bm.verts.new(co)
                    ring_verts.append(v)
                    vert_uv[v] = (u_val, v_val)
                    uv_ring.append(Vector((u_val, v_val, 0.0)))
                rings.append((uv_ring, ring_verts))

            if not rings:
                continue

            faces = []
            for uv_ring, ring_verts in rings:
                # one tessellate call per contour: scanfill treats all input
                # polylines as a single edge net, so touching/crossing blade
                # contours get stitched into a web of sliver faces spanning
                # the transparent gaps between blades
                tris = tessellate_polygon([uv_ring])
                for i0, i1, i2 in tris:
                    v0, v1, v2 = ring_verts[i0], ring_verts[i1], ring_verts[i2]
                    uv0 = vert_uv[v0]
                    uv1 = vert_uv[v1]
                    uv2 = vert_uv[v2]
                    cu = (uv0[0] + uv1[0] + uv2[0]) / 3.0
                    cv = (uv0[1] + uv1[1] + uv2[1]) / 3.0
                    # keep the triangle only where the original card had geometry
                    if not _in_island_uv(Vector((cu, cv))):
                        continue
                    # ...and where the alpha is solid: anything over a
                    # transparent gap would render as a black filler face
                    cx = min(max(int(cu * w), 0), w - 1)
                    cy = min(max(int(cv * h), 0), h - 1)
                    if float(field[cy, cx]) < thr:
                        continue
                    try:
                        f = bm.faces.new((v0, v1, v2))
                        faces.append(f)
                    except ValueError:
                        pass

            bm.normal_update()
            for f in faces:
                if float(f.normal.dot(isl['normal'])) < 0:
                    f.normal_flip()
                f.material_index = isl['mat']
                for l in f.loops:
                    uv = vert_uv.get(l.vert)
                    if uv is not None:
                        l[uvlay].uv = uv
            new_faces += faces
            tris_local += len(faces)
        all_faces = [f for isl in islands for f in isl['faces']]
        if all_faces:
            bmesh.ops.delete(bm, geom=all_faces, context='FACES')
        dead_e = [e for e in bm.edges if len(e.link_faces) == 0]
        if dead_e:
            bmesh.ops.delete(bm, geom=dead_e, context='EDGES')
        dead_v = [v for v in bm.verts if len(v.link_faces) == 0]
        if dead_v:
            bmesh.ops.delete(bm, geom=dead_v, context='VERTS')
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()
        self._tris += tris_local
        entry['report'] = 'islands %d, new faces %d%s' % (
            len(islands), tris_local, (', %d skipped' % skipped) if skipped else '')

    def modal(self, context, event):
        wm = context.window_manager
        if wm.m2n_cancel:
            self._finish(wm, 'Cancelled — finished islands kept (Ctrl+Z to undo)')
            return {'FINISHED'}
        if event.type == 'TIMER':
            t0 = time.time()
            while time.time() - t0 < 0.12:
                if self._phase == 'vector':
                    if self._sig_i < len(self._sigs):
                        sig = self._sigs[self._sig_i]
                        self._vectorize(sig)
                        self._sig_i += 1
                        wm.m2n_progress = 0.85 * self._sig_i / max(self._unique_total, 1)
                        wm.m2n_status = 'Silhouette %d/%d (%s)' % (
                            self._sig_i, self._unique_total, sig[0])
                    else:
                        self._phase = 'apply'
                elif self._phase == 'apply':
                    if self._obj_i < len(self._objs):
                        entry = self._objs[self._obj_i]
                        if entry.get('has_alpha'):
                            self._apply_obj(context, entry)
                        else:
                            entry['report'] = 'skipped (no UVs or alpha)'
                        self._obj_i += 1
                        wm.m2n_progress = 0.85 + 0.15 * self._obj_i / max(len(self._objs), 1)
                        wm.m2n_status = 'Object %d/%d: %s' % (
                            self._obj_i, len(self._objs), entry['obj'].name)
                    else:
                        self._finish(wm, 'Done: %d silhouettes, %d objects, %d faces' % (
                            self._unique_total, len(self._objs), self._tris))
                        return {'FINISHED'}
            for a in context.screen.areas:
                a.tag_redraw()
        return {'RUNNING_MODAL'}

    def _finish(self, wm, text):
        lines = [text]
        for entry in self._objs:
            if entry.get('report'):
                lines.append('%s: %s' % (entry['obj'].name, entry['report']))
        wm.m2n_report = '\n'.join(lines)
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        wm.m2n_running = False
        wm.m2n_progress = 1.0
        wm.m2n_status = text


class M2N_OT_cancel(bpy.types.Operator):
    """Request cancellation of the running cut."""
    bl_idname = 'm2n.cancel'
    bl_label = 'Cancel'
    bl_description = ('Stop the background cut. Islands already rebuilt remain; '
                      'Ctrl+Z undoes all changes')
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return bool(context.window_manager.get('m2n_running', False))

    def execute(self, context):
        context.window_manager.m2n_cancel = True
        return {'FINISHED'}


class M2N_PT_panel(bpy.types.Panel):
    bl_label = 'Cut Cards'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'Masked2Nanite'

    def draw(self, context):
        wm = context.window_manager
        running = bool(wm.get('m2n_running', False))
        c = self.layout.column(align=True)
        c.prop(wm, 'm2n_threshold', text='Alpha Threshold')
        c.prop(wm, 'm2n_step', text='Step (cm)')
        c.prop(wm, 'm2n_simplify', text='Simplify (cm)')
        c.prop(wm, 'm2n_smooth', text='Smoothing')
        c.prop(wm, 'm2n_plane_angle', text='Plane Angle (deg)')
        c.prop(wm, 'm2n_mask', text='Alpha Source')
        if running:
            try:
                c.progress(factor=wm.m2n_progress, type='BAR', text=wm.m2n_status)
            except AttributeError:
                c.prop(wm, 'm2n_progress', slider=True)
                c.label(text=wm.m2n_status)
            c.operator('m2n.cancel', icon='X')
        else:
            c.operator('m2n.cut', icon='SCULPTMODE_HLT')
        rep = wm.get('m2n_report', '')
        if rep:
            box = self.layout.box()
            box.label(text='Report:')
            for line in rep.split('\n'):
                box.label(text=line)


def _mask_items(self, context):
    """Dynamic enum items for the Alpha Source picker (depends on selection)."""
    items = [('DIFFUSE', 'Alpha channel',
              'Use the alpha channel of the first RGBA image found in the object materials')]
    seen = set()
    objs = [o for o in context.selected_objects if o.type == 'MESH']
    act = context.active_object
    if act and act.type == 'MESH' and act not in objs:
        objs.append(act)
    for o in objs:
        for slot in o.material_slots:
            m = slot.material
            if not m or not m.use_nodes:
                continue
            for node in m.node_tree.nodes:
                if node.type == 'TEX_IMAGE' and node.image and node.image.name not in seen:
                    seen.add(node.image.name)
                    items.append((node.image.name, node.image.name,
                                  'Use the alpha channel of this image'))
    return items


classes = (M2N_OT_cut, M2N_OT_cancel, M2N_PT_panel)


def register():
    for c in classes:
        try:
            bpy.utils.unregister_class(c)
        except Exception:
            pass
    wm = bpy.types.WindowManager
    wm.m2n_threshold = bpy.props.FloatProperty(
        name='Alpha Threshold', default=0.3333, min=0.0, max=1.0,
        description='Alpha level traced into the silhouette: lower keeps fainter '
                    'edge pixels, higher cuts closer to the solid core. '
                    '0.33 suits typical soft-edged alpha cards')
    wm.m2n_step = bpy.props.FloatProperty(
        name='Silhouette Step (cm)', default=2.0, min=0.1, max=50.0,
        description='Spacing of the new outline vertices in world centimeters: '
                    'smaller follows the shape more closely but adds geometry')
    wm.m2n_simplify = bpy.props.FloatProperty(
        name='Simplify (cm)', default=0.2, min=0.0, max=5.0,
        description='Outline points that deviate less than this many world centimeters '
                    'from the polyline are removed (Douglas-Peucker). 0 keeps every point')
    wm.m2n_smooth = bpy.props.IntProperty(
        name='Smoothing', default=1, min=0, max=4,
        description='Chaikin smoothing passes applied to the outline before resampling. '
                    '0 disables; each pass rounds the corners further')
    wm.m2n_plane_angle = bpy.props.FloatProperty(
        name='Plane Angle (deg)', default=5.0, min=0.5, max=45.0,
        description='Faces whose normals differ by less than this angle form one island '
                    'and are cut together as a single silhouette')
    wm.m2n_mask = bpy.props.EnumProperty(
        items=_mask_items, name='Alpha Source',
        description="Where the cut mask comes from: 'Alpha channel' uses the alpha of "
                    'the first RGBA image in the object materials, or pick one image')
    wm.m2n_progress = bpy.props.FloatProperty(subtype='FACTOR', default=0.0)
    wm.m2n_status = bpy.props.StringProperty(default='')
    wm.m2n_report = bpy.props.StringProperty(default='')
    wm.m2n_cancel = bpy.props.BoolProperty(default=False)
    wm.m2n_running = bpy.props.BoolProperty(default=False)
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)


if __name__ == '__main__':
    register()
