"""Integration test. Run headless:

    blender --background --factory-startup --python-exit-code 1 \
        --python tests/test_blender_integration.py
"""

import json
import math
import os
import sys

import bpy
import numpy as np

ADDON_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(ADDON_DIR))

import RBFDeform  # noqa: E402

RBFDeform.register()


def get_coords(key_data, count):
    buf = np.empty(count * 3, dtype=np.float32)
    key_data.foreach_get('co', buf)
    return buf.astype(np.float64).reshape(-1, 3)


def bump_weights(points, center=(0.0, 0.0, 1.0), sigma=0.35):
    d2 = ((points - np.asarray(center)) ** 2).sum(axis=1)
    return np.exp(-d2 / (2.0 * sigma * sigma))


def make_body():
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24)
    body = bpy.context.object
    body.name = 'Body'
    body.shape_key_add(name='Basis', from_mix=False)

    n = len(body.data.vertices)
    co = get_coords(body.data.vertices, n)

    # Key 1: gaussian bump on top (like a bust shape)
    sk1 = body.shape_key_add(name='Bump', from_mix=False)
    w = bump_weights(co)
    sk1.data.foreach_set(
        'co', (co + w[:, None] * [0, 0, 0.3]).astype(np.float32).ravel())

    # Key 2: sideways bulge (second key for the batch path)
    sk2 = body.shape_key_add(name='Side', from_mix=False)
    w2 = bump_weights(co, center=(1.0, 0.0, 0.0), sigma=0.5)
    sk2.data.foreach_set(
        'co', (co + w2[:, None] * [0.2, 0, 0]).astype(np.float32).ravel())
    return body


def make_cloth(name='Cloth', radius=1.05):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=radius)
    cloth = bpy.context.object
    cloth.name = name
    return cloth


def transfer(body, cloth_or_list, keys, **kwargs):
    if isinstance(cloth_or_list, (list, tuple)):
        names = [c.name for c in cloth_or_list]
    else:
        names = [cloth_or_list.name]
    try:
        return bpy.ops.rbfdeform.transfer_shape_keys(
            source_name=body.name,
            target_names_json=json.dumps(names),
            key_names_json=json.dumps(keys),
            **kwargs,
        )
    except RuntimeError:
        # bpy.ops raises when an operator reports ERROR and cancels
        return {'CANCELLED'}


def key_disp_world(obj, key_name):
    mesh = obj.data
    n = len(mesh.vertices)
    basis = get_coords(mesh.shape_keys.reference_key.data, n)
    key = get_coords(mesh.shape_keys.key_blocks[key_name].data, n)
    m = np.array(obj.matrix_world, dtype=np.float64)
    return (key - basis) @ m[:3, :3].T


failures = []


def check(label, cond, detail=""):
    status = "ok" if cond else "FAIL"
    print(f"[{status}] {label} {detail}")
    if not cond:
        failures.append(label)


# ---------------------------------------------------------------- test A: basic
# Target on the source surface (radius 1.0): interpolation accuracy against
# the analytic field is well-defined there.
body = make_body()
cloth = make_cloth(radius=1.0)
result = transfer(body, cloth, ['Bump', 'Side'], samples=2000)
check("A1 operator finished", result == {'FINISHED'})

sk = cloth.data.shape_keys
check("A2 keys created", sk is not None
      and 'Bump' in sk.key_blocks and 'Side' in sk.key_blocks)

n = len(cloth.data.vertices)
tco = get_coords(sk.reference_key.data, n)
expect = bump_weights(tco)[:, None] * [0, 0, 0.3]
got = key_disp_world(cloth, 'Bump')
err = np.linalg.norm(got - expect, axis=1).max()
check("A3 bump accuracy", err < 0.012, f"(max err {err:.4f} vs analytic field)")

expect2 = bump_weights(tco, center=(1.0, 0.0, 0.0), sigma=0.5)[:, None] * [0.2, 0, 0]
got2 = key_disp_world(cloth, 'Side')
err2 = np.linalg.norm(got2 - expect2, axis=1).max()
check("A4 second key accuracy", err2 < 0.012, f"(max err {err2:.4f})")

# A garment floats off the body: the surface deformation must carry outward
# nearly unchanged (off-surface normal constraints).
cloth_off = make_cloth('ClothOff', radius=1.05)
transfer(body, cloth_off, ['Bump'], samples=2000)
drift = np.linalg.norm(key_disp_world(cloth_off, 'Bump') - got, axis=1).max()
check("A5 off-surface stability", drift < 0.02,
      f"(drift {drift:.4f} between r=1.0 and r=1.05 shells)")

# ------------------------------------------- test B: rerun overwrites, no dupes
count_before = len(sk.key_blocks)
result = transfer(body, cloth, ['Bump'], samples=1000)
check("B1 rerun finished", result == {'FINISHED'})
check("B2 no duplicate keys", len(sk.key_blocks) == count_before,
      f"({len(sk.key_blocks)} vs {count_before})")

# --------------------------------- test C: object transforms handled correctly
body.location = (0.5, -0.3, 0.2)
cloth2 = make_cloth('Cloth2', radius=1.0)
cloth2.rotation_euler = (0.4, 0.2, 1.1)
cloth2.location = (0.5, -0.3, 0.2)
bpy.context.view_layer.update()

result = transfer(body, cloth2, ['Bump'], samples=2000)
check("C1 transformed transfer finished", result == {'FINISHED'})

# world-space displacement must match the analytic field evaluated in the
# body's (translated) world space
m2 = np.array(cloth2.matrix_world, dtype=np.float64)
n2 = len(cloth2.data.vertices)
t2 = get_coords(cloth2.data.shape_keys.reference_key.data, n2)
t2w = t2 @ m2[:3, :3].T + m2[:3, 3]
expect = bump_weights(t2w - np.array([0.5, -0.3, 0.2]))[:, None] * [0, 0, 0.3]
got = key_disp_world(cloth2, 'Bump')
errc = np.linalg.norm(got - expect, axis=1).max()
check("C2 world-space correctness", errc < 0.012, f"(max err {errc:.4f})")
body.location = (0, 0, 0)
bpy.context.view_layer.update()

# ---------------------------------------------------------- test D: F9 determinism
cloth3 = make_cloth('Cloth3')
transfer(body, cloth3, ['Bump'], samples=800, smoothing=0.2)
d1 = key_disp_world(cloth3, 'Bump').copy()
transfer(body, cloth3, ['Bump'], samples=800, smoothing=0.2)
d2 = key_disp_world(cloth3, 'Bump')
check("D1 redo deterministic", np.array_equal(d1, d2))

# ------------------------------------------------------------- test E: drivers
cloth4 = make_cloth('Cloth4')
transfer(body, cloth4, ['Bump'], samples=800, add_drivers=True)
anim = cloth4.data.shape_keys.animation_data
check("E1 driver created", anim is not None and len(anim.drivers) == 1)

body.data.shape_keys.key_blocks['Bump'].value = 0.7
dg = bpy.context.evaluated_depsgraph_get()
dg.update()
eval_keys = cloth4.data.shape_keys.evaluated_get(dg)
val = eval_keys.key_blocks['Bump'].value
check("E2 driver follows source", abs(val - 0.7) < 1e-5, f"(value {val:.4f})")

# --------------------------------------------------------- test F: vertex mask
cloth5 = make_cloth('Cloth5')
n5 = len(cloth5.data.vertices)
co5 = get_coords(cloth5.data.vertices, n5)
vg = cloth5.vertex_groups.new(name='Mask')
upper = [int(i) for i in np.where(co5[:, 2] > 0.0)[0]]
vg.add(upper, 1.0, 'REPLACE')

transfer(body, cloth5, ['Bump'], samples=800, vertex_group='Mask')
disp = key_disp_world(cloth5, 'Bump')
lower = co5[:, 2] <= 0.0
check("F1 masked verts pinned",
      float(np.abs(disp[lower]).max()) < 1e-6,
      f"(max lower disp {np.abs(disp[lower]).max():.2e})")
check("F2 unmasked verts move",
      float(np.abs(disp[~lower]).max()) > 0.1)

# ------------------------------------ test G: linked duplicates cannot corrupt
n_body = len(body.data.vertices)
bump_before = get_coords(
    body.data.shape_keys.key_blocks['Bump'].data, n_body).copy()

body_link = body.copy()  # linked duplicate: SHARES body.data
bpy.context.collection.objects.link(body_link)
res = transfer(body, body_link, ['Bump'], samples=500)
check("G1 linked duplicate of source rejected", res == {'CANCELLED'})
bump_after = get_coords(
    body.data.shape_keys.key_blocks['Bump'].data, n_body)
check("G2 source key data intact", np.array_equal(bump_before, bump_after))

# Two targets sharing one mesh datablock: written exactly once.
cloth6 = make_cloth('Cloth6', radius=1.0)
cloth6_link = cloth6.copy()
bpy.context.collection.objects.link(cloth6_link)
cloth6_link.location = (3.0, 0.0, 0.0)  # different transform than cloth6
res = transfer(body, [cloth6, cloth6_link], ['Bump'], samples=2000)
check("G3 shared-data targets finished", res == {'FINISHED'})
got6 = key_disp_world(cloth6, 'Bump')
tco6 = get_coords(cloth6.data.shape_keys.reference_key.data,
                  len(cloth6.data.vertices))
expect6 = bump_weights(tco6)[:, None] * [0, 0, 0.3]
err6 = np.linalg.norm(got6 - expect6, axis=1).max()
check("G4 written via first object's transform", err6 < 0.012,
      f"(max err {err6:.4f})")

# --------------------------- test H: relative_key chain on the source is honored
key_blocks = body.data.shape_keys.key_blocks
co_basis = get_coords(body.data.shape_keys.reference_key.data, n_body)
co_bump = get_coords(key_blocks['Bump'].data, n_body)
chain = body.shape_key_add(name='Chain', from_mix=False)
chain.relative_key = key_blocks['Bump']
w_chain = bump_weights(co_basis, center=(0.0, 0.0, -1.0), sigma=0.5)
chain.data.foreach_set(
    'co', (co_bump + w_chain[:, None] * [0, 0, -0.2]).astype(np.float32).ravel())

cloth7 = make_cloth('Cloth7', radius=1.0)
transfer(body, cloth7, ['Chain'], samples=1500)
tco7 = get_coords(cloth7.data.shape_keys.reference_key.data,
                  len(cloth7.data.vertices))
# Only the key's own contribution (key - relative_key) must transfer,
# NOT the underlying 'Bump' offsets.
expect7 = bump_weights(tco7, center=(0.0, 0.0, -1.0), sigma=0.5)[:, None] * [0, 0, -0.2]
got7 = key_disp_world(cloth7, 'Chain')
err7 = np.linalg.norm(got7 - expect7, axis=1).max()
check("H1 relative_key contribution only", err7 < 0.012, f"(max err {err7:.4f})")

# --------------------------- test I: rerun without drivers removes old drivers
transfer(body, cloth4, ['Bump'], samples=800)  # add_drivers defaults to False
anim4 = cloth4.data.shape_keys.animation_data
check("I1 stale driver removed on rerun",
      anim4 is None or len(anim4.drivers) == 0)

# ------------------------------------------------------------------- summary
print()
if failures:
    print(f"FAILED: {len(failures)} check(s): {failures}")
    sys.exit(1)
print("ALL INTEGRATION TESTS PASSED")
