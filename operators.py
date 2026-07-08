import json
import time

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from . import rbf_core
from .props import sync_key_list


def _get_coords(key_data, count):
    """Read shape key / vertex coordinates as a float64 (n, 3) array."""
    buf = np.empty(count * 3, dtype=np.float32)
    key_data.foreach_get('co', buf)
    return buf.astype(np.float64).reshape(-1, 3)


def _vertex_group_weights(obj, group_name):
    """Per-vertex weights of a group as (n,) float64, or None if absent."""
    vg = obj.vertex_groups.get(group_name)
    if vg is None:
        return None
    gi = vg.index
    weights = np.zeros(len(obj.data.vertices), dtype=np.float64)
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group == gi:
                weights[v.index] = g.weight
                break
    return weights


def _remove_value_driver(key_block):
    key_id = key_block.id_data  # the Key datablock owning the fcurve
    try:
        key_id.driver_remove(key_block.path_from_id('value'))
    except Exception:
        pass


def _add_value_driver(dst_key_block, src_obj, key_name):
    """Drive the transferred key's value by the source key's value."""
    src_keys = src_obj.data.shape_keys
    src_kb = src_keys.key_blocks.get(key_name)
    if src_kb is None:
        return
    _remove_value_driver(dst_key_block)
    key_id = dst_key_block.id_data
    fcu = key_id.driver_add(dst_key_block.path_from_id('value'))
    drv = fcu.driver
    drv.type = 'AVERAGE'
    for var in list(drv.variables):
        drv.variables.remove(var)
    var = drv.variables.new()
    var.name = 'value'
    var.type = 'SINGLE_PROP'
    tgt = var.targets[0]
    tgt.id_type = 'KEY'
    tgt.id = src_keys
    tgt.data_path = src_kb.path_from_id('value')


class RBFDEFORM_OT_transfer_shape_keys(bpy.types.Operator):
    """Transfer the checked shape keys from the source mesh onto the target
mesh(es) through a smooth RBF displacement field. Meshes may have completely
different topology. Adjust quality settings in the redo panel (F9)"""

    bl_idname = 'rbfdeform.transfer_shape_keys'
    bl_label = "Transfer Shape Keys"
    bl_options = {'REGISTER', 'UNDO'}

    # --- routing (set by the panel / invoke, hidden from the redo panel) ---
    source_name: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    target_names_json: StringProperty(options={'HIDDEN', 'SKIP_SAVE'}, default='[]')
    key_names_json: StringProperty(options={'HIDDEN', 'SKIP_SAVE'}, default='[]')

    # --- quality settings (redo panel, F9) ---
    samples: IntProperty(
        name="Samples",
        description="RBF sample budget. More samples capture finer detail "
                    "but solve slower. The effective count adapts to where "
                    "the deformation needs it",
        default=1000, min=50, max=5000, soft_max=2500,
    )
    smoothing: FloatProperty(
        name="Smoothing",
        description="Relaxes the field so it follows the source shape less "
                    "exactly. Raise to suppress noise from sculpted or "
                    "scanned shape keys",
        default=0.0, min=0.0, max=1.0, subtype='FACTOR',
    )
    falloff: EnumProperty(
        name="Falloff",
        description="How far the deformation field reaches",
        items=(
            ('GLOBAL', "Global (Smooth)",
             "Biharmonic kernel. Smoothest possible field, deformation blends "
             "far outward. Best default for clothing and props"),
            ('LOCAL', "Local (Tight)",
             "Compactly supported kernel. Influence fades to zero at a fixed "
             "radius, keeping distant areas untouched"),
        ),
        default='GLOBAL',
    )
    local_radius: FloatProperty(
        name="Radius",
        description="Influence radius for Local falloff, as a multiple of "
                    "the average sample spacing",
        default=4.0, min=1.0, max=10.0, soft_max=6.0,
    )
    mirror_x: BoolProperty(
        name="Mirror X",
        description="Assume the source deformation is symmetric across X=0 "
                    "and enforce that symmetry on the result. Disable for "
                    "asymmetric shape keys",
        default=False,
    )
    vertex_group: StringProperty(
        name="Vertex Group",
        description="Optional vertex group on the target mesh(es) that masks "
                    "the transferred deformation",
        default="",
    )
    add_drivers: BoolProperty(
        name="Add Drivers",
        description="Drive each transferred key's value by the source key's "
                    "value, so the target follows the source automatically "
                    "(e.g. a face mask following lip sync)",
        default=False,
    )

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT'

    def invoke(self, context, event):
        # Allow running from the search menu: pull routing from the panel.
        if not self.source_name:
            settings = context.scene.rbf_deform
            self._routing_from_settings(context, settings)
        return self.execute(context)

    def _routing_from_settings(self, context, settings):
        self.source_name = settings.source.name if settings.source else ""
        targets = []
        if settings.target is not None:
            targets.append(settings.target.name)
        if settings.include_selected:
            for obj in context.selected_objects:
                if obj.type == 'MESH' and obj.name not in targets:
                    targets.append(obj.name)
        self.target_names_json = json.dumps(targets)
        self.key_names_json = json.dumps(
            [item.name for item in settings.keys if item.use])

    def execute(self, context):
        t_start = time.perf_counter()
        wm = context.window_manager
        wm.progress_begin(0, 100)
        try:
            return self._execute(context, wm, t_start)
        finally:
            wm.progress_end()

    def _execute(self, context, wm, t_start):
        src = bpy.data.objects.get(self.source_name)
        if src is None or src.type != 'MESH':
            self.report({'ERROR'}, "Set a source mesh in the RBF Deform panel.")
            return {'CANCELLED'}
        if src.data.shape_keys is None:
            self.report({'ERROR'}, f"Source '{src.name}' has no shape keys.")
            return {'CANCELLED'}

        try:
            target_names = json.loads(self.target_names_json)
            key_names = json.loads(self.key_names_json)
        except json.JSONDecodeError:
            self.report({'ERROR'}, "Invalid operator arguments.")
            return {'CANCELLED'}

        targets = []
        seen_meshes = set()
        skipped_linked = 0
        for name in target_names:
            obj = bpy.data.objects.get(name)
            if obj is None or obj.type != 'MESH' or obj == src:
                continue
            if obj.data == src.data:
                # A linked duplicate of the source: writing shape keys here
                # would overwrite the source's own key data.
                skipped_linked += 1
                continue
            if obj.data.name_full in seen_meshes:
                # Linked duplicates share the Key datablock; write once, via
                # the first object's transform.
                continue
            seen_meshes.add(obj.data.name_full)
            targets.append(obj)
        if skipped_linked:
            self.report({'WARNING'},
                        "Skipped linked duplicate(s) of the source mesh.")
        if not targets:
            self.report({'ERROR'}, "Set a target mesh (different from the source).")
            return {'CANCELLED'}

        key_blocks = src.data.shape_keys.key_blocks
        reference = src.data.shape_keys.reference_key
        key_names = [n for n in key_names
                     if n in key_blocks and key_blocks[n] != reference]
        if not key_names:
            self.report({'ERROR'}, "No shape keys checked for transfer.")
            return {'CANCELLED'}

        n = len(src.data.vertices)
        if n < 4:
            self.report({'ERROR'}, "Source mesh needs at least 4 vertices.")
            return {'CANCELLED'}

        # --- gather source samples in world space ---
        src_matrix = np.array(src.matrix_world, dtype=np.float64)
        basis_local = _get_coords(reference.data, n)
        basis_world = basis_local @ src_matrix[:3, :3].T + src_matrix[:3, 3]

        # Vertex normals feed the off-surface constraints, so garments that
        # float above the body receive the surface deformation unchanged.
        normals_world = None
        try:
            buf = np.empty(n * 3, dtype=np.float32)
            src.data.vertices.foreach_get('normal', buf)
            # normals transform by the inverse transpose (row vectors)
            normals_world = (buf.astype(np.float64).reshape(-1, 3)
                             @ np.linalg.inv(src_matrix[:3, :3]))
        except np.linalg.LinAlgError:
            pass  # degenerate object scale; fit without constraints

        # A relative shape key's own contribution is (key - relative_key),
        # which is what must be transferred; relative_key is not always the
        # basis (e.g. correction key chains).
        rel_cache = {reference.name: basis_local}
        vg_cache = {}  # weights are a slow python loop; fetch each group once
        disps = np.empty((len(key_names), n, 3), dtype=np.float64)
        for i, name in enumerate(key_names):
            kb = key_blocks[name]
            rel = kb.relative_key or reference
            rel_co = rel_cache.get(rel.name)
            if rel_co is None:
                rel_co = _get_coords(rel.data, n)
                rel_cache[rel.name] = rel_co
            disp_local = _get_coords(kb.data, n) - rel_co
            if kb.vertex_group:
                if kb.vertex_group not in vg_cache:
                    vg_cache[kb.vertex_group] = _vertex_group_weights(
                        src, kb.vertex_group)
                w = vg_cache[kb.vertex_group]
                if w is not None:
                    disp_local *= w[:, None]
            disps[i] = disp_local @ src_matrix[:3, :3].T  # direction: no translation

        if not np.any(np.abs(disps) > 1e-12):
            self.report({'WARNING'},
                        "All checked shape keys are identical to the basis; nothing to transfer.")
            return {'CANCELLED'}

        # --- fit the displacement field ---
        wm.progress_update(10)
        kernel = 'WENDLAND' if self.falloff == 'LOCAL' else 'BIHARMONIC'
        try:
            field = rbf_core.RBFField.fit(
                basis_world, disps,
                kernel=kernel,
                max_centers=self.samples,
                smoothing=self.smoothing,
                radius_factor=self.local_radius,
                mirror_x=self.mirror_x,
                refine=True,
                normals=normals_world,
                progress=lambda x: wm.progress_update(10 + int(x * 60)),
            )
        except (ValueError, np.linalg.LinAlgError) as err:
            self.report({'ERROR'}, f"RBF solve failed: {err}")
            return {'CANCELLED'}

        # --- apply to targets ---
        num_written = 0
        for tgt_index, tgt in enumerate(targets):
            wm.progress_update(70 + int(30 * tgt_index / len(targets)))
            tmesh = tgt.data
            tn = len(tmesh.vertices)
            if tn == 0:
                continue

            tgt_matrix = np.array(tgt.matrix_world, dtype=np.float64)
            try:
                tgt_inv = np.linalg.inv(tgt_matrix)
            except np.linalg.LinAlgError:
                self.report({'WARNING'},
                            f"Skipped '{tgt.name}': degenerate object transform.")
                continue

            if tmesh.shape_keys is None:
                tgt.shape_key_add(name="Basis", from_mix=False)
            t_reference = tmesh.shape_keys.reference_key
            t_basis_local = _get_coords(t_reference.data, tn)
            t_basis_world = t_basis_local @ tgt_matrix[:3, :3].T + tgt_matrix[:3, 3]

            disp_world = field(t_basis_world)  # (K, tn, 3)

            if self.vertex_group:
                mask = _vertex_group_weights(tgt, self.vertex_group)
                if mask is not None:
                    disp_world = disp_world * mask[None, :, None]

            # Displacements are directions: rotate/scale into local space,
            # then add onto each key's own relative base so the key's
            # contribution (key - relative_key) is exactly the transferred
            # deformation, whatever the relative_key setup is.
            disp_local_all = disp_world @ tgt_inv[:3, :3].T  # (K, tn, 3)
            t_rel_cache = {t_reference.name: t_basis_local}

            for i, name in enumerate(key_names):
                kb = tmesh.shape_keys.key_blocks.get(name)
                if kb is None:
                    kb = tgt.shape_key_add(name=name, from_mix=False)
                    src_kb = key_blocks[name]
                    kb.slider_min = src_kb.slider_min
                    kb.slider_max = src_kb.slider_max
                    kb.value = src_kb.value

                rel = kb.relative_key or t_reference
                rel_co = t_rel_cache.get(rel.name)
                if rel_co is None:
                    rel_co = _get_coords(rel.data, tn)
                    t_rel_cache[rel.name] = rel_co
                new_local = rel_co + disp_local_all[i]

                kb.data.foreach_set(
                    'co', new_local.astype(np.float32).ravel())
                # Keep cached coords current in case a later key in this
                # batch uses this one as its relative_key.
                t_rel_cache[name] = new_local

                if self.add_drivers:
                    _add_value_driver(kb, src, name)
                else:
                    _remove_value_driver(kb)
                num_written += 1

            tmesh.update()

        elapsed = time.perf_counter() - t_start
        unit = context.scene.unit_settings.scale_length or 1.0
        res_mm = field.residual_max * unit * 1000.0
        self.report({'INFO'},
                    f"Transferred {len(key_names)} key(s) to {len(targets)} object(s) "
                    f"| {field.num_centers} samples, fit error {res_mm:.2f}mm, {elapsed:.1f}s")
        return {'FINISHED'}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(self, 'samples')
        layout.prop(self, 'smoothing', slider=True)
        layout.prop(self, 'falloff')
        if self.falloff == 'LOCAL':
            layout.prop(self, 'local_radius')
        layout.prop(self, 'mirror_x')

        # Nicer vertex group picker when a single target is known
        target = None
        try:
            names = json.loads(self.target_names_json)
            if len(names) == 1:
                target = bpy.data.objects.get(names[0])
        except json.JSONDecodeError:
            pass
        if target is not None:
            layout.prop_search(self, 'vertex_group', target, 'vertex_groups')
        else:
            layout.prop(self, 'vertex_group')
        layout.prop(self, 'add_drivers')


class RBFDEFORM_OT_sync_keys(bpy.types.Operator):
    """Refresh the shape key list from the source mesh"""

    bl_idname = 'rbfdeform.sync_keys'
    bl_label = "Refresh Shape Key List"
    bl_options = {'INTERNAL'}

    def execute(self, context):
        sync_key_list(context.scene.rbf_deform)
        return {'FINISHED'}


class RBFDEFORM_OT_set_all_keys(bpy.types.Operator):
    """Check or uncheck all shape keys"""

    bl_idname = 'rbfdeform.set_all_keys'
    bl_label = "Set All Shape Keys"
    bl_options = {'INTERNAL'}

    enable: BoolProperty(default=True, options={'SKIP_SAVE'})

    def execute(self, context):
        for item in context.scene.rbf_deform.keys:
            item.use = self.enable
        return {'FINISHED'}


classes = (
    RBFDEFORM_OT_transfer_shape_keys,
    RBFDEFORM_OT_sync_keys,
    RBFDEFORM_OT_set_all_keys,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
