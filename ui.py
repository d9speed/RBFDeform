import json

import bpy


class RBFDEFORM_UL_keys(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data,
                  active_propname, index):
        row = layout.row(align=True)
        row.prop(item, 'use', text="")
        row.label(text=item.name, icon='SHAPEKEY_DATA')


class RBFDEFORM_PT_main(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "RBF"
    bl_label = "RBF Deform"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.rbf_deform

        col = layout.column(align=True)
        col.prop(settings, 'source', text="From", icon='OUTLINER_OB_ARMATURE')
        col.prop(settings, 'target', text="To", icon='MOD_CLOTH')
        layout.prop(settings, 'include_selected')

        src = settings.source
        has_keys = (src is not None and src.type == 'MESH'
                    and src.data.shape_keys is not None
                    and len(src.data.shape_keys.key_blocks) > 1)

        if src is not None and not has_keys:
            box = layout.box()
            box.label(text="Source has no shape keys", icon='INFO')
        elif has_keys:
            row = layout.row()
            row.template_list('RBFDEFORM_UL_keys', '', settings, 'keys',
                              settings, 'active_key_index', rows=5)
            side = row.column(align=True)
            side.operator('rbfdeform.sync_keys', text="", icon='FILE_REFRESH')
            side.separator()
            side.operator('rbfdeform.set_all_keys', text="",
                          icon='CHECKBOX_HLT').enable = True
            side.operator('rbfdeform.set_all_keys', text="",
                          icon='CHECKBOX_DEHLT').enable = False

            if len(settings.keys) != len(src.data.shape_keys.key_blocks) - 1:
                layout.label(text="List out of date - press refresh",
                             icon='ERROR')

        checked = [item.name for item in settings.keys if item.use]
        targets = []
        if settings.target is not None and settings.target != src:
            targets.append(settings.target.name)
        if settings.include_selected:
            for obj in context.selected_objects:
                if (obj.type == 'MESH' and obj != src
                        and obj.name not in targets):
                    targets.append(obj.name)

        row = layout.row()
        row.scale_y = 1.4
        op = row.operator('rbfdeform.transfer_shape_keys',
                          icon='SHAPEKEY_DATA')
        op.source_name = src.name if src else ""
        op.target_names_json = json.dumps(targets)
        op.key_names_json = json.dumps(checked)
        row.enabled = bool(src and targets and checked)


classes = (
    RBFDEFORM_UL_keys,
    RBFDEFORM_PT_main,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
