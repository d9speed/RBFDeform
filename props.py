import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)


def _poll_mesh(self, obj):
    return obj is not None and obj.type == 'MESH'


def sync_key_list(settings):
    """Rebuild the shape key checklist from the source object.

    Keeps the enabled/disabled state of keys that still exist (matched by
    name) so refreshing does not lose the artist's selection.
    """
    previous = {item.name: item.use for item in settings.keys}
    settings.keys.clear()

    src = settings.source
    if src is None or src.type != 'MESH':
        return
    shape_keys = src.data.shape_keys
    if shape_keys is None:
        return

    reference = shape_keys.reference_key
    for kb in shape_keys.key_blocks:
        if kb == reference:
            continue
        item = settings.keys.add()
        item.name = kb.name
        item.use = previous.get(kb.name, True)
    settings.active_key_index = min(settings.active_key_index,
                                    max(0, len(settings.keys) - 1))


def _on_source_changed(self, context):
    sync_key_list(self)


class RBFDeformKeyItem(bpy.types.PropertyGroup):
    # 'name' doubles as the lookup key in the collection
    name: StringProperty()
    use: BoolProperty(
        name="Transfer",
        description="Include this shape key in the transfer",
        default=True,
    )


class RBFDeformSettings(bpy.types.PropertyGroup):
    source: PointerProperty(
        name="From",
        description="Source mesh that owns the shape keys (e.g. the body)",
        type=bpy.types.Object,
        poll=_poll_mesh,
        update=_on_source_changed,
    )
    target: PointerProperty(
        name="To",
        description="Target mesh that receives the shape keys (e.g. the outfit)",
        type=bpy.types.Object,
        poll=_poll_mesh,
    )
    include_selected: BoolProperty(
        name="Also Selected Meshes",
        description="Additionally transfer to all selected mesh objects "
                    "(useful for outfits made of multiple objects)",
        default=False,
    )
    keys: CollectionProperty(type=RBFDeformKeyItem)
    active_key_index: IntProperty(default=0)


classes = (
    RBFDeformKeyItem,
    RBFDeformSettings,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.rbf_deform = PointerProperty(type=RBFDeformSettings)


def unregister():
    del bpy.types.Scene.rbf_deform
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
