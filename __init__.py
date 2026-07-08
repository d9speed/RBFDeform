bl_info = {
    "name": "RBF Deform",
    "author": "D9speed / Claude",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > RBF",
    "description": "Transfer shape keys between meshes of different topology "
                   "using a smooth RBF displacement field",
    "category": "Mesh",
}

if "bpy" in locals():
    import importlib
    importlib.reload(rbf_core)
    importlib.reload(props)
    importlib.reload(operators)
    importlib.reload(ui)
else:
    from . import rbf_core
    from . import props
    from . import operators
    from . import ui

import bpy  # noqa: E402


def register():
    props.register()
    operators.register()
    ui.register()


def unregister():
    ui.unregister()
    operators.unregister()
    props.unregister()
