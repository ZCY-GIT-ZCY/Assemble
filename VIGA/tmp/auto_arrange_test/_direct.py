
import bpy
from mathutils import Vector

# Pick the first mesh and verify width extraction
meshes = [o for o in bpy.data.objects if o.type == 'MESH' and o.name not in ('Ground', 'Plane')]
meshes.sort(key=lambda o: o.name)
o = meshes[0]
print(f"obj={o.name} type={type(o).__name__}")
print(f"bound_box type: {type(o.bound_box)}")
print(f"bound_box length: {len(o.bound_box)}")
print(f"bound_box[0] type: {type(o.bound_box[0])}  value: {o.bound_box[0]}")

# Method 1: explicit Vector conversion
xs1 = [(o.matrix_world @ Vector(list(c))).x for c in o.bound_box]
print(f"Method 1 (Vector(list)): {xs1}")
print(f"Method 1 width: {max(xs1) - min(xs1):.3f}")

# Method 2: direct (matrix_world @ bound_box[i])
xs2 = [(o.matrix_world @ o.bound_box[i]).x for i in range(8)]
print(f"Method 2 (direct mul): {xs2}")
print(f"Method 2 width: {max(xs2) - min(xs2):.3f}")

# Method 3: iterate via tuple
xs3 = []
for c in o.bound_box:
    v = o.matrix_world @ Vector((c[0], c[1], c[2]))
    xs3.append(v.x)
print(f"Method 3 (manual): {xs3}")
print(f"Method 3 width: {max(xs3) - min(xs3):.3f}")
