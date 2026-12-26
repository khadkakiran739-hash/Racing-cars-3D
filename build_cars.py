import bpy
import bmesh
import math
import os
from mathutils import Vector, Matrix

OUT_DIR = "/workspace/assets/models"
os.makedirs(OUT_DIR, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_material(
    name,
    base_color,
    metallic=0.0,
    roughness=0.4,
    clearcoat=0.0,
    coat_roughness=0.06,
    emission=None,
    emission_strength=0.0,
    alpha=1.0,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = clearcoat
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
    return mat


def add_uv_and_ao(obj, ao_min=0.72):
    """Box-projected UVs + smooth vertical ambient occlusion vertex colors."""
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    uv_layer = bm.loops.layers.uv.verify()
    color_layer = bm.loops.layers.color.verify()

    zs = [v.co.z for v in bm.verts]
    min_z = min(zs) if zs else 0.0
    max_z = max(zs) if zs else 1.0
    span_z = max(max_z - min_z, 0.01)

    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                u, v = co.x * 0.5, co.y * 0.5
            elif ax >= ay:
                u, v = co.y * 0.5, co.z * 0.5
            else:
                u, v = co.x * 0.5, co.z * 0.5
            loop[uv_layer].uv = (u, v)

            t = (co.z - min_z) / span_z
            ao = ao_min + (1.0 - ao_min) * min(max(t, 0.0), 1.0)
            loop[color_layer] = (ao, ao, ao, 1.0)

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def set_smooth(obj):
    mesh = obj.data
    for p in mesh.polygons:
        p.use_smooth = True


def subdivide_profile(profile_yz, subdivisions=2):
    """Smooths a 2D closed profile using Chaikin corner-cutting for realistic automotive curves."""
    pts = list(profile_yz)
    for _ in range(subdivisions):
        nxt = []
        n = len(pts)
        for i in range(n):
            p0 = pts[i]
            p1 = pts[(i + 1) % n]
            nxt.append((p0[0] * 0.75 + p1[0] * 0.25, p0[1] * 0.75 + p1[1] * 0.25))
            nxt.append((p0[0] * 0.25 + p1[0] * 0.75, p0[1] * 0.25 + p1[1] * 0.75))
        pts = nxt
    return pts


def create_sculpted_body(
    name,
    profile_yz,
    half_width,
    taper_fn=None,
    wheel_y_f=1.32,
    wheel_y_r=-1.26,
    wheel_r=0.34,
    mat=None,
    is_cabin=False,
):
    """Creates a high-resolution sculpted automotive body with smooth crown, fender haunches, and curved tumblehome."""
    mesh = bpy.data.meshes.new(name + "_mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    smooth_prof = subdivide_profile(profile_yz, subdivisions=1 if is_cabin else 2)
    bm = bmesh.new()

    # Denser X cross-section stations for realistic curved fenders and hood crown
    x_stations = [-1.0, -0.94, -0.82, -0.60, -0.30, 0.0, 0.30, 0.60, 0.82, 0.94, 1.0]
    n_prof = len(smooth_prof)
    rings = []

    for xf in x_stations:
        ax = abs(xf)
        ring = []
        for (y, z) in smooth_prof:
            w_scale = taper_fn(y, z) if taper_fn else 1.0

            # Subtle fender flare muscular haunches over front & rear wheel arches
            fender_bulge = 0.0
            if not is_cabin and z > 0.28 and z < 0.84:
                df = abs(y - wheel_y_f)
                dr = abs(y - wheel_y_r)
                if df < 0.58:
                    fender_bulge = max(fender_bulge, 0.045 * math.cos((df / 0.58) * math.pi * 0.5))
                if dr < 0.62:
                    fender_bulge = max(fender_bulge, 0.065 * math.cos((dr / 0.62) * math.pi * 0.5))

            # Tumblehome (upper body tapers slightly inward)
            tumble = 1.0
            if is_cabin:
                tumble = 1.0 - max(0.0, (z - 0.72) * 0.38)
            elif z > 0.62:
                tumble = 1.0 - (z - 0.62) * 0.14

            x = xf * (half_width * w_scale * tumble + fender_bulge * ax)

            # Realistic hood/roof crown & rounded shoulder drop
            crown = (1.0 - ax * ax) * (0.042 if not is_cabin else 0.055)
            edge_drop = 0.0
            if ax > 0.88:
                edge_drop = (ax - 0.88) / 0.12 * (0.075 if not is_cabin else 0.04)
            elif ax > 0.65:
                edge_drop = (ax - 0.65) / 0.23 * 0.015

            if z > 0.34:
                z_adj = z + crown - edge_drop
            else:
                z_adj = z + edge_drop * 0.2

            # Slight recessed wheel-well cutout on outer lower body
            if not is_cabin and ax > 0.85 and z < wheel_r + 0.16:
                for wy in (wheel_y_f, wheel_y_r):
                    dy = y - wy
                    if abs(dy) < wheel_r * 1.15:
                        arch_h = math.sqrt(max(0.0, (wheel_r * 1.15) ** 2 - dy * dy))
                        if z_adj < wheel_r + arch_h * 0.65:
                            x *= 0.86

            v = bm.verts.new((x, y, z_adj))
            ring.append(v)
        rings.append(ring)

    for ri in range(len(rings) - 1):
        r0 = rings[ri]
        r1 = rings[ri + 1]
        for pi in range(n_prof):
            p_next = (pi + 1) % n_prof
            try:
                bm.faces.new((r0[pi], r0[p_next], r1[p_next], r1[pi]))
            except ValueError:
                pass

    # Cap left & right sides cleanly using triangle fans to centroid
    for ring, rev in ((rings[0], True), (rings[-1], False)):
        cx = sum(v.co.x for v in ring) / len(ring)
        cy = sum(v.co.y for v in ring) / len(ring)
        cz = sum(v.co.z for v in ring) / len(ring)
        center_v = bm.verts.new((cx, cy, cz))
        for pi in range(n_prof):
            v0 = ring[pi]
            v1 = ring[(pi + 1) % n_prof]
            try:
                if rev:
                    bm.faces.new((center_v, v1, v0))
                else:
                    bm.faces.new((center_v, v0, v1))
            except ValueError:
                pass

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    if mat:
        obj.data.materials.append(mat)
    set_smooth(obj)
    add_uv_and_ao(obj, ao_min=0.76)
    return obj


def create_box(name, size_xyz, loc_xyz, mat, bevel=0.018, rot_xyz=(0, 0, 0)):
    mesh = bpy.data.meshes.new(name + "_mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= size_xyz[0]
        v.co.y *= size_xyz[1]
        v.co.z *= size_xyz[2]
    if bevel > 0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=bevel,
            segments=2,
            affect="EDGES",
            clamp_overlap=True,
        )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj.location = loc_xyz
    obj.rotation_euler = rot_xyz
    if mat:
        obj.data.materials.append(mat)
    set_smooth(obj)
    add_uv_and_ao(obj)
    return obj


def create_cylinder(name, radius, depth, segments, loc_xyz, mat, rot_xyz=(0, 0, 0), bevel=0.0):
    mesh = bpy.data.meshes.new(name + "_mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    if bevel > 0:
        end_edges = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 0.001]
        if end_edges:
            bmesh.ops.bevel(bm, geom=end_edges, offset=bevel, segments=2, affect="EDGES", clamp_overlap=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj.location = loc_xyz
    obj.rotation_euler = rot_xyz
    if mat:
        obj.data.materials.append(mat)
    set_smooth(obj)
    add_uv_and_ao(obj)
    return obj


def create_wheel(name, radius, width, loc_xyz, mat_tire, mat_rim, mat_caliper, mat_disc, is_left=True):
    """Creates a realistic concave multi-spoke sports wheel with brake disc & caliper, origin at axle center."""
    wheel_empty = bpy.data.objects.new(name, None)
    wheel_empty.location = loc_xyz
    bpy.context.collection.objects.link(wheel_empty)

    rot_y = Matrix.Rotation(math.pi / 2, 3, "Y")
    out_sign = -1.0 if is_left else 1.0

    # 1. Sculpted Tire (toroidal-profiled cylinder with rounded sidewalls)
    tire_mesh = bpy.data.meshes.new(name + "_tire_mesh")
    tire = bpy.data.objects.new(name + "_tire", tire_mesh)
    bpy.context.collection.objects.link(tire)
    bm = bmesh.new()

    segs = 28
    # Cross-section profile of tire (x_offset_from_center, radial_dist)
    rim_r = radius * 0.67
    half_w = width * 0.5
    tire_prof = [
        (-half_w * 0.88, rim_r),
        (-half_w * 1.02, rim_r + (radius - rim_r) * 0.48),
        (-half_w * 0.94, radius * 0.985),
        (-half_w * 0.68, radius),
        (half_w * 0.68, radius),
        (half_w * 0.94, radius * 0.985),
        (half_w * 1.02, rim_r + (radius - rim_r) * 0.48),
        (half_w * 0.88, rim_r),
    ]
    rings = []
    for s in range(segs):
        ang = (s / segs) * math.tau
        ca, sa = math.cos(ang), math.sin(ang)
        ring = []
        for (tx, tr) in tire_prof:
            ring.append(bm.verts.new((tx, ca * tr, sa * tr)))
        rings.append(ring)

    n_tp = len(tire_prof)
    for s in range(segs):
        r0 = rings[s]
        r1 = rings[(s + 1) % segs]
        for p in range(n_tp):
            p_next = (p + 1) % n_tp
            bm.faces.new((r0[p], r0[p_next], r1[p_next], r1[p]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(tire_mesh)
    bm.free()
    tire.data.materials.append(mat_tire)
    set_smooth(tire)
    add_uv_and_ao(tire, ao_min=0.72)
    tire.parent = wheel_empty

    # 2. Concave Alloy Rim (outer lip barrel + central hub + 5 Y-split twin spokes = 10 sporty spokes)
    rim_mesh = bpy.data.meshes.new(name + "_rim_mesh")
    rim = bpy.data.objects.new(name + "_rim", rim_mesh)
    bpy.context.collection.objects.link(rim)
    bm = bmesh.new()

    # Outer barrel ring
    barrel_prof = [
        (-half_w * 0.86, rim_r * 0.90),
        (-half_w * 0.90, rim_r * 1.01),
        (half_w * 0.90, rim_r * 1.01),
        (half_w * 0.86, rim_r * 0.90),
    ]
    b_rings = []
    for s in range(segs):
        ang = (s / segs) * math.tau
        ca, sa = math.cos(ang), math.sin(ang)
        b_rings.append([bm.verts.new((bx, ca * br, sa * br)) for (bx, br) in barrel_prof])
    for s in range(segs):
        r0 = b_rings[s]
        r1 = b_rings[(s + 1) % segs]
        for p in range(len(barrel_prof)):
            p_next = (p + 1) % len(barrel_prof)
            bm.faces.new((r0[p], r0[p_next], r1[p_next], r1[p]))

    # Center hub cap
    hub_res = bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=16,
        radius1=rim_r * 0.28,
        radius2=rim_r * 0.24,
        depth=width * 0.45,
    )
    bmesh.ops.rotate(bm, verts=hub_res["verts"], matrix=rot_y)
    for v in hub_res["verts"]:
        v.co.x += out_sign * width * 0.14

    # 5 Twin-Spokes (10 sculpted angled spokes sloping slightly concave from rim lip to center hub)
    spoke_len = rim_r * 0.78
    for s in range(5):
        base_ang = (s / 5.0) * math.tau
        for pair_off in (-0.16, 0.16):
            ang = base_ang + pair_off
            res = bmesh.ops.create_cube(bm, size=1.0)
            verts = res["verts"]
            rot_x = Matrix.Rotation(ang, 3, "X")
            for v in verts:
                # Taper spoke slightly toward outer edge and curve inward toward hub
                radial_t = v.co.y + 0.5  # 0 at hub, 1 at rim lip
                sx = v.co.x * 0.028 + out_sign * (width * 0.28 + radial_t * width * 0.15)
                sy = rim_r * 0.18 + radial_t * spoke_len
                sz = v.co.z * (0.032 - radial_t * 0.008)
                # Slight Y-fork splay
                sz += (1.0 if pair_off > 0 else -1.0) * radial_t * 0.028
                rotated = rot_x @ Vector((0.0, sy, sz))
                v.co = Vector((sx, rotated.y, rotated.z))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(rim_mesh)
    bm.free()
    rim.data.materials.append(mat_rim)
    set_smooth(rim)
    add_uv_and_ao(rim, ao_min=0.80)
    rim.parent = wheel_empty

    # 3. Ventilated Metallic Brake Disc Rotor behind spokes
    disc = create_cylinder(
        name + "_disc",
        rim_r * 0.74,
        0.028,
        20,
        (out_sign * width * 0.06, 0.0, 0.0),
        mat_disc,
        rot_xyz=(0.0, math.pi / 2, 0.0),
    )
    disc.parent = wheel_empty

    # 4. Performance Brake Caliper (stationary relative to wheel spin)
    cal = create_box(
        name + "_caliper",
        (0.065, rim_r * 0.42, rim_r * 0.30),
        (out_sign * width * 0.14, -rim_r * 0.46, 0.05),
        mat_caliper,
        bevel=0.012,
    )
    cal.parent = wheel_empty

    return wheel_empty


def build_car(spec):
    clear_scene()
    root = bpy.data.objects.new(spec["id"], None)
    bpy.context.collection.objects.link(root)

    # Realistic automotive PBR materials
    mat_paint = make_material("CarPaint", spec["color"], metallic=0.72, roughness=0.20, clearcoat=1.0, coat_roughness=0.05)
    mat_accent = make_material("CarAccent", spec["accent"], metallic=0.55, roughness=0.28, clearcoat=0.6)
    mat_carbon = make_material("CarbonTrim", (0.06, 0.065, 0.075), metallic=0.35, roughness=0.34, clearcoat=0.35)
    mat_glass = make_material("Glass", (0.04, 0.07, 0.11), metallic=0.18, roughness=0.05, clearcoat=1.0, coat_roughness=0.02)
    mat_interior = make_material("Interior", (0.09, 0.09, 0.11), metallic=0.08, roughness=0.70)
    mat_tire = make_material("TireRubber", (0.05, 0.052, 0.058), metallic=0.04, roughness=0.88)
    mat_rim = make_material("AlloyRim", (0.84, 0.86, 0.90), metallic=0.95, roughness=0.14)
    mat_disc = make_material("BrakeDisc", (0.58, 0.60, 0.64), metallic=0.88, roughness=0.32)
    mat_caliper = make_material("BrakeCaliper", (0.90, 0.12, 0.10), metallic=0.45, roughness=0.28, clearcoat=0.6)
    mat_headlight = make_material(
        "Headlight", (0.96, 0.98, 1.0), metallic=0.1, roughness=0.08, emission=(0.98, 0.99, 1.0), emission_strength=2.6
    )
    mat_taillight = make_material(
        "Taillight", (0.98, 0.07, 0.06), metallic=0.1, roughness=0.12, emission=(1.0, 0.08, 0.06), emission_strength=2.2
    )

    half_w = spec["half_width"]
    wheel_r = spec["wheel_radius"]
    wheel_w = 0.27
    wheel_y_f = spec["wheel_y_front"]
    wheel_y_r = spec["wheel_y_rear"]
    wheel_x = half_w - 0.11

    # 1. Sculpted lower chassis body
    body = create_sculpted_body(
        "ChassisBody",
        spec["body_profile"],
        half_w,
        taper_fn=spec["body_taper"],
        wheel_y_f=wheel_y_f,
        wheel_y_r=wheel_y_r,
        wheel_r=wheel_r,
        mat=mat_paint,
        is_cabin=False,
    )
    body.parent = root

    # 2. Sleek aerodynamic glass greenhouse
    cabin = create_sculpted_body(
        "CabinGlass",
        spec["cabin_profile"],
        half_w * 0.74,
        taper_fn=lambda y, z: 0.86 if y > 0.5 else (0.92 if y < -0.7 else 1.0),
        mat=mat_glass,
        is_cabin=True,
    )
    cabin.parent = root

    # 3. Painted roof cap + sculpted A/C pillars
    roof = create_box(
        "RoofPanel",
        (half_w * 1.04, spec["roof_len"], 0.05),
        (0.0, spec["roof_y"], spec["roof_z"] + 0.01),
        mat_paint,
        bevel=0.022,
    )
    roof.parent = root

    # 4. Recessed interior seats & dash
    for sx in (-0.30, 0.30):
        seat = create_box(
            f"Seat_{sx:.1f}",
            (0.36, 0.42, 0.46),
            (sx, spec["roof_y"] - 0.10, 0.62),
            mat_interior,
            bevel=0.03,
            rot_xyz=(-0.22, 0, 0),
        )
        seat.parent = root
    dash = create_box("Dashboard", (half_w * 1.12, 0.34, 0.16), (0.0, spec["roof_y"] + 0.45, 0.72), mat_interior, bevel=0.02)
    dash.parent = root

    # 5. Front aerodynamic splitter, recessed grille + intake mesh, rear diffuser with vertical strakes
    front_y = max(p[0] for p in spec["body_profile"])
    rear_y = min(p[0] for p in spec["body_profile"])

    splitter = create_box("FrontSplitter", (half_w * 1.82, 0.24, 0.045), (0.0, front_y - 0.14, 0.20), mat_carbon, bevel=0.012)
    splitter.parent = root

    grille = create_box("FrontGrille", (half_w * 1.24, 0.10, 0.17), (0.0, front_y - 0.06, 0.34), mat_carbon, bevel=0.015)
    grille.parent = root

    diffuser = create_box("RearDiffuser", (half_w * 1.72, 0.24, 0.17), (0.0, rear_y + 0.08, 0.24), mat_carbon, bevel=0.016)
    diffuser.parent = root
    for dx in (-0.48, -0.22, 0.22, 0.48):
        strake = create_box(f"DiffStrake_{dx:.2f}", (0.035, 0.22, 0.14), (dx, rear_y + 0.04, 0.23), mat_carbon, bevel=0.005)
        strake.parent = root

    # Side skirts, aero side intakes, door mirror stalks & housings
    for sx in (-1, 1):
        skirt = create_box(
            f"SideSkirt_{sx}",
            (0.11, (wheel_y_f - wheel_y_r) * 0.70, 0.09),
            (sx * (half_w - 0.02), (wheel_y_f + wheel_y_r) * 0.5, 0.21),
            mat_carbon,
            bevel=0.016,
        )
        skirt.parent = root
        intake = create_box(
            f"SideIntake_{sx}",
            (0.08, 0.66, 0.24),
            (sx * (half_w - 0.02), -0.35, 0.54),
            mat_carbon,
            bevel=0.016,
        )
        intake.parent = root
        mirror_stalk = create_box(
            f"MirrorStalk_{sx}",
            (0.12, 0.05, 0.04),
            (sx * (half_w * 0.78), spec["roof_y"] + 0.52, 0.82),
            mat_carbon,
            bevel=0.008,
        )
        mirror_stalk.parent = root
        mirror = create_box(
            f"Mirror_{sx}",
            (0.18, 0.11, 0.075),
            (sx * (half_w * 0.88), spec["roof_y"] + 0.50, 0.85),
            mat_paint,
            bevel=0.022,
        )
        mirror.parent = root

    # 6. Recessed LED Headlights & Taillights with dark housings
    for sx in (-1, 1):
        hl_house = create_box(
            f"HeadlightHouse_{sx}",
            (0.42, 0.18, 0.11),
            (sx * (half_w * 0.62), front_y - 0.20, 0.51),
            mat_carbon,
            bevel=0.02,
            rot_xyz=(0.18, 0, sx * -0.20),
        )
        hl_house.parent = root
        hl = create_box(
            f"Headlight_{sx}",
            (0.36, 0.14, 0.065),
            (sx * (half_w * 0.62), front_y - 0.18, 0.52),
            mat_headlight,
            bevel=0.015,
            rot_xyz=(0.18, 0, sx * -0.20),
        )
        hl.parent = root

        tl_house = create_box(
            f"TaillightHouse_{sx}",
            (0.54, 0.08, 0.12),
            (sx * (half_w * 0.56), rear_y + 0.05, 0.66),
            mat_carbon,
            bevel=0.015,
        )
        tl_house.parent = root
        tl = create_box(
            f"Taillight_{sx}",
            (0.48, 0.07, 0.07),
            (sx * (half_w * 0.56), rear_y + 0.03, 0.66),
            mat_taillight,
            bevel=0.012,
        )
        tl.parent = root

    # Center rear light bar for modern supercar look
    tl_bar = create_box("TaillightBar", (half_w * 1.05, 0.05, 0.03), (0.0, rear_y + 0.03, 0.66), mat_taillight, bevel=0.008)
    tl_bar.parent = root

    # Quad cylindrical chrome exhaust tips
    for ex in (-0.36, -0.20, 0.20, 0.36):
        exh = create_cylinder(
            f"Exhaust_{ex:.2f}",
            0.052,
            0.18,
            14,
            (ex, rear_y + 0.01, 0.25),
            mat_rim,
            rot_xyz=(math.pi / 2, 0.0, 0.0),
            bevel=0.008,
        )
        exh.parent = root

    # 7. Sculpted hood vent / racing stripe
    if spec["style"] in ("racing", "supercar", "hypercar"):
        stripe = create_box("HoodAccent", (0.30, 1.10, 0.022), (0.0, 1.10, 0.68), mat_accent, bevel=0.008, rot_xyz=(0.14, 0, 0))
        stripe.parent = root

    # 8. Rear Spoiler / Wing
    if spec["spoiler"] == "gt_wing":
        wing = create_box("RearWing", (half_w * 1.90, 0.28, 0.045), (0.0, rear_y + 0.14, 1.05), mat_carbon, bevel=0.014, rot_xyz=(-0.08, 0, 0))
        wing.parent = root
        for sx in (-1, 1):
            pylon = create_box(f"WingPylon_{sx}", (0.045, 0.22, 0.28), (sx * 0.42, rear_y + 0.18, 0.89), mat_carbon, bevel=0.008)
            pylon.parent = root
            endplate = create_box(f"WingEnd_{sx}", (0.032, 0.34, 0.18), (sx * (half_w * 0.95), rear_y + 0.14, 1.03), mat_paint, bevel=0.008)
            endplate.parent = root
    elif spec["spoiler"] == "tall_race":
        wing = create_box("RearWing", (half_w * 2.00, 0.34, 0.05), (0.0, rear_y + 0.10, 1.15), mat_paint, bevel=0.014, rot_xyz=(-0.10, 0, 0))
        wing.parent = root
        for sx in (-1, 1):
            pylon = create_box(f"WingPylon_{sx}", (0.045, 0.24, 0.36), (sx * 0.48, rear_y + 0.16, 0.94), mat_carbon, bevel=0.008)
            pylon.parent = root
            endplate = create_box(f"WingEnd_{sx}", (0.036, 0.40, 0.23), (sx * (half_w * 1.00), rear_y + 0.10, 1.13), mat_accent, bevel=0.008)
            endplate.parent = root
        scoop = create_box("RoofScoop", (0.34, 0.46, 0.11), (0.0, spec["roof_y"] - 0.1, spec["roof_z"] + 0.08), mat_carbon, bevel=0.02)
        scoop.parent = root
    elif spec["spoiler"] == "lip":
        lip = create_box("RearLip", (half_w * 1.72, 0.20, 0.075), (0.0, rear_y + 0.14, 0.82), mat_carbon, bevel=0.02, rot_xyz=(-0.18, 0, 0))
        lip.parent = root
    elif spec["spoiler"] == "twin_fin":
        wing = create_box("RearWing", (half_w * 1.86, 0.26, 0.045), (0.0, rear_y + 0.12, 1.02), mat_paint, bevel=0.014, rot_xyz=(-0.06, 0, 0))
        wing.parent = root
        for sx in (-1, 1):
            fin = create_box(f"AeroFin_{sx}", (0.045, 0.70, 0.22), (sx * 0.56, rear_y + 0.44, 0.90), mat_carbon, bevel=0.01)
            fin.parent = root
    else:
        duck = create_box("Ducktail", (half_w * 1.76, 0.26, 0.11), (0.0, rear_y + 0.12, 0.86), mat_paint, bevel=0.025, rot_xyz=(-0.25, 0, 0))
        duck.parent = root

    # 9. Four detailed articulated wheels grounded at z = wheel_r (min_z = 0.0)
    wheels = [
        ("wheel_fl", (-wheel_x, wheel_y_f, wheel_r), True),
        ("wheel_fr", (wheel_x, wheel_y_f, wheel_r), False),
        ("wheel_rl", (-wheel_x, wheel_y_r, wheel_r), True),
        ("wheel_rr", (wheel_x, wheel_y_r, wheel_r), False),
    ]
    for wname, wloc, is_left in wheels:
        w = create_wheel(wname, wheel_r, wheel_w, wloc, mat_tire, mat_rim, mat_caliper, mat_disc, is_left=is_left)
        w.parent = root

    out_path = os.path.join(OUT_DIR, f"{spec['id']}.glb")
    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        export_lights=False,
        export_cameras=False,
        export_yup=True,
        export_apply=True,
    )
    print(f"Exported {out_path}")


CAR_SPECS = [
    {
        "id": "car_red_supercar",
        "color": (0.86, 0.09, 0.11),
        "accent": (0.12, 0.12, 0.14),
        "style": "supercar",
        "spoiler": "gt_wing",
        "half_width": 0.88,
        "wheel_radius": 0.34,
        "wheel_y_front": 1.32,
        "wheel_y_rear": -1.26,
        "roof_len": 1.08,
        "roof_y": -0.10,
        "roof_z": 1.24,
        "body_profile": [
            (-2.12, 0.24), (-2.18, 0.76), (-1.55, 0.86), (-0.85, 0.86),
            (0.85, 0.76), (1.75, 0.59), (2.22, 0.38), (2.15, 0.20),
            (1.65, 0.20), (-1.70, 0.20),
        ],
        "cabin_profile": [
            (-1.26, 0.82), (-0.65, 1.24), (0.36, 1.24), (1.06, 0.76),
            (0.95, 0.70), (-1.15, 0.72),
        ],
        "body_taper": lambda y, z: 0.86 if y > 1.7 else (0.94 if y < -1.8 else 1.0),
    },
    {
        "id": "car_blue_sports",
        "color": (0.07, 0.36, 0.88),
        "accent": (0.88, 0.92, 0.98),
        "style": "gt_coupe",
        "spoiler": "lip",
        "half_width": 0.87,
        "wheel_radius": 0.34,
        "wheel_y_front": 1.34,
        "wheel_y_rear": -1.24,
        "roof_len": 1.24,
        "roof_y": -0.16,
        "roof_z": 1.28,
        "body_profile": [
            (-2.08, 0.24), (-2.14, 0.80), (-1.50, 0.88), (-0.70, 0.88),
            (0.90, 0.82), (1.80, 0.65), (2.20, 0.42), (2.12, 0.22),
            (1.60, 0.22), (-1.68, 0.22),
        ],
        "cabin_profile": [
            (-1.42, 0.84), (-0.75, 1.28), (0.38, 1.27), (1.02, 0.80),
            (0.92, 0.74), (-1.32, 0.76),
        ],
        "body_taper": lambda y, z: 0.88 if y > 1.75 else (0.95 if y < -1.75 else 1.0),
    },
    {
        "id": "car_yellow_racing",
        "color": (0.96, 0.76, 0.06),
        "accent": (0.10, 0.10, 0.12),
        "style": "racing",
        "spoiler": "tall_race",
        "half_width": 0.91,
        "wheel_radius": 0.35,
        "wheel_y_front": 1.36,
        "wheel_y_rear": -1.28,
        "roof_len": 1.10,
        "roof_y": -0.12,
        "roof_z": 1.25,
        "body_profile": [
            (-2.16, 0.22), (-2.22, 0.80), (-1.60, 0.88), (-0.80, 0.88),
            (0.88, 0.78), (1.82, 0.58), (2.28, 0.35), (2.20, 0.19),
            (1.65, 0.19), (-1.75, 0.19),
        ],
        "cabin_profile": [
            (-1.28, 0.84), (-0.68, 1.25), (0.36, 1.25), (1.04, 0.78),
            (0.94, 0.72), (-1.18, 0.74),
        ],
        "body_taper": lambda y, z: 0.90 if y > 1.8 else (0.98 if y < -1.8 else 1.02),
    },
    {
        "id": "car_green_supercar",
        "color": (0.08, 0.72, 0.26),
        "accent": (0.06, 0.08, 0.08),
        "style": "hypercar",
        "spoiler": "twin_fin",
        "half_width": 0.90,
        "wheel_radius": 0.34,
        "wheel_y_front": 1.35,
        "wheel_y_rear": -1.28,
        "roof_len": 1.02,
        "roof_y": -0.05,
        "roof_z": 1.21,
        "body_profile": [
            (-2.18, 0.22), (-2.24, 0.74), (-1.50, 0.84), (-0.75, 0.84),
            (0.92, 0.73), (1.85, 0.54), (2.30, 0.35), (2.22, 0.19),
            (1.65, 0.19), (-1.75, 0.19),
        ],
        "cabin_profile": [
            (-1.18, 0.80), (-0.58, 1.21), (0.40, 1.21), (1.12, 0.73),
            (1.00, 0.67), (-1.08, 0.70),
        ],
        "body_taper": lambda y, z: 0.84 if y > 1.75 else (0.96 if y < -1.8 else 1.0),
    },
    {
        "id": "car_purple_sports",
        "color": (0.54, 0.16, 0.84),
        "accent": (0.95, 0.82, 0.22),
        "style": "exotic",
        "spoiler": "ducktail",
        "half_width": 0.88,
        "wheel_radius": 0.34,
        "wheel_y_front": 1.32,
        "wheel_y_rear": -1.25,
        "roof_len": 1.14,
        "roof_y": -0.14,
        "roof_z": 1.26,
        "body_profile": [
            (-2.10, 0.24), (-2.16, 0.80), (-1.52, 0.89), (-0.78, 0.87),
            (0.86, 0.79), (1.78, 0.62), (2.22, 0.40), (2.14, 0.21),
            (1.62, 0.21), (-1.70, 0.21),
        ],
        "cabin_profile": [
            (-1.32, 0.84), (-0.70, 1.26), (0.36, 1.26), (1.00, 0.78),
            (0.90, 0.72), (-1.22, 0.74),
        ],
        "body_taper": lambda y, z: 0.87 if y > 1.72 else (0.94 if y < -1.75 else 1.0),
    },
]

if __name__ == "__main__":
    for spec in CAR_SPECS:
        build_car(spec)
    print("All 5 realistic sports cars exported successfully.")
