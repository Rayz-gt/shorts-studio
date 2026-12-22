"""Small Town, Big Mess - episode scene builder and renderer (Blender as a Python module).

Builds a toy-diorama town square from primitives, poses everything from the
episode timings (build/timings.json) and renders a frame range with Cycles on CPU.

  python pipeline/scene.py --timings build/timings.json --out build/frames --start 0 --end 47
"""
import argparse
import json
import math
import os
import random
import sys
import time

import bpy
from mathutils import Euler, Vector

FPS = 12  # animated on twos: stop-motion toy look, half the render cost
RNG = random.Random(11)


# ---------------------------------------------------------------- helpers
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def ease_out_back(x, k=1.9):
    x = clamp(x) - 1
    return 1 + (k + 1) * x ** 3 + k * x ** 2


def ease_in(x):
    x = clamp(x)
    return x * x


def lerp(a, b, x):
    return a + (b - a) * x


def vlerp(a, b, x):
    return Vector(a).lerp(Vector(b), x)


_mats = {}


def mat(name, color, rough=0.45, metal=0.0, coat=0.0, sss=0.0, emit=None, bump=None):
    key = name
    if key in _mats:
        return _mats[key]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*color, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    if "Coat Weight" in p.inputs:
        p.inputs["Coat Weight"].default_value = coat
    if sss and "Subsurface Weight" in p.inputs:
        p.inputs["Subsurface Weight"].default_value = sss
        p.inputs["Subsurface Radius"].default_value = (0.3, 0.12, 0.08)
        p.inputs["Subsurface Scale"].default_value = 0.05
    if emit:
        p.inputs["Emission Color"].default_value = (*emit, 1)
        p.inputs["Emission Strength"].default_value = 3.0
    if bump:
        # small noise bump so plastic/paint/stone does not look CG-perfect
        tex = nt.nodes.new("ShaderNodeTexNoise" if bump[0] == "noise" else "ShaderNodeTexVoronoi")
        tex.inputs["Scale"].default_value = bump[1]
        b = nt.nodes.new("ShaderNodeBump")
        b.inputs["Strength"].default_value = bump[2]
        nt.links.new(tex.outputs["Distance" if bump[0] == "voronoi" else "Fac"], b.inputs["Height"])
        nt.links.new(b.outputs["Normal"], p.inputs["Normal"])
    _mats[key] = m
    return m


def finish(obj, material, smooth_shade=False, bevel=0.0, parent=None):
    obj.data.materials.clear()
    obj.data.materials.append(material)
    if smooth_shade:
        for poly in obj.data.polygons:
            poly.use_smooth = True
    if bevel:
        mod = obj.modifiers.new("bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 3
        mod.limit_method = "ANGLE"
    if parent:
        obj.parent = parent
    return obj


def box(size, loc, material, bevel=0.05, rot=(0, 0, 0), parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return finish(o, material, bevel=bevel, parent=parent)


def sphere(r, loc, material, scale=(1, 1, 1), seg=40, parent=None):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=seg, ring_count=seg // 2)
    o = bpy.context.active_object
    o.scale = scale
    return finish(o, material, smooth_shade=True, parent=parent)


def cyl(r, depth, loc, material, verts=48, rot=(0, 0, 0), bevel=0.0, smooth_shade=True, parent=None, r2=None):
    if r2 is not None:
        bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r, radius2=r2, depth=depth, location=loc, rotation=rot)
    else:
        bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=depth, location=loc, rotation=rot)
    o = bpy.context.active_object
    finish(o, material, smooth_shade=smooth_shade, bevel=bevel, parent=parent)
    if smooth_shade:
        # keep caps flat-looking: auto smooth by angle via modifier-free edge split
        es = o.modifiers.new("split", "EDGE_SPLIT")
        es.split_angle = math.radians(40)
    return o


def empty(name, loc=(0, 0, 0), parent=None):
    o = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(o)
    o.location = loc
    if parent:
        o.parent = parent
    return o


# ---------------------------------------------------------------- palette
C = dict(
    grass=(0.32, 0.62, 0.22), wood=(0.42, 0.24, 0.12), stone=(0.78, 0.74, 0.66), table=(0.55, 0.36, 0.22),
    cream=(0.93, 0.86, 0.72), brick=(0.75, 0.30, 0.22), roof=(0.55, 0.13, 0.12), roof2=(0.18, 0.30, 0.50),
    win=(0.08, 0.10, 0.16), skin=(0.95, 0.72, 0.58), black=(0.02, 0.02, 0.02), gold=(0.95, 0.70, 0.20),
    duck=(1.0, 0.78, 0.05), beak=(1.0, 0.38, 0.02), sheet=(0.62, 0.05, 0.10), white=(0.95, 0.95, 0.93),
    leaf=(0.20, 0.50, 0.16), trunk=(0.35, 0.20, 0.10), navy=(0.10, 0.14, 0.32),
)
PASTELS = [(0.95, 0.55, 0.45), (0.45, 0.68, 0.90), (0.98, 0.82, 0.35), (0.55, 0.82, 0.55), (0.82, 0.55, 0.85), (0.98, 0.68, 0.40)]
HAIR = [(0.12, 0.07, 0.04), (0.35, 0.18, 0.07), (0.80, 0.60, 0.25), (0.55, 0.20, 0.08), (0.75, 0.75, 0.75)]
SHIRTS = [(0.85, 0.20, 0.20), (0.20, 0.50, 0.85), (0.20, 0.65, 0.35), (0.95, 0.60, 0.10), (0.55, 0.30, 0.70), (0.90, 0.45, 0.60), (0.15, 0.60, 0.65)]


# ---------------------------------------------------------------- builders
def peg_person(name, loc, shirt, face_angle, height=0.75, hat=None, mayor=False):
    root = empty(name, loc)
    root.rotation_euler = (0, 0, face_angle)
    body_h = height * 0.62
    cyl(height * 0.2, body_h, (0, 0, body_h / 2), mat("shirt%s" % (shirt,), shirt, 0.5, coat=0.3, bump=("noise", 60, 0.05)),
        bevel=0.03, parent=root)
    head_r = height * 0.19
    hz = body_h + head_r * 0.95
    sphere(head_r, (0, 0, hz), mat("skin", C["skin"], 0.45, sss=0.15), parent=root)
    eye = mat("eye", C["black"], 0.15, coat=1.0)
    for sx in (-1, 1):
        sphere(head_r * 0.13, (sx * head_r * 0.38, -head_r * 0.88, hz + head_r * 0.15), eye, parent=root)
        sphere(head_r * 0.16, (sx * head_r * 0.62, -head_r * 0.72, hz - head_r * 0.25),
               mat("cheek", (1.0, 0.45, 0.45), 0.5), scale=(1, 0.5, 0.7), parent=root)
    if mayor:
        stache = mat("stache", (0.25, 0.14, 0.08), 0.7)
        for sx in (-1, 1):
            sphere(head_r * 0.28, (sx * head_r * 0.25, -head_r * 0.92, hz - head_r * 0.22), stache, scale=(1.3, 0.5, 0.45), parent=root)
        bpy.ops.mesh.primitive_torus_add(major_radius=height * 0.205, minor_radius=0.018, location=(0, 0, body_h * 0.93),
                                         rotation=(math.radians(18), 0, 0))
        finish(bpy.context.active_object, mat("gold", C["gold"], 0.2, metal=1.0), smooth_shade=True, parent=root)
        sphere(0.05, (0, -height * 0.2, body_h * 0.78), mat("gold", C["gold"]), scale=(1, 0.4, 1), parent=root)
        hat = "top"
    if hat is None and not mayor:
        hair = HAIR[int(abs(hash(name)) % len(HAIR))]
        sphere(head_r * 1.06, (0, head_r * 0.12, hz + head_r * 0.12), mat("hair%s" % (hair,), hair, 0.6, bump=("noise", 90, 0.3)),
               scale=(1, 1, 0.85), parent=root)
    if hat == "top":
        hm = mat("hat", C["black"], 0.35, coat=0.5)
        cyl(head_r * 1.25, 0.03, (0, 0, hz + head_r * 0.8), hm, parent=root)
        cyl(head_r * 0.8, head_r * 1.3, (0, 0, hz + head_r * 1.45), hm, parent=root)
        cyl(head_r * 0.82, head_r * 0.25, (0, 0, hz + head_r * 1.0), mat("band", C["sheet"], 0.5), parent=root)
    elif hat == "cap":
        cyl(head_r * 0.95, head_r * 0.5, (0, 0, hz + head_r * 0.55), mat("cap%s" % (shirt,), shirt, 0.5), r2=head_r * 0.7, parent=root)
    return root


def house(loc, face_angle, w, d, h, wall, roof, seed):
    r = random.Random(seed)
    root = empty("house", loc)
    root.rotation_euler = (0, 0, face_angle)
    box((w, d, h), (0, 0, h / 2), mat("wall%s" % (wall,), wall, 0.7, bump=("noise", 25, 0.08)), bevel=0.05, parent=root)
    # gable roof: triangular prism along y
    hw, hd, rh = w * 0.62, d * 0.58, w * 0.45
    me = bpy.data.meshes.new("roof")
    me.from_pydata([(-hw, -hd, h), (hw, -hd, h), (0, -hd, h + rh), (-hw, hd, h), (hw, hd, h), (0, hd, h + rh)], [],
                   [(0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)])
    me.update()
    o = bpy.data.objects.new("roof", me)
    bpy.context.scene.collection.objects.link(o)
    finish(o, mat("roof%s" % (roof,), roof, 0.6, bump=("voronoi", 18, 0.25)), bevel=0.03, parent=root)
    wm = mat("window", C["win"], 0.1, coat=1.0, emit=(1.0, 0.75, 0.4) if r.random() < 0.3 else None)
    frame = mat("frame", C["white"], 0.5)
    rows = 2 if h > 1.3 else 1
    for row in range(rows):
        for col in (-1, 1):
            z = h * (0.35 + 0.38 * row) if rows == 2 else h * 0.6
            box((0.24, 0.04, 0.3), (col * w * 0.27, -d / 2 - 0.01, z), frame, bevel=0.01, parent=root)
            box((0.18, 0.04, 0.24), (col * w * 0.27, -d / 2 - 0.025, z), wm, bevel=0.005, parent=root)
    box((0.26, 0.05, 0.45), (0, -d / 2 - 0.01, 0.225), mat("door%d" % (seed % 3), SHIRTS[seed % len(SHIRTS)], 0.4, coat=0.4),
        bevel=0.015, parent=root)
    cyl(0.07, 0.4, (w * 0.3, d * 0.1, h + rh * 0.55), mat("brick", C["brick"], 0.8), verts=12, parent=root)
    return root


def tree(loc, s, seed):
    root = empty("tree", loc)
    cyl(0.07 * s, 0.6 * s, (0, 0, 0.3 * s), mat("trunk", C["trunk"], 0.8), verts=12, parent=root)
    leaf = mat("leaf", C["leaf"], 0.6, sss=0.1, bump=("noise", 8, 0.3))
    r = random.Random(seed)
    for k in range(3):
        sphere(0.38 * s * (1 - 0.15 * k), (r.uniform(-.08, .08) * s, r.uniform(-.08, .08) * s, (0.75 + 0.32 * k) * s), leaf,
               seg=24, parent=root)
    return root


def lamp(loc):
    m = mat("iron", (0.05, 0.06, 0.07), 0.3, metal=0.6)
    cyl(0.03, 1.1, (loc[0], loc[1], 0.55), m, verts=12)
    sphere(0.09, (loc[0], loc[1], 1.15), mat("bulb", (1, 0.9, 0.7), 0.2, emit=(1.0, 0.8, 0.5)))
    cyl(0.1, 0.05, (loc[0], loc[1], 1.25), m, verts=16, r2=0.02)


def build(T):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    objs = {}

    # tabletop + diorama board
    box((60, 60, 1), (0, 0, -1.1), mat("table", C["table"], 0.35, coat=0.6, bump=("noise", 3, 0.05)), bevel=0)
    cyl(6.6, 0.6, (0, 0, -0.3), mat("board", C["wood"], 0.4, coat=0.5, bump=("noise", 40, 0.05)), verts=96, bevel=0.04)
    cyl(6.45, 0.06, (0, 0, 0.0), mat("grass", C["grass"], 0.9, bump=("noise", 120, 0.4)), verts=96)
    cyl(3.0, 0.05, (0, 0.4, 0.03), mat("cobble", C["stone"], 0.8, bump=("voronoi", 14, 0.6)), verts=96)
    box((1.2, 3.5, 0.05), (0, -4.6, 0.02), mat("cobble", C["stone"]), bevel=0.01)

    # houses around the back
    for i, ang in enumerate([150, 125, 100, 80, 55, 30, 195]):
        a = math.radians(ang)
        rr = 4.7 if i < 6 else 5.0
        x, y = rr * math.cos(a), rr * math.sin(a)
        if i == 3:
            continue  # gap behind the clock tower
        h = 1.1 + (i % 3) * 0.35
        house((x, y, 0), math.atan2(-x, y) + math.pi, 1.3, 1.1, h, PASTELS[i % len(PASTELS)], C["roof"] if i % 2 else C["roof2"], i)
    for i, (x, y) in enumerate([(-3.3, -2.4), (5.6, -2.6), (-5.2, 1.0), (4.6, 3.4), (-2.4, 4.9), (2.2, 5.3), (-4.6, -3.6), (4.4, -3.8)]):
        tree((x, y, 0), 1.0 + 0.25 * (i % 3), i)
    for x, y in [(2.0, -2.0), (-2.4, 2.4)]:
        lamp((x, y))
    # flower beds
    for i in range(40):
        a = RNG.uniform(0, 2 * math.pi)
        rr = RNG.uniform(3.2, 3.5)
        sphere(0.06, (rr * math.cos(a), rr * math.sin(a) + 0.4, 0.08), mat("flower%d" % (i % 4), [(1, .3, .4), (1, .9, .2), (.9, .9, 1), (.7, .4, 1)][i % 4], 0.5), seg=12)

    # plinth + duck statue (pivot at the plinth's +x top edge so it can tip over)
    stone = mat("plinth", (0.70, 0.68, 0.64), 0.6, bump=("noise", 30, 0.15))
    box((1.1, 1.1, 0.8), (0, 1.0, 0.4), stone, bevel=0.05)
    box((1.3, 1.3, 0.12), (0, 1.0, 0.06), stone, bevel=0.03)
    box((0.62, 0.04, 0.2), (0, 0.44, 0.45), mat("plaque", C["gold"], 0.25, metal=1.0), bevel=0.01)
    pivot = empty("duck_pivot", (0.55, 1.0, 0.8))
    duck = empty("duck", (-0.55, 0, 0), parent=pivot)
    dm = mat("duck", C["duck"], 0.18, coat=1.0, sss=0.05)
    sphere(0.55, (0, 0.05, 0.48), dm, scale=(1.05, 1.25, 0.85), parent=duck)
    sphere(0.36, (0, -0.35, 1.12), dm, parent=duck)
    sphere(0.16, (0, 0.62, 0.62), dm, scale=(1, 1.2, 1.1), parent=duck)  # tail
    bm = mat("beak", C["beak"], 0.25, coat=1.0)
    sphere(0.2, (0, -0.68, 1.06), bm, scale=(1.1, 1.0, 0.38), parent=duck)
    for sx in (-1, 1):
        sphere(0.06, (sx * 0.15, -0.62, 1.22), mat("eye", C["black"]), parent=duck)
        sphere(0.025, (sx * 0.15 + 0.02, -0.67, 1.25), mat("glint", C["white"], 0.1, emit=(1, 1, 1)), parent=duck)
        sphere(0.3, (sx * 0.5, 0.15, 0.55), dm, scale=(0.35, 1.0, 0.6), parent=duck)  # wings
    objs.update(duck_pivot=pivot)

    # the sheet covering it
    bpy.ops.mesh.primitive_cone_add(vertices=64, radius1=1.2, radius2=0.22, depth=2.1, location=(0, 0.95, 1.85))
    sheet = bpy.context.active_object
    sub = sheet.modifiers.new("sub", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    tex = bpy.data.textures.new("folds", "CLOUDS")
    tex.noise_scale = 0.35
    dsp = sheet.modifiers.new("folds", "DISPLACE")
    dsp.texture = tex
    dsp.strength = 0.12
    finish(sheet, mat("sheet", C["sheet"], 0.75, sss=0.05, bump=("noise", 80, 0.1)), smooth_shade=True)
    objs["sheet"] = sheet

    # clock tower (pivot on its far bottom edge so the duck can knock it over)
    tpiv = empty("tower_pivot", (2.95, 1.0, 0.0))
    tower = empty("tower", (-0.45, 0, 0), parent=tpiv)
    box((0.9, 0.9, 3.0), (0, 0, 1.5), mat("tower", C["cream"], 0.7, bump=("noise", 25, 0.08)), bevel=0.05, parent=tower)
    box((1.05, 1.05, 0.15), (0, 0, 3.05), mat("trim", C["white"], 0.5), bevel=0.03, parent=tower)
    bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=0.78, depth=0.9, location=(0, 0, 3.57), rotation=(0, 0, math.radians(45)))
    finish(bpy.context.active_object, mat("roof_t", C["roof"], 0.6, bump=("voronoi", 18, 0.25)), bevel=0.02, parent=tower)
    cyl(0.3, 0.05, (-0.46, 0, 2.5), mat("face", C["white"], 0.3), rot=(0, math.radians(90), 0), parent=tower)
    cyl(0.33, 0.04, (-0.455, 0, 2.5), mat("gold", C["gold"]), rot=(0, math.radians(90), 0), parent=tower)
    hand = mat("eye", C["black"])
    box((0.02, 0.025, 0.22), (-0.49, 0, 2.58), hand, bevel=0, parent=tower)
    box((0.02, 0.16, 0.025), (-0.49, -0.07, 2.5), hand, bevel=0, parent=tower)
    box((0.3, 0.05, 0.5), (-0.1, -0.46, 0.25), mat("door2", SHIRTS[2], 0.4), bevel=0.02, parent=tower)
    objs.update(tower_pivot=tpiv)

    # mayor + crowd
    objs["mayor"] = peg_person("mayor", (-1.25, 0.25, 0), C["navy"], math.radians(-20), height=0.85, mayor=True)
    crowd = []
    spots = [(-1.6, -1.6), (-0.9, -2.1), (-0.1, -2.3), (0.7, -2.1), (1.4, -1.6), (-2.2, -0.6), (2.0, -0.4), (0.3, -1.4), (-0.6, -1.3), (1.1, -0.9)]
    for i, (x, y) in enumerate(spots):
        face = math.atan2(1.0 - y, 0 - x) - math.pi / 2  # look at the statue
        p = peg_person("fan%d" % i, (x, y, 0), SHIRTS[i % len(SHIRTS)], face + math.pi, height=RNG.uniform(0.6, 0.75),
                       hat="cap" if i % 3 == 0 else None)
        crowd.append((p, Vector((x, y, 0)), face + math.pi, RNG.uniform(0, 6.28)))
    objs["crowd"] = crowd

    # dust puffs for the crash
    dust = []
    dmat = mat("dust", (0.85, 0.80, 0.72), 0.9, sss=0.2)
    for i in range(14):
        a = RNG.uniform(0, 2 * math.pi)
        base = Vector((3.0 + 1.6 + RNG.uniform(-1.4, 1.4), 1.0 + RNG.uniform(-0.7, 0.7), 0.1))
        o = sphere(0.25, base, dmat, seg=20)
        o.scale = (0.001,) * 3
        dust.append((o, base, Vector((math.cos(a), math.sin(a), RNG.uniform(0.3, 1.0))), RNG.uniform(0.7, 1.3)))
    objs["dust"] = dust

    # lights + world
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(50), math.radians(-12), math.radians(-35)))
    sun = bpy.context.active_object
    sun.data.energy = 2.6
    sun.data.angle = math.radians(6)
    sun.data.color = (1.0, 0.92, 0.80)
    bpy.ops.object.light_add(type="AREA", location=(6, -6, 6), rotation=(math.radians(55), 0, math.radians(45)))
    fill = bpy.context.active_object
    fill.data.energy = 500
    fill.data.size = 8
    fill.data.color = (0.8, 0.88, 1.0)
    world = bpy.data.worlds.new("world")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.55, 0.70, 0.95, 1)
    bg.inputs["Strength"].default_value = 0.45
    # what the camera sees directly: a brighter, warmer sky than what lights the set
    nt = world.node_tree
    lp = nt.nodes.new("ShaderNodeLightPath")
    sky = nt.nodes.new("ShaderNodeBackground")
    sky.inputs["Color"].default_value = (0.62, 0.80, 1.0, 1)
    sky.inputs["Strength"].default_value = 1.1
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(bg.outputs[0], mix.inputs[1])
    nt.links.new(sky.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], nt.nodes["World Output"].inputs["Surface"])

    # camera
    cam_data = bpy.data.cameras.new("cam")
    cam = bpy.data.objects.new("cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam_data.lens = 40
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_fstop = 0.9
    cam_data.dof.aperture_blades = 6
    objs["cam"] = cam
    objs["target"] = empty("target")
    con = cam.constraints.new("TRACK_TO")
    con.target = objs["target"]
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    cam_data.dof.focus_object = objs["target"]
    return objs


# ---------------------------------------------------------------- animation
def beats(T):
    b = {l["beat"]: l for l in T["lines"]}
    ev = T["events"]
    return b, ev


def shots(T):
    b, ev = beats(T)
    end = T["duration"]
    return [
        # t0, t1, cam from, cam to, target from, target to
        (0.0, b["speech"]["start"], (-1.5, -15.5, 9.5), (-0.8, -10.5, 5.2), (0, 1.2, 0.6), (0, 0.8, 0.9)),
        (b["speech"]["start"], ev["unveil"], (-2.6, -4.6, 1.5), (-2.3, -3.9, 1.35), (-1.2, 0.2, 0.75), (-1.1, 0.4, 0.8)),
        (ev["unveil"], b["wobble"]["start"], (0.3, -5.6, 1.6), (0.2, -4.6, 1.7), (0, 1.0, 1.5), (0, 1.0, 1.65)),
        (b["wobble"]["start"], ev["fall"] - 0.2, (-2.8, -3.2, 1.3), (-2.6, -3.0, 1.3), (-0.9, 0.6, 1.0), (-0.7, 0.8, 1.05)),
        (ev["fall"] - 0.2, end + 1, (2.4, -10.5, 4.8), (2.7, -9.4, 4.2), (3.0, 1.0, 0.9), (3.4, 0.9, 0.6)),
    ]


def pose(objs, T, t):
    b, ev = beats(T)
    # camera
    for (t0, t1, c0, c1, g0, g1) in shots(T):
        if t0 <= t < t1:
            x = smooth((t - t0) / max(0.01, t1 - t0)) * 0.6 + 0.4 * ((t - t0) / max(0.01, t1 - t0))
            cam_loc = vlerp(c0, c1, x)
            tgt = vlerp(g0, g1, x)
            break
    shake = 0.0
    if t > ev["crash"]:
        shake = 0.18 * math.exp(-4.0 * (t - ev["crash"]))
    if ev["fall"] + 0.4 < t < ev["crash"]:
        shake = 0.05
    cam_loc = cam_loc + Vector((math.sin(t * 57) * shake, 0, math.cos(t * 43) * shake))
    objs["cam"].location = cam_loc
    objs["target"].location = tgt

    # sheet flies off at the unveil
    s = objs["sheet"]
    u = clamp((t - ev["unveil"]) / 0.7)
    s.location = vlerp((0, 0.95, 1.85), (-3.5, 3.0, 6.5), ease_in(u) * 0.3 + 0.7 * smooth(u))
    s.rotation_euler = (u * 1.2, -u * 2.4, u * 3.0)
    s.scale = (1 + 0.3 * u, 1 + 0.3 * u, 1 - 0.4 * u)
    s.hide_render = u >= 1.0

    # duck: wobble during "Nobody panic", then tip onto the tower
    p = objs["duck_pivot"]
    rot = 0.0
    if b["wobble"]["start"] - 0.3 < t < ev["fall"]:
        k = (t - (b["wobble"]["start"] - 0.3)) / (ev["fall"] - b["wobble"]["start"] + 0.3)
        rot = math.sin(t * 22) * 0.06 * (0.3 + k) + 0.05 * k
    if t >= ev["fall"]:
        f = (t - ev["fall"])
        contact = 0.42
        if f < contact:
            rot = 0.05 + ease_in(f / contact) * math.radians(62)
        else:
            # rests against the tower as it goes, then lands on its side
            g = clamp((f - contact) / (ev["crash"] - ev["fall"] - contact))
            rot = math.radians(62) + ease_in(g) * math.radians(26)
            if t > ev["crash"]:
                rot = math.radians(88) + math.sin((t - ev["crash"]) * 18) * math.radians(4) * math.exp(-5 * (t - ev["crash"]))
    p.rotation_euler = (0, rot, 0)

    # tower topples once the duck hits it, lands at the crash
    tp = objs["tower_pivot"]
    tr = 0.0
    t_hit = ev["fall"] + 0.42
    if t >= t_hit:
        g = clamp((t - t_hit) / (ev["crash"] - t_hit))
        tr = ease_in(g) * math.radians(90)
        if t > ev["crash"]:
            tr = math.radians(90) - abs(math.sin((t - ev["crash"]) * 14)) * math.radians(6) * math.exp(-6 * (t - ev["crash"]))
    tp.rotation_euler = (0, tr, 0)

    # mayor: bounce while talking, jitter while panicking
    m = objs["mayor"]
    talking = any(l["speaker"] == "mayor" and l["start"] <= t <= l["end"] for l in T["lines"])
    hop = abs(math.sin(t * 13)) * 0.06 if talking else 0
    jitter = math.sin(t * 61) * 0.05 if b["wobble"]["start"] <= t <= ev["crash"] + 0.6 else 0
    m.location = (-1.25 + jitter, 0.25, hop)
    turn = smooth((t - ev["unveil"] - 0.2) / 0.4)
    m.rotation_euler = (0, 0, math.radians(-20) + turn * math.radians(-55) + (math.radians(60) * smooth((t - ev["crash"]) / 0.3)))
    if t > ev["crash"] + 0.2:  # mayor faints backwards
        fz = smooth((t - ev["crash"] - 0.8) / 0.4)
        m.rotation_euler.x = fz * math.radians(-80)

    # crowd: cheer at unveil, freeze at reveal, scatter after the crash
    for (o, base, face, ph) in objs["crowd"]:
        z = 0
        if ev["unveil"] - 0.3 < t < b["reveal"]["start"]:
            z = abs(math.sin(t * 9 + ph)) * 0.2
        if t > ev["crash"]:
            k = t - ev["crash"]
            jump = max(0, math.sin(min(k * 6, math.pi))) * 0.5
            run = smooth(k / 1.2) * 1.2
            away = (base - Vector((3.5, 1.0, 0))).normalized()
            o.location = base + away * run + Vector((0, 0, jump + abs(math.sin(k * 14 + ph)) * 0.08))
            o.rotation_euler = (0, 0, math.atan2(away.y, away.x) - math.pi / 2 + math.pi)
            continue
        o.location = base + Vector((0, 0, z))
        o.rotation_euler = (0, 0, face)

    # dust
    for (o, base, d, sc) in objs["dust"]:
        k = t - ev["crash"]
        if k < 0:
            o.scale = (0.001,) * 3
            continue
        g = clamp(k / 1.8)
        r = sc * (0.3 + 1.4 * math.sqrt(g)) * (1 - smooth((g - 0.6) / 0.4))
        o.scale = (max(r, 0.001),) * 3
        o.location = base + d * (1.6 * math.sqrt(g))


# ---------------------------------------------------------------- render
def setup_render(width, height, samples):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.04
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except TypeError:
        pass
    sc.cycles.max_bounces = 4
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 2
    sc.cycles.transmission_bounces = 2
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.render.use_persistent_data = True
    sc.render.resolution_x = width
    sc.render.resolution_y = height
    sc.render.resolution_percentage = 100
    sc.render.fps = FPS
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 92
    sc.view_settings.view_transform = "AgX"
    for look in ("AgX - Punchy", "Punchy", "AgX - Medium High Contrast"):
        try:
            sc.view_settings.look = look
            break
        except TypeError:
            continue


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--timings", default="build/timings.json")
    ap.add_argument("--out", default="build/frames")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--chunk", type=int, default=-1, help="chunk index (with --chunks)")
    ap.add_argument("--chunks", type=int, default=1)
    ap.add_argument("--width", type=int, default=540)
    ap.add_argument("--height", type=int, default=960)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--frames", default="", help="comma list of frames, overrides range")
    a = ap.parse_args(argv)
    T = json.load(open(a.timings))
    total = int(math.ceil(T["duration"] * FPS))
    if a.frames:
        frames = [int(x) for x in a.frames.split(",")]
    elif a.chunk >= 0:
        frames = list(range(a.chunk, total, a.chunks))  # interleaved so every chunk costs about the same
    else:
        frames = list(range(a.start, total if a.end < 0 else min(total, a.end + 1)))
    os.makedirs(a.out, exist_ok=True)
    objs = build(T)
    setup_render(a.width, a.height, a.samples)
    sc = bpy.context.scene
    t_all = time.time()
    for i, f in enumerate(frames):
        t0 = time.time()
        pose(objs, T, f / FPS)
        sc.frame_set(f)
        sc.render.filepath = os.path.join(a.out, "f%05d.jpg" % f)
        bpy.ops.render.render(write_still=True)
        print(f"frame {f} ({i+1}/{len(frames)}) {time.time()-t0:.1f}s", flush=True)
    print(f"RENDER_DONE frames={len(frames)} seconds={time.time()-t_all:.1f}", flush=True)


if __name__ == "__main__":
    main()
