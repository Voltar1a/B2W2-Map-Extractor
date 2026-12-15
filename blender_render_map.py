import bpy
import bmesh
import math
import json
import re
import sys
import traceback
from pathlib import Path
from mathutils import Vector


def render_scene(cfg: dict):
    # Reset scene for each map (persistent worker safe)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.filter_size = 0.0
    scene.render.film_transparent = True

    # Color management (standard sRGB output)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    if not scene.world:
        scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    bg_node = scene.world.node_tree.nodes.get("Background")
    if bg_node:
        bg_node.inputs["Color"].default_value = (0.95, 0.95, 0.95, 1.0)
        bg_node.inputs["Strength"].default_value = 0.60

    # Unshadowed directional sun light
    light_data = bpy.data.lights.new(name="SunLight", type="SUN")
    light_data.energy = 0.65
    light_data.use_shadow = False
    light_obj = bpy.data.objects.new(name="SunLight", object_data=light_data)
    scene.collection.objects.link(light_obj)
    light_obj.location = (0, -256.0, 600.0)
    light_obj.rotation_euler = (math.radians(45), math.radians(-15), math.radians(45))

    # Import terrain chunks
    terrain_objs = []
    mat_bmd_info: dict[bpy.types.Material, dict] = {}
    _mat_suffix_re = re.compile(r"\.\d{3}$")

    def _register_mat_lighting(new_mats, mat_lighting_dict: dict):
        if not mat_lighting_dict:
            return
        for m in new_mats:
            info = mat_lighting_dict.get(m.name)
            if info is None:
                base_name = _mat_suffix_re.sub("", m.name)
                info = mat_lighting_dict.get(base_name)
            if info is not None:
                mat_bmd_info[m] = info

    for chunk in cfg.get("chunks", []):
        glb_path = chunk["glb_path"]
        x_offset = chunk.get("x_offset", 0.0)
        y_offset = chunk.get("y_offset", 0.0)
        before_keys = set(bpy.data.objects.keys())
        before_mats = set(bpy.data.materials)
        bpy.ops.import_scene.gltf(filepath=str(glb_path))
        new_objs = [bpy.data.objects[k] for k in bpy.data.objects.keys() if k not in before_keys]
        new_mats = [m for m in bpy.data.materials if m not in before_mats]
        _register_mat_lighting(new_mats, chunk.get("mat_lighting", {}))
        for obj in new_objs:
            if obj.parent is None:
                obj.location.x += x_offset
                obj.location.y += y_offset
            if obj.type == "MESH":
                terrain_objs.append(obj)

    # Compute depsgraph for terrain height raycasting (before props/NPCs are added)
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    terrain_obj_set = set(terrain_objs)

    def sample_terrain_z(xw: float, yw: float, fallback_z: float, lift_within: float = 0.0, include_grass: bool = False, grass_only_kw: tuple[str, ...] | None = None) -> float:
        cur_z = 2000.0
        hits: list[float] = []
        skip_kw = ("sky", "cloud", "dummy", "icosphere", "air", "kumo", "sora", "fence", "saku") if include_grass else ("sky", "cloud", "dummy", "icosphere", "air", "kumo", "sora", "fence", "saku", "ue_grass", "kusa")
        for _ in range(16):
            hit, loc, norm, poly_idx, hit_obj, _mat = scene.ray_cast(
                depsgraph, Vector((xw, yw, cur_z)), Vector((0.0, 0.0, -1.0)), distance=cur_z + 2000.0
            )
            if not hit:
                break
            skip = (hit_obj is None) or (hit_obj not in terrain_obj_set)
            mname = ""
            if not skip:
                oname = hit_obj.name.lower()
                if any(k in oname for k in skip_kw):
                    skip = True
                elif hit_obj.type == "MESH" and hit_obj.data and 0 <= poly_idx < len(hit_obj.data.polygons):
                    midx = hit_obj.data.polygons[poly_idx].material_index
                    if 0 <= midx < len(hit_obj.data.materials) and hit_obj.data.materials[midx]:
                        mname = hit_obj.data.materials[midx].name.lower()
                        if any(k in mname for k in skip_kw):
                            skip = True
            if not skip and grass_only_kw is not None and not any(k in mname for k in grass_only_kw):
                skip = True
            if not skip and norm.z > 0.5:
                hits.append(float(loc.z))
            cur_z = float(loc.z) - 0.5
            if cur_z < -1999.0:
                break
        if not hits:
            return fallback_z
        if abs(fallback_z) < 1e-3:
            return max(hits)
        if lift_within > 0.0:
            near_above = [h for h in hits if 0.0 < (h - fallback_z) <= lift_within]
            if near_above:
                return max(near_above)
        return min(hits, key=lambda z: abs(z - fallback_z))

    # Import unique 3D props and instance them
    props_dir = Path(cfg.get("props_dir", ".")).resolve()
    prop_glb_map: dict[str, str] = cfg.get("prop_glb_map", {})
    prop_mat_lighting: dict[str, dict] = cfg.get("prop_mat_lighting", {})
    prop_templates: dict[int, list[bpy.types.Object]] = {}
    unique_pids = sorted({p["prop_id"] for p in cfg.get("props", [])})

    for pid in unique_pids:
        glb_file = prop_glb_map.get(str(pid))
        if glb_file and Path(glb_file).exists():
            glb_path = Path(glb_file)
        else:
            glb_files = list((props_dir / f"prop_{pid}_glb").glob("*.glb"))
            if not glb_files:
                continue
            glb_path = glb_files[0]
        before_keys = set(bpy.data.objects.keys())
        before_mats = set(bpy.data.materials)
        bpy.ops.import_scene.gltf(filepath=str(glb_path))
        imported = [bpy.data.objects[k] for k in bpy.data.objects.keys() if k not in before_keys]
        new_mats = [m for m in bpy.data.materials if m not in before_mats]
        _register_mat_lighting(new_mats, prop_mat_lighting.get(str(pid), {}))
        for obj in imported:
            # Fix apicula scale bug on Nimbasa Ferris Wheel rim/spokes (1/27 scale)
            if obj.type == "MESH" and "fwheel" in obj.name.lower() and obj.data:
                wheel_mat_idxs = {
                    mi for mi, m in enumerate(obj.data.materials)
                    if m and m.name.lower() in ("wheel_a", "wheel_c")
                }
                if wheel_mat_idxs:
                    w_vidxs = {
                        vi for p in obj.data.polygons
                        if p.material_index in wheel_mat_idxs
                        for vi in p.vertices
                    }
                    # Remove pCylinder1 bone weight from wheel rim/spokes and rescale to match gondolas
                    for vi in w_vidxs:
                        v = obj.data.vertices[vi]
                        v.co.x *= 26.5
                        v.co.y *= 4.0
                        v.co.z = (v.co.z - 5.0) * 26.5 + 125.0
                    if "pCylinder1" in obj.vertex_groups:
                        vg = obj.vertex_groups["pCylinder1"]
                        vg.remove(list(w_vidxs))
                    obj.data.update()
            # Strength boulder is 2x2 anchored SW; shift X +8 to center on [tx, tx+1]
            if obj.type == "MESH" and "bigrock" in obj.name.lower() and obj.data:
                for v in obj.data.vertices:
                    v.co.x += 8.0
                obj.data.update()
            if obj.name in scene.collection.objects:
                scene.collection.objects.unlink(obj)
        prop_templates[pid] = imported

    def instance_hierarchy(template_objs: list[bpy.types.Object], loc_x: float, loc_y: float, loc_z: float, yaw: float):
        clone_map = {}
        for orig in template_objs:
            dup = orig.copy()
            clone_map[orig] = dup
            scene.collection.objects.link(dup)
        for orig, dup in clone_map.items():
            for mod in dup.modifiers:
                if mod.type == "ARMATURE" and mod.object in clone_map:
                    mod.object = clone_map[mod.object]
            if orig.parent in clone_map:
                dup.parent = clone_map[orig.parent]
                dup.matrix_parent_inverse = orig.matrix_parent_inverse.copy()
            else:
                dup.location.x = loc_x
                dup.location.y = loc_y
                dup.location.z = loc_z
                dup.rotation_mode = "XYZ"
                dup.rotation_euler.z += yaw

    for prop in cfg.get("props", []):
        pid = prop["prop_id"]
        if pid not in prop_templates:
            continue
        px = prop["x"] + prop.get("chunk_x_offset", 0.0)
        py = prop["z"] + prop.get("chunk_y_offset", 0.0)
        pz = prop["y"]
        angle = prop["rot"] * (2.0 * math.pi) / 65536.0
        instance_hierarchy(prop_templates[pid], px, py, pz, angle)

    # Set up DS shading, alpha clip, and nearest-neighbor textures
    season_name = cfg.get("season", "spring").lower()
    has_seasonal_area = bool(cfg.get("has_seasonal_area", False))

    for obj in bpy.data.objects:
        obj_name_lower = obj.name.lower()
        if any(k in obj_name_lower for k in ("sky", "cloud", "dummy", "icosphere")):
            obj.hide_render = True

    img_semi_alpha_cache: dict[str, bool] = {}

    def _mat_has_semi_alpha(mat: bpy.types.Material) -> bool:
        imgs = [n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
        if not imgs:
            return True
        for img in imgs:
            cached = img_semi_alpha_cache.get(img.name)
            if cached is None:
                px = img.pixels
                cached = any(0.02 < a < 0.98 for a in px[3::4]) if len(px) >= 4 else False
                img_semi_alpha_cache[img.name] = cached
            if cached:
                return True
        return False

    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        mat_name_lower = mat.name.lower()

        is_night_light = any(
            k in mat_name_lower
            for k in ("sui01", "hikari", "slamp03", "slampkg", "c3_line", "gra_w", "w_gra", "c13_ho02b", "light", "lighit", "_ray")
        ) or (mat.blend_method == "BLEND" and mat_name_lower.endswith("_l"))
        is_window_mat = ("h_mado" in mat_name_lower)
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image:
                node.interpolation = "Closest"
                img_lower = node.image.name.lower()
                if (
                    ("sui01" in img_lower)
                    or ("hikari" in img_lower)
                    or ("slamp03" in img_lower)
                    or ("slampkg" in img_lower)
                    or ("sky" in img_lower)
                    or ("c3_line" in img_lower)
                    or ("gra_w" in img_lower)
                    or ("w_gra" in img_lower)
                    or ("light" in img_lower)
                    or ("lighit" in img_lower)
                    or (mat.blend_method == "BLEND" and img_lower.endswith("_l.png"))
                ):
                    is_night_light = True
                if "h_mado" in img_lower:
                    is_window_mat = True

        if is_window_mat and not cfg.get("field_light"):
            # Fallback daytime unlit windows only when DS FieldLight data is unavailable
            for node in mat.node_tree.nodes:
                if node.type == "EMISSION":
                    node.inputs["Strength"].default_value = 0.28
                    if node.inputs["Color"].is_linked:
                        orig_sock = node.inputs["Color"].links[0].from_socket
                        mat.node_tree.links.remove(node.inputs["Color"].links[0])
                        tint = mat.node_tree.nodes.new("ShaderNodeMix")
                        tint.data_type = "RGBA"
                        tint.blend_type = "MULTIPLY"
                        tint.inputs["Factor"].default_value = 1.0
                        tint.inputs[7].default_value = (0.55, 0.70, 0.90, 1.0)
                        mat.node_tree.links.new(orig_sock, tint.inputs[6])
                        mat.node_tree.links.new(tint.outputs[2], node.inputs["Color"])
            continue

        is_seasonal_snow = has_seasonal_area and ("yuki" in mat_name_lower and season_name != "winter")
        is_seasonal_leaves = has_seasonal_area and (any(k in mat_name_lower for k in ("ochiba", "_ha01")) and season_name != "autumn")
        is_seasonal_flower = has_seasonal_area and ("hana" in mat_name_lower and season_name == "winter")
        is_invisible_vol = any(k in mat_name_lower for k in ("dummy", "sky", "cloud")) or mat_name_lower == "air" or mat_name_lower.startswith("air_") or "_air" in mat_name_lower

        if is_night_light or is_seasonal_snow or is_seasonal_leaves or is_seasonal_flower or is_invisible_vol:
            mat.node_tree.nodes.clear()
            transp = mat.node_tree.nodes.new("ShaderNodeBsdfTransparent")
            output = mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
            mat.node_tree.links.new(transp.outputs["BSDF"], output.inputs["Surface"])
            mat.blend_method = "BLEND"
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "DITHERED"
            continue

        if mat.blend_method == "HASHED":
            mat.blend_method = "CLIP"
            mat.alpha_threshold = 0.5
        elif "kage" in mat_name_lower or "ki02c" in mat_name_lower:
            mat.blend_method = "BLEND"
        elif mat.blend_method == "BLEND" and not _mat_has_semi_alpha(mat):
            mat.blend_method = "CLIP"
            mat.alpha_threshold = 0.5
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "DITHERED"

    # Apply DS per-material FieldLight + MAT0 lighting (sRGB -> linear via gamma 2.2)
    field_light = cfg.get("field_light")
    if field_light and field_light.get("lights"):
        # Detect baked vertex colors (COLOR_0 < 0.98) so they keep DS vertex shading
        baked_vc_mats: set[bpy.types.Material] = set()
        for obj in scene.collection.objects:
            if obj.type != "MESH" or obj.hide_render or not obj.data:
                continue
            ca = obj.data.color_attributes
            if not ca or len(ca[0].data) == 0:
                continue
            vc_data = ca[0].data
            domain = ca[0].domain
            mats = obj.data.materials
            for poly in obj.data.polygons:
                midx = poly.material_index
                if not (0 <= midx < len(mats)) or mats[midx] is None or mats[midx] in baked_vc_mats:
                    continue
                if domain == "CORNER":
                    for li in poly.loop_indices:
                        c = vc_data[li].color
                        if c[0] < 0.98 or c[1] < 0.98 or c[2] < 0.98:
                            baked_vc_mats.add(mats[midx])
                            break
                elif domain == "POINT":
                    for vi in poly.vertices:
                        c = vc_data[vi].color
                        if c[0] < 0.98 or c[1] < 0.98 or c[2] < 0.98:
                            baked_vc_mats.add(mats[midx])
                            break

        fl_lights = field_light["lights"]
        fl_diff = field_light["diff"]
        fl_amb = field_light["amb"]
        fl_emi = field_light["emi"]

        for mat, m_info in mat_bmd_info.items():
            if not mat.use_nodes or not mat.node_tree:
                continue
            if mat in baked_vc_mats:
                continue
            ml = mat.name.lower()
            if any(k in ml for k in ("kage", "shadow")):
                continue
            light_mask = int(m_info.get("light_mask", 0))
            if light_mask == 0:
                continue
            nt = mat.node_tree
            emiss_nodes = [n for n in nt.nodes if n.type == "EMISSION"]
            if not emiss_nodes:
                continue
            em = emiss_nodes[0]
            col_in = em.inputs["Color"]
            if not col_in.is_linked:
                continue

            flag = int(m_info.get("flag", 0x1FCE))
            diff = m_info["diff"] if (flag & 0x0040) else fl_diff
            amb = m_info["amb"] if (flag & 0x0080) else fl_amb
            emi = m_info["emi"] if (flag & 0x0400) else fl_emi

            active = [
                fl_lights[i]
                for i in range(min(4, len(fl_lights)))
                if (light_mask & (1 << i)) and fl_lights[i].get("enabled", False)
            ]

            base_rgb = [
                emi[c] + sum(amb[c] * L["color"][c] for L in active)
                for c in range(3)
            ]
            # If base alone already saturates >= 1.0 on all channels (e.g. emi=(1,1,1)), skip nodes
            if base_rgb[0] >= 0.999 and base_rgb[1] >= 0.999 and base_rgb[2] >= 0.999:
                continue

            orig_socket = col_in.links[0].from_socket
            nt.links.remove(col_in.links[0])

            geom = None
            acc_socket = None
            base_node = nt.nodes.new("ShaderNodeCombineXYZ")
            base_node.inputs["X"].default_value = base_rgb[0]
            base_node.inputs["Y"].default_value = base_rgb[1]
            base_node.inputs["Z"].default_value = base_rgb[2]
            acc_socket = base_node.outputs["Vector"]

            for L in active:
                scale_rgb = [diff[c] * L["color"][c] for c in range(3)]
                if max(scale_rgb) < 1e-4:
                    continue
                if geom is None:
                    geom = nt.nodes.new("ShaderNodeNewGeometry")
                ldir = L["dir_bl"]
                dot = nt.nodes.new("ShaderNodeVectorMath")
                dot.operation = "DOT_PRODUCT"
                # DS diffuse = max(0, -dot(N, L_dir)) = max(0, dot(N, -L_dir))
                dot.inputs[1].default_value = (-ldir[0], -ldir[1], -ldir[2])
                nt.links.new(geom.outputs["Normal"], dot.inputs[0])

                clamp_d = nt.nodes.new("ShaderNodeMath")
                clamp_d.operation = "MAXIMUM"
                clamp_d.inputs[1].default_value = 0.0
                nt.links.new(dot.outputs["Value"], clamp_d.inputs[0])

                scale_v = nt.nodes.new("ShaderNodeVectorMath")
                scale_v.operation = "SCALE"
                scale_v.inputs[0].default_value = (scale_rgb[0], scale_rgb[1], scale_rgb[2])
                nt.links.new(clamp_d.outputs["Value"], scale_v.inputs["Scale"])

                add_v = nt.nodes.new("ShaderNodeVectorMath")
                add_v.operation = "ADD"
                nt.links.new(acc_socket, add_v.inputs[0])
                nt.links.new(scale_v.outputs["Vector"], add_v.inputs[1])
                acc_socket = add_v.outputs["Vector"]

            # Clamp light_srgb to [0, 1] per channel
            clamp_hi = nt.nodes.new("ShaderNodeVectorMath")
            clamp_hi.operation = "MINIMUM"
            clamp_hi.inputs[1].default_value = (1.0, 1.0, 1.0)
            nt.links.new(acc_socket, clamp_hi.inputs[0])

            clamp_lo = nt.nodes.new("ShaderNodeVectorMath")
            clamp_lo.operation = "MAXIMUM"
            clamp_lo.inputs[1].default_value = (0.0, 0.0, 0.0)
            nt.links.new(clamp_hi.outputs["Vector"], clamp_lo.inputs[0])

            # Convert DS sRGB light multiplier -> Blender linear space (pow 2.2)
            gamma = nt.nodes.new("ShaderNodeGamma")
            gamma.inputs["Gamma"].default_value = 2.2
            nt.links.new(clamp_lo.outputs["Vector"], gamma.inputs["Color"])

            mix_rgb = nt.nodes.new("ShaderNodeMix")
            mix_rgb.data_type = "RGBA"
            mix_rgb.blend_type = "MULTIPLY"
            mix_rgb.inputs["Factor"].default_value = 1.0
            nt.links.new(orig_socket, mix_rgb.inputs[6])
            nt.links.new(gamma.outputs["Color"], mix_rgb.inputs[7])
            nt.links.new(mix_rgb.outputs[2], col_in)

    # Orthographic camera setup
    theta = math.radians(cfg.get("pitch_deg", 36.0))
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)

    cam_data = bpy.data.cameras.new("TopDownCam")
    cam_data.type = "ORTHO"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.ortho_scale = cfg.get("ortho_scale", 512.0)
    cam_data.clip_start = 1.0
    cam_data.clip_end = 6000.0
    cam_obj = bpy.data.objects.new("TopDownCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    cam_center_x = cfg.get("cam_center_x", 0.0)
    cam_center_y = cfg.get("cam_center_y", 0.0)

    # Auto-fit ortho camera to mesh bounds for pure NG mega meshes (mainly just for Castelia)
    if cfg.get("auto_fit_bounds"):
        bpy.context.view_layer.update()
        # Exclude outer ocean planes and hidden fog/beam curtains so Castelia hub frames tightly around the piers
        skip_fit_kw = ("umi", "sea", "water", "mizu", "ocean", "w_gra", "gra_w", "c3_line", "sky", "cloud", "dummy")
        min_x = min_y = float("inf")
        max_x = max_y = float("-inf")
        for obj in scene.collection.objects:
            if obj.type != "MESH" or obj.hide_render or not obj.data:
                continue
            mats = obj.data.materials
            for poly in obj.data.polygons:
                midx = poly.material_index
                if 0 <= midx < len(mats) and mats[midx]:
                    mname = mats[midx].name.lower()
                    if any(k in mname for k in skip_fit_kw):
                        continue
                for vi in poly.vertices:
                    wc = obj.matrix_world @ obj.data.vertices[vi].co
                    if wc.x < min_x: min_x = wc.x
                    if wc.x > max_x: max_x = wc.x
                    if wc.y < min_y: min_y = wc.y
                    if wc.y > max_y: max_y = wc.y
        if max_x > min_x and max_y > min_y:
            span_x = (max_x - min_x) + 32.0
            span_y = (max_y - min_y) * cos_t + 32.0
            cam_center_x = (min_x + max_x) * 0.5
            cam_center_y = (min_y + max_y) * 0.5
            cam_data.ortho_scale = max(span_x, 512.0)
            cfg["resolution_x"] = min(1200, max(512, int(round(span_x * 0.9))))
            cfg["resolution_y"] = min(1200, max(512, int(round(span_y * (cfg["resolution_x"] / span_x)))))

    z_cam = 2500.0
    y_cam = cam_center_y - z_cam * (sin_t / cos_t) if cos_t > 1e-4 else cam_center_y
    cam_obj.location = (cam_center_x, y_cam, z_cam)
    cam_obj.rotation_euler = (theta, 0, 0)

    # Ground shadows and billboard actors
    shadow_mat = bpy.data.materials.new(name="Mat_ActorShadow")
    shadow_mat.use_nodes = True
    s_nodes = shadow_mat.node_tree.nodes
    s_nodes.clear()
    s_bsdf = s_nodes.new("ShaderNodeBsdfPrincipled")
    s_out = s_nodes.new("ShaderNodeOutputMaterial")
    shadow_mat.node_tree.links.new(s_bsdf.outputs["BSDF"], s_out.inputs["Surface"])
    s_bsdf.inputs["Base Color"].default_value = (0.04, 0.05, 0.07, 1.0)
    s_bsdf.inputs["Alpha"].default_value = 0.42
    if "Specular IOR Level" in s_bsdf.inputs:
        s_bsdf.inputs["Specular IOR Level"].default_value = 0.0
    elif "Specular" in s_bsdf.inputs:
        s_bsdf.inputs["Specular"].default_value = 0.0
    if "Roughness" in s_bsdf.inputs:
        s_bsdf.inputs["Roughness"].default_value = 1.0
    shadow_mat.blend_method = "BLEND"

    shadow_mesh_cache: dict[bool, bpy.types.Mesh] = {}

    def get_shadow_mesh(is_item: bool) -> bpy.types.Mesh:
        if is_item in shadow_mesh_cache:
            return shadow_mesh_cache[is_item]
        s_mesh = bpy.data.meshes.new(f"ShadowMesh_{'item' if is_item else 'npc'}")
        s_bm = bmesh.new()
        rx, ry = (3.5, 1.8) if is_item else (7.0, 4.5)
        center = s_bm.verts.new((0, 0, 0))
        n_seg = 16
        verts = [
            s_bm.verts.new((rx * math.cos(i * 2 * math.pi / n_seg), ry * math.sin(i * 2 * math.pi / n_seg), 0))
            for i in range(n_seg)
        ]
        for i in range(n_seg):
            s_bm.faces.new((center, verts[i], verts[(i + 1) % n_seg]))
        s_bm.to_mesh(s_mesh)
        s_bm.free()
        s_mesh.materials.append(shadow_mat)
        shadow_mesh_cache[is_item] = s_mesh
        return s_mesh

    sprite_mat_cache: dict[str, tuple[bpy.types.Material, float, float, float, float]] = {}

    def get_sprite_material(image_path: str, is_item: bool = False) -> tuple[bpy.types.Material, float, float, float, float]:
        cache_key = f"{image_path}|{'item' if is_item else 'npc'}"
        if cache_key in sprite_mat_cache:
            return sprite_mat_cache[cache_key]
        tex_img = bpy.data.images.load(image_path)
        spr_w = float(tex_img.size[0]) if tex_img.size[0] > 0 else 32.0
        spr_h = float(tex_img.size[1]) if tex_img.size[1] > 0 else 32.0
        v_bot, v_top = 0.0, 1.0
        if is_item and tex_img.size[0] > 0 and tex_img.size[1] > 0:
            iw, ih = int(tex_img.size[0]), int(tex_img.size[1])
            px = tex_img.pixels[:]
            # Blender image pixels are bottom-to-top (row 0 = v=0)
            opaque_rows = [r for r in range(ih) if any(px[(r * iw + c) * 4 + 3] > 0.5 for c in range(iw))]
            if opaque_rows:
                v_bot = opaque_rows[0] / float(ih)
                v_top = (opaque_rows[-1] + 1) / float(ih)

        mat = bpy.data.materials.new(name=f"Mat_Spr_{Path(image_path).stem}")
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        nodes.clear()
        tex_node = nodes.new("ShaderNodeTexImage")
        tex_node.image = tex_img
        tex_node.interpolation = "Closest"

        emiss = nodes.new("ShaderNodeEmission")
        emiss.inputs["Strength"].default_value = 1.0 if is_item else 0.92
        transp = nodes.new("ShaderNodeBsdfTransparent")
        mix = nodes.new("ShaderNodeMixShader")
        out = nodes.new("ShaderNodeOutputMaterial")
        mat.node_tree.links.new(tex_node.outputs["Color"], emiss.inputs["Color"])
        mat.node_tree.links.new(tex_node.outputs["Alpha"], mix.inputs["Fac"])
        mat.node_tree.links.new(transp.outputs["BSDF"], mix.inputs[1])
        mat.node_tree.links.new(emiss.outputs["Emission"], mix.inputs[2])
        mat.node_tree.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        mat.blend_method = "CLIP"
        mat.alpha_threshold = 0.5
        if hasattr(mat, "shadow_method"):
            mat.shadow_method = "NONE"

        sprite_mat_cache[cache_key] = (mat, spr_w, spr_h, v_bot, v_top)
        return sprite_mat_cache[cache_key]

    def create_actor(npc: dict, depth_bias: int):
        spr_path = npc.get("sprite_path", "")
        if not spr_path or not Path(spr_path).exists():
            return
        xw = npc["world_x"]
        yw = npc["world_y"]
        is_item = bool(npc.get("is_item", False))
        zw = npc["world_z"]
        if npc.get("has_explicit_y", False):
            # Lift actors/items buried slightly under leaf piles/snow onto the visible surface without snapping down off props
            lifted_z = sample_terrain_z(xw, yw, zw, lift_within=14.0, include_grass=False)
            if 0.0 < (lifted_z - zw) <= 14.0:
                zw = lifted_z
        else:
            zw = sample_terrain_z(xw, yw, zw, lift_within=14.0, include_grass=False)
        if is_item:
            # Items in tall grass nestle inside the top grass plane without UV clipping
            grass_z = sample_terrain_z(xw, yw, zw, lift_within=14.0, include_grass=True)
            if 0.0 < (grass_z - zw) <= 14.0:
                zw = max(zw, grass_z - 6.8)
        else:
            grass_z = zw
        s_obj = bpy.data.objects.new(
            f"Shadow_{npc['index']}_M{npc['model']}", get_shadow_mesh(is_item)
        )
        scene.collection.objects.link(s_obj)
        s_cam_bias = 0.5 if is_item else 0.6
        shadow_y_offset = (0.5 / cos_t) if is_item else (2.0 / cos_t)
        s_obj.location = (xw, yw + shadow_y_offset - s_cam_bias * sin_t, zw + 0.06 + s_cam_bias * cos_t)
        s_obj.visible_shadow = False

        mat, spr_w, spr_h, v_bot, v_top = get_sprite_material(spr_path, is_item=is_item)
        if is_item and v_bot > 0.15:
            # Sprites with large bottom padding (e.g. model 216) float north; shift down by v_bot and compensate zw in tall grass
            z_off = -v_bot * spr_h
            if 0.0 < (grass_z - zw) <= 14.0:
                zw = max(zw, grass_z - 2.2)
        else:
            z_off = 0.0
        mesh = bpy.data.meshes.new(f"NPC_{npc['index']}_M{npc['model']}")
        bm = bmesh.new()
        if sin_t < 0.17:
            v0 = bm.verts.new((-spr_w / 2.0, -spr_h / 2.0, 0.0))
            v1 = bm.verts.new((+spr_w / 2.0, -spr_h / 2.0, 0.0))
            v2 = bm.verts.new((+spr_w / 2.0, +spr_h / 2.0, 0.0))
            v3 = bm.verts.new((-spr_w / 2.0, +spr_h / 2.0, 0.0))
        elif is_item:
            # Camera-facing billboard so item balls keep DS Z height
            v0 = bm.verts.new((-spr_w / 2.0, 0.0, z_off))
            v1 = bm.verts.new((+spr_w / 2.0, 0.0, z_off))
            v2 = bm.verts.new((+spr_w / 2.0, 0.0, spr_h + z_off))
            v3 = bm.verts.new((-spr_w / 2.0, 0.0, spr_h + z_off))
        else:
            h = spr_h / sin_t
            v0 = bm.verts.new((-spr_w / 2.0, 0.0, 0.0))
            v1 = bm.verts.new((+spr_w / 2.0, 0.0, 0.0))
            v2 = bm.verts.new((+spr_w / 2.0, 0.0, h))
            v3 = bm.verts.new((-spr_w / 2.0, 0.0, h))
        face = bm.faces.new((v0, v1, v2, v3))
        uv_layer = bm.loops.layers.uv.new()
        face.loops[0][uv_layer].uv = (0.0, 0.0)
        face.loops[1][uv_layer].uv = (1.0, 0.0)
        face.loops[2][uv_layer].uv = (1.0, 1.0)
        face.loops[3][uv_layer].uv = (0.0, 1.0)
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mat)

        obj = bpy.data.objects.new(f"NPC_{npc['index']}_M{npc['model']}", mesh)
        scene.collection.objects.link(obj)
        obj.visible_shadow = False

        cam_bias = 0.6
        obj_y = yw - depth_bias * 0.005 - cam_bias * sin_t
        obj_z = (zw + 0.05 + cam_bias * cos_t) if is_item else (zw + 0.05 + cam_bias * cos_t)
        obj.location = (xw, obj_y, obj_z)
        obj.rotation_euler = (-(math.pi / 2.0 - theta), 0, 0) if (is_item and sin_t >= 0.17) else (0, 0, 0)

    npcs_sorted = sorted(cfg.get("npcs", []), key=lambda n: (-n["world_y"], n["world_x"]))
    for idx, npc in enumerate(npcs_sorted):
        create_actor(npc, depth_bias=idx)

    # Render frame
    scene.render.resolution_x = cfg.get("resolution_x", 512)
    scene.render.resolution_y = cfg.get("resolution_y", 512)
    out_png = Path(cfg["output_png"]).resolve()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)


def main():
    argv = sys.argv
    custom_args = argv[argv.index("--") + 1 :] if "--" in argv else []

    if "--worker" in custom_args:
        # Persistent worker mode, read one config JSON path per line from stdin
        sys.stdout.write("WORKER_READY\n")
        sys.stdout.flush()
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line or line == "QUIT":
                break
            try:
                with open(line, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                render_scene(cfg)
                sys.stdout.write("DONE_OK\n")
                sys.stdout.flush()
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}".replace("\n", " ")
                sys.stderr.write(traceback.format_exc())
                sys.stderr.flush()
                sys.stdout.write(f"DONE_ERR {err_msg}\n")
                sys.stdout.flush()
        return

    config_path = None
    for i, arg in enumerate(custom_args):
        if arg in ("--config", "-c") and i + 1 < len(custom_args):
            config_path = custom_args[i + 1]

    if not config_path or not Path(config_path).exists():
        raise RuntimeError(f"Config path missing or invalid: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    render_scene(cfg)
    print(f"Successfully rendered map to {Path(cfg['output_png']).resolve()}")


if __name__ == "__main__":
    main()
