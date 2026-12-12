"""Camera-relative lighting for the companion volume and its annotations."""
from types import MethodType
import numpy as np

from vispy.visuals.markers import MarkersVisual, _SPHERICAL_LIGHTING
from vispy.visuals.shaders import Function

_LAMPS = """
    vec3 whiteLamp = normalize(eyeDir + 0.45 * screenUp);
    vec3 greenLamp = normalize(0.35 * eyeDir + screenRight);
    vec3 redLamp = normalize(0.35 * eyeDir - screenRight);
"""

_FRAME = """
    vec3 eyeDir = -view_ray;
    vec3 screenRight = normalize(dFdx(nearpos));
    vec3 screenUp = normalize(dFdy(nearpos));
""" + _LAMPS

_SHADE = """
    vec3 delta = 1.0 / u_shape;
    vec3 normal = vec3(
        $get_data(POS + vec3(delta.x,0,0)).r - $get_data(POS - vec3(delta.x,0,0)).r,
        $get_data(POS + vec3(0,delta.y,0)).r - $get_data(POS - vec3(0,delta.y,0)).r,
        $get_data(POS + vec3(0,0,delta.z)).r - $get_data(POS - vec3(0,0,delta.z)).r);
    if (length(normal) > 0.0001) {
        normal = normalize(normal);
        if (dot(normal,eyeDir) < 0.0) normal = -normal;
"""
_MATERIAL = """
        float shine = pow(max(dot(normal,normalize(whiteLamp+eyeDir)),0.0),32.0);
        color.rgb = color.rgb * (0.60 + 0.44 * max(dot(normal,whiteLamp),0.0))
                  + vec3(0.27 * shine)
                  + vec3(0.085,0.015,0.012) * max(dot(normal,redLamp),0.0)
                  + vec3(0.012,0.085,0.018) * max(dot(normal,greenLamp),0.0);
"""
_SHADE += _MATERIAL + "\n}"


def install_marker_lighting(markers):
    _, signature, depth_body = _SPHERICAL_LIGHTING.partition("void write_depth(")
    if not signature:
        raise RuntimeError("VisPy spherical shader is incompatible with path lighting.")
    source = """
        vec4 apply_lighting(vec2 pointcoord, vec4 color) {
            vec2 xy = clamp((pointcoord * 2.0 - 1.0) * v_alias_ratio, -1.0, 1.0);
            // Instanced quads and GL_POINTS may use opposite texture Y conventions.
            xy *= vec2(sign(dFdx(pointcoord.x)), sign(dFdy(pointcoord.y)));
            vec3 normal = normalize(vec3(xy, sqrt(max(0.0, 1.0-dot(xy,xy)))));
            vec3 eyeDir = vec3(0,0,1);
            vec3 screenRight = vec3(1,0,0);
            vec3 screenUp = vec3(0,1,0);
    """ + _LAMPS + _MATERIAL + """
            return vec4(color.rgb, color.a * u_alpha);
        }
    """ + signature + depth_body
    # Napari resets spherical shading on every point/color update, including
    # camera-driven depth changes. Customize only this annotation's setup.
    def setup(visual, spherical):
        if spherical:
            visual.shared_program.frag["lighting_functions"] = source
        else:
            MarkersVisual._setup_lighting_functions(visual, False)

    markers._setup_lighting_functions = MethodType(setup, markers)
    setup(markers, markers.spherical)
    markers.update()


def _mask_region(mask, scale):
    texture, origin, step = mask
    vec = lambda values: "vec3(" + ",".join(f"{float(v):.9f}" for v in values) + ")"
    region = Function(f"""
        float mask_contains(vec3 loc, vec3 shape) {{
            vec3 native = (loc * shape - vec3(0.5)) * {vec(scale[::-1])};
            vec3 size = {vec(texture.shape[:3][::-1])};
            vec3 uvw = ((native - {vec(origin[::-1])}) / {vec(np.broadcast_to(step,(3,))[::-1])} + vec3(0.5)) / size;
            if (any(lessThan(uvw, vec3(0.0))) || any(greaterThanEqual(uvw, vec3(1.0)))) return 0.0;
            return texture3D($mask, uvw).r;
        }}
    """)
    region["mask"] = texture
    return region


_JUNCTION_RGB = """mix(mix(vec3(0.61, 0.43, 0.59), vec3(0.95, 0.92, 0.80),
    smoothstep(0.03, 0.36, color.a)), vec3(0.99, 0.99, 0.98), smoothstep(0.36, 0.82, color.a))"""
_TILLER_RGB = """mix(mix(vec3(0.57, 0.53, 0.08), vec3(0.23, 0.64, 0.17),
    smoothstep(0.08, 0.55, color.a)), vec3(0.07, 0.45, 0.59), smoothstep(0.55, 0.95, color.a))"""


def install_lighting(node, *, methods=None, zone=None, grain=None, junction=None, stake=None, brush=None,
                     brush_fade=None, transition=None, scale=(1, 1, 1)):
    # Keep the library's ray casting / first-hit refinement and depth output.
    methods = (node._rendering_methods if methods is None else methods).copy()
    for mode, sample in (("iso", "iloc"), ("translucent", "loc")):
        snippet = methods[mode].copy()
        loop = snippet["in_loop"]
        if mode == "iso":
            old = "color = calculateColor(color, iloc, dstep);"
            output = next((s for s in ("gl_FragColor = applyColormap(color.r);",
                                       "gl_FragColor = applyColormap(color);") if s in loop), None)
            new = output.replace("gl_FragColor", "color") if output else None
        else:
            old = next((s for s in ("color = applyColormap(val);", "color = applyColormap(color);")
                        if s in loop), None)
            output = None
            new = old
            if brush is not None and new is not None:
                new += "\nvec3 originalAtlasRGB = color.rgb;"
        if old is None or old not in loop or new is None:
            raise RuntimeError(f"VisPy shader is incompatible with {mode} lighting.")
        if output:
            loop = loop.replace(output, "gl_FragColor = color;")
        if mode == "translucent" and stake is not None:
            new += """
                bool onStake = color.a > 0.0 && $stake_contains(loc, u_shape) > 0.5;
                if (onStake) {
                    vec3 darkGray = vec3(0.25, 0.24, 0.22);
                    vec3 lightGray = vec3(0.86, 0.85, 0.81);
                    color.rgb = mix(darkGray, lightGray, smoothstep(0.0, 0.9, color.a));
                } else {
            """
        if mode == "translucent" and grain is not None:
            new += """
                if (color.a > 0.0 && $grain_contains(loc, u_shape) > 0.5) {
                    vec3 brown = vec3(0.55, 0.36, 0.24);
                    vec3 yellow = vec3(0.85, 0.77, 0.43);
                    color.rgb = mix(brown, yellow, smoothstep(0.10, 0.90, color.a));
                }
            """
        if mode == "translucent" and (zone is not None or junction is not None or brush is not None):
            if grain is not None:
                new += "else"
            new += " {"
        if mode == "translucent" and junction is not None:
            new += """
                if (color.a > 0.0) {
                    float junctionRamp = clamp($junction_contains(loc, u_shape), 0.0, 1.0);
                    float junctionBlend = mix(junctionRamp, smoothstep(0.0, 1.0, junctionRamp), 0.5);
                    if (junctionBlend > 0.0) {
                        vec3 junctionColor = %s;
                        color.rgb = mix(color.rgb, junctionColor, junctionBlend);
                    }
                }
            """ % _JUNCTION_RGB
        if mode == "translucent" and zone is not None:
            point, direction, blend_width = zone
            vec = lambda values: "vec3(" + ",".join(f"{float(v):.9f}" for v in values) + ")"
            new += f"""
                float shootDistance = dot((loc * u_shape - vec3(0.5)) * {vec(scale[::-1])}
                                          - {vec(point[::-1])}, {vec(direction[::-1])});
                float shootBlend = smoothstep(-{blend_width:.9f}, 0.0, shootDistance);
                if (shootBlend > 0.0 && color.a > 0.0) {{
                    vec3 shootColor = {_TILLER_RGB};
                    color.rgb = mix(color.rgb, shootColor, shootBlend);
                }}
            """
        if mode == "translucent" and brush is not None:
            new += """
                float tissueClass = $brush_contains(loc, u_shape) * 255.0;
                if (color.a > 0.0 && tissueClass > 0.5) {
                    if (tissueClass < 2.5) color.rgb = mix(originalAtlasRGB,
                        mix(%s, %s, %s), %s);
                    else if (tissueClass < 3.5) color.rgb = mix(vec3(0.55,0.36,0.24),
                        vec3(0.85,0.77,0.43), smoothstep(0.10,0.90,color.a));
                    else color.rgb = originalAtlasRGB;
                }
            """ % (_JUNCTION_RGB, _TILLER_RGB,
                   "$transition_mix(loc, u_shape)" if transition else "(tissueClass < 1.5 ? 0.0 : 1.0)",
                   "$root_edge_weight(loc, u_shape)" if brush_fade else "1.0")
        if mode == "translucent" and (zone is not None or junction is not None or brush is not None):
            new += "}"
        if mode == "translucent" and stake is not None:
            new += "}"
        shade = _SHADE.replace("POS",sample)
        if mode == "translucent" and stake is not None:
            # Keep CT relief on bamboo without the red/green side-light tints.
            shade = shade.replace(_MATERIAL, """
                if (onStake) {
                    float shine = pow(max(dot(normal,normalize(whiteLamp+eyeDir)),0.0),32.0);
                    color.rgb = color.rgb * (0.60 + 0.44 * max(dot(normal,whiteLamp),0.0))
                              + vec3(0.27 * shine);
                } else {
            """ + _MATERIAL + "}")
        snippet["in_loop"] = loop.replace(old, new + "\nif (color.a > 0.005) {" + shade + "}")
        snippet["before_loop"] = _FRAME + snippet["before_loop"]
        methods[mode] = snippet
    frag = node.shared_program.frag
    regions = (("grain_contains", grain), ("junction_contains", junction), ("stake_contains", stake),
               ("brush_contains", brush), ("root_edge_weight", brush_fade), ("transition_mix", transition))
    for name, _ in regions:
        if name in frag._set_items:
            frag[name] = None
            # Do not replay a binding once the snippet is removed.
            frag._set_items.pop(name)
    node._rendering_methods = methods
    node.method = node.method
    if node.method == "translucent":
        for name, region in regions:
            if region is not None:
                frag[name] = _mask_region(region, scale)
