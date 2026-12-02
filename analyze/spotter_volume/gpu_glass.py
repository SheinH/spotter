"""Liquid Glass on the GPU: the maths of glass.py (refraction maps, frost, colour curves,
rim light, Fresnel) as three OpenGL passes.

    backdrop --box--> mip 0 --13 taps--> ... mip 1, mip 2   (frost; only when the backdrop changes)
    frost + backdrop + maps --composite--> card pixels   (also per animation frame)

The card is a Qt layered window, so the result is read back (a card is ~0.5 MB) and drawn
by QPainter. Every row is stored top row first in every texture, so gl_FragCoord.y counts down
the card and nothing needs flipping.
"""
from __future__ import annotations

import numpy as np

from .glass import GlassMaps, GlassParams

_VERT = """
#version 330
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);   // one triangle covering the target
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

_DOWN = """
#version 330
uniform sampler2D src;
uniform int k;               // box size: each target texel averages k x k source texels
out vec4 color;
void main() {
    ivec2 o = ivec2(gl_FragCoord.xy) * k;
    ivec2 hi = textureSize(src, 0) - 1;
    vec3 acc = vec3(0.0);
    for (int y = 0; y < k; y++)
        for (int x = 0; x < k; x++)
            acc += texelFetch(src, min(o + ivec2(x, y), hi), 0).rgb;
    color = vec4(acc / float(k * k), 1.0);
}
"""

# Apple's frost blur (QuartzCore variable_blur_downsample_compute): after each 2x downsample,
# a fixed 13-tap diamond, a Gaussian of sigma ~1.79 texels truncated at distance 2.
_G13 = """
#version 330
uniform sampler2D src;
out vec4 color;
vec3 at(ivec2 p) { return texelFetch(src, clamp(p, ivec2(0), textureSize(src, 0) - 1), 0).rgb; }
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec3 c = 0.105469 * at(p)
           + 0.0902099 * (at(p + ivec2(1, 0)) + at(p - ivec2(1, 0)) + at(p + ivec2(0, 1)) + at(p - ivec2(0, 1)))
           + 0.0770874 * (at(p + ivec2(1, 1)) + at(p - ivec2(1, 1)) + at(p + ivec2(1, -1)) + at(p + ivec2(-1, 1)))
           + 0.0563354 * (at(p + ivec2(2, 0)) + at(p - ivec2(2, 0)) + at(p + ivec2(0, 2)) + at(p - ivec2(0, 2)));
    color = vec4(c, 1.0);
}
"""

_COMPOSITE = """
#version 330
uniform sampler2D sharp;     // backdrop, region around the card
uniform sampler2D frost0;    // the frost pyramid, Apple's: texels of 4, 8 and 16 logical px
uniform sampler2D frost1;
uniform sampler2D frost2;
uniform float frost_lod;     // mip level the glass reads (Apple: blur radius 2 texels -> level 1)
uniform float fill_lod;      // the blur fill's level (Apple: radius 3.2 -> log2 3.2)
uniform sampler2D maps;      // per card pixel: x shift, y shift, rim, fresnel (device px)
uniform sampler2D shape;     // card coverage 0..1
uniform vec2 bsize;          // backdrop size
uniform vec2 offset;         // card's top-left inside the backdrop
uniform float amount;        // 0 = not materialized yet, 1 = full glass
uniform float chroma;
uniform vec4 col_dark;        // colour response (k, luma gain, chroma gain, offset), see glass.color
uniform vec4 col_light;
uniform float light;          // appearance, 0 = dark .. 1 = light
uniform float fill_minmax;    // blur fill: lighten (light glass) / darken (dark glass) weight
uniform float fill_mix;       // blur fill: share of the unbent sample
uniform float specular;
uniform float fresnel;
out vec4 color;

vec3 level(int i, vec2 uv) {
    return i == 0 ? texture(frost0, uv).rgb : (i == 1 ? texture(frost1, uv).rgb : texture(frost2, uv).rgb);
}

vec3 pick(vec2 at, float lod) {          // trilinear, like Metal's sample(level(lod))
    vec2 uv = (at + 0.5) / bsize;
    lod = clamp(lod, 0.0, 2.0);
    int i = min(int(lod), 1);
    vec3 f = mix(level(i, uv), level(i + 1, uv), lod - float(i));
    return mix(texture(sharp, uv).rgb, f, amount);
}

vec3 respond(vec3 c, float L, vec4 q) {
    float s = clamp(1.0 - q.x * L, 0.0, 1.0);
    return vec3(q.w + q.y * s * L) + (c - vec3(L)) * (q.z * s * (1.0 + 0.3 * (1.0 - s)));
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec4 m = texelFetch(maps, p, 0);
    float a = texelFetch(shape, p, 0).r;
    vec2 at = offset + vec2(p);
    vec2 shift = m.xy * amount;          // convex glass: rim pixels show backdrop from further in
    vec3 c = vec3(pick(at + shift * (1.0 + chroma), frost_lod).r,
                  pick(at + shift, frost_lod).g,
                  pick(at + shift * (1.0 - chroma), frost_lod).b);
    vec3 bf = pick(at, fill_lod);        // blur fill: the unbent frost, blurrier
    vec3 mm = mix(min(c, bf), max(c, bf), light);
    c = mix(mix(c, mm, fill_minmax), bf, fill_mix);
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    vec3 g = clamp(mix(respond(c, luma, col_dark), respond(c, luma, col_light), light), 0.0, 1.0);
    c = mix(c, g, amount);
    float glow = (m.w * fresnel + m.z * specular) * amount;
    c = c + (1.0 - c) * glow;            // screen-blend white
    color = vec4(c * a, a);
}
"""


class GpuGlass:
    """One renderer per card size. Raises on machines without OpenGL 3.3; the card then
    falls back to the solid material."""

    def __init__(self, maps: GlassMaps, scale: float, params: GlassParams = GlassParams()) -> None:
        import moderngl
        self.ctx = moderngl.create_standalone_context()
        self.p = params
        self.scale = scale
        self.h, self.w = maps.alpha.shape
        self._down = self.ctx.program(vertex_shader=_VERT, fragment_shader=_DOWN)
        self._g13 = self.ctx.program(vertex_shader=_VERT, fragment_shader=_G13)
        self._comp = self.ctx.program(vertex_shader=_VERT, fragment_shader=_COMPOSITE)
        self._vao_down = self.ctx.vertex_array(self._down, [])
        self._vao_g13 = self.ctx.vertex_array(self._g13, [])
        self._vao_comp = self.ctx.vertex_array(self._comp, [])

        packed = np.stack([maps.sx, maps.sy, maps.rim, maps.fres], -1).astype("f4")
        self._maps = self.ctx.texture((self.w, self.h), 4, np.ascontiguousarray(packed).tobytes(), dtype="f4")
        self._shape = self.ctx.texture((self.w, self.h), 1, np.ascontiguousarray(maps.alpha, "f4").tobytes(), dtype="f4")
        for t in (self._maps, self._shape):
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self._out = self.ctx.simple_framebuffer((self.w, self.h), components=4)
        self._bsize: tuple[int, int] | None = None
        self._offset = (0.0, 0.0)
        self.renders = 0                       # full (blur + composite) renders, for tests/logs

    def _texel(self) -> int:
        """Device px per mip-0 texel of the frost (Apple: 4 logical px)."""
        return max(1, int(round(self.p.frost_texel_px * self.scale)))

    def _alloc(self, bw: int, bh: int) -> None:
        import moderngl
        if self._bsize == (bw, bh):
            return
        self._sharp = self.ctx.texture((bw, bh), 3, alignment=1)
        self._sharp.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._sharp.repeat_x = self._sharp.repeat_y = False
        k = self._texel()
        self._levels = []                       # (box target, blurred) per mip level
        for i in range(3):
            size = (bw // (k << i), bh // (k << i))
            pair = []
            for _ in range(2):
                t = self.ctx.texture(size, 4, dtype="f2")
                t.filter = (moderngl.LINEAR, moderngl.LINEAR)
                t.repeat_x = t.repeat_y = False
                pair.append((t, self.ctx.framebuffer([t])))
            self._levels.append(pair)
        self._bsize = (bw, bh)

    def set_backdrop(self, rgb: np.ndarray, offset: tuple[float, float]) -> None:
        """rgb: (h, w, 3) uint8 of the card's surroundings; offset: the card's (x, y) in it."""
        rgb, offset = self._under_card(rgb, offset)
        bh, bw = rgb.shape[:2]
        self._alloc(bw, bh)
        self._sharp.write(np.ascontiguousarray(rgb, np.uint8).tobytes())
        self._offset = (float(offset[0]), float(offset[1]))
        # Apple's frost: box down to 4 logical px per texel, then per level a 13-tap blur and
        # a 2x box down to the next level (variable_blur_downsample_compute)
        src, k = self._sharp, self._texel()
        for (box, box_fb), (blur, blur_fb) in self._levels:
            box_fb.use()
            src.use(0)
            self._down["src"].value = 0
            self._down["k"].value = k
            self._vao_down.render(vertices=3)
            blur_fb.use()
            box.use(0)
            self._g13["src"].value = 0
            self._vao_g13.render(vertices=3)
            src, k = blur, 2
        self.renders += 1

    def _under_card(self, rgb: np.ndarray, offset: tuple[float, float]) -> tuple[np.ndarray, tuple[int, int]]:
        """Only what lies under the card, mirrored outward past its edge by as far as the frost
        and the refraction reach. Apple's glass does not pull in what surrounds it: over a
        white stripe just above the card, its top edge keeps the colour of what is under it.
        Blurring the surroundings washed that edge out (the largest error left after the fit)."""
        H, W = rgb.shape[:2]
        x0, y0 = int(round(offset[0])), int(round(offset[1]))
        self_w, self_h = self.w, self.h
        cx0, cy0 = max(x0, 0), max(y0, 0)
        cx1, cy1 = min(x0 + self_w, W), min(y0 + self_h, H)
        if cx1 <= cx0 or cy1 <= cy0:
            return rgb, (x0, y0)
        # far enough for the coarsest frost level's blur (16 px texels, 2 texels) plus the bend
        pad = int(np.ceil((10 * self.p.frost_texel_px + abs(self.p.max_shift_px)) * self.scale)) + 2
        # the frost's coarsest texel must tile the region exactly: round the far sides up
        q = self._texel() * 4
        ex, ey = (-(self_w + 2 * pad)) % q, (-(self_h + 2 * pad)) % q
        # the parts of the card the capture misses (card past the screen edge) are mirrored too
        widths = ((pad + cy0 - y0, pad + ey + y0 + self_h - cy1), (pad + cx0 - x0, pad + ex + x0 + self_w - cx1), (0, 0))
        return np.ascontiguousarray(np.pad(rgb[cy0:cy1, cx0:cx1], widths, mode="symmetric")), (pad, pad)

    def compose(self, amount: float, light: float) -> np.ndarray:
        """light: appearance, 0 = dark glass .. 1 = light glass. (h, w, 4) uint8 premultiplied RGBA of the card (Qt Format_RGBA8888_Premultiplied)."""
        if self._bsize is None:
            raise RuntimeError("set_backdrop first")
        c = self._comp
        self._out.use()
        frost = [("frost%d" % i, lv[1][0]) for i, lv in enumerate(self._levels)]
        for unit, (name, tex) in enumerate([("sharp", self._sharp), *frost,
                                            ("maps", self._maps), ("shape", self._shape)]):
            tex.use(unit)
            c[name].value = unit
        c["bsize"].value = self._bsize
        c["offset"].value = self._offset
        c["amount"].value = float(amount)
        c["chroma"].value = self.p.chroma
        c["col_dark"].value = tuple(self.p.color_dark)
        c["col_light"].value = tuple(self.p.color_light)
        c["light"].value = float(light)
        c["fill_minmax"].value = self.p.blur_fill_minmax
        c["fill_mix"].value = self.p.blur_fill_mix
        c["frost_lod"].value = self.p.frost_lod
        c["fill_lod"].value = self.p.fill_lod
        c["specular"].value = self.p.specular
        c["fresnel"].value = self.p.fresnel
        self._vao_comp.render(vertices=3)
        buf = self._out.read(components=4, alignment=1)
        return np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 4)

    @property
    def ready(self) -> bool:
        return self._bsize is not None

    def release(self) -> None:
        self.ctx.release()
