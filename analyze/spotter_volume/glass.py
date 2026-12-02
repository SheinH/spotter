"""Liquid Glass, ported to numpy from the open recreations of Apple's material.

Sources (none is Apple's own code; Apple has not published the shader):
- kube.io, "Liquid Glass in the browser" (2025): the bezel surface profiles, the convex
  squircle y = (1 - (1 - x)^4)^(1/4) that keeps refracted rays inside the glass, Snell's law
  with n = 1.5, one 1D ray computation per distance from the border turned into a 2D map
  along the border normal, and the -60 degree specular angle.
- Prismal TECHNICAL.md: Rec. 709 luma for vibrancy, Schlick Fresnel, and a rim highlight that
  is strongest on the border facing the light with a weaker echo on the opposite border.
- liquid-glass-react: a small red/blue split (chromatic aberration).

The material's colour response follows the form of Apple's own glass shader (the
glass_background_* functions in QuartzCore's system metallib); its values are fitted to
macOS's NSGlassEffectView (regular style) over flat greys and colours, captured with
ScreenCaptureKit.

The maps depend only on the card's size and are built once here, in numpy. The per-frame work
(frost, refraction lookup, tint, light) runs on the GPU in gpu_glass.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


# Colour response, per appearance: (k, luma gain, chroma gain, offset), sRGB, Rec. 709 luma.
# The form is the one in Apple's own glass shader (QuartzCore's glass_background_* Metal
# functions, read from the system metallib): a luma compressor s = 1 - k L that also raises
# chroma by up to 1.3x, then a saturation matrix with one offset for all channels. The values
# are Apple's own: read from the shader's uniforms (face_cm*, face_color_matrix_max_luma_complement)
# while CARenderer drew an NSGlassEffectView in-process (regular style). Fits to screen captures
# had landed within 0.01 of them. face_cm = chroma_gain I + (luma_gain - chroma_gain) 1 w^T + offset,
# w = Rec. 709 luma. See color().
COLOR_LIGHT = (0.06, 0.448, 0.960, 0.52)
COLOR_DARK = (0.65, 1.045, 1.300, 0.08)


@dataclass(frozen=True)
class GlassParams:
    # Geometry, light and shadow below are fitted (CMA-ES, pixel error) to NSGlassEffectView
    # captures over ten test backdrops, light and dark, card 296 x 128, radius 22.
    bezel_px: float = 39.5        # width of the curved rim, logical px
    thickness_px: float = 8.0     # glass height at the top of the rim, logical px
    ior: float = 1.5              # kube.io: "prefer 1.5"
    # Refraction along a quarter circle, shift = A (1 - sqrt(1 - (1 - depth/band)^2)), then a
    # "blur fill": the bent sample is blended with an unbent, blurrier one (lighten on light
    # glass, darken on dark) and mixed with it. The structure is Apple's shader. Apple's values
    # (A 60 pt, band 20 pt, minmax 0.9, mix 0.5) score worse here (0.99 vs 0.45 at 2x), so our
    # reading of its bend is still off somewhere; these are fitted on top of Apple's frost
    # (FIT_ONLY in tools/glass_match/opt.py). mix 1.0 means the fill covers the bent sample.
    max_shift_px: float = 21.7
    refraction_band_px: float = 2.4
    blur_fill_minmax: float = 0.89
    blur_fill_mix: float = 1.0
    # Frost, Apple's (QuartzCore variable_blur_downsample_compute + the glass shader's mip
    # taps): the backdrop boxed down to 4 logical px per texel, three levels each blurred by
    # a 13-tap Gaussian (sigma ~1.79 texels); the glass reads level log2(blur radius 2) = 1,
    # the blur fill level log2(3.2).
    frost_texel_px: float = 4.0
    frost_lod: float = 1.0
    fill_lod: float = 1.678
    # Apple's regular glass does not lay a tint over the frost: it remaps each pixel's luma L
    # and keeps its chroma (c - L), both through gains that depend on L (see color()).
    # Light glass lifts black to ~0.52 so dark text always reads; dark glass caps white at
    # ~0.47 (its luma bends back down past mid-grey) so white text always reads.
    color_light: tuple[float, float, float, float] = COLOR_LIGHT
    color_dark: tuple[float, float, float, float] = COLOR_DARK
    chroma: float = 0.0           # red/blue split as a share of the shift (Apple's regular glass: none)
    light_deg: float = -24.0      # specular angle (screen: 0 = right, -90 = up)
    specular: float = 0.03        # rim highlight strength (Apple's is barely there)
    fresnel: float = 0.02         # edge brightening; keep low or every corner glows white
    rim_power: float = 8.0        # how tightly the highlight hugs the border facing the light
    rim_echo: float = 0.32        # the weaker highlight on the opposite border
    rim_line_px: float = 0.87     # width of the crisp edge line, logical px
    rim_broad: float = 0.065      # soft glow inside the lit border
    rim_broad_power: float = 8.0
    # drop shadow: a wide soft one plus a tight contact one right under the edge. Apple's glass
    # (in a panel that never takes focus) has only the tight one: a soft dark hairline.
    shadow_offset_px: float = 10.0
    shadow_blur_px: float = 14.0
    shadow_opacity: float = 0.0
    contact_offset_px: float = 0.0
    contact_blur_px: float = 0.68
    contact_opacity: float = 0.6


def profile(x: np.ndarray) -> np.ndarray:
    """Convex squircle surface: 0 at the outer edge, 1 where the flat top starts."""
    x = np.clip(x, 0.0, 1.0)
    return (1.0 - (1.0 - x) ** 4) ** 0.25


def snell_shift(n: int, p: GlassParams) -> tuple[np.ndarray, np.ndarray]:
    """1D: for each distance across the rim (0..1), how far a straight-down ray is pushed
    sideways after refracting at the curved top surface, and the cosine between the view and
    the surface normal (for Fresnel). Shift is normalized to max 1; the caller scales it."""
    x = np.linspace(0.0, 1.0, n)
    dx = 1e-3
    slope = (profile(x + dx) - profile(np.maximum(x - dx, 0.0))) / (x + dx - np.maximum(x - dx, 0.0))
    slope *= p.thickness_px / p.bezel_px               # height units -> same units as width
    theta1 = np.arctan(slope)                           # incidence angle vs the surface normal
    theta2 = np.arcsin(np.clip(np.sin(theta1) / p.ior, -1, 1))
    depth = p.thickness_px * profile(x) + 1.0           # glass the bent ray travels through
    shift = depth * np.tan(theta1 - theta2)
    shift[-1] = 0.0                                      # flat top: no bend
    peak = shift.max()
    return (shift / peak if peak > 0 else shift), np.cos(theta1)


@dataclass
class GlassMaps:
    alpha: np.ndarray     # (h, w) coverage of the card shape, antialiased
    sy: np.ndarray        # sampling offset, rows (device px)
    sx: np.ndarray        # sampling offset, cols (device px)
    rim: np.ndarray       # specular highlight 0..1
    fres: np.ndarray      # Fresnel 0..1


def build_maps(alpha: np.ndarray, scale: float, p: GlassParams = GlassParams()) -> GlassMaps:
    """alpha: the card's shape at device resolution (1 inside, 0 outside, soft edge).
    scale: device pixels per logical pixel."""
    # the card fills its canvas edge to edge: pad with "outside" so the straight sides have a
    # border to measure from (otherwise only the corners would bend anything)
    P = 4
    inside = np.pad(alpha > 0.5, P)
    dist = ndimage.distance_transform_edt(inside) - 0.5          # device px from the border
    bezel = p.bezel_px * scale
    x = np.clip(dist / bezel, 0.0, 1.0)

    # border normal: gradient of a smoothed distance field points inward
    g = ndimage.gaussian_filter(np.minimum(dist, bezel * 1.5), 1.2 * scale)
    gy, gx = np.gradient(g)
    norm = np.hypot(gx, gy) + 1e-9
    ny, nx = gy / norm, gx / norm                                  # inward unit normal
    crop = (slice(P, -P), slice(P, -P))
    dist, x, ny, nx = dist[crop], x[crop], ny[crop], nx[crop]

    _, cos_t = snell_shift(256, p)
    idx = np.clip((x * 255).round().astype(int), 0, 255)
    t = np.clip(np.maximum(dist, 0.0) / (p.refraction_band_px * scale), 0.0, 1.0)
    shift = p.max_shift_px * scale * (1.0 - np.sqrt(1.0 - (1.0 - t) ** 2))
    # convex glass keeps rays inside: each rim pixel shows the backdrop from further in
    sy, sx = ny * shift, nx * shift

    # rim light: strongest on the border facing the light, a weaker echo opposite (Prismal)
    a = np.deg2rad(p.light_deg)
    ly, lx = np.sin(a), np.cos(a)
    facing = -(nx * lx + ny * ly)                                 # outward normal . light
    lit = np.clip(facing, 0, None) ** p.rim_power                  # border facing the light
    echo = np.clip(-facing, 0, None) ** p.rim_power                # the opposite border, faint
    line = np.exp(-np.maximum(dist, 0.0) / (p.rim_line_px * scale))   # crisp edge line
    broad = (1.0 - x) ** p.rim_broad_power * (x < 1.0)            # soft glow just inside it
    rim = np.clip(line * (0.9 * lit + p.rim_echo * echo) + broad * p.rim_broad * lit, 0.0, 1.0)

    r0 = ((1 - p.ior) / (1 + p.ior)) ** 2
    fres = (r0 + (1 - r0) * (1 - cos_t[idx]) ** 5) * (x < 1.0)
    return GlassMaps(alpha=alpha.astype(np.float32), sy=sy.astype(np.float32),
                     sx=sx.astype(np.float32), rim=rim.astype(np.float32),
                     fres=fres.astype(np.float32))


def looks_blank(backdrop: np.ndarray) -> bool:
    """Some games hand screen capture a black frame; then glass would just be dark grey."""
    return float(backdrop.std()) < 1.5 and float(backdrop.mean()) < 4.0


def shadow(alpha: np.ndarray, scale: float, p: GlassParams = GlassParams()) -> np.ndarray:
    """The glass's drop shadow: a wide, soft one shifted down plus a tight contact one hugging
    the edge, the way NSGlassEffectView floats. alpha is the card shape on the full (padded)
    canvas; the result is the black shadow's coverage 0..1."""
    a = alpha.astype(np.float32)

    def layer(offset_px: float, blur_px: float, opacity: float) -> np.ndarray:
        if opacity <= 0:
            return np.zeros_like(a)
        s = ndimage.shift(a, (offset_px * scale, 0), order=1, mode="constant")
        return ndimage.gaussian_filter(s, max(blur_px * scale, 0.1)) * opacity

    wide = layer(p.shadow_offset_px, p.shadow_blur_px, p.shadow_opacity)
    contact = layer(p.contact_offset_px, p.contact_blur_px, p.contact_opacity)
    return np.clip(1 - (1 - wide) * (1 - contact), 0, 1)


def backdrop_luma(rgb: np.ndarray) -> float:
    """Mean Rec. 709 luma (0..1) of what is behind the card; a coarse sample is plenty."""
    s = rgb[::4, ::4].astype(np.float32).mean(axis=(0, 1)) / 255.0   # no BLAS: no worker threads
    return float(0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2])


class Appearance:
    """Light or dark glass, from how bright the backdrop is, with hysteresis so a backdrop
    that sits near the middle does not make the card flicker between the two."""

    TO_LIGHT, TO_DARK = 0.62, 0.48

    def __init__(self) -> None:
        self.light = False

    def update(self, luma: float) -> bool:
        if self.light and luma < self.TO_DARK:
            self.light = False
        elif not self.light and luma > self.TO_LIGHT:
            self.light = True
        return self.light



def color(rgb: np.ndarray, light: float, p: GlassParams = GlassParams()) -> np.ndarray:
    """The glass's colour response to frosted sRGB colours (..., 3) in 0..1, for an appearance
    between dark (0) and light (1). Same maths as the composite shader in gpu_glass.py:
        s = clamp(1 - k L),  out = offset + luma_gain s L + chroma_gain s (1 + 0.3 (1 - s)) (c - L)"""
    c = np.asarray(rgb, np.float64)
    L = (c @ np.array([0.2126, 0.7152, 0.0722]))[..., None]

    def respond(q) -> np.ndarray:
        k, lg, cg, off = q
        s = np.clip(1 - k * L, 0, 1)
        return off + lg * s * L + cg * s * (1 + 0.3 * (1 - s)) * (c - L)
    return np.clip(respond(p.color_dark) * (1 - light) + respond(p.color_light) * light, 0, 1)
