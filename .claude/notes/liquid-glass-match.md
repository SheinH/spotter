# Matching spotter_volume's Liquid Glass to Apple's (2026-11-27)

The volume overlay's glass (`analyze/spotter_volume/glass.py`, `gpu_glass.py`) was ported from
open recreations (kube.io, Prismal, liquid-glass-react). It was then measured against macOS's
real `NSGlassEffectView` and refitted. It now matches to about 1/255 mean error per channel
over the card, down from 5.5 (light) and 12.5 (dark).

## How

`analyze/tools/glass_match/` (see its README). A Swift tool captures real glass over test
backdrops through ScreenCaptureKit. A headless renderer draws the repo's own glass over the
same backdrops. The loss is the pixel difference between the two, so tuning is numeric rather
than eyeballed. `./run.sh` captures and scores in about 40 s. `./run.sh fit N` also runs CMA-ES.

## What the real glass does

- **The colour is not a tint.** Regular glass maps each pixel's luma through a curve and keeps
  its chroma: `out = luma(L, A) + chroma(L, A)·(c − L)`. Light glass lifts black to ~0.53.
  Dark glass caps white near 0.45, and the curve bends back down above mid-grey. That is what
  keeps text readable, so the old `saturation` / `tint_*` / `legibility_tint` model was
  replaced by measured tables (`LUMA_*`, `CHROMA_*`). `A` is the backdrop's mean luma and
  matters only slightly, in dark mode.
- **No temporal adaptation.** The glass is final within a frame. An early "it adapts over
  ~4 s" reading was wrong: those captures mixed two focus states.
- **Focus changes dark glass.** In a key window of the active app, dark glass is lighter
  (white→121, black→32) than in a non-activating panel (114, 20). The overlay is
  `Tool | WindowDoesNotAcceptFocus`, i.e. a panel, so the fit uses the panel state. iOS has
  no such state and was not measured.
- **Fitted look.** Frost σ ≈ 15.5 pt. The bezel is wide and shallow (39.5 pt, thickness 8).
  The rim highlight is barely there, and there is no white stroke. The shadow is a soft dark
  hairline (contact shadow, σ 0.7 pt, 0.43), with no wide drop shadow.

## Frost sees only what is under the card (2026-11-30)

Compared with glisse (github.com/0kzh/glisse), which bends the rim about 3x harder than we did.
Refitting the bend with four rim shapes (ours, glisse's squircle table, glisse's circle
`1 - sqrt((2-x)x)`, a free power curve) changed almost nothing: 0.933 → 0.905–0.914 at 1x.
The leftover error was not the bend. On the stripe backdrops our edge pulled in colour from
*outside* the card (the white stripe above it went into the frost) while Apple's edge kept
the colour of what was under it. `GpuGlass.set_backdrop` now crops to the card and mirrors it
outward before blurring. With that, a refit drives the bend to ~0 (`max_shift_px` 23 → 0):
the bend had been standing in for the mirror. Score at 2x: light 0.94 → 0.63, dark 1.09 → 0.82.
The experiment scripts lived in the session scratchpad: they patched `snell_shift` and
`set_backdrop` and ran CMA-ES over the refraction parameters only.

## Apple's real uniforms (2026-11-30)

The glass shaders are `glass_background_*` in QuartzCore's `default.metallib` (AIR bitcode; `llvm-dis`
reads it). The app process never runs them (WindowServer does), but `CARenderer` drawing an
NSGlassEffectView in a never-shown NSWindow does, in-process. A DYLD_INSERT Metal hook on
`setFragmentBuffer`/draws then dumps the 240 B `GlassBackgroundUniforms` (+ 28 B ext at index 9).
Harness: scratchpad `hook/` (Off.swift, hook.m, decode.py); rebuild from this note if lost.
Regular glass, light / dark:
- face_cm (saturation matrix + offset): light luma 0.448, chroma 0.960, offset 0.52, k 0.06;
  dark luma 1.045, chroma 1.300, offset 0.08, k 0.65. Now `COLOR_LIGHT/DARK` in glass.py.
  Score 2x: light 0.62, dark 0.70 (fitted tables: 0.63 / 0.82).
- Off (opacity 0): edge bleed, ring shadow, drop shadow, aberration, outer refraction.
- Backdrop texture the shader samples: 128x64, 3 mips, spanning 512x256 pt (1 texel = 4 pt).
- Ported the structure (quarter-circle bend + blur fill). Apple's literal bend/fill values score
  worse over our full-res Gaussian frost (0.72 vs 0.62), so they're refitted (FIT_ONLY in opt.py):
  2x light 0.63, dark 0.67. To use Apple's values as-is, the frost would have to be Apple's
  (1/8-size texture + mip LOD sampling).
- Were listed as not yet ported: inner_refraction_amount -60 / inv_height 0.05 (20 px band, units
  unclear: displacement_mat [0.002, 0, 0, -0.0039]); blur_radius 2 with blur_alpha0 0.667,
  alpha2 -0.333 (the main frost is likely a separate pass before this shader);
  key_fill_highlight color_bias -0.1875 (a darkening), height 0.5, spread -0.5, dir (1,0);
  blur_fill radius 3.2, lighten (light) / darken (dark) 0.9, normal 0.5; shadow_face_opacity 0.3.

## Apple's frost (2026-11-30)

Not in the glass shader: CA builds it first with compute kernels (hook all pipelines + compute
encoders; dump the texture at exit with a blit). `Kbds_TimgA2Xh_Isrc` boxes the window down to a
~2 pt base; `variable_blur_downsample_compute_agx2` (decompiled from default.metallib) then makes
each mip: a 2x box (bilinear tap at dst centres) and a 13-tap diamond, weights 0.105469 centre,
0.0902099 at 1, 0.0770874 diagonal, 0.0563354 at 2, i.e. a Gaussian sigma ~1.79 texels. Mips are
4/8/16 pt per texel; the card's region is mirrored outward. blur_dist knots are all 0, so inside
the card the glass reads LOD exactly 1; the blur fill reads log2(3.2). Ported in gpu_glass.py
(`_DOWN`, `_G13`, manual trilinear). Score 2x: Apple frost + bend/fill refit = light 0.45,
dark 0.49 (was 0.63 / 0.67). Apple's literal bend/fill still scores 0.99 / 1.10, so how its
inner_refraction_amount maps to pixels is still not understood. Harness: scratchpad hook/hook5.m.
Resolved: the port is right, the harness isn't the screen. Inside the card d < 0, so the blur ramp
gives multiplier blur_alpha0 (LOD 0.74 at 1x), not 1. With that, our literal port matches the
in-process CARenderer output to 0.45-0.9, but CARenderer itself is 1.8-3.8 off the real screen
captures, at 1x and at 2x (2x: 192x128 texture, 4 mips, 2 pt texels, blur_radius 4, fill 6.4:
the same recipe in device px). On screen the frost is visibly blurrier than in-process;
WindowServer's own uniforms are behind SIP. So bend/fill/LOD stay fitted to the captures.

## Open

- Not yet run on Windows (the shader is plain GLSL 3.30).
- Largest remaining error: stripes (~1.3–1.5) and dark-over-black (a flat ~1, colour curve).
- Rim light, Fresnel and shadow refitted after the mirror change (2026-11-30, 40 gens, 1x):
  0.652 → 0.645, too small to adopt; the fit only drifted knobs to their bounds. Left as is.
- Keep optimizer runs light (1x scale, ≤3 workers). 7 workers overheated the laptop.
