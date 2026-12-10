# Primary grade in DaVinci Resolve terms (approximate)

Files: `p3/primary.cube` (65^3, float, stateless), `p3/primary_params.json`, `p3/secondary_params.json`, `p3/pipeline_opts.json`.
Order in code: pre-clean -> Primary (.cube) -> secondaries -> static vignette. Input = original gamma-encoded BT.709 (no colour-space transform; do the same in Resolve: Rec.709 timeline, no CST).

| Resolve control | value | note |
|---|---|---|
| Temperature (as per-channel gain R/B) | R x1.33 , B x0.75 (temp param +0.57) | removes the cyan cast (R up / B down) |
| Tint | G x1.11 (tint param -0.11) | small green-ward trim |
| Gain (RGB wheels, multiplier) | R 1.412  G 0.688  B 0.869 | applied after temp/tint (these gains already include the global exposure trim) |
| Lift (RGB, additive in shadows) | R +0.147  G +0.002  B +0.046 | fitted value: lifts R in the deepest shadows; after the contrast stretch the net shadow tint is teal (see class Lab table) |
| Gamma (RGB, exponent 1/gamma) | R 1.200  G 1.162  B 1.016 | fitted values; R and G >1 darken those mids before the contrast stretch |
| Contrast / Pivot | 2.45 / 0.455 | linear contrast about the pivot (gamma-encoded) |
| Saturation (+ sat vs luma slope) | 1.151 ; slope -0.99 (sat falls towards highlights) | saturation x(sat*(1+slope*(luma-0.5))): about 1.7x in shadows, 0.6x in highlights |
| Shadow toe | 0.249 | soft toe, monotone |
| Highlight knee | 0.70 (tanh roll-off) | |
| Vignette (soft Power Window, inverted, outside) | strength 0.67, radius 0.23..1.59 (ellipse, 0.8 vertical), vertical tilt +0.053 | deep teal edges; very soft |

Secondaries (qualifier keyed from the ORIGINAL, Lab L, key blur sigma 2.5 px, matte blur sigma 1.5 px; SAM only as coarse window: dilate 32 px, feather sigma 11 px):
* Capital (bright qualifier, L 62.0..73.0, window = column, upper 30% only): Lab offset dL -1.0, da +15.0, db +16.0, highlight soft-limit L>78, gamut-aware desaturation near clip.
* Shaft (dark qualifier, L 50.0..60.0, window = column): dL -3.0, da +2.0, db -1.0.
* Fragments / amphoras (one wide dark qualifier, L 52.0..63.0, windows around their masks): hue rotation -22 deg, saturation x0.92, luma x0.97.

NOTE: this is the optimiser's parameterisation (Resolve-style controls, same order of operations as written above) - NOT a Resolve preset. The .cube is the exact primary; load it as a LUT on a Rec.709 node and use the wheels only as a starting point for hand-tuning (values will not map 1:1 onto Resolve's own wheel scaling).
