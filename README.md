# Gaussian Splat Export

A free Blender extension (Blender 5.3 or newer) that exports Blender's native Gaussian splats, which
Blender itself can't export yet.

- **File › Export › Gaussian Splat (.ply)**: standard 3DGS PLY, lossless.
- **File › Export › Gaussian Splat (.sog)**: PlayCanvas SOG (version 2, opens in every SOG viewer).
- Object transforms (with mirroring, non-uniform scale and parenting), modifiers such as Geometry Nodes crops,
  and Edit Mode deletes are baked into the exported splats, including their spherical harmonics.
- **Import**: drag and drop a `.sog` onto the 3D Viewport, or **File › Import › Gaussian Splat** for
  `.sog` (versions 2 and 3), SuperSplat `.compressed.ply`, and PLY files with linear opacity.

## Install

Get it from [Blender Extensions](https://extensions.blender.org/add-ons/gaussian-splat-export/), or in
Blender: **Edit › Preferences › Get Extensions**, search for "Gaussian Splat Export".

## Report issues

Use the [issues page](https://github.com/NuninhoSousa25/Gaussian-Splat-Export/issues). Say which Blender
version you use, and attach (or link) a small file that shows the problem if you can.

## Development

The extension is in `src/gaussian_splat_export/`. It only uses what ships with Blender (Python and numpy).

```bash
# Tests, inside Blender
blender -b --factory-startup --disable-autoexec --python tests/test_blender.py -- <output folder>
# Build and validate the zip
blender --command extension build --source-dir src/gaussian_splat_export --output-dir dist
blender --command extension validate dist/gaussian_splat_export-<version>.zip
```

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).
