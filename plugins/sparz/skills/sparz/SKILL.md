---
name: sparz
description: Compresses and reconstructs Single Molecule Localization Microscopy (SMLM) image stacks with the local SPARZ command line tools (sparz, unsparz). Use whenever the user mentions SPARZ, sparz, unsparz, or asks to compress, shrink, archive, decompress, reconstruct or restore SMLM, STORM, PALM, PAINT or other single-molecule microscopy stacks in TIFF or DAT files, including biplane data, or asks which codec or compression level to use for such data.
---

# SPARZ: compress SMLM stacks from the conversation

SPARZ encodes each image stack as a video with FFmpeg. For lossy codecs it also stores the exact pixel values around detected peaks in a sparse `.npz` sidecar, and `unsparz` patches them back during reconstruction. Everything runs locally on the user's files.

## Find the tools

Check once, at the start:

1. Run `sparz --help`. If it works, use `sparz` and `unsparz` as they are.
2. Otherwise look for the install made by the setup page: `~/.sparz/venv/bin/sparz` (on Windows `%USERPROFILE%\.sparz\venv\Scripts\sparz.exe`). If it is there, call the tools by that full path.
3. If neither exists, SPARZ is not installed. Offer to install it by following https://raw.githubusercontent.com/dgound/SPARZ/main/INSTALL-PROMPT.md.

`ffmpeg` and `ffprobe` must be on `PATH`. If a run fails because they are missing, say so and point to the setup page.

## Before compressing

- Never delete, move or overwrite the user's original files. Write outputs to a new directory.
- Inputs are TIFF or DAT stacks, one channel only. Multi-channel TIFFs are rejected with an error.
- Quote glob patterns (`"data/*.tiff"`) so SPARZ expands them, not the shell.
- Ask what the user needs when it is unclear: exact reconstruction of every pixel, or exact peaks with a near-lossless background.
- For a large dataset, try one file first and report the size ratio before running everything.

## Choosing a codec

| Need | Use |
| --- | --- |
| Every pixel exact | `--codec ffv1` (video, `.avi`) or `--codec zstd` (arrays, `.zst`) |
| Smallest files, detected peaks exact, background near-lossless | `--codec x265 --level 0` (the default) |
| More compression, detected peaks still exact | `--codec x265` with `--level 1`, `2` or `3` |
| Faster encoding | `--codec x264` |
| Slower, often smaller | `--codec av1` |
| Every pixel exact with a lossy codec | residual sidecars, Python API only (see below) |

Things to state honestly when they matter:

- `x265` stores 12 bits, `x264` 10 bits, `av1` and `ffv1` 16 bits. So `x265 --level 0` is not bit-exact for 16-bit data outside the peak neighbourhoods. The peak pixels are exact because they come from the `.npz` sidecar.
- Only detected peaks are exact. Detection is per frame and relative: a spot dimmer than `--threshold` (default 0.45) times the brightest pixel of its frame, or one sitting right next to a brighter spot, is not detected and is stored only as lossy video. Lower `--threshold` to keep more spots exact, at the cost of a larger `.npz`.
- Levels are `0` to `3` for video codecs (higher is more lossy and usually smaller) and `0` to `22` for `zstd` (higher is slower and smaller). For `ffv1` every level is lossless.
- `--no-roi` turns off peak detection, so no `.npz` is written and nothing is patched back. Only use it with `ffv1` or `zstd`, or when the user asks.

## Compress

```bash
sparz "data/*.tiff" -o output/ --codec x265 --level 0
```

Options:

```text
-o, --output DIR      Output directory. Default: ./
--stem NAME           Output stem. Default: derived from input.
--bp2 GLOB            Second biplane input glob.
-c, --codec CODEC     x265, av1, x264, ffv1, prores, or zstd. Default: x265.
-l, --level N         0-3 for video codecs, 0-22 for zstd. Default: 0.
--threshold FLOAT     Peak detection threshold. Default: 0.45.
--kernel N            Peak detection kernel size. Default: 9.
--no-roi              Disable ROI/peak detection.
--metadata            Extract and preserve TIFF metadata.
--single-file         Package each output video into a matching MKV.
-w, --workers N       Parallel workers. Default: 4.
--align               Align biplane images.
--reflect             Reflect the second biplane.
```

Outputs are named after the inputs: `<input_stem>_compression_level_<N>.mp4` (`.avi` for ffv1, `.mov` for prores), `<input_stem>.npz` for the peaks, and `<input_stem>_level_<N>.zst` for zstd.

Add `--metadata` when the user wants the TIFF metadata (including `ImageDescription`) kept. Add `--single-file` when they want one `.mkv` per stack with the sidecars attached. The MKV replaces the separate video and sidecar files.

## Reconstruct

```bash
# Separate video and NPZ sidecars
unsparz "output/*.mp4" --npz "output/*.npz" -o reconstructed/

# MKV packages (self-contained, sidecars next to them are ignored)
unsparz "output/*.mkv" -o reconstructed/

# ffv1, where no NPZ exists
unsparz "output/*.avi" --no-roi -o reconstructed/
```

Options:

```text
-o, --output DIR      Output directory. Default: ./
--stem NAME           Output stem. Default: derived from input.
--npz GLOB            BP1 ROI NPZ sidecars. Auto-detected for non-MKV inputs.
--npz2 GLOB           BP2 ROI NPZ sidecars.
--video2 GLOB         BP2 encoded videos.
--no-roi              Skip ROI patching.
--format FMT          tiff or dat. Default: tiff.
-w, --workers N       Parallel workers. Default: 4.
```

Outputs are named `<stem>_<video_stem>.tiff`. Without `--stem` the stem comes from the input name, or is `output` for a bare glob such as `"output/*.mp4"`. When `--npz` is not given, every `.npz` next to the videos is used and matched to the videos by sorted order, so pass `--npz` explicitly when a folder holds more than one dataset.

## Biplane data

Pass the second plane with `--bp2`. Both planes use the union of the peaks found in either plane. When the two planes share file names, outputs get `_bp1` and `_bp2` suffixes.

```bash
sparz "bp1/*.tiff" --bp2 "bp2/*.tiff" -o output/ --codec x265 --level 0
unsparz "output/*_bp1_compression_level_0.mp4" --npz "output/*_bp1.npz" \
        --video2 "output/*_bp2_compression_level_0.mp4" --npz2 "output/*_bp2.npz" \
        --stem reconstructed -o reconstructed/
```

Always pass `--npz` and `--npz2` explicitly for biplane reconstruction.

## Exact reconstruction with a lossy codec (Python API)

The command line does not expose residual sidecars. Use the Python of the environment SPARZ is installed in (for the setup page install, `~/.sparz/venv/bin/python`). The output directories must already exist.

```python
from SPARZ import SPARZIP, UNSPARZ

z = SPARZIP("data/*.tiff", stem="experiment", output_path="output/",
            save_residuals=True, residual_mode="auto")
z.run(codec="x265", compression_level=1)

u = UNSPARZ(path_sparse_bp1="output/*.npz", path_encoded_bp1="output/*.mp4",
            stem="reconstructed", output_path="reconstructed/")
u.run()
```

Residuals are skipped for `ffv1` and are not supported for `zstd`.

## Verify and report

After a compression, report the input size, the output size (video plus sidecars) and the ratio. When the user cares about fidelity, reconstruct and compare with the same Python environment:

```python
import numpy as np, tifffile
a = tifffile.imread("data/stack.tiff").astype(np.int64)
b = tifffile.imread("reconstructed/output_stack_compression_level_0.tiff").astype(np.int64)
print(a.shape == b.shape, np.abs(a - b).max())
```

A maximum difference of `0` means exact. Report the number you measured and do not call a result lossless unless it is `0`.

## Other entry points

- `sparz-gui` opens the desktop GUI.
- Full documentation: https://github.com/dgound/SPARZ
- Problems: https://github.com/dgound/SPARZ/issues
