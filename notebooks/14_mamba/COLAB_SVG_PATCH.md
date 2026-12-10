# Colab-compatible SVG patch for Seminar 14

This patch replaces two Markdown cells that relied on embedded HTML/CSS:

- the title/cover layout;
- the four-stage "Why a different memory organization?" diagram.

They are replaced with ordinary Markdown headings, prose and image links to standalone SVG files. The mathematical and experimental notebook cells are not changed.

## Files

- `assets/mamba-banner.svg` — cover illustration.
- `assets/hippo-memory-map.svg` — four-stage seminar map.
- `apply_colab_svg_patch.py` — deterministic patch script.

## Apply

From the repository root, run:

```bash
python notebooks/14_mamba/apply_colab_svg_patch.py
```

The script verifies that exactly one expected title cell and one `hippo-map` cell exist before writing. It leaves all other notebook cells untouched.

The image URLs point to `main`, so they resolve in Colab after this branch is merged into the default branch. For local Jupyter/VS Code, the assets are also present beside the notebook under `assets/`; the Markdown links can be changed to relative paths if preferred.
