# Seminar 14 · Colab artwork

Open `seminar14_mamba_colab.ipynb` for the Markdown version. Its cover and memory map use two standalone SVG files. The map links to the full-size drawing for zooming. Both images are loaded from GitHub, so viewing this version needs a network connection.

- `assets/mamba-banner.svg` keeps the title clear of the signal.
- `assets/hippo-memory-map.svg` preserves the original four stages, all 21 TeX expressions, the input to Attention and the final seminar roadmap. Equations are vector outlines typeset with KaTeX. The source TeX is in the SVG labels. No math rendering extension or web font is required to display the drawing.

The notebook and script pin the artwork to `4623e78d9c111443a93e3e3dfb409d95f8bb8362` so that they refer to the same images before and after merge. When changing the artwork, commit the assets first and update `ARTWORK_REVISION` in the script.

## Rebuild the Colab copy

Run the following commands from the repository root. This preserves the canonical notebook.

```bash
cd notebooks/14_mamba
python apply_colab_svg_patch.py --output seminar14_mamba_colab.ipynb
```

Omitting `--output` applies the same change to the local canonical notebook in place, as in the original patch. The script checks that each source cell occurs exactly once. The two affected cells are the title and the map, at zero-based indices 2 and 3 in the reviewed version. All code, outputs and other cells stay unchanged.
