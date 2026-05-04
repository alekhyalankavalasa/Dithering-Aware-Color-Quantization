# Dithering-Aware Colour Quantization

This project is a research-demo interface for comparing:

- normal colour quantization,
- normal Floyd-Steinberg dithering,
- a proposed dithering-aware colour quantizer.

The proposed method, **DAQC**, uses a perceptual Lab-space palette, then refines that palette using the actual labels produced by error diffusion. The final output uses edge-aware perceptual error diffusion, blue-noise micro-dither, and low-frequency residual compensation so the palette is optimized for the dithered reconstruction rather than for isolated nearest-colour assignment.

## Run

```powershell
pip install -r requirements.txt
python web_app.py
```

Then open:

```text
http://127.0.0.1:5000
```

The older Streamlit prototype is still available with `streamlit run app.py`, but the polished presentation interface is `web_app.py`.

## Research Positioning

Good prior work shows that colour quantization and dithering should not be treated as fully separate stages. Puzicha et al.'s *On Spatial Quantization of Color Images* frames joint quantization and dithering as a cost-function problem, colour error diffusion work emphasizes perceptual spaces and HVS-shaped quantization noise, and model-based colour halftoning with Direct Binary Search minimizes perceived halftone error but is computationally expensive.

DAQC is designed as a practical middle path for a student paper:

1. **Dither-aware palette refinement**: update palette centroids using pixels assigned during error diffusion, not only nearest-colour K-means assignments.
2. **Perceptual diffusion space**: perform nearest-colour decisions and residual propagation in CIE Lab instead of raw RGB.
3. **Edge-aware residual control**: reduce cross-edge error diffusion to limit colour bleeding.
4. **Low-frequency compensation**: run a warm diffusion pass, estimate blurred residual, and precondition the final pass to reduce visible tone loss.
5. **Blue-noise micro-dither**: add weak high-frequency perturbation in smooth regions to break contouring while preserving edges.

The app reports RGB RMSE, PSNR, SSIM, mean CIEDE2000, low-frequency CIEDE2000, and a dither-aware perceptual loss:

```text
loss = 0.78 * low-frequency ΔE00 + 0.20 * mean ΔE00 + 0.02 * (100 * (1 - SSIM))
```

This score intentionally emphasizes the blurred colour reconstruction that human vision recovers from high-frequency dither texture. For the paper, evaluate on a fixed image set and compare against median cut, K-means, octree, ordered Bayer dithering, and Floyd-Steinberg.

## References

- Damera-Venkata, Evans, and Monga, *Color Error Diffusion Halftoning*, IEEE Signal Processing Magazine, 2003. https://users.ece.utexas.edu/~bevans/papers/2003/colorDiffusion/index.html
- Agar and Allebach, *Model-based color halftoning using direct binary search*, IEEE Transactions on Image Processing, 2005. https://doi.org/10.1109/TIP.2005.859380
- Celebi, *Improving the Performance of K-Means for Color Quantization*, Image and Vision Computing, 2011. https://arxiv.org/abs/1101.0395
- Temel and AlRegib, *CSV: Image Quality Assessment Based on Color, Structure, and Visual System*, Signal Processing: Image Communication, 2016. https://arxiv.org/abs/1810.06464
