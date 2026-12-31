# Line 3 (JCIM) · Final Frozen Main Figures (`figures/jcim_final/`)

- **Target journal**: *Journal of Chemical Information and Modeling* (JCIM, ACS, 178 mm / 7.0 in double-column)
- **Workflow**: Complete v6.1 4-Stage `figkit` + `M5 Studio` pipeline (zero skipping, zero downgrade)
  - **Stage 1 (`l3-jcim-stage1`)**: User-selected 5 whole-figure blueprints (`CNSV5_FIG1A_nature_2026_pmc13275300`, `CNSV5_WHOLEFIG_current_biology_2026_pmc13784731_fig4`, `CNSV5_WHOLEFIG_nature_cell_biology_2026_pmc13751312_fig3`, `PMC13642036_F2`, `PMC7618434_F4`).
  - **Stage 2 (`l3-jcim-stage2`)**: 36/36 user-locked sub-panel recipes (`gate_ok=true, gate_errors=0`).
  - **Stage 3**: Multi-round blind `figure-art-editor`, `figure-geometry-check`, and `story_readback` polish to `0 / 0 / 0 / 0 / 0` text issues and `m5-studio audit-polish PASS` (`errors=0`).
  - **Stage 4a (`l3-jcim-stage4a-colour-ref`)**: User-selected 4 ★3 top-journal `11–14`-colour reference figures.
  - **Stage 4b (`l3-jcim-stage4b-colour`)**: User-selected **`S2`** (*Current Biology 2026*, `CNSV5_WHOLEFIG_current_biology_2026_pmc13784731_fig4`, 14 semantic & companion colour roles, `C2=Keep, C3=Keep, C4=DefaultDepth`, CVD-checked via `colorspacious`).

## Included Files
- `fig1.{svg,pdf,png}`, `fig2.{svg,pdf,png}`, `fig3.{svg,pdf,png}`, `fig4.{svg,pdf,png}`, `fig5.{svg,pdf,png}` (600 dpi PNG, Inkscape TrueType PDF, editable Arial SVG)
- `fig{1..5}.audit.json` & `fig{1..5}.story.json` (**`0 / 0 / 0 / 0 / 0` text issues**, `0` story checks)
- `palettes.json` (active system `S2`: `natural=#C61013`, `denovo=#0E6FB5`, `mpnn=#1B7A62`, `ffn_ko=#3CAEE4`, `frust_hi=#F59C66`, `frust_mid=#FBBE38`, `attn_ko=#8E3A78`, `destab=#31475C`, `hero=#C94894`, `warm_grey=#A8A59E`)
- `inkscape/fig{1..5}.svg` (grouped Inkscape-editable copies)
- `toc/toc_graphic_jcim.{png,tif,pdf,svg}` (JCIM TOC Graphic, `82.5 × 44.5 mm` / `3.25 × 1.75 in`, 600 dpi)
- `art_editor_final.json` & `geometry_check_final.json` (verified blind review receipts)

## Exact Rebuild Command
```bash
/Users/vv/Documents/Bioinformatics/bin/python3 figures/jcim_v1/scripts/compose_jcim_stage3.py \
  --palettes figures/jcim_final/palettes.json --pal S2 \
  --panels-out figures/jcim_final/panels --composed-out figures/jcim_final
```
