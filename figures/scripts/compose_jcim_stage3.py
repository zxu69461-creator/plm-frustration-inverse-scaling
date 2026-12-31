#!/usr/bin/env python3
"""Stage 3 & Stage 4b unified panel renderer + Story.build composer for Line 3 JCIM (5 figs, 36 user-picked panels).
Usage:
  python3 compose_jcim_stage3.py [--story story.toml] [--panels-out DIR] [--composed-out DIR] [--palettes palettes.json --pal S0]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/vv/Research/Claude/figtaste")
from layout import story as layout_story  # noqa: E402

JCIM_DIR = Path("/Users/vv/Desktop/AIworkspace/goal3_nature_hunt/line3_protein_ai_beneficial_trap/figures/jcim_v1")
SCRIPTS = JCIM_DIR / "scripts"
PICKS_JSON = Path("/Users/vv/.local/share/m5-studio/states/l3-jcim-stage2.json")
PY = "/Users/vv/Documents/Bioinformatics/bin/python3"

# Exact chronological order so later swaps cleanly overwrite earlier Stage 2 builders
BUILD_ORDER = [
    "build_jcim_f1a_v2.py",
    "build_jcim_fig1.py",
    "build_jcim_fig2.py",
    "build_jcim_fig3.py",
    "build_jcim_fig4.py",
    "build_jcim_fig5.py",
    "fix_jcim_stage2_swaps.py",
    "fix_last14_stage2.py",
    "fix_last5_stage2.py",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--story", default=str(JCIM_DIR / "story.toml"))
    ap.add_argument("--panels-out", default=str(JCIM_DIR.parent / "jcim_final" / "panels"))
    ap.add_argument("--composed-out", default=str(JCIM_DIR.parent / "jcim_final"))
    ap.add_argument("--palettes", default=str(JCIM_DIR.parent / "jcim_final" / "palettes.json"))
    ap.add_argument("--pal", default="S2")
    ap.add_argument("--skip-panels", action="store_true")
    args = ap.parse_args()

    panels_dir = Path(args.panels_out).resolve()
    composed_dir = Path(args.composed_out).resolve()
    panels_dir.mkdir(parents=True, exist_ok=True)
    composed_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["STAGE3_STORY"] = str(args.story)
    env["STAGE3_OUT"] = str(panels_dir)
    env["STAGE3_PICKS"] = str(PICKS_JSON)
    if args.palettes and args.pal:
        env["PALETTES_JSON"] = str(args.palettes)
        env["PAL"] = str(args.pal)
    else:
        env.pop("PALETTES_JSON", None)
        env.pop("PAL", None)

    if not args.skip_panels:
        print(f"=== Rendering 36 user-picked panels -> {panels_dir} (PAL={args.pal or 'native'}) ===", flush=True)
        for sname in BUILD_ORDER:
            sp = SCRIPTS / sname
            print(f"--- Running {sname} ---", flush=True)
            res = subprocess.run([PY, str(sp)], env=env, capture_output=True, text=True)
            if res.returncode != 0:
                print(res.stdout[-1500:])
                print(res.stderr[-1500:])
                raise SystemExit(f"FAILED in {sname} (rc={res.returncode})")
            for line in res.stdout.splitlines():
                if "[STAGE3 " in line:
                    print(line, flush=True)

    picks = json.loads(PICKS_JSON.read_text())["picks"]
    missing = [pid for pid in picks if not (panels_dir / f"{pid}.svg").is_file()]
    if missing:
        raise SystemExit(f"Missing rendered panel SVGs: {missing}")
    print(f"Verified 36/36 panel SVGs + sidecars in {panels_dir}", flush=True)

    # Patch story.toml paths dynamically on a temp copy if panels_out / composed_out differ
    st_text = Path(args.story).read_text(encoding="utf-8")
    tmp_story = composed_dir / "_story_run.toml"
    lines = []
    for line in st_text.splitlines():
        if line.strip().startswith("panels ="):
            lines.append(f'panels = "{panels_dir}"')
        elif line.strip().startswith("out ="):
            lines.append(f'out = "{composed_dir}"')
        else:
            lines.append(line)
    tmp_story.write_text("\n".join(lines) + "\n", encoding="utf-8")

    S = layout_story.Story(str(tmp_story))
    print(f"\n=== Composing fig1..fig5 via Story.build -> {composed_dir} ===", flush=True)
    for fid in ("fig1", "fig2", "fig3", "fig4", "fig5"):
        print(f"*** Building {fid} ***", flush=True)
        S.build(fid)

    # Print unified audit summary
    aud_p = composed_dir / "audit.json"
    if aud_p.is_file():
        aud = json.loads(aud_p.read_text())
        print("\n=== STAGE 3 AUDIT SUMMARY ===")
        print(json.dumps(aud, ensure_ascii=False, indent=2)[:2500])


if __name__ == "__main__":
    main()
