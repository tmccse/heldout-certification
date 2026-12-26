"""Copy the saved result tables of a finished run into this repository, and check them before they are made public.

    python tools/collect_results.py --src /path/to/working/folder            (add --dry-run to only list)

Copies tables, frozen models and sample lists; leaves out expression matrices, downloads and caches.
Two things are changed on the way: files named sealed_* become test_*, as the notebooks here expect,
and nothing is copied that holds one of the words given with --forbid or a home folder path."""
import argparse, re, shutil, sys
from pathlib import Path
KEEP = ["results/N*/*.csv", "results/N*/*.json", "results/N*/*.R", "results/N*/frozen/*", "data/processed/tumour_samples.csv", "data/processed/splits.csv", "data/processed/genes.csv",
        "data/processed/cohort_summary.csv", "data/cptac/cptac_samples.csv", "data/cptac_corrected/cptac_samples.csv", "data/gdc_ext/ext_samples.csv", "data/**/gdc_release.json"]
NOTEBOOKS = "N15 N16 N18 N19 N20 N21 N22 N23 N24 N26 N27 N28 N29 N30 N31 N32 N33".split()
ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--max-mb", type=float, default=50); ap.add_argument("--forbid", nargs="*", default=[]); a = ap.parse_args()
src, dst = Path(a.src).expanduser().resolve(), Path(__file__).resolve().parents[1]
if not src.is_dir(): sys.exit(f"not a folder: {src}")
if src == dst: sys.exit("--src must be the working folder, not this repository")
bad = re.compile("|".join([r"/home/\w", r"/root/", r"/Users/\w"] + [re.escape(w) for w in a.forbid]).encode(), re.I)
n, held, big = 0, [], []
for p in sorted({p for g in KEEP for p in src.glob(g) if p.is_file()}):
    r = p.relative_to(src)
    if r.parts[0] == "results" and r.parts[1] not in NOTEBOOKS: continue
    if p.stat().st_size > a.max_mb * 1e6: big.append(f"{r} ({p.stat().st_size / 1e6:.0f} MB)"); continue
    b = p.read_bytes(); m = bad.search(b)
    if m: held.append(f"{r}: ...{b[max(0, m.start() - 20):m.end() + 40]!r}"); continue
    t = dst / r.parent / re.sub("^sealed_", "test_", r.name); n += 1; print(f"{p.stat().st_size / 1e3:9.0f} kB  {t.relative_to(dst)}")
    if not a.dry_run: t.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, t)
print(f"\n{'would copy' if a.dry_run else 'copied'} {n} files")
missing = [k for k in NOTEBOOKS if not (src / "results" / k).is_dir()]
if missing: print("no results folder for:", ", ".join(missing))
if big: print(f"\nnot copied, larger than {a.max_mb:.0f} MB:", *big, sep="\n  ")
if held: print("\nNOT copied, please look at these:", *held, sep="\n  ")
