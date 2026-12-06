"""Parse sweep.sh / smoke.sbatch logs into one CSV.  Usage: python3 analysis/parse_sweep.py <log or dir> [...]"""
import csv
import re
import sys
from pathlib import Path

POINT = re.compile(r"CS598_POINT (.*)")
TIME = re.compile(r"dramSolRatio(?:WithSkip)?: ([\d.]+)% \(([\d.]+) ms")
SKIPPED = re.compile(r"kernel skippedBlockCount: (\d+)/(\d+)")
KERNEL = re.compile(r"CS598_KERNEL (.*)")
PLACEMENT = re.compile(r"CS598_PLACEMENT (.*)")
M2 = re.compile(r"CS598_M2 mismatches=(\d+)")


def parse(log):
    rows, cur, variant, tags = [], None, log.stem, {}
    for line in log.read_text().splitlines():
        if line.startswith("--- variant="):
            tags = dict(kv.split("=", 1) for kv in line[4:].split())
            variant = tags.pop("variant")
        if m := POINT.search(line):
            fields = dict(kv.split("=", 1) for kv in m[1].split())
            cur = {"variant": variant, **tags, **fields, "skipped": None, "total_blocks": None}
        elif cur and (m := KERNEL.search(line)):
            cur |= dict(kv.split("=", 1) for kv in m[1].split())
        elif cur and (m := PLACEMENT.search(line)):
            cur |= {f"place_{k}": v for k, v in (kv.split("=", 1) for kv in m[1].split())}
        elif cur and (m := M2.search(line)):
            cur["m2_mismatches"] = int(m[1])
        elif cur and (m := SKIPPED.search(line)):
            cur["skipped"], cur["total_blocks"] = int(m[1]), int(m[2])
        elif cur and (m := TIME.search(line)):
            rows.append(cur | {"dram_sol_pct": float(m[1]), "ms": float(m[2]), "log": str(log)})
            cur = None
    return rows


def main(paths):
    logs = []
    for p in map(Path, paths):
        logs += sorted(p.glob("*.log")) + sorted(p.glob("*.out")) if p.is_dir() else [p]
    rows = [r for log in logs for r in parse(log)]
    if not rows:
        sys.exit("no CS598_POINT rows found")
    out = (Path(paths[0]) if Path(paths[0]).is_dir() else Path(paths[0]).parent) / "sweep.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
