#!/usr/bin/env python3
"""
Step 02b — project V-Dem down to the columns we need, once.

The full country-year V-Dem frame is roughly 27,000 rows by 4,600 columns.
`pyreadr` materialises the whole thing in memory and gets OOM-killed in a 4 GB
sandbox, so this script runs the load in a *child process* with an explicit
address-space cap. If the child dies, we say so plainly and the pipeline
continues without V-Dem rather than taking the whole run down with it.

Outputs
    data/interim/vdem_slim.csv    (only if the load succeeds)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import INTERIM, RAW, write_json  # noqa: E402

VDEM_DIR = RAW / "vdem"
OUT = INTERIM / "vdem_slim.csv"

CHILD = textwrap.dedent(
    """
    import json, resource, sys
    import pandas as pd, pyreadr

    cap = int(sys.argv[3])
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    keep = json.load(open(sys.argv[4]))
    res = pyreadr.read_r(sys.argv[1])
    key = next(iter(res))
    df = res[key]
    del res

    have = [c for c in keep if c in df.columns]
    missing = [c for c in keep if c not in df.columns]
    df = df[have]
    df.to_csv(sys.argv[2], index=False)
    print(json.dumps({"rows": len(df), "kept": have, "missing": missing}))
    """
)


def main() -> int:
    rdata = VDEM_DIR / "vdem.RData"
    keep_file = VDEM_DIR / "_keep_columns.json"
    if not rdata.exists() or not keep_file.exists():
        print("V-Dem raw files not present; run 00_fetch_data.py first. Skipping.")
        return 0

    # Keep the helper off the mounted volume: the host filesystem does not
    # always permit unlink, and a stray file in data/ would be confusing.
    script = Path(tempfile.gettempdir()) / "_ccp_vdem_child.py"
    script.write_text(CHILD, encoding="utf-8")

    # Leave headroom for the parent and the OS.
    cap = int(os.environ.get("CCP_VDEM_MEM_BYTES", 3_000_000_000))

    print(f"Loading V-Dem in a child process (address-space cap {cap/1e9:.1f} GB)")
    proc = subprocess.run(
        [sys.executable, str(script), str(rdata), str(OUT), str(cap), str(keep_file)],
        capture_output=True, text=True,
    )
    script.unlink(missing_ok=True)

    if proc.returncode != 0:
        print("  V-Dem load FAILED (most likely out of memory).")
        print(f"  stderr tail: {proc.stderr.strip()[-400:]}")
        print("  Continuing without V-Dem. The contemporary layer will fall back")
        print("  to World Bank indicators only, and state-capacity, corruption")
        print("  and polarisation constructs will be thinner. This is recorded")
        print("  in outputs/contemporary_coverage.json.")
        write_json({"vdem_available": False, "error": proc.stderr.strip()[-800:]},
                   INTERIM / "vdem_status.json")
        return 0

    try:
        info = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        info = {"raw_stdout": proc.stdout[-400:]}
    info["vdem_available"] = True
    if info.get("missing"):
        print(f"  note: {len(info['missing'])} requested column(s) absent upstream: "
              f"{info['missing']}")
    print(f"  wrote {OUT}  ({info.get('rows', '?')} rows, "
          f"{len(info.get('kept', []))} columns)")
    write_json(info, INTERIM / "vdem_status.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
