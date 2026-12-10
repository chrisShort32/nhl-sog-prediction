"""Load the latest pipeline outputs into the dashboard database.

Runs the backend's loaders inside the `dashboard` container (services/infra):
  app.loader_v2  - v2 schema used by /api/v2 (reads this pipeline folder, mounted at /pipeline)
  app.loader     - v1 tables used by the current frontend (reads dashboard_data/latest)
Called at the end of the daily job and after the pre-game job. A failure is
reported but never fails the pipeline: the outputs on disk are already complete.
"""
from __future__ import annotations

import subprocess

CONTAINER = "dashboard"
LOADERS = [
    ["python", "-m", "app.loader_v2"],
    ["python", "-m", "app.loader"],
]


def main(days: int | None = None) -> bool:
    ok = True
    for cmd in LOADERS:
        full = ["docker", "exec", CONTAINER, *cmd]
        if days is not None and cmd[-1] == "app.loader_v2":
            full += ["--days", str(days)]
        try:
            r = subprocess.run(full, capture_output=True, text=True, timeout=1800)
        except Exception as e:  # docker missing, container down, timeout
            print(f"WARNING: {' '.join(cmd)} could not run: {type(e).__name__}: {e}")
            ok = False
            continue
        tail = (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]
        if r.returncode == 0:
            print(f"DB load ok ({cmd[-1]}): {tail[0][:300]}")
        else:
            print(f"WARNING: DB load failed ({cmd[-1]}, exit {r.returncode}): {tail[0][:300]}")
            ok = False
    return ok


if __name__ == "__main__":
    main()
