"""Independent fits run concurrently, one per device slot, each in its own process.

Cross-validation folds, seeds and learning-rate arms are fits that share nothing but the frozen model they read, so
they parallelize without collectives: each runs as its own process seeing only its own devices, with its seed, data
order and numerics unchanged from a run alone. :func:`dispatch_fits` runs a list of them over the visible devices,
one fit per device at a time. A fit whose executed layers do not fit one device asks for two (``devices=2``) and takes
a pair.

The dispatcher knows nothing of row masks, seeds or what a fit runs: a :class:`FitSpec` carries its own command line,
so the same dispatcher runs an interpretune CLI fit or a component's script. Each fit's output directory receives its
log (``fit.log``) and its record (``fit_record.json``: command, devices, start, end, exit status), the provenance a
store or artifact written there is read beside.

Fits start in the order given. A fit waiting for its devices holds back the fits after it, so a two-device fit is never
starved by one-device fits overtaking it; place the two-device fits where the wait costs least. A failed fit is
recorded and the others run on.

Run from a file with ``python -m interpretune.runners.fits <specs.yaml>``, which exits non-zero naming each failed
fit. The file holds ``fits`` (a list of :class:`FitSpec` fields) and, optionally, ``devices``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FitSpec:
    """One fit to dispatch.

    Args:
        name: The fit's name, unique among the fits dispatched together.
        argv: The fit's command line.
        output_dir: The fit's own directory: its log and record are written there, and its command should write its
            outputs there too. Unique among the fits dispatched together.
        devices: How many devices the fit holds at once.
        env: Environment variables set for the fit's process, over the dispatcher's own. ``CUDA_VISIBLE_DEVICES`` is
            the dispatcher's to set.
    """

    name: str
    argv: Sequence[str]
    output_dir: str | Path
    devices: int = 1
    env: Mapping[str, str] = field(default_factory=dict)


@dataclass
class FitRecord:
    """What happened to one fit: the devices it ran on, when, and its exit status (``None`` if it never started)."""

    name: str
    argv: list[str]
    devices: list[str]
    output_dir: str
    start: str | None = None
    end: str | None = None
    returncode: int | None = None

    @property
    def ok(self) -> bool:
        """Whether the fit ran and exited with status zero."""
        return self.returncode == 0


def visible_devices() -> list[str]:
    """The devices this process may hand out: ``CUDA_VISIBLE_DEVICES``'s entries when it is set, otherwise one index
    per CUDA device torch counts."""
    listed = os.environ.get("CUDA_VISIBLE_DEVICES")
    if listed is not None:
        return [d.strip() for d in listed.split(",") if d.strip()]
    import torch

    return [str(i) for i in range(torch.cuda.device_count())]


def _check_specs(specs: Sequence[FitSpec], devices: Sequence[str]) -> None:
    if not devices:
        raise ValueError("no devices to dispatch fits on: pass `devices`, or make CUDA devices visible")
    for key in ("name", "output_dir"):
        values = [str(Path(getattr(s, key)).resolve()) if key == "output_dir" else s.name for s in specs]
        if dups := sorted({v for v in values if values.count(v) > 1}):
            raise ValueError(f"each fit needs its own {key}; shared by several fits: {dups}")
    for spec in specs:
        if type(spec.devices) is not int or not 1 <= spec.devices <= len(devices):
            raise ValueError(
                f"fit {spec.name!r} asks for {spec.devices!r} devices, but a slot holds 1 to {len(devices)} "
                f"(devices {list(devices)})"
            )
        if not spec.argv:
            raise ValueError(f"fit {spec.name!r} has no command")
        if "CUDA_VISIBLE_DEVICES" in spec.env:
            raise ValueError(f"fit {spec.name!r} sets CUDA_VISIBLE_DEVICES; the dispatcher assigns its devices")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _write_record(record: FitRecord) -> None:
    (Path(record.output_dir) / "fit_record.json").write_text(
        json.dumps(asdict(record), indent=2) + "\n", encoding="utf-8"
    )


def dispatch_fits(
    specs: Sequence[FitSpec], devices: Sequence[str] | None = None, *, poll_interval: float = 0.2
) -> list[FitRecord]:
    """Run ``specs`` concurrently, each in its own process on its own devices, one fit per device at a time.

    Args:
        specs: The fits, in the order they start.
        devices: The device ids to hand out (``CUDA_VISIBLE_DEVICES`` entries); by default :func:`visible_devices`.
        poll_interval: Seconds between checks for finished fits.

    Returns:
        One record per fit, in the order given. A fit that failed has a non-zero ``returncode``; the others still ran.

    Raises:
        ValueError: before anything starts, when there are no devices, two fits share a name or an output directory,
            a fit has no command, sets ``CUDA_VISIBLE_DEVICES`` itself, or asks for more devices than there are.
    """
    devices = list(visible_devices() if devices is None else devices)
    _check_specs(specs, devices)
    records = [FitRecord(s.name, list(s.argv), [], str(s.output_dir)) for s in specs]
    free, pending = list(devices), list(range(len(specs)))
    running: dict[int, tuple[subprocess.Popen, Any]] = {}
    try:
        while pending or running:
            while pending and specs[pending[0]].devices <= len(free):
                index = pending.pop(0)
                running[index] = _start(specs[index], records[index], free)
            for index, (process, log) in list(running.items()):
                if (code := process.poll()) is not None:
                    log.close()
                    record = records[index]
                    record.returncode, record.end = code, _now()
                    _write_record(record)
                    free = [d for d in devices if d in free or d in record.devices]
                    del running[index]
            if running:
                time.sleep(poll_interval)
    finally:
        for process, log in running.values():
            process.terminate()
            process.wait()
            log.close()
    return records


def _start(spec: FitSpec, record: FitRecord, free: list[str]) -> tuple[subprocess.Popen, Any]:
    """Start ``spec`` on the first of ``free`` devices it needs, taking them out of ``free``."""
    record.devices = [free.pop(0) for _ in range(spec.devices)]
    out = Path(spec.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **spec.env, "CUDA_VISIBLE_DEVICES": ",".join(record.devices)}
    log = open(out / "fit.log", "w", encoding="utf-8")
    record.start = _now()
    _write_record(record)
    return subprocess.Popen(list(spec.argv), env=env, stdout=log, stderr=subprocess.STDOUT), log


def load_fit_specs(path: str | Path) -> tuple[list[FitSpec], list[str] | None]:
    """The fits and devices a YAML or JSON file declares (``fits``: a list of :class:`FitSpec` fields; ``devices``:

    optional).
    """
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or not isinstance(data.get("fits"), list):
        raise ValueError(f"{path} must hold a mapping with a `fits` list")
    unknown = set(data) - {"fits", "devices"}
    if unknown:
        raise ValueError(f"{path} has keys {sorted(unknown)}; it takes `fits` and `devices`")
    devices = data.get("devices")
    return [FitSpec(**fit) for fit in data["fits"]], None if devices is None else [str(d) for d in devices]


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch the fits a file declares; exit status 1, naming each failed fit, if any failed."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m interpretune.runners.fits <specs.yaml>", file=sys.stderr)
        return 2
    specs, devices = load_fit_specs(args[0])
    records = dispatch_fits(specs, devices)
    for record in records:
        print(f"{record.name}: devices {','.join(record.devices)} exit {record.returncode}")
    failed = [r.name for r in records if not r.ok]
    if failed:
        print(f"failed fits: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
