"""Independent fits dispatched one per device slot, each in its own process (#1309, form 1)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

from interpretune.runners.fits import FitSpec, dispatch_fits, main

# a fit that records the devices it was given and when it ran, as only the running process can
STUB = (
    "import json, os, sys, time\n"
    "start = time.time(); time.sleep(float(sys.argv[2])); end = time.time()\n"
    "json.dump({'devices': os.environ['CUDA_VISIBLE_DEVICES'], 'start': start, 'end': end},"
    " open(sys.argv[1], 'w', encoding='utf-8'))\n"
    "sys.exit(int(sys.argv[3]))\n"
)


def _spec(tmp_path: Path, name: str, devices: int = 1, seconds: float = 0.4, code: int = 0) -> FitSpec:
    out = tmp_path / name
    return FitSpec(name, [sys.executable, "-c", STUB, str(out / "stub.json"), str(seconds), str(code)], out, devices)


def _ran(tmp_path: Path, name: str) -> dict:
    return json.loads((tmp_path / name / "stub.json").read_text(encoding="utf-8"))


def _overlap(a: dict, b: dict) -> bool:
    return a["start"] < b["end"] and b["start"] < a["end"]


def test_six_fits_on_two_devices_run_in_three_rounds_one_per_device(tmp_path):
    names = [f"fold{i}" for i in range(6)]
    records = dispatch_fits([_spec(tmp_path, n) for n in names], ["0", "1"], poll_interval=0.02)
    assert all(r.ok for r in records)
    runs = {n: _ran(tmp_path, n) for n in names}
    for device in ("0", "1"):
        on_device = sorted((r for r in runs.values() if r["devices"] == device), key=lambda r: r["start"])
        assert len(on_device) == 3  # three rounds
        assert not any(_overlap(a, b) for a, b in zip(on_device, on_device[1:]))  # one fit at a time
    assert all(sum(_overlap(a, b) for b in runs.values()) <= 2 for a in runs.values())  # itself and one other
    record = json.loads((tmp_path / "fold0" / "fit_record.json").read_text(encoding="utf-8"))
    assert record["returncode"] == 0 and record["devices"] == [runs["fold0"]["devices"]]
    assert record["start"] and record["end"]


def test_a_two_device_fit_takes_a_pair_and_holds_back_later_fits(tmp_path):
    specs = [_spec(tmp_path, "a"), _spec(tmp_path, "b", seconds=0.8), _spec(tmp_path, "pair", 2), _spec(tmp_path, "c")]
    records = dispatch_fits(specs, ["0", "1"], poll_interval=0.02)
    assert [r.devices for r in records] == [["0"], ["1"], ["0", "1"], ["0"]]
    a, b, pair, c = (_ran(tmp_path, n) for n in ("a", "b", "pair", "c"))
    assert pair["devices"] == "0,1"
    assert pair["start"] >= max(a["end"], b["end"])
    assert c["start"] >= pair["end"]  # it does not overtake the pair, which would delay it


def test_a_failed_fit_is_recorded_and_the_others_run(tmp_path, capsys):
    fits = [_spec(tmp_path, "good", seconds=0.1), _spec(tmp_path, "bad", seconds=0.1, code=3)]
    spec_file = tmp_path / "fits.yaml"
    spec_file.write_text(
        encoding="utf-8",
        data=yaml.safe_dump(
            {
                "devices": ["7"],
                "fits": [{"name": f.name, "argv": list(f.argv), "output_dir": str(f.output_dir)} for f in fits],
            }
        ),
    )
    assert main([str(spec_file)]) == 1
    assert "failed fits: bad" in capsys.readouterr().err
    assert _ran(tmp_path, "good")["devices"] == "7"
    assert json.loads((tmp_path / "bad" / "fit_record.json").read_text(encoding="utf-8"))["returncode"] == 3


def test_bad_specs_are_refused_before_anything_starts(tmp_path):
    with pytest.raises(ValueError, match=r"fit 'big' asks for 3 devices, but a slot holds 1 to 2"):
        dispatch_fits([_spec(tmp_path, "ok"), _spec(tmp_path, "big", 3)], ["0", "1"])
    assert not (tmp_path / "ok").exists()
    with pytest.raises(ValueError, match=r"each fit needs its own name; shared by several fits: \['x'\]"):
        dispatch_fits([_spec(tmp_path, "x"), _spec(tmp_path, "x")], ["0"])
    shared = FitSpec("y", ["true"], tmp_path / "x")
    with pytest.raises(ValueError, match="each fit needs its own output_dir"):
        dispatch_fits([_spec(tmp_path, "x"), shared], ["0"])
    with pytest.raises(ValueError, match="sets CUDA_VISIBLE_DEVICES"):
        dispatch_fits([FitSpec("z", ["true"], tmp_path / "z", env={"CUDA_VISIBLE_DEVICES": "0"})], ["0"])
    with pytest.raises(ValueError, match="no devices to dispatch fits on"):
        dispatch_fits([_spec(tmp_path, "w")], [])
