import json
from pathlib import Path

import pytest

from pouw_bench import __main__ as cli
from pouw_bench.records import Shape, canonical_json
from pouw_bench.runner import SampleRecord


def make_run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "metadata.json").write_text("{}", encoding="utf-8")
    shape = Shape("op", 128, 256, 128)
    record = SampleRecord(
        stage="L0_int8",
        shape=shape,
        repeat=0,
        phase="timed",
        status="ok",
        host_ms=1.0,
        gpu_ms=1.0,
    )
    (run_dir / "samples.jsonl").write_text(
        canonical_json(record) + "\n", encoding="utf-8"
    )
    return run_dir


def test_cli_report_writes_summary_files(tmp_path, capsys):
    run_dir = make_run_dir(tmp_path)
    code = cli.main(["report", "--run", str(run_dir)])
    assert code == 0
    assert (run_dir / "summary.csv").exists()
    assert (run_dir / "summary.md").exists()


def test_cli_validate_exit_status_reflects_issue_list(tmp_path, monkeypatch, capsys):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.setattr(cli, "validate_run", lambda path: ["broken thing"])
    code = cli.main(["validate", "--run", str(run_dir)])
    assert code == 1
    assert "broken thing" in capsys.readouterr().out

    monkeypatch.setattr(cli, "validate_run", lambda path: [])
    code = cli.main(["validate", "--run", str(run_dir)])
    assert code == 0


def test_cli_run_checks_gpu_and_passes_resume(tmp_path, monkeypatch):
    calls = []

    def fake_identity():
        return {
            "name": "NVIDIA H100 NVL",
            "available": True,
            "compute_processes": [],
        }

    def fake_run(config_path, out_dir, *, resume=True):
        calls.append((Path(config_path), Path(out_dir), resume))

    monkeypatch.setattr(cli, "gpu_identity", fake_identity)
    monkeypatch.setattr(cli, "run_experiment", fake_run)
    config = tmp_path / "experiment.json"
    config.write_text("{}", encoding="utf-8")
    out = tmp_path / "out"
    code = cli.main(
        [
            "run",
            "--out",
            str(out),
            "--config",
            str(config),
            "--resume",
        ]
    )
    assert code == 0
    assert calls == [(config, out, True)]


def test_cli_run_aborts_if_another_gpu_process_is_present(tmp_path, monkeypatch, capsys):
    def fake_identity():
        return {
            "name": "NVIDIA H100 NVL",
            "available": True,
            "compute_processes": [
                {"pid": 12345, "process_name": "other.py", "used_memory_mib": 100}
            ],
        }

    called = []
    monkeypatch.setattr(cli, "gpu_identity", fake_identity)
    monkeypatch.setattr(cli, "run_experiment", lambda *a, **k: called.append(1))
    code = cli.main(["run", "--out", str(tmp_path / "out")])
    assert code != 0
    assert not called
    assert "process" in capsys.readouterr().err.lower()


def test_cli_run_requires_h100_nvl(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "gpu_identity",
        lambda: {"name": "NVIDIA A100", "available": True, "compute_processes": []},
    )
    called = []
    monkeypatch.setattr(cli, "run_experiment", lambda *a, **k: called.append(1))
    code = cli.main(["run", "--out", str(tmp_path / "out")])
    assert code != 0
    assert not called
    assert "H100 NVL" in capsys.readouterr().err


def test_run_experiment_script_exists_and_checks_h100():
    root = Path(__file__).resolve().parents[2]
    script = root / "harness" / "scripts" / "run_experiment.sh"
    assert script.exists()
    text = script.read_text(encoding="utf-8")
    assert "env.sh" in text
    assert "H100 NVL" in text
    assert "pouw_bench run" in text


def test_cli_run_accepts_optional_shapes_path(tmp_path, monkeypatch):
    calls = []

    def fake_identity():
        return {"name": "NVIDIA H100 NVL", "available": True, "compute_processes": []}

    def fake_run(config_path, out_dir, *, resume=True, shapes_path=None):
        calls.append((Path(config_path), Path(out_dir), resume, Path(shapes_path)))

    monkeypatch.setattr(cli, "gpu_identity", fake_identity)
    monkeypatch.setattr(cli, "run_experiment", fake_run)
    config = tmp_path / "experiment.json"
    config.write_text("{}", encoding="utf-8")
    shapes = tmp_path / "shapes.json"
    shapes.write_text("{}", encoding="utf-8")
    out = tmp_path / "out"
    code = cli.main(
        [
            "run",
            "--out",
            str(out),
            "--config",
            str(config),
            "--shapes",
            str(shapes),
        ]
    )
    assert code == 0
    assert calls == [(config, out, False, shapes)]
