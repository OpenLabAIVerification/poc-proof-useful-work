import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

from pouw_bench.pearl_backend import StageResult
from pouw_bench.records import (
    EASIEST_TARGET,
    HARDEST_TARGET,
    Job,
    Shape,
    Verdict,
    VerificationRequest,
    VerifierResponse,
    canonical_json,
)
from pouw_bench.runner import load_samples, run_experiment


ROOT = Path(__file__).resolve().parents[2]
FIXED_KEY_HEX = "11" * 32


@dataclass(frozen=True)
class _Call:
    method: str
    shape: Shape
    target: int


class FakeBackend:
    def __init__(
        self,
        *,
        fail_stage: str | None = None,
        fail_op: str | None = None,
        unsupported_stage: str | None = None,
        unsupported_op: str | None = None,
        unsupported_target: int | None = None,
        blocked_l3: bool = False,
    ) -> None:
        self.fail_stage = fail_stage
        self.fail_op = fail_op
        self.unsupported_stage = unsupported_stage
        self.unsupported_op = unsupported_op
        self.unsupported_target = unsupported_target
        self.blocked_l3 = blocked_l3
        self.calls: list[_Call] = []
        self._targets: dict[str, int] = {}
        self._keys: dict[str, str] = {}
        self._jobs = 0

    def new_job(self, shape: Shape, *, key: bytes, target: int) -> Job:
        self.calls.append(_Call("new_job", shape, target))
        assert len(key) == 32
        self._jobs += 1
        job_id = f"fake-{self._jobs}"
        self._targets[job_id] = target
        self._keys[job_id] = key.hex()
        return Job(
            job_id=job_id,
            shape=shape,
            public_inputs={
                "key_hex": key.hex(),
                "target": target,
                "fake": True,
            },
            expect_hit=False,
        )

    def prepare(self, job: Job) -> None:
        self.calls.append(_Call("prepare", job.shape, self._targets[job.job_id]))

    def release(self, job_or_id: Job | str) -> None:
        shape = job_or_id.shape if isinstance(job_or_id, Job) else Shape("released", 1, 1, 1)
        self.calls.append(_Call("release", shape, 0))

    def reference_output(self, job: Job) -> torch.Tensor:
        target = self._targets[job.job_id]
        self.calls.append(_Call("reference_output", job.shape, target))
        return torch.full(
            (job.shape.m, job.shape.n),
            fill_value=(job.shape.m * 31 + job.shape.k * 17 + job.shape.n) % 1000,
            dtype=torch.int32,
        )

    def _stage(
        self,
        method: str,
        stage: str,
        job: Job,
        artifact: object | None = None,
        substage_ms: dict[str, float] | None = None,
    ) -> StageResult:
        target = self._targets[job.job_id]
        self.calls.append(_Call(method, job.shape, target))
        if (
            self.fail_stage == stage
            and (self.fail_op is None or job.shape.op == self.fail_op)
        ):
            raise RuntimeError(f"synthetic failure in {stage}")
        if (
            self.unsupported_stage == stage
            and (self.unsupported_op is None or job.shape.op == self.unsupported_op)
            and (self.unsupported_target is None or target == self.unsupported_target)
        ):
            return StageResult(
                status="unsupported",
                artifact=None,
                detail=f"synthetic unsupported in {stage}",
            )
        return StageResult(
            status="ok",
            artifact=artifact,
            substage_ms=substage_ms or {},
        )

    def run_l0_int8(self, job: Job) -> StageResult:
        artifact = SimpleNamespace(output=self.reference_output(job), kind="int8", context_only=False)
        # Keep only the stage call in the log for stage call assertions.
        self.calls.pop()
        return self._stage("run_l0_int8", "L0_int8", job, artifact)

    def run_l0_bf16(self, job: Job) -> StageResult:
        artifact = SimpleNamespace(output=self.reference_output(job), kind="bf16", context_only=True)
        self.calls.pop()
        return self._stage("run_l0_bf16", "L0_bf16", job, artifact)

    def run_l1_commit(self, job: Job) -> StageResult:
        artifact = SimpleNamespace(noise_seed_a_hex="aa" * 32, noise_seed_b_hex="bb" * 32)
        return self._stage("run_l1_commit", "L1_commit", job, artifact)

    def run_l1_tensor_hash(self, job: Job) -> StageResult:
        artifact = SimpleNamespace(a_root_hex="cc" * 32, b_root_hex="dd" * 32)
        return self._stage("run_l1_tensor_hash", "L1_tensor_hash", job, artifact)

    def run_l1_noise(self, job: Job) -> StageResult:
        artifact = SimpleNamespace(
            shapes={"E_AL": [job.shape.m, 128]},
            noise_rank=128,
            noise_range=128,
        )
        return self._stage("run_l1_noise", "L1_noise", job, artifact)

    def run_l2(self, job: Job) -> StageResult:
        target = self._targets[job.job_id]
        input_result = self._stage("run_l2", "L2", job)
        if input_result.status != "ok":
            return input_result
        hit = target == EASIEST_TARGET
        opened = (
            SimpleNamespace(
                a_row_indices=list(range(16)),
                b_column_indices=list(range(16)),
                noise_rank=128,
                commitment_a_hex="aa" * 32,
                commitment_b_hex="bb" * 32,
            )
            if hit
            else None
        )
        artifact = SimpleNamespace(
            output=self.reference_output(job),
            transcript="00" * 64,
            transcript_tile=[0, 0],
            target_met=hit,
            opened_block=opened,
        )
        self.calls.pop()
        return StageResult(status="ok", artifact=artifact)

    def run_l3_prove(self, job: Job, l2_result: StageResult) -> StageResult:
        self.calls.append(
            _Call("run_l3_prove", job.shape, self._targets[job.job_id])
        )
        if self.blocked_l3:
            return StageResult(
                status="blocked",
                artifact=None,
                detail="L3 prove: RuntimeError: synthetic proof generation blocked",
            )
        assert l2_result.status == "ok"
        artifact = SimpleNamespace(
            proof_bytes=59724,
            cert_version=3,
            cert_version_name="CERT_VERSION_ZK_V3",
            proof_mode="zk_v3_dense",
            public_data_hex="00" * 164,
            proof_data_hex="00" * 59560,
            plain_proof_base64="AA==",
            output=l2_result.artifact.output,
            transcript=l2_result.artifact.transcript,
            transcript_tile=l2_result.artifact.transcript_tile,
            target_met=True,
            opened_block=l2_result.artifact.opened_block,
            kind="zk_proof",
            context_only=False,
        )
        return StageResult(
            status="ok",
            artifact=artifact,
            substage_ms={"plain_proof": 1.25, "zk_prove": 2.5},
        )

    def verification_request(self, job: Job, l3_result: StageResult) -> VerificationRequest:
        self.calls.append(
            _Call("verification_request", job.shape, self._targets[job.job_id])
        )
        artifact = l3_result.artifact
        return VerificationRequest(
            shape=job.shape,
            public_inputs=job.public_inputs,
            artifact={
                "proof": {
                    "proof_bytes": artifact.proof_bytes,
                    "cert_version": artifact.cert_version,
                    "cert_version_name": artifact.cert_version_name,
                    "proof_mode": artifact.proof_mode,
                }
            },
        )


def fake_verifier(_request: VerificationRequest) -> VerifierResponse:
    return VerifierResponse(
        verdict=Verdict(accepted=True, reason="fake verifier accepted"),
        worker_verify_ms=0.75,
        maxrss_bytes=2048,
    )


def write_configs(
    tmp_path: Path,
    *,
    ops: list[dict] | None = None,
    m_values: list[int] | None = None,
    warmup_repeats: int = 1,
    measured_repeats: int = 2,
    l3_m_values: list[int] | None = None,
    l3_repeats: int = 1,
) -> tuple[Path, Path]:
    if ops is None:
        ops = [{"op": "fake_proj", "k": 256, "n": 128, "per_layer": 1}]
    if m_values is None:
        m_values = [128]
    if l3_m_values is None:
        l3_m_values = [64]
    shapes = {
        "model": "fake",
        "provenance": {"note": "test fixture"},
        "layers": 2,
        "lm_head_per_token": 1,
        "m_values": m_values,
        "ops": ops,
    }
    shapes_path = tmp_path / "shapes.json"
    shapes_path.write_text(canonical_json(shapes), encoding="utf-8")
    experiment = {
        "fixed_key_hex": FIXED_KEY_HEX,
        "warmup_repeats": warmup_repeats,
        "measured_repeats": measured_repeats,
        "l3_m_values": l3_m_values,
        "l3_repeats": l3_repeats,
        "calibration_shapes": [[128, 256, 128]],
        "hit_rates": [1e-9, 1e-6, 1e-4],
    }
    config_path = tmp_path / "experiment.json"
    config_path.write_text(canonical_json(experiment), encoding="utf-8")
    return config_path, shapes_path


def test_metadata_phases_and_fixed_keys(tmp_path):
    config_path, shapes_path = write_configs(tmp_path)
    out_dir = tmp_path / "run-one"
    backend = FakeBackend()
    run_experiment(
        config_path,
        out_dir,
        resume=False,
        backend=backend,
        verify=fake_verifier,
        shapes_path=shapes_path,
    )

    metadata = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert isinstance(metadata["schema_version"], int)
    assert metadata["run_id"] == "run-one"
    assert metadata["started_utc"].endswith("Z")
    assert metadata["git_commit"]
    assert metadata["pearl_commit"] == "42dcf7777af880e4de14fe8334b35a76080aa64c"
    assert len(metadata["uv_lock_sha256"]) == 64
    assert len(metadata["config_sha256"]) == 64
    assert len(metadata["shapes_sha256"]) == 64
    assert isinstance(metadata["gpu"], dict)
    for key in ("python", "torch", "cuda", "rustc"):
        assert key in metadata["versions"]
    assert metadata["proof_mode"] == "zk_v3_dense"
    assert (out_dir / "run.log").exists()
    assert (out_dir / "run.log").stat().st_size > 0

    samples = load_samples(out_dir / "samples.jsonl")
    shape = Shape(op="fake_proj", m=128, k=256, n=128)
    l0_int8 = [
        record
        for record in samples
        if record.stage == "L0_int8" and record.shape == shape
    ]
    assert len(l0_int8) == 3
    phases = [record.phase for record in l0_int8]
    assert phases == ["warmup", "timed", "timed"]
    assert len({record.repeat for record in l0_int8}) == 3
    assert all(record.key_hex == FIXED_KEY_HEX for record in l0_int8)
    assert all(record.status == "ok" for record in l0_int8)
    assert all(record.host_ms is not None and record.host_ms >= 0 for record in l0_int8)

    l1_commit = [
        record
        for record in samples
        if record.stage == "L1_commit" and record.shape == shape
    ]
    assert len(l1_commit) == 1
    assert l1_commit[0].phase == "setup"

    # Every timed stage has exactly the configured warmup/timed records.
    for stage in ("L0_bf16", "L1_tensor_hash", "L1_noise", "L2"):
        stage_records = [
            record
            for record in samples
            if record.stage == stage and record.shape == shape
        ]
        assert [record.phase for record in stage_records] == [
            "warmup",
            "timed",
            "timed",
        ]

    # Calibration uses the calibration op and records plain int8 timings.
    calibration = [
        record
        for record in samples
        if record.stage == "L0_int8" and record.shape.op == "calibration"
    ]
    assert [record.phase for record in calibration] == ["warmup", "timed", "timed"]


def test_stage_exception_becomes_error_and_later_shapes_run(tmp_path):
    ops = [
        {"op": "op_a", "k": 256, "n": 128, "per_layer": 1},
        {"op": "op_b", "k": 256, "n": 128, "per_layer": 1},
    ]
    config_path, shapes_path = write_configs(tmp_path, ops=ops)
    out_dir = tmp_path / "run-error"
    backend = FakeBackend(fail_stage="L1_tensor_hash", fail_op="op_a")
    run_experiment(
        config_path,
        out_dir,
        resume=False,
        backend=backend,
        verify=fake_verifier,
        shapes_path=shapes_path,
    )
    samples = load_samples(out_dir / "samples.jsonl")
    shape_a = Shape("op_a", 128, 256, 128)
    shape_b = Shape("op_b", 128, 256, 128)
    errors = [
        record
        for record in samples
        if record.stage == "L1_tensor_hash"
        and record.shape == shape_a
        and record.status == "error"
    ]
    assert len(errors) == 1
    assert "synthetic failure in L1_tensor_hash" in errors[0].detail
    later = [
        record
        for record in samples
        if record.stage == "L1_tensor_hash"
        and record.shape == shape_b
        and record.status == "ok"
    ]
    assert len(later) == 3
    # The failed stage stops, but later stages for the same shape still run.
    assert any(
        record.stage == "L1_noise"
        and record.shape == shape_a
        and record.phase == "timed"
        for record in samples
    )


def test_unsupported_stage_is_written_once_and_not_retried(tmp_path):
    ops = [
        {"op": "op_a", "k": 256, "n": 128, "per_layer": 1},
        {"op": "op_b", "k": 256, "n": 128, "per_layer": 1},
    ]
    config_path, shapes_path = write_configs(tmp_path, ops=ops)
    out_dir = tmp_path / "run-unsupported"
    backend = FakeBackend(
        unsupported_stage="L2",
        unsupported_op="op_a",
        unsupported_target=HARDEST_TARGET,
    )
    run_experiment(
        config_path,
        out_dir,
        resume=False,
        backend=backend,
        verify=fake_verifier,
        shapes_path=shapes_path,
    )
    samples = load_samples(out_dir / "samples.jsonl")
    shape_a = Shape("op_a", 128, 256, 128)
    l2_a = [
        record
        for record in samples
        if record.stage == "L2" and record.shape == shape_a
    ]
    assert len(l2_a) == 1
    assert l2_a[0].status == "unsupported"
    assert "synthetic unsupported in L2" in l2_a[0].detail
    l2_calls = [
        call
        for call in backend.calls
        if call.method == "run_l2"
        and call.shape == shape_a
        and call.target == HARDEST_TARGET
    ]
    assert len(l2_calls) == 1
    shape_b = Shape("op_b", 128, 256, 128)
    assert any(
        record.stage == "L2"
        and record.shape == shape_b
        and record.phase == "timed"
        and record.status == "ok"
        for record in samples
    )


def test_forced_hit_l3_records_come_after_and_stay_separate_from_l2(tmp_path):
    config_path, shapes_path = write_configs(tmp_path)
    out_dir = tmp_path / "run-l3"
    backend = FakeBackend()
    run_experiment(
        config_path,
        out_dir,
        resume=False,
        backend=backend,
        verify=fake_verifier,
        shapes_path=shapes_path,
    )
    samples = load_samples(out_dir / "samples.jsonl")
    l3_records = [record for record in samples if record.stage.startswith("L3_")]
    assert {record.stage for record in l3_records} == {"L3_prove", "L3_verify"}
    assert all(record.phase == "l3" for record in l3_records)
    assert all(record.status == "ok" for record in l3_records)
    last_l2_index = max(
        index for index, record in enumerate(samples) if record.stage == "L2"
    )
    first_l3_index = min(
        index for index, record in enumerate(samples) if record.stage.startswith("L3_")
    )
    assert last_l2_index < first_l3_index

    # No L2 sample is recorded for the L3-only m value.
    assert not any(
        record.stage == "L2" and record.shape.m == 64 for record in samples
    )
    prove = next(record for record in samples if record.stage == "L3_prove")
    verify = next(record for record in samples if record.stage == "L3_verify")
    assert prove.info["proof_bytes"] == 59724
    assert prove.info["proof_mode"] == "zk_v3_dense"
    assert prove.info["cert_version_name"] == "CERT_VERSION_ZK_V3"
    assert verify.info["accepted"] is True
    assert verify.info["worker_verify_ms"] == 0.75
    assert verify.info["maxrss_bytes"] == 2048
    assert any(
        call.method == "new_job"
        and call.shape.m == 64
        and call.target == EASIEST_TARGET
        for call in backend.calls
    )


def test_blocked_proof_generation_records_labelled_fixture(tmp_path):
    config_path, shapes_path = write_configs(tmp_path)
    out_dir = tmp_path / "run-blocked"
    backend = FakeBackend(blocked_l3=True)
    fixture_calls = []

    def fixture_verifier():
        fixture_calls.append(1)
        return (
            Verdict(
                accepted=True,
                reason="fixture v2_stark_proof.bin (m=6144, n=4096, k=2048, rank=64): Verified",
            ),
            59724,
            3.5,
        )

    run_experiment(
        config_path,
        out_dir,
        resume=False,
        backend=backend,
        verify=fake_verifier,
        shapes_path=shapes_path,
        fixture_verifier=fixture_verifier,
    )
    assert fixture_calls == [1]
    samples = load_samples(out_dir / "samples.jsonl")
    blocked = [record for record in samples if record.stage == "L3_prove"]
    assert len(blocked) == 1
    assert blocked[0].status == "blocked"
    assert "synthetic proof generation blocked" in blocked[0].detail
    assert not any(record.stage == "L3_verify" for record in samples)
    fixture = [record for record in samples if record.stage == "L3_fixture_verify"]
    assert len(fixture) == 1
    assert fixture[0].status == "ok"
    assert fixture[0].info["fixture"] is True
    assert fixture[0].info["proof_bytes"] == 59724
    assert fixture[0].info["cert_version_name"] == "CERT_VERSION_ZK_V2_MOE"
    assert "fixture" in fixture[0].detail.lower()
    assert fixture[0].phase == "l3"


def test_resume_ignores_unterminated_final_line_and_skips_completed_keys(tmp_path):
    config_path, shapes_path = write_configs(
        tmp_path, warmup_repeats=1, measured_repeats=1
    )
    out_dir = tmp_path / "run-resume"
    backend = FakeBackend()
    run_experiment(
        config_path,
        out_dir,
        resume=False,
        backend=backend,
        verify=fake_verifier,
        shapes_path=shapes_path,
    )
    path = out_dir / "samples.jsonl"
    original = load_samples(path)
    assert len(original) > 0
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"stage":"L2","partial":')

    # The unterminated final line is ignored, not parsed as a sample.
    assert len(load_samples(path)) == len(original)

    backend2 = FakeBackend()
    run_experiment(
        config_path,
        out_dir,
        resume=True,
        backend=backend2,
        verify=fake_verifier,
        shapes_path=shapes_path,
    )
    resumed = load_samples(path)
    assert len(resumed) == len(original)
    assert not any(call.method != "release" for call in backend2.calls)
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_resume_runs_only_missing_repeat_key(tmp_path):
    config_path, shapes_path = write_configs(
        tmp_path, warmup_repeats=1, measured_repeats=2
    )
    out_dir = tmp_path / "run-resume-missing"
    backend = FakeBackend()
    run_experiment(
        config_path,
        out_dir,
        resume=False,
        backend=backend,
        verify=fake_verifier,
        shapes_path=shapes_path,
    )
    path = out_dir / "samples.jsonl"
    records = load_samples(path)
    shape = Shape("fake_proj", 128, 256, 128)
    target_l0 = [
        record
        for record in records
        if record.stage == "L0_int8"
        and record.shape == shape
        and record.phase == "timed"
    ]
    removed = target_l0[-1]
    kept = [record for record in records if record != removed]
    path.write_text(
        "".join(canonical_json(record) + "\n" for record in kept), encoding="utf-8"
    )

    backend2 = FakeBackend()
    run_experiment(
        config_path,
        out_dir,
        resume=True,
        backend=backend2,
        verify=fake_verifier,
        shapes_path=shapes_path,
    )
    resumed = load_samples(path)
    keys = [
        (record.stage, record.shape, record.repeat) for record in resumed
    ]
    assert len(keys) == len(set(keys))
    assert len(resumed) == len(records)
    # Completed stages were not retried at all.
    assert not any(
        call.method in ("run_l0_bf16", "run_l1_commit", "run_l1_tensor_hash", "run_l1_noise", "run_l3_prove")
        for call in backend2.calls
    )
    # Gate calls plus the single missing timed repeat for L0_int8.
    l0_calls = [
        call
        for call in backend2.calls
        if call.method == "run_l0_int8"
        and call.shape == shape
        and call.target == HARDEST_TARGET
    ]
    assert len(l0_calls) == 2


def test_metadata_records_shapes_config_for_validity_checks(tmp_path):
    config_path, shapes_path = write_configs(tmp_path)
    out_dir = tmp_path / "run-shapes-meta"
    run_experiment(
        config_path,
        out_dir,
        resume=False,
        backend=FakeBackend(),
        verify=fake_verifier,
        shapes_path=shapes_path,
    )
    metadata = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["shapes_config"]["m_values"] == [128]
    assert metadata["shapes_config"]["ops"][0]["op"] == "fake_proj"
    assert metadata["shapes_config"]["layers"] == 2
