from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from pouw_bench.config import iter_shapes, load_shapes


def test_shapes_match_qwen25_32b_config():
    cfg = load_shapes(ROOT / "harness/configs/shapes.json")
    got = [(o["op"], o["k"], o["n"], o["per_layer"]) for o in cfg["ops"]]
    assert got == [
        ("q_proj", 5120, 5120, 1),
        ("k_proj", 5120, 1024, 1),
        ("v_proj", 5120, 1024, 1),
        ("o_proj", 5120, 5120, 1),
        ("gate_proj", 5120, 27648, 1),
        ("up_proj", 5120, 27648, 1),
        ("down_proj", 27648, 5120, 1),
        ("lm_head", 5120, 152064, 0),
    ]
    assert cfg["m_values"] == [1, 8, 16, 32, 64, 128, 256, 512, 1024]
    assert cfg["layers"] == 64
    assert cfg["lm_head_per_token"] == 1
    assert sum(o["per_layer"] for o in cfg["ops"]) == 7


def test_iter_shapes_yields_72_positive_shapes_including_m1():
    cfg = load_shapes(ROOT / "harness/configs/shapes.json")
    shapes = list(iter_shapes(cfg))
    assert len(shapes) == 8 * 9 == 72
    assert len({(s.op, s.m, s.k, s.n) for s in shapes}) == 72
    assert 1 in {s.m for s in shapes}
    assert all(s.m > 0 and s.k > 0 and s.n > 0 for s in shapes)
    assert {s.op for s in shapes} == {o["op"] for o in cfg["ops"]}


def test_config_records_dimension_and_token_range_provenance():
    cfg = load_shapes(ROOT / "harness/configs/shapes.json")
    provenance = cfg["provenance"]
    assert "Qwen2.5-32B-Instruct" in provenance["dimensions"]
    assert "max_num_seqs" in provenance["decode_range"]
    assert "VA_TOKCAP" in provenance["prefill_range"]
    assert "exp/varena/scripts/reproduce/reference.env" in provenance["prefill_range"]
