// Every measured number on the site comes from here: the run's own records, read at build time.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

export const runId = "2026-12-15-h100-nvl";
// pnpm runs the build and the tests from website/.
const read = (name) => readFileSync(resolve("..", "results", runId, name), "utf8");

export const meta = JSON.parse(read("metadata.json"));
const records = read("samples.jsonl").trim().split("\n").map((line) => JSON.parse(line));

const [head, ...lines] = read("summary.csv").trim().split(/\r?\n/).map((line) => line.split(","));
const rows = lines.map((cells) =>
  Object.fromEntries(head.map((key, i) => [key, cells[i] === "" || isNaN(cells[i]) ? cells[i] : Number(cells[i])])),
);

const names = {
  q_proj: "Q projection",
  k_proj: "K projection",
  v_proj: "V projection",
  o_proj: "O projection",
  gate_proj: "Gate",
  up_proj: "Up",
  down_proj: "Down",
  lm_head: "LM head",
};
export const ops = meta.shapes_config.ops.map((o) => ({ id: o.op, k: o.k, n: o.n, name: names[o.op] }));
export const batches = meta.shapes_config.m_values;
export const minBatch = Math.min(...rows.filter((r) => r.stage === "L2").map((r) => r.m));

export const row = (stage, op, m) => rows.find((r) => r.stage === stage && r.op === op && r.m === m);
/** One stage over the shapes that the whole protocol supports. */
export const stage = (id) =>
  rows.filter((r) => r.stage === id && r.op !== "calibration" && r.m >= minBatch).sort((a, b) => a.median_ms - b.median_ms);
export const range = (id) => {
  const all = stage(id);
  return { min: all[0].median_ms, max: all.at(-1).median_ms };
};
export const samples = (id, op, m) =>
  records.filter((r) => r.stage === id && r.phase === "timed" && r.shape.op === op && r.shape.m === m).map((r) => r.host_ms);

export const peak = rows.filter((r) => r.op === "calibration").sort((a, b) => b.throughput_tops - a.throughput_tops)[0];
export const ratios = rows.filter((r) => r.stage === "L2").sort((a, b) => a.ratio_to_l0 - b.ratio_to_l0);

export const proofs = ops.map(({ id, name }) => {
  const of = (s) => records.find((r) => r.stage === s && r.shape.op === id);
  const verify = of("L3_verify");
  return {
    id,
    name,
    proveMs: of("L3_prove").host_ms,
    verifyMs: verify.info.worker_verify_ms,
    bytes: verify.info.proof_bytes,
    accepted: verify.info.accepted,
  };
});

export const count = {
  records: records.length,
  errors: records.filter((r) => r.status === "error").length,
  repeats: meta.experiment_config.measured_repeats,
  shapes: ops.length * batches.length,
  unsupported: ops.length * batches.filter((m) => m < minBatch).length,
};

export const int = (x) => Math.round(x).toLocaleString("en-GB");
/** Milliseconds as text, three significant figures. */
export const time = (ms) => {
  if (ms < 999.5) return `${ms.toPrecision(3)} ms`;
  const s = ms / 1000;
  return `${s >= 100 ? s.toFixed(1) : s.toPrecision(3)} s`;
};
export const span = ({ min, max }) => `${time(min)} to ${time(max)}`;
