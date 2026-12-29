import assert from "node:assert/strict";
import { test } from "node:test";
import * as run from "./run.mjs";
import { A, B, job, mul, wins } from "./toy.mjs";

test("the records say what the README says", () => {
  assert.equal(run.count.records, 7243);
  assert.equal(run.minBatch, 128);
  assert.equal(run.count.unsupported, 40);
  assert.equal(run.span(run.range("L2")), "538 ms to 285.5 s");
  assert.equal(run.span(run.range("L1_noise")), "103 ms to 661 ms");
  assert.equal(run.span(run.range("L0_int8")), "0.113 ms to 1.64 ms");
  assert.equal(run.stage("L2").length, 32);
  assert.ok(run.proofs.length === 8 && run.proofs.every((p) => p.accepted && p.bytes === 59724));
});

test("removing the noise gives back the plain product, whatever the key", () => {
  const plain = mul(A, B);
  const seen = new Set();
  for (let key = 1; key <= 200; key++) {
    const { clean, noised, tiles } = job(key);
    assert.deepEqual(clean, plain);
    assert.notDeepEqual(noised, plain);
    seen.add(tiles[0].hash);
  }
  assert.equal(seen.size, 200);
});

test("tiles win about as often as the target says", () => {
  const tiles = Array.from({ length: 500 }, (_, k) => job(k + 1).tiles).flat();
  const rate = tiles.filter((t) => wins(t, 0.1)).length / tiles.length;
  assert.ok(Math.abs(rate - 0.1) < 0.02, `rate ${rate}`);
});
