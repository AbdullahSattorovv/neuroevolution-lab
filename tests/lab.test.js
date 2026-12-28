const test = require("node:test");
const assert = require("node:assert");
const Lab = require("../lab.js");

const evolve = (seed, gens) => { const E = Lab.evolution(seed, true); while (E.gen < gens) E.tick(); return E; };

test("evolution is reproducible from its seed", () => {
  assert.deepStrictEqual(evolve(3, 5).champion, evolve(3, 5).champion);
});

test("randomized training solves held-out 180 px pipes", () => {
  assert.ok(Lab.heldOut(evolve(1, 30).champion, 180) >= 0.9);
});

test("PPO learns to solve held-out 180 px pipes", () => {
  const E = Lab.ppo(1);
  while (E.steps < 200000) E.train();
  assert.ok(Lab.heldOut(E.policy, 180) >= 0.9);
});

test("inspect() reports the same decision the network acts on", () => {
  const E = evolve(1, 3), x = [-0.4, 0.5, 0.2];
  assert.strictEqual(Lab.inspect(E.champion, x).output, Lab.forward(E.champion, x));
  const P = Lab.ppo(1);
  P.train();
  assert.strictEqual(P.inspect(x).flap, P.policy(x));
});

test("sensor noise is bounded, repeatable and off by default", () => {
  const x = [-0.4, 0.5, 0.2];
  assert.strictEqual(Lab.sense(x, 0, Lab.rng(1)), x);
  const noisy = Lab.sense(x, 20, Lab.rng(1));
  assert.deepStrictEqual(noisy, Lab.sense(x, 20, Lab.rng(1)));
  assert.ok(Math.abs(noisy[0] - x[0]) <= 0.1 && noisy[2] === x[2]);
});

test("heavy sensor noise lowers the stress-test score", () => {
  const E = evolve(1, 30);
  assert.ok(Lab.heldOut(E.champion, 180, 80) < Lab.heldOut(E.champion, 180));
});
