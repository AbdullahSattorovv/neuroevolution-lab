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
