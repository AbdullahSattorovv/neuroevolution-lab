// Seeded in-browser neuroevolution: fixed-topology 3-4-1 network, elitism + Gaussian mutation.
// This is a plain genetic algorithm, not NEAT. Physics mirrors src/neat_flappy/sim.py.
const Lab = (() => {
  const H = 4, N = H * 4 + H + 1, POP = 60, CAP = 30;
  const rng = a => () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const gauss = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  function forward(w, x) {
    const h = [];
    for (let j = 0; j < H; j++) h.push(Math.tanh(x[0]*w[j*4] + x[1]*w[j*4+1] + x[2]*w[j*4+2] + w[j*4+3]));
    return Math.tanh(h.reduce((s, v, j) => s + v * w[H*4+j], w[N-1]));
  }
  function world(seed, gap) { // gap: number, or [low, high] sampled per pipe
    const r = rng(seed);
    const pipe = x => { const g = Array.isArray(gap) ? gap[0] + r() * (gap[1] - gap[0]) : gap;
      const h = 50 + Math.floor(r() * 400); return { x, top: h, bottom: h + g, passed: false }; };
    return { pipe, pipes: [pipe(700)], score: 0, steps: 0 };
  }
  const agent = w => ({ w, y: 350, jv: 0, t: 0, vel: 0, alive: true, fit: 0 });
  const target = W => W.pipes.length > 1 && 230 > W.pipes[0].x + 104 ? W.pipes[1] : W.pipes[0];
  // `action` forces the decision for every agent; otherwise each genome decides from its
  // post-move observation, optionally distorted by `perceive` (used by the stress test).
  function step(W, agents, action, perceive = x => x) {
    W.steps++;
    const p = target(W);
    for (const a of agents) if (a.alive) {
      let d = Math.min(a.jv * ++a.t + 1.5 * a.t * a.t, 16); if (d < 0) d -= 2;
      a.y += d; a.vel = d;
      if (action ?? forward(a.w, perceive([(p.top - a.y) / 200, (p.bottom - a.y) / 200, d / 16])) > 0.5) { a.jv = -10.5; a.t = 0; }
    }
    let add = false;
    for (const q of W.pipes) { q.x -= 5; if (!q.passed && q.x < 230) q.passed = add = true; }
    for (const a of agents) if (a.alive) {
      const hit = a.y + 38 >= 730 || a.y < -50 ||
        W.pipes.some(q => q.x < 298 && q.x + 104 > 230 && (a.y < q.top || a.y + 48 > q.bottom));
      if (hit) a.alive = false; else a.fit = W.steps + 100 * (W.score + add);
    }
    if (add && agents.some(a => a.alive)) { W.score++; W.pipes.push(W.pipe(600)); }
    W.pipes = W.pipes.filter(q => q.x + 104 >= 0);
    return W.score < CAP && agents.some(a => a.alive);
  }
  // Simulated sensor error: shift the measured bird height by up to +/- `noise` pixels.
  function sense(x, noise, random) {
    if (!noise) return x;
    const e = (random() * 2 - 1) * noise / 200;
    return [x[0] - e, x[1] - e, x[2]];
  }
  // Share of 20 pipe sequences never used in training on which the policy passes 20 pipes.
  // `w` is either a genome (evolution) or a policy function (PPO).
  function heldOut(w, gap, noise = 0) {
    let solved = 0;
    for (let i = 0; i < 20; i++) {
      const W = world(900000 + i, gap), a = [agent(w)], random = rng(700000 + i);
      const perceive = x => sense(x, noise, random);
      const policy = typeof w === "function";
      while (W.score < 20 && step(W, a, policy ? w(perceive(see(W, a[0]))) : undefined, perceive));
      solved += W.score >= 20;
    }
    return solved / 20;
  }
  // Hidden activations and output of the evolved 3-4-1 network, for visualisation.
  function inspect(w, x) {
    const hidden = [];
    for (let j = 0; j < H; j++) hidden.push(Math.tanh(x[0]*w[j*4] + x[1]*w[j*4+1] + x[2]*w[j*4+2] + w[j*4+3]));
    const output = forward(w, x);
    return { hidden, output, flap: output > 0.5,
      inWeights: hidden.map((_, j) => [w[j*4], w[j*4+1], w[j*4+2]]), outWeights: hidden.map((_, j) => w[H*4+j]) };
  }
  function evolution(seed, randomized) {
    const r = rng(seed);
    const E = { steps: 0, gen: 0, history: [], champion: null };
    let genomes = Array.from({ length: POP }, () => Array.from({ length: N }, () => gauss(r)));
    const start = () => { E.world = world(seed * 1000 + E.gen, randomized ? [150, 220] : 200);
      E.agents = genomes.map(agent); };
    E.tick = () => {
      E.steps += E.agents.filter(a => a.alive).length;
      if (step(E.world, E.agents)) return false;
      const rank = [...E.agents].sort((a, b) => b.fit - a.fit);
      E.champion = rank[0].w;
      E.history.push({ score: E.world.score, held: heldOut(E.champion, 180) });
      const parents = rank.slice(0, 12);
      const pick = () => parents[Math.floor(r() * parents.length)].w;
      genomes = rank.slice(0, 3).map(a => a.w);
      while (genomes.length < POP) { const m = pick(), f = pick();
        genomes.push(m.map((v, i) => (r() < 0.5 ? v : f[i]) + (r() < 0.2 ? 0.6 * gauss(r) : 0))); }
      E.gen++; start(); return true;
    };
    start(); return E;
  }
  // PPO (actor-critic, one 16-unit tanh layer each), trained from the same three inputs.
  function net(r, out) { const n = 16, w = Array.from({ length: n * 5 + 1 }, (_, i) => i < n * 4 ? gauss(r) * 0.6 : 0);
    w[n * 5] = out; return { w, m: w.map(() => 0), v: w.map(() => 0), g: w.map(() => 0), h: new Array(n), k: 0 }; }
  function run(c, x) { let y = c.w[80]; for (let j = 0; j < 16; j++) { const b = j * 4, w = c.w;
      c.h[j] = Math.tanh(x[0]*w[b] + x[1]*w[b+1] + x[2]*w[b+2] + w[b+3]); y += c.h[j] * w[64+j]; } return y; }
  function back(c, x, d) { c.g[80] += d; for (let j = 0; j < 16; j++) { const b = j * 4, e = d * c.w[64+j] * (1 - c.h[j] ** 2);
      c.g[64+j] += d * c.h[j]; c.g[b] += e * x[0]; c.g[b+1] += e * x[1]; c.g[b+2] += e * x[2]; c.g[b+3] += e; } }
  function adam(c, lr) { c.k++; for (let i = 0; i < c.w.length; i++) { const g = c.g[i]; c.g[i] = 0;
      c.m[i] = 0.9 * c.m[i] + 0.1 * g; c.v[i] = 0.999 * c.v[i] + 0.001 * g * g;
      c.w[i] -= lr * (c.m[i] / (1 - 0.9 ** c.k)) / (Math.sqrt(c.v[i] / (1 - 0.999 ** c.k)) + 1e-8); } }
  const sig = z => 1 / (1 + Math.exp(-z));
  const see = (W, a) => { const p = target(W); return [(p.top - a.y) / 200, (p.bottom - a.y) / 200, a.vel / 16]; };
  function ppo(seed) {
    const r = rng(seed), actor = net(r, -2), critic = net(r, 0); // start with rare flaps
    let worlds = 0;
    const fresh = () => ({ W: world(seed * 100000 + worlds++, [150, 220]), a: agent(null) });
    const envs = Array.from({ length: 8 }, fresh);
    const E = { updates: 0, steps: 0 };
    E.train = () => {
      const data = [];
      for (const env of envs) {
        const roll = [];
        for (let t = 0; t < 256; t++) {
          const { W, a } = env, x = see(W, a), p = sig(run(actor, x)), act = r() < p ? 1 : 0, score = W.score;
          step(W, [a], act); E.steps++;
          const done = !a.alive || W.score >= CAP;
          roll.push({ x, act, p: act ? p : 1 - p, v: run(critic, x), done,
            rew: a.alive ? 0.1 + (W.score - score) : -1 });
          // Reaching the score cap is a time limit, not a failure: keep the value of what follows.
          if (a.alive && done) roll.at(-1).rew += 0.99 * run(critic, see(W, a));
          if (done) Object.assign(env, fresh());
        }
        let adv = 0, next = run(critic, see(env.W, env.a));
        for (let t = roll.length - 1; t >= 0; t--) { const s = roll[t], keep = s.done ? 0 : 1;
          adv = s.rew + 0.99 * next * keep - s.v + 0.99 * 0.95 * keep * adv;
          s.adv = adv; s.ret = adv + s.v; next = s.v; }
        data.push(...roll);
      }
      const mean = data.reduce((q, s) => q + s.adv, 0) / data.length;
      const sd = Math.sqrt(data.reduce((q, s) => q + (s.adv - mean) ** 2, 0) / data.length) + 1e-6;
      const lr = Math.max(0.1, 1 - E.steps / 400000); // decay the step size to limit late collapse
      for (let epoch = 0; epoch < 4; epoch++) {
        for (let i = data.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [data[i], data[j]] = [data[j], data[i]]; }
        for (let i = 0; i < data.length; i += 64) {
          for (const s of data.slice(i, i + 64)) {
            const p = sig(run(actor, s.x)), pa = s.act ? p : 1 - p, ratio = pa / s.p, A = (s.adv - mean) / sd;
            const clipped = (A > 0 && ratio > 1.2) || (A < 0 && ratio < 0.8);
            const dlog = s.act - p; // d log pi / d logit
            const ent = 0.01 * p * (1 - p) * Math.log(p / (1 - p) + 1e-12);
            back(actor, s.x, ((clipped ? 0 : -A * ratio * dlog) + ent) / 64);
            back(critic, s.x, (run(critic, s.x) - s.ret) / 64);
          }
          adam(actor, 0.003 * lr); adam(critic, 0.01 * lr);
        }
      }
      E.updates++;
    };
    E.policy = x => sig(run(actor, x)) > 0.5;
    E.inspect = x => {
      const output = sig(run(actor, x)), hidden = [...actor.h], w = actor.w;
      return { hidden, output, flap: output > 0.5,
        inWeights: hidden.map((_, j) => [w[j*4], w[j*4+1], w[j*4+2]]), outWeights: hidden.map((_, j) => w[64+j]) };
    };
    return E;
  }
  return { H, CAP, rng, forward, inspect, sense, ppo, agent, world, step, see, evolution, heldOut, target };
})();
if (typeof module !== "undefined") module.exports = Lab;
