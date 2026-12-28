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
  function step(W, agents) {
    W.steps++;
    const p = target(W);
    for (const a of agents) if (a.alive) {
      let d = Math.min(a.jv * ++a.t + 1.5 * a.t * a.t, 16); if (d < 0) d -= 2;
      a.y += d; a.vel = d;
      if (forward(a.w, [(p.top - a.y) / 200, (p.bottom - a.y) / 200, d / 16]) > 0.5) { a.jv = -10.5; a.t = 0; }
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
  // Share of 20 pipe sequences never used in training on which the policy passes 20 pipes.
  function heldOut(w, gap) {
    let solved = 0;
    for (let i = 0; i < 20; i++) { const W = world(900000 + i, gap), a = [agent(w)];
      while (W.score < 20 && step(W, a)); solved += W.score >= 20; }
    return solved / 20;
  }
  function evolution(seed, randomized) {
    const r = rng(seed);
    const E = { gen: 0, history: [], champion: null };
    let genomes = Array.from({ length: POP }, () => Array.from({ length: N }, () => gauss(r)));
    const start = () => { E.world = world(seed * 1000 + E.gen, randomized ? [150, 220] : 200);
      E.agents = genomes.map(agent); };
    E.tick = () => {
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
  return { H, CAP, forward, evolution, heldOut, target };
})();
if (typeof module !== "undefined") module.exports = Lab;
