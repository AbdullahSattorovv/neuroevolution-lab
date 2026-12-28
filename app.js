// UI state and animation loop. Learning code is in lab.js, drawing in render.js and panels.js.
const $ = id => document.getElementById(id);
const g = $("scene").getContext("2d");
const scale = Math.min(window.devicePixelRatio || 1, 2);
$("scene").width = Scene.W * scale;
$("scene").height = Scene.H * scale;
g.scale(scale, scale);

const ABOUT = {
  evo: "60 birds fly at once. The best ones pass on their networks, slightly changed.",
  ppo: "One agent practises and adjusts its network after each batch of attempts (PPO).",
  you: "Click the sky or press space to flap.",
};

let mode = "evo", frame = 0, paused = false, fast = false;
let evo, ppo, world, player, testing, best, noiseRandom, seen;

const percent = v => `${Math.round(v * 100)}%`;
const curve = { evo: [], ppo: [] };

function newFlight() {
  world = Lab.world(Date.now() % 100000, mode === "you" ? 200 : [170, 220]);
  player = Lab.agent();
  player.flap = false;
}

function restart() {
  frame = best = 0;
  testing = false;
  evo = Lab.evolution(7, true);
  ppo = Lab.ppo(7);
  curve.evo.length = curve.ppo.length = 0;
  newFlight();
  score();
}

// The trained policy for the current method, or null before there is one.
function trained(method) {
  if (method === "evo") return evo.champion;
  return ppo.updates ? ppo.policy : null;
}

function startTest() {
  testing = true;
  noiseRandom = Lab.rng(Date.now() % 100000);
  newTestFlight();
}

function newTestFlight() {
  world = Lab.world(Date.now() % 100000, Number($("gap").value));
  player = Lab.agent(trained(mode));
  seen = Lab.see(world, player);
}

// Simulated sensor noise, applied only during a test flight. Keeps the last reading for the diagram.
function perceive(x) {
  seen = testing ? Lab.sense(x, Number($("noise").value), noiseRandom) : x;
  return seen;
}

function tick() {
  frame++;
  if (testing) {
    const w = trained(mode);
    const flap = typeof w === "function" ? w(perceive(Lab.see(world, player))) : undefined;
    if (!Lab.step(world, [player], flap, perceive)) newTestFlight();
  } else if (mode === "evo") {
    const generation = evo.gen;
    evo.tick();
    if (evo.gen !== generation) {
      curve.evo.push({ steps: evo.steps, held: evo.history.at(-1).held });
      score();
    }
  } else if (mode === "ppo") {
    const flap = ppo.policy(Lab.see(world, player));
    if (frame % (fast ? 3 : 20) === 0) {
      ppo.train();
      curve.ppo.push({ steps: ppo.steps, held: Lab.heldOut(ppo.policy, 180) });
      score();
    }
    if (!Lab.step(world, [player], flap)) newFlight();
  } else {
    const flap = player.flap;
    player.flap = false;
    if (!world.steps && !flap) return;
    const alive = Lab.step(world, [player], flap);
    best = Math.max(best, world.score);
    if (!alive) newFlight();
  }
}

// Stress test: both trained models on 20 unseen courses with the chosen settings.
function score() {
  const gap = Number($("gap").value), noise = Number($("noise").value);
  for (const method of ["evo", "ppo"]) {
    const w = trained(method);
    $(`${method}-score`).textContent = w ? percent(Lab.heldOut(w, gap, noise)) : "Not trained";
  }
  Panels.chart($("chart"), [
    { id: "evo", name: "Evolution", points: curve.evo },
    { id: "ppo", name: "PPO", points: curve.ppo },
  ]);
  const rows = ["evo", "ppo"].map(m => {
    const p = curve[m].at(-1);
    return `<tr><th>${m === "evo" ? "Evolution" : "PPO"}</th><td>${p ? p.steps.toLocaleString("en") : "0"}</td><td>${p ? percent(p.held) : "–"}</td></tr>`;
  });
  $("table").innerHTML = `<tr><th>Method</th><th>Steps</th><th>Solved</th></tr>${rows.join("")}`;
}

function setText(id, text) {
  if ($(id).textContent !== text) $(id).textContent = text;
}

function draw() {
  const training = mode === "evo" && !testing;
  const W = training ? evo.world : world;
  const birds = training ? evo.agents.filter(a => a.alive) : [player];
  const showSensors = mode !== "you" && $("sensors").checked;
  Scene.draw(g, { world: W, frame, birds, showSensors, t: training ? evo.gen * 997 + W.steps : W.steps || frame * 0.2 });

  const lead = birds[0];
  $("brain").hidden = mode === "you";
  if (mode !== "you" && lead) {
    const x = testing ? seen : Lab.see(W, lead);
    Panels.network($("net"), mode === "evo" ? Lab.inspect(lead.w, x) : ppo.inspect(x), x);
  }

  setText("status",
    testing ? `Test flight: gap ${$("gap").value} px, noise ±${$("noise").value} px. Training is paused.`
      : mode === "evo" ? `Generation ${evo.gen + 1}, ${birds.length} of 60 birds still flying`
      : mode === "ppo" ? `${ppo.updates} training updates`
      : `Best score: ${best}`);
  setText("watch", testing ? "Back to training" : "Watch a test flight");
  $("watch").disabled = !testing && (mode === "you" || !trained(mode));
}

let previous = 0, pending = 0;
function loop(now) {
  pending += Math.min(now - previous, 100);
  previous = now;
  for (; pending >= 1000 / 30; pending -= 1000 / 30)
    if (!paused) for (let i = fast && mode === "evo" && !testing ? 8 : 1; i--;) tick();
  draw();
  requestAnimationFrame(loop);
}

function setMode(next) {
  mode = next;
  testing = false;
  document.querySelectorAll("[data-mode]").forEach(b => b.setAttribute("aria-pressed", b.dataset.mode === mode));
  setText("about", ABOUT[mode]);
  $("fast").hidden = mode === "you";
  newFlight();
}

function toggle(id, value) {
  $(id).setAttribute("aria-pressed", value);
  return value;
}

const flap = () => { if (mode === "you") player.flap = true; };
$("modes").onclick = e => e.target.dataset.mode && setMode(e.target.dataset.mode);
$("scene").onpointerdown = flap;
addEventListener("keydown", e => {
  if (e.code === "Space" && mode === "you" && !e.target.closest("button, select, input, summary")) {
    e.preventDefault();
    flap();
  }
});
$("scene").addEventListener("keydown", e => { if (e.code === "Space") { e.preventDefault(); flap(); } });
$("pause").onclick = () => { paused = toggle("pause", !paused); };
$("fast").onclick = () => { fast = toggle("fast", !fast); };
$("reset").onclick = () => { restart(); setMode(mode); };
$("gap").onchange = $("noise").onchange = () => { score(); if (testing) newTestFlight(); };
$("watch").onclick = () => {
  if (testing) { testing = false; newFlight(); return; }
  startTest();
  $("scene").scrollIntoView({ block: "nearest" });
};

restart();
setMode("evo");
requestAnimationFrame(loop);
