// Canvas drawing for the flight scene. Original artwork drawn with paths; no image assets.
const Scene = (() => {
  const W = 600, H = 800, FLOOR = 730, BIRD_X = 264; // centre of the 68x48 hit box

  function path(g, d, fill) {
    g.fillStyle = fill;
    g.fill(new Path2D(d));
  }

  function gradient(g, x0, y0, x1, y1, stops) {
    const s = g.createLinearGradient(x0, y0, x1, y1);
    stops.forEach((c, i) => s.addColorStop(i / (stops.length - 1), c));
    return s;
  }

  function hills(g, t, color, speed, base, height) {
    g.fillStyle = color;
    g.beginPath();
    g.moveTo(0, FLOOR);
    for (let x = 0; x <= W; x += 8) {
      const u = x + t * speed;
      g.lineTo(x, base + Math.sin(u / 97) * height + Math.sin(u / 41) * height * 0.3);
    }
    g.lineTo(W, FLOOR);
    g.fill();
  }

  function background(g, t) {
    g.fillStyle = gradient(g, 0, 0, 0, FLOOR, ["#131d47", "#33478a", "#8a73a8", "#f4a67f"]);
    g.fillRect(0, 0, W, H);
    for (let i = 0; i < 40; i++) { // stars
      g.fillStyle = `rgba(255,255,255,${0.2 + (i % 5) * 0.12})`;
      g.fillRect((i * 137 + 40) % W, (i * 71) % 330, i % 7 ? 2 : 3, i % 7 ? 2 : 3);
    }
    const glow = g.createRadialGradient(455, 150, 10, 455, 150, 120);
    glow.addColorStop(0, "rgba(255,233,200,.55)");
    glow.addColorStop(1, "rgba(255,233,200,0)");
    g.fillStyle = glow;
    g.fillRect(300, 0, 300, 300);
    g.fillStyle = "#ffeccf";
    g.beginPath(); g.arc(455, 150, 34, 0, 7); g.fill();
    hills(g, t, "#5d5590", 0.7, 610, 42);
    hills(g, t, "#3b3f74", 1.6, 670, 30);
  }

  function column(g, x, y, h, capAtBottom) {
    const body = gradient(g, x, 0, x + 104, 0, ["#2b4a63", "#4d7a8e", "#1d3148"]);
    g.fillStyle = body;
    g.fillRect(x + 10, y, 84, h);
    const cap = capAtBottom ? y + h - 24 : y;
    g.beginPath(); g.roundRect(x, cap, 104, 24, 7); g.fill();
    g.fillStyle = "#6ff0d8"; // lit edge marks the opening
    g.fillRect(x + 6, capAtBottom ? y + h - 4 : y + 1, 92, 3);
    g.fillStyle = "rgba(255,255,255,.14)";
    g.fillRect(x + 24, capAtBottom ? y : y + 24, 4, Math.max(0, h - 24));
  }

  function ground(g, t) {
    g.fillStyle = "#1b2142";
    g.fillRect(0, FLOOR, W, H - FLOOR);
    g.fillStyle = "#6ff0d8";
    g.fillRect(0, FLOOR, W, 3);
    g.strokeStyle = "rgba(111,240,216,.22)";
    g.lineWidth = 2;
    for (let x = -((t * 5) % 50); x < W + 60; x += 50) {
      g.beginPath(); g.moveTo(x, FLOOR + 3); g.lineTo(x - 36, H); g.stroke();
    }
  }

  // The bird: swept crest, forked tail and a three-feather wing that beats after each flap.
  function bird(g, a, frame) {
    g.save();
    g.translate(BIRD_X, a.y + 24);
    g.rotate(Math.max(-0.4, Math.min(0.75, a.vel / 22)));
    path(g, "M-22-2 L-52-19 Q-44-6-36 0 Q-46 6-54 18 L-20 10 Z", "#8d2c59");
    path(g, "M-24 1 L-46-8 Q-38 1-40 2 Q-40 5-46 11 L-22 9 Z", "#c5406a");
    path(g, "M2-19 Q-10-37-28-33 Q-15-27-13-16 Z", "#c5406a");
    path(g, "M8-21 Q2-33-12-34 Q-1-26-2-17 Z", "#ff6b5b");
    path(g, "M33-4 C31-20 17-25 4-22 C-14-19-32-7-30 3 C-26 19-6 25 9 23 C26 20 34 9 33-4 Z",
      gradient(g, 0, -24, 0, 24, ["#ff5f6d", "#ff7b54", "#ffa24c"]));
    path(g, "M31 4 C27 17 12 23-2 22 C-12 21-19 17-22 12 C-6 16 8 10 15 3 C20-1 28-1 31 4 Z", "#ffe3bd");
    path(g, "M29-9 Q42-9 49 1 Q40 1 30 3 Z", "#ffd25a");
    path(g, "M30 3 Q39 3 45 3 Q39 10 29 9 Z", "#e89a2e");

    g.fillStyle = "#fff";
    g.beginPath(); g.ellipse(18, -8, 8.5, 9.5, 0, 0, 7); g.fill();
    g.fillStyle = "#141a33";
    g.beginPath(); g.ellipse(20.5, -7.5, 4.6, 5.6, 0, 0, 7); g.fill();
    g.fillStyle = "#fff";
    g.beginPath(); g.arc(22, -10, 1.8, 0, 7); g.fill();
    g.strokeStyle = "#8d2c59"; g.lineWidth = 2.5; g.lineCap = "round";
    g.beginPath(); g.moveTo(9, -18); g.quadraticCurveTo(18, -22, 27, -16); g.stroke();

    // Rising: a full stroke, negative values raise the wing. Falling: held low with a gentle ripple.
    const stroke = a.vel < 0 ? 0.15 + Math.sin(frame * 1.5) * 0.95 : 0.8 + Math.sin(frame * 0.35) * 0.2;
    g.translate(-2, 0);
    g.rotate((0.5 - stroke) * 0.3);
    g.scale(1, stroke);
    path(g, "M10-1 C0-9-18-8-34 6 Q-25 7-23 9 Q-27 14-29 20 Q-18 17-15 16 Q-17 21-16 27 C-4 24 8 14 10-1 Z",
      gradient(g, 8, 0, -28, 22, ["#e24a62", "#8d2c59"]));
    path(g, "M7 0 C-2-5-13-3-22 6 Q-12 6-9 8 Q-11 12-11 15 C-2 12 5 8 7 0 Z", "#ff8a65");
    g.restore();
  }

  // Lines from the bird to the two gap edges: the vertical offsets the network receives.
  function sensors(g, a, pipe) {
    const x = pipe.x + 52, y = a.y + 24;
    g.save();
    g.strokeStyle = g.fillStyle = "#6ff0d8";
    g.lineWidth = 2.5;
    g.setLineDash([7, 7]);
    for (const edge of [pipe.top, pipe.bottom]) {
      g.beginPath(); g.moveTo(BIRD_X + 30, y); g.lineTo(x, edge); g.stroke();
      g.beginPath(); g.arc(x, edge, 6, 0, 7); g.fill();
    }
    g.restore();
  }

  function draw(g, { world, t, frame, birds, showSensors }) {
    background(g, t);
    for (const p of world.pipes) {
      column(g, p.x, -10, p.top + 10, true);
      column(g, p.x, p.bottom, FLOOR - p.bottom, false);
    }
    ground(g, t);
    const [lead, ...rest] = birds;
    g.globalAlpha = 0.22;
    rest.slice(0, 24).forEach((a, i) => bird(g, a, frame + i));
    g.globalAlpha = 1;
    if (lead) {
      if (showSensors) sensors(g, lead, Lab.target(world));
      bird(g, lead, frame);
    }
    g.textAlign = "center";
    g.font = "800 72px Manrope, system-ui, sans-serif";
    g.shadowColor = "rgba(10,14,40,.55)";
    g.shadowBlur = 14;
    g.fillStyle = "#fff";
    g.fillText(world.score, W / 2, 98);
    g.shadowBlur = 0;
  }

  return { W, H, draw, bird };
})();
