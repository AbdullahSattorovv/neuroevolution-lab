// SVG panels: the live network diagram and the learning-curve chart.
const Panels = (() => {
  const esc = v => (Math.round(v * 100) / 100).toFixed(2);
  const INPUTS = ["Gap top", "Gap bottom", "Speed"];

  function network(svg, net, x) {
    const height = 190, col = [112, 215, 318];
    const rows = n => Array.from({ length: n }, (_, i) => n === 1 ? height / 2 : 12 + i * (height - 24) / (n - 1));
    const inY = rows(3), hidY = rows(net.hidden.length), outY = height / 2;
    const radius = net.hidden.length > 8 ? 4.5 : 9;
    const link = (x1, y1, x2, y2, signal) => {
      const s = Math.min(1, Math.abs(signal));
      return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" class="${signal >= 0 ? "pos" : "neg"}"
        stroke-width="${0.4 + s * 2.6}" opacity="${0.12 + s * 0.75}"/>`;
    };
    const node = (cx, cy, v, r) => `<circle cx="${cx}" cy="${cy}" r="${r}" class="node"/>
      <circle cx="${cx}" cy="${cy}" r="${r}" class="${v >= 0 ? "pos-fill" : "neg-fill"}" opacity="${Math.min(1, Math.abs(v))}"/>`;
    let out = "";
    hidY.forEach((hy, j) => {
      inY.forEach((iy, i) => { out += link(col[0], iy, col[1], hy, x[i] * net.inWeights[j][i]); });
      out += link(col[1], hy, col[2], outY, net.hidden[j] * net.outWeights[j]);
    });
    inY.forEach((iy, i) => {
      out += node(col[0], iy, x[i], 9) + `<text x="${col[0] - 16}" y="${iy - 1}" text-anchor="end">${INPUTS[i]}</text>
        <text x="${col[0] - 16}" y="${iy + 13}" text-anchor="end" class="value">${esc(x[i])}</text>`;
    });
    hidY.forEach((hy, j) => { out += node(col[1], hy, net.hidden[j], radius); });
    out += `<circle cx="${col[2]}" cy="${outY}" r="15" class="${net.flap ? "flap-on" : "node"}"/>
      <text x="${col[2] + 24}" y="${outY - 1}">${net.flap ? "Flap" : "Glide"}</text>
      <text x="${col[2] + 24}" y="${outY + 13}" class="value">${esc(net.output)}</text>`;
    svg.innerHTML = out;
  }

  const L = 40, R = 408, T = 10, B = 150;
  const kilo = v => `${Math.round(v / 1000)}k`;

  function chart(svg, series) {
    const max = Math.max(100000, ...series.map(s => s.points.at(-1)?.steps ?? 0));
    const px = v => L + v / max * (R - L), py = v => B - v * (B - T);
    let out = "";
    for (const v of [0, 0.5, 1])
      out += `<line x1="${L}" x2="${R}" y1="${py(v)}" y2="${py(v)}" class="grid"/>
        <text x="${L - 7}" y="${py(v) + 4}" text-anchor="end" class="value">${v * 100}%</text>`;
    for (const v of [0, max / 2, max])
      out += `<text x="${px(v)}" y="${B + 18}" text-anchor="${v === 0 ? "start" : v === max ? "end" : "middle"}" class="value">${kilo(v)}</text>`;
    for (const s of series) {
      if (!s.points.length) continue;
      const d = s.points.map((p, i) => `${i ? "L" : "M"}${px(p.steps)} ${py(p.held)}`).join("");
      const last = s.points.at(-1);
      out += `<path d="${d}" class="series ${s.id}"/>
        <circle cx="${px(last.steps)}" cy="${py(last.held)}" r="4" class="dot ${s.id}"/>`;
    }
    out += `<line class="cursor" y1="${T}" y2="${B}" x1="-10" x2="-10"/>`;
    svg.innerHTML = out;

    svg.onpointerleave = () => { svg.querySelector(".cursor").setAttribute("opacity", 0); svg.nextElementSibling.textContent = ""; };
    svg.onpointermove = e => {
      const box = svg.getBoundingClientRect();
      const x = Math.max(L, Math.min(R, (e.clientX - box.left) / box.width * 420));
      const steps = (x - L) / (R - L) * max;
      const read = series.map(s => {
        const p = s.points.filter(q => q.steps <= steps).at(-1);
        return p ? `${s.name} ${Math.round(p.held * 100)}%` : null;
      }).filter(Boolean);
      const cursor = svg.querySelector(".cursor");
      cursor.setAttribute("x1", x); cursor.setAttribute("x2", x); cursor.setAttribute("opacity", 1);
      svg.nextElementSibling.textContent = `At ${kilo(steps)} steps: ${read.join(", ") || "no data yet"}`;
    };
  }

  return { network, chart };
})();
