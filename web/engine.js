// The Next Ten transformer in plain JavaScript: no framework, no server.
// tests/test_web.py checks it against PyTorch.
(function (root) {
  function half(h) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
    return e === 0 ? s * 2 ** -24 * f : s * 2 ** (e - 15) * (1 + f / 1024);
  }
  function erf(x) {
    const t = 1 / (1 + 0.5 * Math.abs(x));
    const c = [-1.26551223, 1.00002368, 0.37409196, 0.09678418, -0.18628806, 0.27886807, -1.13520398, 1.48851587, -0.82215223, 0.17087277];
    const r = t * Math.exp(-x * x + c.reduceRight((a, b) => b + t * a, 0));
    return x >= 0 ? 1 - r : r - 1;
  }
  const gelu = x => 0.5 * x * (1 + erf(x / Math.SQRT2));
  const sigmoid = x => 1 / (1 + Math.exp(-x));

  class NextTen {
    constructor(model) { // {cfg, grid, tensors: {name: shape}, weights: base64 float16}
      this.cfg = model.cfg; this.grid = model.grid; this.w = {};
      const raw = atob(model.weights);
      let at = 0;
      for (const [name, shape] of Object.entries(model.tensors)) {
        const n = shape.reduce((a, b) => a * b, 1), v = new Float32Array(n);
        for (let i = 0; i < n; i++, at += 2) v[i] = half(raw.charCodeAt(at) | raw.charCodeAt(at + 1) << 8);
        this.w[name] = v;
      }
    }
    linear(name, x) {
      const W = this.w[name + '.weight'], b = this.w[name + '.bias'], n = x.length, y = new Float32Array(b.length);
      for (let i = 0; i < y.length; i++) {
        let s = b[i];
        for (let j = 0, k = i * n; j < n; j++) s += W[k + j] * x[j];
        y[i] = s;
      }
      return y;
    }
    norm(name, x) {
      const g = this.w[name + '.weight'], b = this.w[name + '.bias'];
      const m = x.reduce((a, v) => a + v, 0) / x.length;
      const sd = Math.sqrt(x.reduce((a, v) => a + (v - m) ** 2, 0) / x.length + 1e-5);
      return x.map((v, i) => (v - m) / sd * g[i] + b[i]);
    }
    numeric(e) {
      const [x0, y0, x1, y1] = e.xy, w = Math.abs((0.5 - y1) * 0.8);
      const goal = gx => Math.sqrt(((gx - x1) * 1.2) ** 2 + w * w + 1e-6);
      const move = Math.sqrt(((x1 - x0) * 1.2) ** 2 + ((y1 - y0) * 0.8) ** 2 + 1e-6);
      return [x0 - .5, y0 - .5, x1 - .5, y1 - .5, goal(1), goal(0), w, w / (goal(1) + .05), w / (goal(0) + .05),
        move, Math.log1p(e.dt) / 2, e.diff / 3, e.clock - 2, e.pressure];
    }
    logits(events) {
      const team = events.map(e => e.ref); // work from the acting team's side, then translate back
      events = events.map(e => e.ref ? e : { ...e, xy: e.xy.map(v => 1 - v), diff: -e.diff });
      const { d, layers, heads } = this.cfg, dh = d / heads, w = this.w;
      let xs = events.map((e, t) => {
        const cell = (v, n) => Math.min(n - 1, Math.max(0, Math.floor(v * n)));
        const rows = [['event.weight', e.type * 4 + e.ok * 2 + e.ref], ['body.weight', e.body],
          ['cell.weight', cell(e.xy[2], this.grid[0]) * this.grid[1] + cell(e.xy[3], this.grid[1])]];
        const x = new Float32Array(d);
        [120, 80, 120, 80].forEach((n, i) => rows.push(['yard.weight', Math.floor(e.xy[i] * n + 1e-3) + [0, 121, 202, 323][i]]));
        for (const [name, r] of rows) for (let i = 0; i < d; i++) x[i] += w[name][r * d + i];
        const input = new Float32Array(d + 14);
        input.set(x); input.set(this.numeric(e), d);
        const m = this.linear('mix.2', this.linear('mix.0', input).map(gelu));
        return x.map((v, i) => v + m[i] + w['pos.weight'][t * d + i]);
      });
      for (let l = 0; l < layers; l++) {
        const p = `blocks.${l}.`, qkv = xs.map(x => this.linear(p + 'qkv', this.norm(p + 'n1', x)));
        xs = xs.map((x, t) => {
          const h = new Float32Array(d);
          for (let k = 0; k < heads; k++) {
            const s = [];
            for (let u = 0; u <= t; u++) { // causal: only the past
              let a = 0;
              for (let i = 0; i < dh; i++) a += qkv[t][k * dh + i] * qkv[u][d + k * dh + i];
              s.push(a / Math.sqrt(dh));
            }
            const top = Math.max(...s), z = s.map(v => Math.exp(v - top)), sum = z.reduce((a, b) => a + b, 0);
            for (let u = 0; u <= t; u++) for (let i = 0; i < dh; i++) h[k * dh + i] += z[u] / sum * qkv[u][2 * d + k * dh + i];
          }
          const o = this.linear(p + 'out', h), y = x.map((v, i) => v + o[i]);
          const f = this.linear(p + 'ff.2', this.linear(p + 'ff.0', this.norm(p + 'n2', y)).map(gelu));
          return y.map((v, i) => v + f[i]);
        });
      }
      return xs.map((x, t) => {
        const z = this.linear('head', this.norm('norm', x));
        return team[t] ? [z[0], z[1]] : [z[1], z[0]];
      });
    }
    // [P(reference team scores), P(opponent scores)] after every event
    predict(events) {
      events = events.slice(-this.cfg.ctx);
      const a = this.logits(events);
      const b = this.logits(events.map(e => ({ ...e, xy: e.xy.map(v => 1 - v), ref: 1 - e.ref, diff: -e.diff })));
      return a.map((z, t) => [sigmoid((z[0] + b[t][1]) / 2), sigmoid((z[1] + b[t][0]) / 2)]);
    }
  }
  root.NextTen = NextTen;
})(typeof self !== 'undefined' ? self : globalThis);
