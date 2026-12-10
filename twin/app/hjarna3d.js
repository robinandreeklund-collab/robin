// Demopanelens levande hjärna (panel.html): ett punktmoln i WebGL2 med sju områden som sitter där samma sak sköts i en riktig
// hjärna. Områdena, signalerna och gnistorna styrs bara av panelens händelser; punkternas svaga skimmer är dekoration.
//   const h = Hjarna(canvas); h.niva(id, 0..1); h.signal(fran, till); h.gnista(id, 'kastad'); h.stopp(); h.plats(id) -> [x, y]
window.Hjarna = function (cv) {
  'use strict';
  const gl = cv.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: true });
  if (!gl) return { niva() {}, signal() {}, gnista() {}, stopp() {}, plats: () => [0, 0], rita() {} };
  // x: pannan är minus, y: upp, z: sida
  const ORT = { oron: [.10, -.30, .60], tur: [.66, -.50, .30], hjarna: [-.74, .20, .34], rost: [-.40, -.06, .58], ansikte: [.02, .56, .42], syn: [.86, .16, .30], minne: [.20, -.10, .20] };
  const ID = Object.keys(ORT), IN = [.95, .53, .12], UT = [.20, .62, 1.0], MIN = [.95, .28, .55], FARG = { oron: IN, tur: IN, hjarna: UT, rost: UT, ansikte: UT, syn: IN, minne: MIN };
  let fro = 7; const rnd = () => { fro = (fro * 16807) % 2147483647; return fro / 2147483647; };

  // ---- formen: storhjärnan med veck, tinningloberna, lillhjärnan och hjärnstammen ----
  const hash = (x, y, z) => { const s = Math.sin(x * 127.1 + y * 311.7 + z * 74.7) * 43758.5453; return s - Math.floor(s); };
  const mj = t => t * t * (3 - 2 * t), bl = (a, b, t) => a + (b - a) * t;
  function brus(x, y, z) {
    const X = Math.floor(x), Y = Math.floor(y), Z = Math.floor(z), u = mj(x - X), v = mj(y - Y), w = mj(z - Z), h = (a, b, c) => hash(X + a, Y + b, Z + c);
    return bl(bl(bl(h(0, 0, 0), h(1, 0, 0), u), bl(h(0, 1, 0), h(1, 1, 0), u), v), bl(bl(h(0, 0, 1), h(1, 0, 1), u), bl(h(0, 1, 1), h(1, 1, 1), u), v), w);
  }
  // vindlingar: banden där ett vridet brus passerar mitten är fårorna
  function veck(x, y, z) {
    const q = brus(x * 2.6 + 9, y * 2.6, z * 2.6), n = brus(x * 4.3 + q * 2.4, y * 4.3 + q * 2.0, z * 4.3 + 5);
    return mj(Math.min(1, Math.abs(n - .5) * 6.5));   // 0 i fåran, 1 på vindlingen
  }
  const P = [];   // x y z ljus frö, ytans riktning (baksidan ska inte lysa igenom) och en nolla
  const riktn = (x, y, z) => { const l = Math.hypot(x, y, z) || 1; return [x / l, y / l, z / l, 0]; };
  function klot() { const a = rnd() * 6.2832, c = rnd() * 2 - 1, r = Math.sqrt(1 - c * c); return [r * Math.cos(a), c, r * Math.sin(a)]; }
  while (P.length < 46000) {
    const d = klot(); let x = d[0] * 1.02, y = d[1] * (d[1] > 0 ? .74 : .44), z = d[2] * .66;
    y += .07 * (1 - x * x) - .05 * Math.max(0, x); x += .02;
    const f = veck(x, y, Math.abs(z)), mitt = Math.exp(-Math.pow(z / .055, 2)) * (d[1] > -.2 ? 1 : 0), s = 1 - .075 * (1 - f) - .13 * mitt;
    if (rnd() > .06 + .94 * f) continue;
    P.push([x * s, y * s, z * s, (.08 + .92 * f) * (1 - .7 * mitt), rnd(), ...riktn(d[0] / 1.02, d[1] / (d[1] > 0 ? .74 : .44), d[2] / .66)]);
  }
  for (let n = 0; n < 9000;) {   // tinninglober
    const d = klot(), sida = rnd() < .5 ? -1 : 1, x = .03 + d[0] * .56, y = -.34 + d[1] * .20 + .10 * d[0], z = sida * (.43 + d[2] * .20);
    const f = veck(x + 3, y * 1.4, Math.abs(z)); if (rnd() > .08 + .92 * f) continue; n++; P.push([x, y, z, .1 + .9 * f, rnd(), ...riktn(d[0] / .56, d[1] / .2, d[2] / .2)]);
  }
  for (let n = 0; n < 8000; n++) {   // lillhjärnan: täta vågräta veck
    const d = klot(), f = .5 + .5 * Math.sin(d[1] * 30 + d[0] * 2); if (rnd() > .2 + .8 * f) { n--; continue; }
    P.push([.64 + d[0] * .33, -.50 + d[1] * .22 - .08 * d[0], d[2] * .44, .12 + .8 * f, rnd(), ...riktn(d[0] / .33, d[1] / .22, d[2] / .44)]);
  }
  for (let n = 0; n < 1300; n++) { const t = rnd(), a = rnd() * 6.2832, r = .13 - .05 * t; P.push([.30 + .12 * t + Math.cos(a) * r, -.42 - .62 * t, Math.sin(a) * r, .5 * (1 - .85 * t), rnd(), Math.cos(a), 0, Math.sin(a), 0]); }
  const YTA = P.length;   // hippocampus: två böjda band djupt inne, som syns genom skalet
  for (let n = 0; n < 5200; n++) {
    const sida = rnd() < .5 ? -1 : 1, t = rnd(), a = -2.5 + 3.7 * t, r = .050 * (1.25 - .75 * t), b = rnd() * 6.2832, e = r * Math.sqrt(rnd());
    P.push([.20 + (.27 + Math.cos(b) * e) * Math.cos(a), -.10 + (.17 + Math.cos(b) * e) * Math.sin(a), sida * (.20 + Math.sin(b) * e + .05 * t), 1, rnd(), 0, 0, 0, 1]);
  }
  // nervtrådar: närmaste grannar bland en del av punkterna
  const L = [], ur = P.filter((_, i) => i < YTA && i % 24 === 0);
  ur.forEach((p, i) => {
    const nara = []; for (let j = i + 1; j < ur.length; j++) { const q = ur[j], a = p[0] - q[0], b = p[1] - q[1], c = p[2] - q[2], d = a * a + b * b + c * c; if (d < .012) nara.push([d, q]); }
    nara.sort((a, b) => a[0] - b[0]).slice(0, 3).forEach(([, q]) => L.push(p, q));
  });

  // ---- skuggprogram ----
  const VS = `#version 300 es
  layout(location=0) in vec3 p; layout(location=1) in vec2 q; layout(location=2) in vec4 f;
  uniform float t, skala, hojd, lage, aspekt; uniform vec2 vrid; uniform float akt[7]; uniform vec3 ort[7]; uniform vec3 farg[7]; uniform float fall; out vec4 c;
  void main() {
    vec3 v = p; float g = 0.; vec3 k = vec3(0.);
    if (lage < 1.5) for (int i = 0; i < 6; i++) {   // minnet (nummer 7) ligger inuti och har egna punkter
      vec3 d = vec3(p.xy, abs(p.z)) - ort[i]; float l = length(d), w = exp(-l * l / .052) * akt[i];
      w += akt[i] * .30 * exp(-pow((l - fract(t * .9 + float(i) * .2) * .62) / .035, 2.)) * exp(-l * 3.);   // ringar ut från området
      g += w; k += farg[i] * w; }
    v *= 1. + .03 * min(g, 1.5);
    float a = vrid.x, b = vrid.y;
    v = vec3(cos(a) * v.x + sin(a) * v.z, v.y, -sin(a) * v.x + cos(a) * v.z);
    v = vec3(v.x, cos(b) * v.y - sin(b) * v.z, sin(b) * v.y + cos(b) * v.z);
    float dj = 1. / (3.4 - v.z), fram = 1.;
    if (lage < 1.5) { vec3 n = f.xyz; n = vec3(cos(a) * n.x + sin(a) * n.z, n.y, -sin(a) * n.x + cos(a) * n.z); fram = smoothstep(-.12, .75, sin(b) * n.y + cos(b) * n.z); }
    gl_Position = vec4(v.x * dj * skala / aspekt - .115, (v.y + .05) * dj * skala, 0., 1.);
    if (lage < 1.5 && f.w > .5) { float m = akt[6], s = .5 + .5 * sin(q.y * 90. + t * 14.); c = vec4(farg[6] * (.10 + 1.05 * m * (.55 + .45 * s)) + vec3(.35) * m * m * s, 0.); gl_PointSize = (.0060 + .0065 * m) * hojd * dj; return; }
    if (lage > 1.5) { c = f; gl_PointSize = q.x * hojd * dj; return; }
    float blink = .82 + .18 * sin(t * (1. + q.y * 2.) + q.y * 40.);
    vec3 vila = mix(vec3(.10, .17, .30), vec3(.34, .50, .74), q.x) * q.x * blink * (1. - .45 * fall);
    vec3 s = vila * (.05 + .95 * fram) * .50 + k * (.10 + .80 * q.x) * (.12 + .88 * fram) + vec3(1.) * pow(min(g, 1.4), 3.) * .12 * q.x * fram;
    c = vec4(lage > .5 ? s * .22 : s, 0.); gl_PointSize = (.0062 + .0040 * min(g, 1.3)) * hojd * dj * (.7 + .6 * q.x);
  }`;
  const FS = `#version 300 es
  precision mediump float; in vec4 c; uniform float linje; out vec4 o;
  void main() { float m = 1.; if (linje < .5) { float d = length(gl_PointCoord - .5) * 2.; m = smoothstep(1., .1, d); } o = vec4(c.rgb * m, max(max(c.r, c.g), c.b) * m * .55); }`;
  const pr = gl.createProgram();
  for (const [typ, kod] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) {
    const s = gl.createShader(typ); gl.shaderSource(s, kod); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('hjarna3d: ' + gl.getShaderInfoLog(s));
    gl.attachShader(pr, s);
  }
  gl.linkProgram(pr); gl.useProgram(pr);
  const U = n => gl.getUniformLocation(pr, n), u = Object.fromEntries(['t', 'skala', 'hojd', 'lage', 'aspekt', 'vrid', 'akt', 'ort', 'farg', 'fall', 'linje'].map(n => [n, U(n)]));
  gl.uniform3fv(u.ort, ID.flatMap(i => ORT[i])); gl.uniform3fv(u.farg, ID.flatMap(i => FARG[i]));
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
  function natt(data) {
    const va = gl.createVertexArray(), b = gl.createBuffer(); gl.bindVertexArray(va); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    if (data) gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
    const st = 36; gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, st, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.FLOAT, false, st, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.FLOAT, false, st, 20);
    return { va, b, n: data ? data.length / 9 : 0 };
  }
  const moln = natt(P.flat()), tradar = natt(L.flat()), flyg = natt(null);

  // ---- läget, signalerna och gnistorna ----
  const mal = {}, nu = {}; ID.forEach(i => { mal[i] = nu[i] = 0; });
  let vrid = [0, 0], fall = 0, forra = 0, sig = [], gn = [];
  const YTTRE = { in: [.1, -1.25, 1.1], ansiktet: [-2.3, .25, .5], bild: [-2.1, -.35, .6] };   // ljudet kommer nerifrån (remsan), bilderna går mot ansiktet
  const ort = i => ORT[i] || YTTRE[i];
  function bana(a, b, k) {   // en båge utanför hjärnans yta
    const m = a.map((v, i) => (v + b[i]) / 2), l = Math.hypot(...m) || 1, h = ORT_IN(a) && ORT_IN(b) ? 1.02 / l : 1.05, c = [m[0] * h, m[1] * h + .05, m[2] * h + .34];
    return [0, 1, 2].map(i => (1 - k) * (1 - k) * a[i] + 2 * (1 - k) * k * c[i] + k * k * b[i]);
  }
  const ORT_IN = p => Math.hypot(...p) < 1.1;
  function projicera(p) {
    const [a, b] = vrid; let [x, y, z] = p; [x, z] = [Math.cos(a) * x + Math.sin(a) * z, -Math.sin(a) * x + Math.cos(a) * z];
    [y, z] = [Math.cos(b) * y - Math.sin(b) * z, Math.sin(b) * y + Math.cos(b) * z];
    const d = SK / (3.4 - z), W = cv.clientWidth, H = cv.clientHeight; return [((x * d / (W / H) + SIDA) * .5 + .5) * W, (.5 - (y + LYFT) * d * .5) * H];
  }
  const SK = 2.3, LYFT = .05, SIDA = -.115;
  function rita(tid) {
    const t = tid / 1000, dt = Math.min(.1, t - forra || .016); forra = t;
    const d = Math.min(1.5, devicePixelRatio || 1), W = Math.round(cv.clientWidth * d), H = Math.round(cv.clientHeight * d);
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    for (const i of ID) nu[i] += (mal[i] - nu[i]) * (1 - Math.exp(-dt / (mal[i] > nu[i] ? .035 : .30)));
    fall *= Math.exp(-dt / .9);
    vrid = [-.10 + .30 * Math.sin(t * .23), .10 + .05 * Math.sin(t * .31)];
    const b = []; const prick = (p, stor, f, l) => b.push(p[0], p[1], p[2], stor, 0, f[0] * l, f[1] * l, f[2] * l, 0);
    sig = sig.filter(s => t - s.t < s.tid + .28);
    for (const s of sig) for (let i = 0; i < 34; i++) {
      const k = (t - s.t) / s.tid - i * .0105; if (k < 0 || k > 1) continue; const l = Math.pow(1 - i / 34, 1.7), e = mj(k);
      prick(bana(ort(s.a), ort(s.b), e), .020 + .040 * l, i < 3 ? [1, 1, 1] : s.f, .85 * l);
    }
    gn = gn.filter(g => t - g.t < g.liv);
    for (const g of gn) { const k = (t - g.t) / g.liv; prick(g.p.map((v, i) => v + g.v[i] * (1 - Math.pow(1 - k, 2.2))), .030 * (1 - k * .6), g.f, (1 - k) * .9); }
    gl.viewport(0, 0, W, H); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform1f(u.t, t); gl.uniform1f(u.skala, SK); gl.uniform1f(u.hojd, H * SK * .5); gl.uniform1f(u.aspekt, W / H); gl.uniform2fv(u.vrid, vrid);
    gl.uniform1fv(u.akt, ID.map(i => nu[i])); gl.uniform1f(u.fall, fall);
    gl.uniform1f(u.linje, 1); gl.uniform1f(u.lage, 1); gl.bindVertexArray(tradar.va); gl.drawArrays(gl.LINES, 0, tradar.n);
    gl.uniform1f(u.linje, 0); gl.uniform1f(u.lage, 0); gl.bindVertexArray(moln.va); gl.drawArrays(gl.POINTS, 0, moln.n);
    if (b.length) { gl.uniform1f(u.lage, 2); gl.bindVertexArray(flyg.va); gl.bindBuffer(gl.ARRAY_BUFFER, flyg.b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(b), gl.DYNAMIC_DRAW); gl.drawArrays(gl.POINTS, 0, b.length / 9); }
  }
  const sek = () => performance.now() / 1000;
  return {
    rita, plats: i => projicera(ORT[i]), styrka: i => nu[i],
    niva(i, v) { mal[i] = v; },
    slag(i, v = 1.2) { nu[i] = Math.max(nu[i], v); },
    signal(a, b, tid = .34) { if (sig.length < 24) sig.push({ a, b, tid, t: sek(), f: FARG[a] || FARG[b] }); },
    gnista(i, kastad, n = 46) { const t = sek(); for (let k = 0; k < n; k++) { const d = klot(), s = .16 + .34 * Math.random();
      gn.push({ p: ORT[i], v: [d[0] * s, d[1] * s + (kastad ? -.12 : .06), d[2] * s], t, liv: .5 + .7 * Math.random(), f: kastad ? [.52, .56, .62] : FARG[i] }); } if (gn.length > 600) gn.splice(0, gn.length - 600); },
    stopp() { fall = 1; sig = []; for (const i of ID) { mal[i] = 0; if (nu[i] > .15) this.gnista(i, true, 40); nu[i] = 0; } },
  };
};
