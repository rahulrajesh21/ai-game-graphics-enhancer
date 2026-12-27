import * as THREE from 'three';
import { Effect, EffectAttribute, BlendFunction } from 'postprocessing';

// AI Enhancer: a small network, trained on a game's pictures and on photo-like repaints of them, looks at a thumbnail of the frame and answers with
// a coarse grid of colour changes (one 3x4 matrix per cell and brightness level). The full-size picture is then only recoloured by that
// grid, never redrawn, so signs and edges stay as sharp as they were. It runs in the last effect pass, so it adds no full-screen pass.

export const WIDTH = 1024;
/** The layers: outputs, inputs, kernel size, stride. */
export const LAYERS = { c1: [16, 3, 3, 2], c2: [32, 16, 3, 2], c3: [48, 32, 3, 2], c4: [64, 48, 3, 2], l1: [64, 64, 3, 1], l2: [64, 64, 3, 1], g1: [64, 64, 1, 1], g2: [64, 64, 1, 1], m1: [64, 48, 1, 1], m2: [48, 64, 3, 1], head: [96, 48, 1, 1] };
/** Where each layer's numbers start in the file, in texels of four: 4x4 blocks by output, input and kernel place, then the offsets. */
export function layout() {
  const at = {}; let n = 0;
  for (const [name, [o, i, k]] of Object.entries(LAYERS)) { const O = Math.ceil(o / 4), I = Math.ceil(i / 4); at[name] = { base: n, bias: n + O * I * k * k * 4, O, I, k }; n = at[name].bias + O; }
  return { at, texels: n, height: Math.ceil(n / WIDTH) };
}
/** The thumbnail is 160 high; its width follows the screen in steps of 16, so that a cell is square on any screen. */
export const thumbWidth = (w, h) => Math.min(400, Math.max(96, Math.round(160 * w / Math.max(1, h) / 16) * 16));

const HEAD = 'precision highp float; precision highp int; precision highp sampler2D; out vec4 o;\n';
const CURVES = `vec3 toS(vec3 c) { c = clamp(c, 0., 1.); return mix(c * 12.92, 1.055 * pow(c, vec3(1. / 2.4)) - .055, step(.0031308, c)); }
`;
const CONV = `uniform sampler2D a, W; uniform ivec4 z; uniform ivec2 b; uniform int relu;      // z: input width, height and tiles, output width
vec4 g(int i) { return texelFetch(W, ivec2(i & ${WIDTH - 1}, i >> ${Math.log2(WIDTH)}), 0); }
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy); int t0 = p.x / z.w; p.x -= t0 * z.w;
  vec4 s = g(b.y + t0); int i = b.x + t0 * z.z * K * K * 4;
  for (int t = 0; t < z.z; t++) for (int y = 0; y < K; y++) for (int x = 0; x < K; x++) {
    ivec2 q = p * S + ivec2(x, y) - K / 2;
    if (q.x >= 0 && q.y >= 0 && q.x < z.x && q.y < z.y) s += mat4(g(i), g(i + 1), g(i + 2), g(i + 3)) * texelFetch(a, ivec2(q.x + t * z.x, q.y), 0);
    i += 4;
  }
  o = relu == 1 ? max(s, 0.) : s;
}`;
const DOWN = `${CURVES}uniform sampler2D a; uniform vec2 r;                       // top row first, as the network learned it
void main() {
  vec2 p = gl_FragCoord.xy - .5; vec3 s = vec3(0.);
  for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) { vec2 u = (p + (vec2(x, y) + .5) / 4.) * r; s += toS(textureLod(a, vec2(u.x, 1. - u.y), 0.).rgb); }
  o = vec4(s / 8. - 1., 0.);
}`;
const MEAN = `uniform sampler2D a; uniform ivec4 z;
void main() { int t = int(gl_FragCoord.x); o = vec4(0.); for (int y = 0; y < z.y; y++) for (int x = 0; x < z.x; x++) o += texelFetch(a, ivec2(x + t * z.x, y), 0); o /= float(z.x * z.y); }`;
const ADD = `uniform sampler2D a, W; uniform ivec4 z;
void main() { ivec2 p = ivec2(gl_FragCoord.xy); o = max(texelFetch(a, p, 0) + texelFetch(W, ivec2(p.x / z.x, 0), 0), 0.); }`;
const MIX = `uniform sampler2D a, W; uniform ivec4 z;                                      // the near view, and the wide view at half its size
void main() { ivec2 p = ivec2(gl_FragCoord.xy); int t = p.x / z.x; o = max(texelFetch(a, p, 0) + texelFetch(W, ivec2((p.x - t * z.x) / 2 + t * (z.x / 2), p.y / 2), 0), 0.); }`;

const USE = /* glsl */ `
uniform sampler2D uGrid;
uniform vec2 uCells;
uniform float uOn;
vec4 cellAt(float t, vec2 u) { return textureLod(uGrid, vec2((t * uCells.x + clamp(u.x * uCells.x, 0.5, uCells.x - 0.5)) / (24.0 * uCells.x), clamp(u.y * uCells.y, 0.5, uCells.y - 0.5) / uCells.y), 0.0); }
void mainImage(const in vec4 inputColor, const in vec2 uv, out vec4 outputColor) {
  outputColor = inputColor;
  if (uOn > 0.0) {
    vec3 x = clamp(inputColor.rgb, 0.0, 1.0);
    vec4 c = vec4(mix(x * 12.92, 1.055 * pow(x, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, x)), 1.0);
    vec2 u = vec2(uv.x, 1.0 - uv.y);
    float d = sqrt(dot(c.rgb, vec3(0.3, 0.59, 0.11))) * 7.0, l = min(floor(d), 6.0), f = d - l; l *= 3.0;
    vec3 y = c.rgb + uOn * vec3(dot(mix(cellAt(l, u), cellAt(l + 3.0, u), f), c), dot(mix(cellAt(l + 1.0, u), cellAt(l + 4.0, u), f), c), dot(mix(cellAt(l + 2.0, u), cellAt(l + 5.0, u), f), c));
    y = clamp(y, 0.0, 1.0);
    outputColor.rgb = mix(y / 12.92, pow((y + 0.055) / 1.055, vec3(2.4)), step(0.04045, y));
  }
}`;

/** Where the weights lie if nothing else is said: a bundler such as Vite finds and copies them by itself. */
const OURS = () => new URL('../weights/enhancer.bin', import.meta.url).href;
const fetched = new Map();                                // each file is fetched once, however often the effects are rebuilt
function load(url) {
  if (!fetched.has(url)) fetched.set(url, fetch(url).then((r) => { if (!r.ok) throw new Error(`enhancer ${r.status}`); return r.arrayBuffer(); }).then((b) => {
    const { height } = layout(), data = new Uint16Array(b);
    if (data.length !== WIDTH * height * 4) throw new Error('enhancer file has the wrong size');
    const t = new THREE.DataTexture(data, WIDTH, height, THREE.RGBAFormat, THREE.HalfFloatType); t.needsUpdate = true; return t;
  }).catch((e) => { fetched.delete(url); console.warn('AI Enhancer off:', e.message); return null; }));
  return fetched.get(url);
}

/**
 * An effect for the `postprocessing` library. Put it in the last EffectPass, after tone mapping.
 * on: whether it starts switched on. url: the weights file, if it lies somewhere else.
 * onLevel(level): called every frame with how strongly it works, 0..1, for a game that wants to change something along with it.
 * Set `.on` to switch it, and `.hold` to stop it at once, for a scene it was not trained on.
 */
export class EnhancerEffect extends Effect {
  constructor({ on = true, url = OURS(), onLevel = null } = {}) {
    super('EnhancerEffect', USE, { blendFunction: BlendFunction.NORMAL, attributes: EffectAttribute.NONE, uniforms: new Map([['uGrid', new THREE.Uniform(null)], ['uCells', new THREE.Uniform(new THREE.Vector2(1, 1))], ['uOn', new THREE.Uniform(0)]]) });
    this.on = on; this.hold = false; this.onLevel = onLevel; this.level = on ? 1 : 0; this.fresh = true; this.step = 0; this.weights = null; this.gone = false; this.at = layout().at; this.rt = null;
    const mat = (frag, defines = {}) => new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, defines, depthTest: false, depthWrite: false, vertexShader: 'in vec3 position; void main() { gl_Position = vec4(position.xy, 0., 1.); }', fragmentShader: HEAD + frag, uniforms: { a: { value: null }, W: { value: null }, z: { value: new THREE.Vector4() }, b: { value: new THREE.Vector2() }, relu: { value: 1 }, r: { value: new THREE.Vector2() } } });
    this.mats = { '3,2': mat(CONV, { K: 3, S: 2 }), '3,1': mat(CONV, { K: 3, S: 1 }), '1,1': mat(CONV, { K: 1, S: 1 }), down: mat(DOWN), mean: mat(MEAN), add: mat(ADD), mix: mat(MIX) };
    // the last layer is eased into the grid of the frames before it, so that nothing flickers
    this.last = mat(CONV, { K: 1, S: 1 }); Object.assign(this.last, { transparent: true, blending: THREE.CustomBlending, blendSrc: THREE.ConstantAlphaFactor, blendDst: THREE.OneMinusConstantAlphaFactor, blendSrcAlpha: THREE.ConstantAlphaFactor, blendDstAlpha: THREE.OneMinusConstantAlphaFactor });
    const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
    this.tri = new THREE.Mesh(geo, this.mats.down); this.tri.frustumCulled = false; this.stage = new THREE.Scene(); this.stage.matrixWorldAutoUpdate = false; this.stage.add(this.tri); this.eye = new THREE.Camera();
    load(url).then((t) => { if (!this.gone) this.weights = t; });
  }
  setSize(w, h) {
    const tw = thumbWidth(w, h); if (this.rt?.in.w === tw) return;
    this.drop();
    const B = (bw, bh, tiles, smooth) => { const f = smooth ? THREE.LinearFilter : THREE.NearestFilter, t = new THREE.WebGLRenderTarget(bw * tiles, bh, { type: THREE.HalfFloatType, depthBuffer: false, minFilter: f, magFilter: f }); return { t, w: bw, h: bh, tiles }; };
    const cw = tw / 16;
    this.rt = { in: B(tw, 160, 1), c1: B(tw / 2, 80, 4), c2: B(tw / 4, 40, 8), c3: B(tw / 8, 20, 12), c4: B(cw, 10, 16), l1: B(cw, 10, 16), l2: B(cw, 10, 16), me: B(1, 1, 16), g1: B(1, 1, 16), g2: B(1, 1, 16), sum: B(cw, 10, 16), m1: B(cw * 2, 20, 16), mix: B(cw * 2, 20, 16), m2: B(cw * 2, 20, 12), head: B(cw * 2, 20, 24, true) };
    this.uniforms.get('uGrid').value = this.rt.head.t.texture; this.uniforms.get('uCells').value.set(cw * 2, 20); this.fresh = true;
  }
  pass(renderer, m, out, a, W, set) { const u = m.uniforms; u.a.value = a; u.W.value = W; set(u); this.tri.material = m; renderer.setRenderTarget(out.t); renderer.render(this.stage, this.eye); }
  layer(renderer, name, from, out, relu = 1, m = null) {
    const L = this.at[name], [, , k, s] = LAYERS[name];
    this.pass(renderer, m || this.mats[`${k},${s}`], out, from.t.texture, this.weights, (u) => { u.z.value.set(from.w, from.h, L.I, out.w); u.b.value.set(L.base, L.bias); u.relu.value = relu; });
  }
  update(renderer, inputBuffer, dt = 0) {
    const want = this.on && !this.hold && this.weights && this.rt ? 1 : 0;
    this.level = this.hold ? 0 : Math.max(0, Math.min(1, this.level + Math.sign(want - this.level) * Math.min(Math.abs(want - this.level), dt * 5)));
    const live = this.weights && this.rt ? this.level : 0; this.uniforms.get('uOn').value = live;
    this.onLevel?.(live);
    if (!live) { this.fresh = true; return; }             // switched off, it costs nothing
    const R = this.rt, M = this.mats, clear = renderer.autoClear; renderer.autoClear = false;
    // a quarter of the thinking each frame, all of it on the first; the grid eases towards the latest answer every frame
    const now = (n) => this.fresh || this.step === n;
    if (now(0)) {
      this.pass(renderer, M.down, R.in, inputBuffer.texture, null, (u) => u.r.value.set(1 / R.in.w, 1 / R.in.h));
      this.layer(renderer, 'c1', R.in, R.c1); this.layer(renderer, 'c2', R.c1, R.c2);
    }
    if (now(1)) { this.layer(renderer, 'c3', R.c2, R.c3); this.layer(renderer, 'c4', R.c3, R.c4); this.layer(renderer, 'l1', R.c4, R.l1); this.layer(renderer, 'l2', R.l1, R.l2, 0); }
    if (now(2)) {
      this.pass(renderer, M.mean, R.me, R.c4.t.texture, null, (u) => u.z.value.set(R.c4.w, R.c4.h, 0, 0));
      this.layer(renderer, 'g1', R.me, R.g1); this.layer(renderer, 'g2', R.g1, R.g2, 0);
      this.pass(renderer, M.add, R.sum, R.l2.t.texture, R.g2.t.texture, (u) => u.z.value.set(R.l2.w, 0, 0, 0));
    }
    if (now(3)) {
      this.layer(renderer, 'm1', R.c3, R.m1, 0);
      this.pass(renderer, M.mix, R.mix, R.m1.t.texture, R.sum.t.texture, (u) => u.z.value.set(R.m1.w, 0, 0, 0));
      this.layer(renderer, 'm2', R.mix, R.m2);
    }
    this.last.blendAlpha = this.fresh ? 1 : 1 - Math.exp(-Math.max(dt, 0.004) * 14); this.step = this.fresh ? 0 : (this.step + 1) % 4; this.fresh = false;
    this.layer(renderer, 'head', R.m2, R.head, 0, this.last);
    renderer.autoClear = clear;
  }
  drop() { if (this.rt) for (const b of Object.values(this.rt)) b.t.dispose(); this.rt = null; }
  dispose() { this.gone = true; this.onLevel?.(0); this.drop(); for (const m of [...Object.values(this.mats), this.last]) m.dispose(); this.tri.geometry.dispose(); super.dispose(); }
}
