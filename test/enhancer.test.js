import test from 'node:test';
import assert from 'node:assert/strict';
import { statSync } from 'node:fs';
import { layout, thumbWidth, LAYERS, WIDTH } from '../src/enhancer.js';

test('the weights file holds exactly the numbers its layers ask for', () => {
  const { at, texels, height } = layout();
  assert.equal(statSync(new URL('../weights/enhancer.bin', import.meta.url)).size, WIDTH * height * 4 * 2);
  let end = 0; for (const n of Object.keys(LAYERS)) { assert.equal(at[n].base, end); end = at[n].bias + at[n].O; }
  assert.equal(end, texels);
});
test('the thumbnail follows the screen and always divides into whole cells', () => {
  for (const [w, h] of [[1920, 1280], [1920, 1080], [3440, 1440], [390, 844], [844, 390], [1, 1], [5000, 10]]) { const t = thumbWidth(w, h); assert.equal(t % 16, 0); assert.ok(t >= 96 && t <= 400); }
  assert.equal(thumbWidth(1920, 1280), 240);
});
