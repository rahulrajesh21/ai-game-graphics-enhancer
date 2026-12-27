// The smallest use of the enhancer: a picture from the game stands in for a rendered scene.
import * as THREE from 'three';
import { EffectComposer, EffectPass, RenderPass } from 'postprocessing';
import { EnhancerEffect } from '../src/enhancer.js';

const pictures = import.meta.glob('../training/pairs/*_in.png', { query: '?url', import: 'default' });
const canvas = document.querySelector('#view'), on = document.querySelector('#on'), picture = document.querySelector('#picture'), level = document.querySelector('#level');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true }); renderer.setSize(960, 720, false);
const scene = new THREE.Scene(), camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1), screen = new THREE.MeshBasicMaterial({ toneMapped: false });
scene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), screen));

const enhancer = new EnhancerEffect({ onLevel: (v) => { level.value = `${Math.round(v * 100)}%`; } });
const composer = new EffectComposer(renderer, { frameBufferType: THREE.HalfFloatType });
composer.addPass(new RenderPass(scene, camera));
composer.addPass(new EffectPass(camera, enhancer));

async function show(path) {
  const map = await new THREE.TextureLoader().loadAsync(await pictures[path]());
  map.colorSpace = THREE.SRGBColorSpace; screen.map?.dispose(); screen.map = map; screen.needsUpdate = true;
}
for (const path of Object.keys(pictures)) picture.add(new Option(path.split('/').pop().replace('_in.png', ''), path));
picture.value = Object.keys(pictures).find((p) => p.includes('/d4_')) || picture.value;
picture.onchange = () => show(picture.value); on.onchange = () => { enhancer.on = on.checked; };
show(picture.value);
const clock = new THREE.Clock(); renderer.setAnimationLoop(() => composer.render(clock.getDelta()));
