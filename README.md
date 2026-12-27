# AI Game Graphics Enhancer

An AI that makes a browser game look closer to a real night photograph, live, while you play. It is a small neural network for three.js games that corrects the light, contrast and colour of every frame.

![The same two frames of a driving game in Tokyo at night, without and with the enhancer: with it, contrast is stronger and signs and tail lights are brighter](docs/before-after.jpg)

*Left: the game. Right: the same frame with the enhancer. Both frames were among the pictures it was trained on. The change is meant to be gentle: look at the signs, the tail lights and the road.*

It was made for the New Tokyo map of World Circuit, a browser driving game, and trained on that game's own frames.

It looks at a small copy of each frame (160 pixels high) and answers with a coarse grid of colour changes. The full-size picture is recoloured by that grid and never redrawn, so signs, lettering and edges stay sharp.

- **Size:** about 0.3 MB of weights.
- **Speed:** the work is spread over four frames. There is no careful measurement yet: short tests on one Mac gave between 0.1 and 0.7 ms a frame.
- **Needs:** WebGL 2, `three` and `postprocessing`.

## What it does not do

- It adds no new detail. Flat people stay flat. `experiments/detail` is a try at that, and it failed (see below).
- It makes no reflections or shadows. In World Circuit the reflections that come on with it are the game's own mirror of the city, switched through `onLevel`.
- It has only seen night scenes from one game: 20 of the city and 2 of old villages. In daylight or in another game, expect to train it again.

## Try it

```bash
npm install
npm run example
```

The page shows frames of the game with a switch for the enhancer. These are pictures it was trained on, so they show what it does, not how well it copes with new scenes.

## Use it in a game

```bash
npm install github:rahulrajesh21/ai-game-graphics-enhancer
```

```js
import { EffectPass } from 'postprocessing';
import { EnhancerEffect } from 'ai-game-graphics-enhancer';
import weights from 'ai-game-graphics-enhancer/weights/enhancer.bin?url';      // Vite; otherwise the address you serve the file from

const enhancer = new EnhancerEffect({ url: weights });
composer.addPass(new EffectPass(camera, toneMapping, enhancer)); // last, after tone mapping

enhancer.on = false;   // fades out; costs nothing once it is off
enhancer.hold = true;  // stops at once, for a scene it was not trained on
```

`onLevel(level)` is called every frame with how strongly it works, from 0 to 1.

## Train it

![One frame three times: the game, the enhancer's result, and the photo-like repaint it learned from](docs/how-it-learned.jpg)

An image model repaints frames of the game as photographs. That takes about half a minute a picture, far too slow for a game, so the small network learns the light and colour of the repaints and applies them live.

You need Python with `torch`, `numpy` and `Pillow`. It uses the graphics chip of a Mac or an NVIDIA card when there is one.

1. Put frames of the game in `training/pairs` as `NAME_in.png`, 960 x 720, without the HUD.
2. Repaint them as photographs, `NAME_t.png`. `training/repaint.sh` does this with Z-Image Turbo through `mflux` on a Mac, at about half a minute a picture. Neither is included here.
3. See how it does on pictures it has not learned from (`d4`, `s4` and `T1_narai`). The results go to `training/out`: the game, ours and the repaint, side by side.

   ```bash
   python3 training/train.py check 60
   ```

4. Train on everything. This replaces `weights/enhancer.pt` and `weights/enhancer.bin`.

   ```bash
   python3 training/train.py full 300
   ```

The repaints move small things about, so only light and colour are learned from them. Three rules are added on top: black stays black, lights are never dimmed, and strong sign colours are never washed out.

## What is where

| Folder | What it holds |
|---|---|
| `src/enhancer.js` | The network and the effect, as WebGL shaders |
| `weights` | `enhancer.bin` for the browser, `enhancer.pt` for PyTorch |
| `training` | The 22 pairs of pictures, the repainting script and the training script |
| `docs` | The pictures on this page |
| `example` | A page that runs it on the training frames |
| `experiments/detail` | A bigger model meant to add detail. On streets it had not seen, bikes and small people turned to mush and the picture changed too much as the view moved, so it is not used. Its close-up pictures (86 MB) are not in the repository. |

## Licence

[MIT](LICENSE): the code, the weights and the pictures. The repaints in `training/pairs` were made with [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo), which its makers release under Apache 2.0. That model is not included.
