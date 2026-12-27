#!/bin/zsh
# Repaints every training/pairs/NAME_in.png (960 x 720, a frame of the game) as a photograph, NAME_t.png, with Z-Image Turbo
# through mflux on a Mac. Pictures that already have a repaint are left alone. About half a minute each on an M-series Mac.
#   MODEL=/path/to/z-image-turbo training/repaint.sh
set -u; cd "${0:A:h}/pairs"; : ${MODEL:?set MODEL to the folder of the Z-Image Turbo model}; TOOL=${TOOL:-mflux-generate-z-image-turbo}
CITY="Real night photograph taken with a full-frame camera in Tokyo after a light shower. Photorealistic physically accurate light: LED screens, neon signs and shop windows throw soft coloured light on nearby walls, coats and the ground; the damp dark grey asphalt shows soft vertical streaks of their colours, red tail lights glow on it, street lamps make neutral warm pools of light that fall off naturally. Deep clean blacks with detail in the shade, black sky, soft natural contact shadows under cars and people, real car paint with crisp reflections, natural film-like highlights, fine texture, 35mm lens"
VILLAGE="Real night photograph taken with a full-frame camera in a quiet old Japanese village under the moon. Photorealistic physically accurate light: warm lamps and paper windows glow softly on wood, thatch and the damp dark grey road, cool moonlight in the shade, soft contact shadows, deep clean blacks with detail, natural highlights, fine texture, 35mm lens"
for i in *_in.png; do
  f=${i%_in.png}; [[ -f ${f}_t.png ]] && continue; [[ $f == T1* ]] && Q=$VILLAGE || Q=$CITY      # T1_...: the villages
  $TOOL --model "$MODEL" --image-path "$i" --image-strength 0.65 --steps 9 --width 960 --height 720 --seed 7 --prompt "$Q" --output "${f}_t.png" || { echo "$f failed"; exit 1; }
  echo "$f done"
done
