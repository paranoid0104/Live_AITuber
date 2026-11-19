# Sample character: Mio

An original sample character released together with this repository.

- `face.png` was generated with the Codex CLI image tool on 2026-11-20
  (text-to-image, no reference image).
- Prompt:

  > Generate an image (do not run shell commands, do not use any reference image or file path). An original anime-style VTuber girl, front-facing bust-up (head and shoulders, face centered, looking straight at the viewer), neutral gentle expression, mouth closed, eyes open, short silver-blue bob haircut, teal eyes, cream-colored hoodie, even soft lighting, plain pure-white background, no text, no logo, no watermark, square 1024x1024.

- The PNG has an opaque plain white background (no transparency). Background matting is off by default; the frontend keys out a white background, so use a plain white background or a transparent PNG for your own image.
- `persona.md` and `character.yaml` were written for this repository.

To make your own character, copy this folder, replace `face.png` and `persona.md`, and point `character.yaml` at it (paths inside it are relative to that yaml file, e.g. `image: face.png`).
