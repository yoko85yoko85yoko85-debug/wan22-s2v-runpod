# Wan2.2-S2V lip-sync (standalone RunPod installer)

Image + original audio -> lip-synced video with Wan2.2-S2V-14B (FP8).
The original audio is attached unchanged. Independent of other kits:
fresh ComfyUI + venv in `/opt/wan22-s2v`, models 25.2GB, no custom nodes.
Two workflows: `Wan22-S2V-LipSync` (20 steps, CFG 6) and
`Wan22-S2V-LipSync-Turbo` (Lightning LoRA, 4 steps, CFG 1; faster,
quality/lip-sync may drop).

## Install (Pod Jupyter Terminal)

```bash
curl -fL --retry 3 https://raw.githubusercontent.com/yoko85yoko85yoko85-debug/wan22-s2v-runpod/main/install.sh -o /tmp/install-wan22-s2v.sh && bash /tmp/install-wan22-s2v.sh
```

Requires: NVIDIA 24GB+ GPU, CUDA 13-compatible driver, Python 3.11-3.13,
50GiB+ free (100GB container disk recommended), port 8188 exposed.

Then open ComfyUI on port 8188 and open `Wan22-S2V-LipSync` or
`Wan22-S2V-LipSync-Turbo`.
Set the person image, the original audio file, and seconds = audio length
(16fps). Output: `/opt/wan22-s2v/ComfyUI/output/video/`.
