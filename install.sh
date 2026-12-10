#!/usr/bin/env bash
# Wan2.2-S2V lip-sync only, standalone Pod installer.
# Independent of the Akumaai and 10Eros installs: fresh ComfyUI + venv in
# /opt/wan22-s2v, S2V models only (25.2GB incl. Lightning LoRA), two workflows:
# Wan22-S2V-LipSync.json (20 steps) and Wan22-S2V-LipSync-Turbo.json
# (Lightning LoRA, 4 steps, CFG 1; faster, quality may drop). No custom nodes; S2V nodes are ComfyUI core.
# Image + original audio -> lip-synced video; the audio is attached unchanged.
# Usage: bash install-wan22-s2v.sh
#        optional S2V_DIR=/opt/wan22-s2v S2V_PORT=8188 S2V_NO_START=1
set -euo pipefail
unset PIP_CONSTRAINT PIP_BUILD_CONSTRAINT PIP_EXTRA_INDEX_URL PIP_INDEX_URL PYTHONPATH
export PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
S2V_DIR="${S2V_DIR:-/opt/wan22-s2v}"
S2V_PORT="${S2V_PORT:-8188}"
S2V_NO_START="${S2V_NO_START:-0}"
if [[ "${1:-}" == "--help" ]]; then
  echo 'Usage: bash install-wan22-s2v.sh; optional S2V_DIR=/opt/wan22-s2v S2V_PORT=8188 S2V_NO_START=1'
  echo 'Requires Linux x86_64, root, Python 3.11-3.13, NVIDIA 24GB+, CUDA 13-compatible driver, at least 50GiB free (100GB container disk recommended).'
  exit 0
fi
[[ $(id -u) == 0 ]] || { echo 'Run in the Pod Jupyter Terminal as root (or sudo bash this script).'; exit 1; }
command -v python3 >/dev/null || { echo 'Select a PyTorch/ComfyUI Pod template with Python 3.11-3.13.'; exit 1; }
command -v nvidia-smi >/dev/null || { echo 'NVIDIA GPU was not detected; do not use a CPU Pod.'; exit 1; }
export S2V_DIR S2V_PORT S2V_NO_START
python3 - <<'PREFLIGHT'
import os,pathlib,re,shutil,subprocess,sys,platform
if not (3,11)<=sys.version_info[:2]<=(3,13):raise SystemExit('Python 3.11-3.13 is required. Existing Jupyter Python is not modified.')
if platform.system()!='Linux' or platform.machine() not in ('x86_64','amd64'):raise SystemExit('Linux x86_64 Pod is required.')
if not shutil.which('apt-get'):raise SystemExit('Use a Debian/Ubuntu based PyTorch Pod template.')
if not os.environ['S2V_PORT'].isdigit() or not 1024<=int(os.environ['S2V_PORT'])<=65535:raise SystemExit('S2V_PORT must be 1024-65535.')
text=subprocess.check_output(['nvidia-smi'],text=True)
m=re.search(r'CUDA Version:\s*(\d+)\.(\d+)',text)
if not m or int(m[1])<13:raise SystemExit('This host driver does not report CUDA 13 support. Choose a GPU host/template supporting CUDA 13; no host driver will be changed by this script.')
root=pathlib.Path(os.environ['S2V_DIR']).resolve()
if root in (pathlib.Path('/'),pathlib.Path('/opt'),pathlib.Path('/workspace'),pathlib.Path('/root')):raise SystemExit('Use a dedicated installation directory, not a system root.')
if root.exists() and any(root.iterdir()) and not (root/'.wan22-s2v-managed').exists():raise SystemExit('Installation directory already contains unmanaged files; choose a different S2V_DIR.')
root.mkdir(parents=True,exist_ok=True)
if shutil.disk_usage(root).free<50*1024**3 and not (root/'.wan22-s2v-managed').exists():raise SystemExit('At least 50GiB free is required for first installation (100GB container disk recommended).')
(root/'.wan22-s2v-managed').touch()
print('Install location:',root,'; free GiB:',round(shutil.disk_usage(root).free/1024**3,1))
PREFLIGHT
mkdir -p "$S2V_DIR/tmp" "$S2V_DIR/cache/hf"
export S2V_DIR S2V_PORT S2V_NO_START HF_HOME="$S2V_DIR/cache/hf" TMPDIR="$S2V_DIR/tmp"
exec 9>"$S2V_DIR/install.lock"
flock -n 9 || { echo 'Another S2V install is already running.'; exit 1; }
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git ffmpeg python3-venv build-essential libgomp1 curl
if [[ ! -x "$S2V_DIR/venv/bin/python" ]]; then python3 -m venv "$S2V_DIR/venv"; fi
PYTHON="$S2V_DIR/venv/bin/python"
if [[ ! -d "$S2V_DIR/ComfyUI/.git" ]]; then
  git init "$S2V_DIR/ComfyUI"
  git -C "$S2V_DIR/ComfyUI" remote add origin https://github.com/Comfy-Org/ComfyUI.git
fi
COMFY_REV=da8bd08e48deee74d9f6c3bc00aed365b00ec209
if [[ $(git -C "$S2V_DIR/ComfyUI" rev-parse HEAD 2>/dev/null || true) != "$COMFY_REV" ]]; then
  if [[ -n $(git -C "$S2V_DIR/ComfyUI" status --porcelain --untracked-files=no) ]]; then echo 'ComfyUI has tracked local edits; not overwriting them.'; exit 1; fi
  git -C "$S2V_DIR/ComfyUI" fetch --depth 1 origin "$COMFY_REV"
  git -C "$S2V_DIR/ComfyUI" checkout --detach "$COMFY_REV"
fi
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.11.0 torchvision==0.26.0
printf '%s\n' 'torch==2.11.0' 'torchvision==0.26.0' > "$S2V_DIR/torch-constraints.txt"
"$PYTHON" -m pip install -c "$S2V_DIR/torch-constraints.txt" -r "$S2V_DIR/ComfyUI/requirements.txt" huggingface-hub==0.36.0
"$PYTHON" - <<'CHECKGPU'
import torch
if not torch.cuda.is_available():raise SystemExit('CUDA initialization failed; models have NOT been downloaded.')
p=torch.cuda.get_device_properties(0)
if p.total_memory<22*1024**3:raise SystemExit('Use a 24GB-class GPU or larger for Wan2.2-S2V 14B FP8.')
print('GPU:',p.name,'VRAM GiB:',round(p.total_memory/1024**3,2),'torch:',torch.__version__)
CHECKGPU

cat > "$S2V_DIR/models.json" <<'S2V_MODELS_JSON'
{
  "files": [
    {
      "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
      "revision": "5df3a4a3ed0628002308022198249dbbbd045d09",
      "hf_path": "split_files/diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors",
      "path": "diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors",
      "size": 16394832474,
      "sha256": "140e75af5534ac3d91e710d9df756f7032addd64b341ba2c1c70e3e6da9aa216"
    },
    {
      "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
      "revision": "5df3a4a3ed0628002308022198249dbbbd045d09",
      "hf_path": "split_files/audio_encoders/wav2vec2_large_english_fp16.safetensors",
      "path": "audio_encoders/wav2vec2_large_english_fp16.safetensors",
      "size": 630997322,
      "sha256": "f0017a43ea57ef6b3d4866be607844bbd8cada6d30966f7d70044ed0d63d3f9e"
    },
    {
      "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
      "revision": "5df3a4a3ed0628002308022198249dbbbd045d09",
      "hf_path": "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
      "path": "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
      "size": 6735906897,
      "sha256": "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68"
    },
    {
      "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
      "revision": "5df3a4a3ed0628002308022198249dbbbd045d09",
      "hf_path": "split_files/vae/wan_2.1_vae.safetensors",
      "path": "vae/wan_2.1_vae.safetensors",
      "size": 253815318,
      "sha256": "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b"
    },
    {
      "repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
      "revision": "5df3a4a3ed0628002308022198249dbbbd045d09",
      "hf_path": "split_files/loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
      "path": "loras/wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
      "size": 1226977424,
      "sha256": "698321cb86bd30c4af06c9b84e656a1048c8cb54e06d50694536fb5de37fde41"
    }
  ]
}
S2V_MODELS_JSON

mkdir -p "$S2V_DIR/ComfyUI/user/default/workflows" "$S2V_DIR/ComfyUI/input"
cat > "$S2V_DIR/ComfyUI/user/default/workflows/Wan22-S2V-LipSync.json" <<'S2V_WORKFLOW_JSON'
{
 "last_node_id": 20,
 "last_link_id": 25,
 "nodes": [
  {
   "id": 1,
   "type": "UNETLoader",
   "pos": [
    -720,
    40
   ],
   "size": [
    390,
    82
   ],
   "flags": {},
   "order": 1,
   "mode": 0,
   "inputs": [],
   "outputs": [
    {
     "name": "MODEL",
     "type": "MODEL",
     "links": [
      1
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "UNETLoader"
   },
   "widgets_values": [
    "wan2.2_s2v_14B_fp8_scaled.safetensors",
    "default"
   ],
   "title": "S2Vモデル"
  },
  {
   "id": 2,
   "type": "ModelSamplingSD3",
   "pos": [
    -720,
    150
   ],
   "size": [
    250,
    60
   ],
   "flags": {},
   "order": 2,
   "mode": 0,
   "inputs": [
    {
     "name": "model",
     "type": "MODEL",
     "link": 1
    }
   ],
   "outputs": [
    {
     "name": "MODEL",
     "type": "MODEL",
     "links": [
      2
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "ModelSamplingSD3"
   },
   "widgets_values": [
    8
   ],
   "title": "シフト（8固定）"
  },
  {
   "id": 3,
   "type": "CLIPLoader",
   "pos": [
    -720,
    240
   ],
   "size": [
    390,
    106
   ],
   "flags": {},
   "order": 3,
   "mode": 0,
   "inputs": [],
   "outputs": [
    {
     "name": "CLIP",
     "type": "CLIP",
     "links": [
      3,
      4
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "CLIPLoader"
   },
   "widgets_values": [
    "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    "wan",
    "default"
   ],
   "title": "テキストエンコーダー"
  },
  {
   "id": 4,
   "type": "VAELoader",
   "pos": [
    -720,
    380
   ],
   "size": [
    390,
    60
   ],
   "flags": {},
   "order": 4,
   "mode": 0,
   "inputs": [],
   "outputs": [
    {
     "name": "VAE",
     "type": "VAE",
     "links": [
      5,
      6
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "VAELoader"
   },
   "widgets_values": [
    "wan_2.1_vae.safetensors"
   ],
   "title": "VAE"
  },
  {
   "id": 5,
   "type": "AudioEncoderLoader",
   "pos": [
    -720,
    470
   ],
   "size": [
    390,
    70
   ],
   "flags": {},
   "order": 5,
   "mode": 0,
   "inputs": [],
   "outputs": [
    {
     "name": "AUDIO_ENCODER",
     "type": "AUDIO_ENCODER",
     "links": [
      7
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "AudioEncoderLoader"
   },
   "widgets_values": [
    "wav2vec2_large_english_fp16.safetensors"
   ],
   "title": "音声エンコーダー"
  },
  {
   "id": 6,
   "type": "LoadImage",
   "pos": [
    -720,
    600
   ],
   "size": [
    360,
    314
   ],
   "flags": {},
   "order": 6,
   "mode": 0,
   "inputs": [],
   "outputs": [
    {
     "name": "IMAGE",
     "type": "IMAGE",
     "links": [
      8
     ],
     "slot_index": 0
    },
    {
     "name": "MASK",
     "type": "MASK",
     "links": [],
     "slot_index": 1
    }
   ],
   "properties": {
    "Node name for S&R": "LoadImage"
   },
   "widgets_values": [
    "input.png",
    "image"
   ],
   "title": "人物画像（顔と口が見える画像）"
  },
  {
   "id": 7,
   "type": "ImageScaleToTotalPixels",
   "pos": [
    -720,
    950
   ],
   "size": [
    300,
    90
   ],
   "flags": {},
   "order": 7,
   "mode": 0,
   "inputs": [
    {
     "name": "image",
     "type": "IMAGE",
     "link": 8
    }
   ],
   "outputs": [
    {
     "name": "IMAGE",
     "type": "IMAGE",
     "links": [
      9,
      10
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "ImageScaleToTotalPixels"
   },
   "widgets_values": [
    "lanczos",
    0.4,
    16
   ],
   "title": "サイズ（MP）"
  },
  {
   "id": 8,
   "type": "GetImageSize",
   "pos": [
    -380,
    950
   ],
   "size": [
    210,
    90
   ],
   "flags": {},
   "order": 8,
   "mode": 0,
   "inputs": [
    {
     "name": "image",
     "type": "IMAGE",
     "link": 9
    }
   ],
   "outputs": [
    {
     "name": "width",
     "type": "INT",
     "links": [
      11
     ],
     "slot_index": 0
    },
    {
     "name": "height",
     "type": "INT",
     "links": [
      12
     ],
     "slot_index": 1
    },
    {
     "name": "batch_size",
     "type": "INT",
     "links": [],
     "slot_index": 2
    }
   ],
   "properties": {
    "Node name for S&R": "GetImageSize"
   },
   "widgets_values": [],
   "title": "幅・高さ（自動）"
  },
  {
   "id": 9,
   "type": "LoadAudio",
   "pos": [
    -720,
    1080
   ],
   "size": [
    360,
    140
   ],
   "flags": {},
   "order": 9,
   "mode": 0,
   "inputs": [],
   "outputs": [
    {
     "name": "AUDIO",
     "type": "AUDIO",
     "links": [
      13,
      14
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "LoadAudio"
   },
   "widgets_values": [
    "audio.wav",
    null,
    null
   ],
   "title": "元の音声（そのまま使う）"
  },
  {
   "id": 10,
   "type": "AudioEncoderEncode",
   "pos": [
    -380,
    1080
   ],
   "size": [
    285,
    46
   ],
   "flags": {},
   "order": 10,
   "mode": 0,
   "inputs": [
    {
     "name": "audio_encoder",
     "type": "AUDIO_ENCODER",
     "link": 7
    },
    {
     "name": "audio",
     "type": "AUDIO",
     "link": 13
    }
   ],
   "outputs": [
    {
     "name": "AUDIO_ENCODER_OUTPUT",
     "type": "AUDIO_ENCODER_OUTPUT",
     "links": [
      15
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "AudioEncoderEncode"
   },
   "widgets_values": [],
   "title": "音声解析（口パク用）"
  },
  {
   "id": 11,
   "type": "CLIPTextEncode",
   "pos": [
    -260,
    40
   ],
   "size": [
    430,
    180
   ],
   "flags": {},
   "order": 11,
   "mode": 0,
   "inputs": [
    {
     "name": "clip",
     "type": "CLIP",
     "link": 3
    }
   ],
   "outputs": [
    {
     "name": "CONDITIONING",
     "type": "CONDITIONING",
     "links": [
      16
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "CLIPTextEncode"
   },
   "widgets_values": [
    "A woman speaks naturally toward the camera, with clear lip movements synchronized to the audio, natural facial expressions and slight head movements. Fixed camera, no zoom, no cutaway, realistic style."
   ],
   "title": "プロンプト（動き・表情）"
  },
  {
   "id": 12,
   "type": "CLIPTextEncode",
   "pos": [
    -260,
    260
   ],
   "size": [
    430,
    180
   ],
   "flags": {},
   "order": 12,
   "mode": 0,
   "inputs": [
    {
     "name": "clip",
     "type": "CLIP",
     "link": 4
    }
   ],
   "outputs": [
    {
     "name": "CONDITIONING",
     "type": "CONDITIONING",
     "links": [
      17
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "CLIPTextEncode"
   },
   "widgets_values": [
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
   ],
   "title": "ネガティブ"
  },
  {
   "id": 13,
   "type": "PrimitiveFloat",
   "pos": [
    -260,
    480
   ],
   "size": [
    300,
    60
   ],
   "flags": {},
   "order": 13,
   "mode": 0,
   "inputs": [],
   "outputs": [
    {
     "name": "FLOAT",
     "type": "FLOAT",
     "links": [
      18
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "PrimitiveFloat"
   },
   "widgets_values": [
    5.0
   ],
   "title": "動画の長さ（秒）＝音声の長さ"
  },
  {
   "id": 14,
   "type": "ComfyMathExpression",
   "pos": [
    -260,
    580
   ],
   "size": [
    300,
    90
   ],
   "flags": {},
   "order": 14,
   "mode": 0,
   "inputs": [
    {
     "name": "values.a",
     "type": "FLOAT",
     "link": 18
    }
   ],
   "outputs": [
    {
     "name": "FLOAT",
     "type": "FLOAT",
     "links": [],
     "slot_index": 0
    },
    {
     "name": "INT",
     "type": "INT",
     "links": [
      19
     ],
     "slot_index": 1
    },
    {
     "name": "BOOL",
     "type": "BOOL",
     "links": [],
     "slot_index": 2
    }
   ],
   "properties": {
    "Node name for S&R": "ComfyMathExpression"
   },
   "widgets_values": [
    "4 * max(1, round((a * 16 - 1) / 4)) + 1"
   ],
   "title": "秒 → フレーム（16fps）"
  },
  {
   "id": 15,
   "type": "WanSoundImageToVideo",
   "pos": [
    240,
    120
   ],
   "size": [
    300,
    320
   ],
   "flags": {},
   "order": 15,
   "mode": 0,
   "inputs": [
    {
     "name": "positive",
     "type": "CONDITIONING",
     "link": 16
    },
    {
     "name": "negative",
     "type": "CONDITIONING",
     "link": 17
    },
    {
     "name": "vae",
     "type": "VAE",
     "link": 5
    },
    {
     "name": "audio_encoder_output",
     "type": "AUDIO_ENCODER_OUTPUT",
     "link": 15
    },
    {
     "name": "ref_image",
     "type": "IMAGE",
     "link": 10
    },
    {
     "name": "control_video",
     "type": "IMAGE",
     "link": null
    },
    {
     "name": "ref_motion",
     "type": "IMAGE",
     "link": null
    },
    {
     "name": "width",
     "type": "INT",
     "link": 11
    },
    {
     "name": "height",
     "type": "INT",
     "link": 12
    },
    {
     "name": "length",
     "type": "INT",
     "link": 19
    }
   ],
   "outputs": [
    {
     "name": "positive",
     "type": "CONDITIONING",
     "links": [
      20
     ],
     "slot_index": 0
    },
    {
     "name": "negative",
     "type": "CONDITIONING",
     "links": [
      21
     ],
     "slot_index": 1
    },
    {
     "name": "latent",
     "type": "LATENT",
     "links": [
      22
     ],
     "slot_index": 2
    }
   ],
   "properties": {
    "Node name for S&R": "WanSoundImageToVideo"
   },
   "widgets_values": [
    864,
    480,
    81,
    1
   ],
   "title": "音声 → 動画（口パク）"
  },
  {
   "id": 16,
   "type": "KSampler",
   "pos": [
    620,
    120
   ],
   "size": [
    300,
    300
   ],
   "flags": {},
   "order": 16,
   "mode": 0,
   "inputs": [
    {
     "name": "model",
     "type": "MODEL",
     "link": 2
    },
    {
     "name": "positive",
     "type": "CONDITIONING",
     "link": 20
    },
    {
     "name": "negative",
     "type": "CONDITIONING",
     "link": 21
    },
    {
     "name": "latent_image",
     "type": "LATENT",
     "link": 22
    }
   ],
   "outputs": [
    {
     "name": "LATENT",
     "type": "LATENT",
     "links": [
      23
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "KSampler"
   },
   "widgets_values": [
    42,
    "fixed",
    20,
    6.0,
    "uni_pc",
    "simple",
    1.0
   ],
   "title": "生成設定（20ステップ）"
  },
  {
   "id": 17,
   "type": "VAEDecode",
   "pos": [
    1000,
    120
   ],
   "size": [
    210,
    46
   ],
   "flags": {},
   "order": 17,
   "mode": 0,
   "inputs": [
    {
     "name": "samples",
     "type": "LATENT",
     "link": 23
    },
    {
     "name": "vae",
     "type": "VAE",
     "link": 6
    }
   ],
   "outputs": [
    {
     "name": "IMAGE",
     "type": "IMAGE",
     "links": [
      24
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "VAEDecode"
   },
   "widgets_values": [],
   "title": "映像デコード"
  },
  {
   "id": 18,
   "type": "CreateVideo",
   "pos": [
    1000,
    240
   ],
   "size": [
    270,
    110
   ],
   "flags": {},
   "order": 18,
   "mode": 0,
   "inputs": [
    {
     "name": "images",
     "type": "IMAGE",
     "link": 24
    },
    {
     "name": "audio",
     "type": "AUDIO",
     "link": 14
    }
   ],
   "outputs": [
    {
     "name": "VIDEO",
     "type": "VIDEO",
     "links": [
      25
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "CreateVideo"
   },
   "widgets_values": [
    16.0,
    "auto",
    "sRGB",
    "auto",
    "none"
   ],
   "title": "動画作成（16fps・元音声付き）"
  },
  {
   "id": 19,
   "type": "SaveVideo",
   "pos": [
    1000,
    400
   ],
   "size": [
    480,
    320
   ],
   "flags": {},
   "order": 19,
   "mode": 0,
   "inputs": [
    {
     "name": "video",
     "type": "VIDEO",
     "link": 25
    }
   ],
   "outputs": [
    {
     "name": "VIDEO",
     "type": "VIDEO",
     "links": [],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "SaveVideo"
   },
   "widgets_values": [
    "video/wan22_s2v",
    "auto",
    "auto",
    "auto"
   ],
   "title": "保存"
  },
  {
   "id": 20,
   "type": "Note",
   "pos": [
    240,
    520
   ],
   "size": [
    680,
    300
   ],
   "flags": {},
   "order": 20,
   "mode": 0,
   "inputs": [],
   "outputs": [],
   "properties": {
    "Node name for S&R": "Note"
   },
   "widgets_values": [
    "使い方\n1. 「人物画像」に顔と口がはっきり見える画像を入れる\n2. 「元の音声」に喋らせたい音声ファイルを選ぶ（音声は再生成されず、そのまま付く）\n3. 「動画の長さ（秒）」を音声の長さに合わせる（16fps固定、フレーム数は自動計算）\n   例: 3秒=49f / 5秒=81f / 8秒=129f / 10秒=161f\n4. 「サイズ（MP）」は0.4が標準。縦画像なら480x848くらいになる\n5. プロンプトは動きと表情だけ書く。セリフは書かなくてよい（音声が口を動かす）\n6. 生成は20ステップ・CFG6。4ステップ系より時間がかかる\n\n注意\n・音声は声だけのきれいなものがよい（BGM入りは口パクが乱れやすい）\n・長さが音声とずれると口の速さが合わなくなる\n・最初は5秒くらいの短い音声で試すのがおすすめ"
   ],
   "title": "使い方"
  }
 ],
 "links": [
  [
   1,
   1,
   0,
   2,
   0,
   "MODEL"
  ],
  [
   2,
   2,
   0,
   16,
   0,
   "MODEL"
  ],
  [
   3,
   3,
   0,
   11,
   0,
   "CLIP"
  ],
  [
   4,
   3,
   0,
   12,
   0,
   "CLIP"
  ],
  [
   5,
   4,
   0,
   15,
   2,
   "VAE"
  ],
  [
   6,
   4,
   0,
   17,
   1,
   "VAE"
  ],
  [
   7,
   5,
   0,
   10,
   0,
   "AUDIO_ENCODER"
  ],
  [
   8,
   6,
   0,
   7,
   0,
   "IMAGE"
  ],
  [
   9,
   7,
   0,
   8,
   0,
   "IMAGE"
  ],
  [
   10,
   7,
   0,
   15,
   4,
   "IMAGE"
  ],
  [
   11,
   8,
   0,
   15,
   7,
   "INT"
  ],
  [
   12,
   8,
   1,
   15,
   8,
   "INT"
  ],
  [
   13,
   9,
   0,
   10,
   1,
   "AUDIO"
  ],
  [
   14,
   9,
   0,
   18,
   1,
   "AUDIO"
  ],
  [
   15,
   10,
   0,
   15,
   3,
   "AUDIO_ENCODER_OUTPUT"
  ],
  [
   16,
   11,
   0,
   15,
   0,
   "CONDITIONING"
  ],
  [
   17,
   12,
   0,
   15,
   1,
   "CONDITIONING"
  ],
  [
   18,
   13,
   0,
   14,
   0,
   "FLOAT"
  ],
  [
   19,
   14,
   1,
   15,
   9,
   "INT"
  ],
  [
   20,
   15,
   0,
   16,
   1,
   "CONDITIONING"
  ],
  [
   21,
   15,
   1,
   16,
   2,
   "CONDITIONING"
  ],
  [
   22,
   15,
   2,
   16,
   3,
   "LATENT"
  ],
  [
   23,
   16,
   0,
   17,
   0,
   "LATENT"
  ],
  [
   24,
   17,
   0,
   18,
   0,
   "IMAGE"
  ],
  [
   25,
   18,
   0,
   19,
   0,
   "VIDEO"
  ]
 ],
 "groups": [
  {
   "id": 1,
   "title": "モデル",
   "bounding": [
    -740,
    0,
    430,
    560
   ],
   "color": "#3f789e",
   "font_size": 24,
   "flags": {}
  },
  {
   "id": 2,
   "title": "入力（画像と音声）",
   "bounding": [
    -740,
    570,
    760,
    700
   ],
   "color": "#a1309b",
   "font_size": 24,
   "flags": {}
  },
  {
   "id": 3,
   "title": "プロンプトと長さ",
   "bounding": [
    -280,
    0,
    480,
    700
   ],
   "color": "#88a",
   "font_size": 24,
   "flags": {}
  },
  {
   "id": 4,
   "title": "生成",
   "bounding": [
    220,
    80,
    1300,
    780
   ],
   "color": "#b58b2a",
   "font_size": 24,
   "flags": {}
  }
 ],
 "config": {},
 "extra": {
  "ds": {
   "scale": 0.7,
   "offset": [
    760,
    60
   ]
  }
 },
 "version": 0.4
}
S2V_WORKFLOW_JSON
cat > "$S2V_DIR/ComfyUI/user/default/workflows/Wan22-S2V-LipSync-Turbo.json" <<'S2V_TURBO_WORKFLOW_JSON'
{
 "last_node_id": 21,
 "last_link_id": 26,
 "nodes": [
  {
   "id": 1,
   "type": "UNETLoader",
   "pos": [
    -720,
    40
   ],
   "size": [
    390,
    82
   ],
   "flags": {},
   "order": 1,
   "mode": 0,
   "inputs": [],
   "outputs": [
    {
     "name": "MODEL",
     "type": "MODEL",
     "links": [
      1
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "UNETLoader"
   },
   "widgets_values": [
    "wan2.2_s2v_14B_fp8_scaled.safetensors",
    "default"
   ],
   "title": "S2Vモデル"
  },
  {
   "id": 2,
   "type": "ModelSamplingSD3",
   "pos": [
    -720,
    260
   ],
   "size": [
    250,
    60
   ],
   "flags": {},
   "order": 2,
   "mode": 0,
   "inputs": [
    {
     "name": "model",
     "type": "MODEL",
     "link": 26
    }
   ],
   "outputs": [
    {
     "name": "MODEL",
     "type": "MODEL",
     "links": [
      2
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "ModelSamplingSD3"
   },
   "widgets_values": [
    8
   ],
   "title": "シフト（8固定）"
  },
  {
   "id": 3,
   "type": "CLIPLoader",
   "pos": [
    -720,
    340
   ],
   "size": [
    390,
    106
   ],
   "flags": {},
   "order": 3,
   "mode": 0,
   "inputs": [],
   "outputs": [
    {
     "name": "CLIP",
     "type": "CLIP",
     "links": [
      3,
      4
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "CLIPLoader"
   },
   "widgets_values": [
    "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    "wan",
    "default"
   ],
   "title": "テキストエンコーダー"
  },
  {
   "id": 4,
   "type": "VAELoader",
   "pos": [
    -720,
    470
   ],
   "size": [
    390,
    60
   ],
   "flags": {},
   "order": 4,
   "mode": 0,
   "inputs": [],
   "outputs": [
    {
     "name": "VAE",
     "type": "VAE",
     "links": [
      5,
      6
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "VAELoader"
   },
   "widgets_values": [
    "wan_2.1_vae.safetensors"
   ],
   "title": "VAE"
  },
  {
   "id": 5,
   "type": "AudioEncoderLoader",
   "pos": [
    -720,
    550
   ],
   "size": [
    390,
    70
   ],
   "flags": {},
   "order": 5,
   "mode": 0,
   "inputs": [],
   "outputs": [
    {
     "name": "AUDIO_ENCODER",
     "type": "AUDIO_ENCODER",
     "links": [
      7
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "AudioEncoderLoader"
   },
   "widgets_values": [
    "wav2vec2_large_english_fp16.safetensors"
   ],
   "title": "音声エンコーダー"
  },
  {
   "id": 6,
   "type": "LoadImage",
   "pos": [
    -720,
    700
   ],
   "size": [
    360,
    314
   ],
   "flags": {},
   "order": 6,
   "mode": 0,
   "inputs": [],
   "outputs": [
    {
     "name": "IMAGE",
     "type": "IMAGE",
     "links": [
      8
     ],
     "slot_index": 0
    },
    {
     "name": "MASK",
     "type": "MASK",
     "links": [],
     "slot_index": 1
    }
   ],
   "properties": {
    "Node name for S&R": "LoadImage"
   },
   "widgets_values": [
    "input.png",
    "image"
   ],
   "title": "人物画像（顔と口が見える画像）"
  },
  {
   "id": 7,
   "type": "ImageScaleToTotalPixels",
   "pos": [
    -720,
    1050
   ],
   "size": [
    300,
    90
   ],
   "flags": {},
   "order": 7,
   "mode": 0,
   "inputs": [
    {
     "name": "image",
     "type": "IMAGE",
     "link": 8
    }
   ],
   "outputs": [
    {
     "name": "IMAGE",
     "type": "IMAGE",
     "links": [
      9,
      10
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "ImageScaleToTotalPixels"
   },
   "widgets_values": [
    "lanczos",
    0.4,
    16
   ],
   "title": "サイズ（MP）"
  },
  {
   "id": 8,
   "type": "GetImageSize",
   "pos": [
    -380,
    1050
   ],
   "size": [
    210,
    90
   ],
   "flags": {},
   "order": 8,
   "mode": 0,
   "inputs": [
    {
     "name": "image",
     "type": "IMAGE",
     "link": 9
    }
   ],
   "outputs": [
    {
     "name": "width",
     "type": "INT",
     "links": [
      11
     ],
     "slot_index": 0
    },
    {
     "name": "height",
     "type": "INT",
     "links": [
      12
     ],
     "slot_index": 1
    },
    {
     "name": "batch_size",
     "type": "INT",
     "links": [],
     "slot_index": 2
    }
   ],
   "properties": {
    "Node name for S&R": "GetImageSize"
   },
   "widgets_values": [],
   "title": "幅・高さ（自動）"
  },
  {
   "id": 9,
   "type": "LoadAudio",
   "pos": [
    -720,
    1180
   ],
   "size": [
    360,
    140
   ],
   "flags": {},
   "order": 9,
   "mode": 0,
   "inputs": [],
   "outputs": [
    {
     "name": "AUDIO",
     "type": "AUDIO",
     "links": [
      13,
      14
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "LoadAudio"
   },
   "widgets_values": [
    "audio.wav",
    null,
    null
   ],
   "title": "元の音声（そのまま使う）"
  },
  {
   "id": 10,
   "type": "AudioEncoderEncode",
   "pos": [
    -380,
    1180
   ],
   "size": [
    285,
    46
   ],
   "flags": {},
   "order": 10,
   "mode": 0,
   "inputs": [
    {
     "name": "audio_encoder",
     "type": "AUDIO_ENCODER",
     "link": 7
    },
    {
     "name": "audio",
     "type": "AUDIO",
     "link": 13
    }
   ],
   "outputs": [
    {
     "name": "AUDIO_ENCODER_OUTPUT",
     "type": "AUDIO_ENCODER_OUTPUT",
     "links": [
      15
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "AudioEncoderEncode"
   },
   "widgets_values": [],
   "title": "音声解析（口パク用）"
  },
  {
   "id": 11,
   "type": "CLIPTextEncode",
   "pos": [
    -260,
    40
   ],
   "size": [
    430,
    180
   ],
   "flags": {},
   "order": 11,
   "mode": 0,
   "inputs": [
    {
     "name": "clip",
     "type": "CLIP",
     "link": 3
    }
   ],
   "outputs": [
    {
     "name": "CONDITIONING",
     "type": "CONDITIONING",
     "links": [
      16
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "CLIPTextEncode"
   },
   "widgets_values": [
    "A woman speaks naturally toward the camera, with clear lip movements synchronized to the audio, natural facial expressions and slight head movements. Fixed camera, no zoom, no cutaway, realistic style."
   ],
   "title": "プロンプト（動き・表情）"
  },
  {
   "id": 12,
   "type": "CLIPTextEncode",
   "pos": [
    -260,
    260
   ],
   "size": [
    430,
    180
   ],
   "flags": {},
   "order": 12,
   "mode": 0,
   "inputs": [
    {
     "name": "clip",
     "type": "CLIP",
     "link": 4
    }
   ],
   "outputs": [
    {
     "name": "CONDITIONING",
     "type": "CONDITIONING",
     "links": [
      17
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "CLIPTextEncode"
   },
   "widgets_values": [
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
   ],
   "title": "ネガティブ"
  },
  {
   "id": 13,
   "type": "PrimitiveFloat",
   "pos": [
    -260,
    480
   ],
   "size": [
    300,
    60
   ],
   "flags": {},
   "order": 13,
   "mode": 0,
   "inputs": [],
   "outputs": [
    {
     "name": "FLOAT",
     "type": "FLOAT",
     "links": [
      18
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "PrimitiveFloat"
   },
   "widgets_values": [
    5.0
   ],
   "title": "動画の長さ（秒）＝音声の長さ"
  },
  {
   "id": 14,
   "type": "ComfyMathExpression",
   "pos": [
    -260,
    580
   ],
   "size": [
    300,
    90
   ],
   "flags": {},
   "order": 14,
   "mode": 0,
   "inputs": [
    {
     "name": "values.a",
     "type": "FLOAT",
     "link": 18
    }
   ],
   "outputs": [
    {
     "name": "FLOAT",
     "type": "FLOAT",
     "links": [],
     "slot_index": 0
    },
    {
     "name": "INT",
     "type": "INT",
     "links": [
      19
     ],
     "slot_index": 1
    },
    {
     "name": "BOOL",
     "type": "BOOL",
     "links": [],
     "slot_index": 2
    }
   ],
   "properties": {
    "Node name for S&R": "ComfyMathExpression"
   },
   "widgets_values": [
    "4 * max(1, round((a * 16 - 1) / 4)) + 1"
   ],
   "title": "秒 → フレーム（16fps）"
  },
  {
   "id": 15,
   "type": "WanSoundImageToVideo",
   "pos": [
    240,
    120
   ],
   "size": [
    300,
    320
   ],
   "flags": {},
   "order": 15,
   "mode": 0,
   "inputs": [
    {
     "name": "positive",
     "type": "CONDITIONING",
     "link": 16
    },
    {
     "name": "negative",
     "type": "CONDITIONING",
     "link": 17
    },
    {
     "name": "vae",
     "type": "VAE",
     "link": 5
    },
    {
     "name": "audio_encoder_output",
     "type": "AUDIO_ENCODER_OUTPUT",
     "link": 15
    },
    {
     "name": "ref_image",
     "type": "IMAGE",
     "link": 10
    },
    {
     "name": "control_video",
     "type": "IMAGE",
     "link": null
    },
    {
     "name": "ref_motion",
     "type": "IMAGE",
     "link": null
    },
    {
     "name": "width",
     "type": "INT",
     "link": 11
    },
    {
     "name": "height",
     "type": "INT",
     "link": 12
    },
    {
     "name": "length",
     "type": "INT",
     "link": 19
    }
   ],
   "outputs": [
    {
     "name": "positive",
     "type": "CONDITIONING",
     "links": [
      20
     ],
     "slot_index": 0
    },
    {
     "name": "negative",
     "type": "CONDITIONING",
     "links": [
      21
     ],
     "slot_index": 1
    },
    {
     "name": "latent",
     "type": "LATENT",
     "links": [
      22
     ],
     "slot_index": 2
    }
   ],
   "properties": {
    "Node name for S&R": "WanSoundImageToVideo"
   },
   "widgets_values": [
    864,
    480,
    81,
    1
   ],
   "title": "音声 → 動画（口パク）"
  },
  {
   "id": 16,
   "type": "KSampler",
   "pos": [
    620,
    120
   ],
   "size": [
    300,
    300
   ],
   "flags": {},
   "order": 16,
   "mode": 0,
   "inputs": [
    {
     "name": "model",
     "type": "MODEL",
     "link": 2
    },
    {
     "name": "positive",
     "type": "CONDITIONING",
     "link": 20
    },
    {
     "name": "negative",
     "type": "CONDITIONING",
     "link": 21
    },
    {
     "name": "latent_image",
     "type": "LATENT",
     "link": 22
    }
   ],
   "outputs": [
    {
     "name": "LATENT",
     "type": "LATENT",
     "links": [
      23
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "KSampler"
   },
   "widgets_values": [
    42,
    "fixed",
    4,
    1.0,
    "uni_pc",
    "simple",
    1.0
   ],
   "title": "生成設定（ターボ4ステップ）"
  },
  {
   "id": 17,
   "type": "VAEDecode",
   "pos": [
    1000,
    120
   ],
   "size": [
    210,
    46
   ],
   "flags": {},
   "order": 17,
   "mode": 0,
   "inputs": [
    {
     "name": "samples",
     "type": "LATENT",
     "link": 23
    },
    {
     "name": "vae",
     "type": "VAE",
     "link": 6
    }
   ],
   "outputs": [
    {
     "name": "IMAGE",
     "type": "IMAGE",
     "links": [
      24
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "VAEDecode"
   },
   "widgets_values": [],
   "title": "映像デコード"
  },
  {
   "id": 18,
   "type": "CreateVideo",
   "pos": [
    1000,
    240
   ],
   "size": [
    270,
    110
   ],
   "flags": {},
   "order": 18,
   "mode": 0,
   "inputs": [
    {
     "name": "images",
     "type": "IMAGE",
     "link": 24
    },
    {
     "name": "audio",
     "type": "AUDIO",
     "link": 14
    }
   ],
   "outputs": [
    {
     "name": "VIDEO",
     "type": "VIDEO",
     "links": [
      25
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "CreateVideo"
   },
   "widgets_values": [
    16.0,
    "auto",
    "sRGB",
    "auto",
    "none"
   ],
   "title": "動画作成（16fps・元音声付き）"
  },
  {
   "id": 19,
   "type": "SaveVideo",
   "pos": [
    1000,
    400
   ],
   "size": [
    480,
    320
   ],
   "flags": {},
   "order": 19,
   "mode": 0,
   "inputs": [
    {
     "name": "video",
     "type": "VIDEO",
     "link": 25
    }
   ],
   "outputs": [
    {
     "name": "VIDEO",
     "type": "VIDEO",
     "links": [],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "SaveVideo"
   },
   "widgets_values": [
    "video/wan22_s2v_turbo",
    "auto",
    "auto",
    "auto"
   ],
   "title": "保存"
  },
  {
   "id": 20,
   "type": "Note",
   "pos": [
    240,
    520
   ],
   "size": [
    680,
    300
   ],
   "flags": {},
   "order": 20,
   "mode": 0,
   "inputs": [],
   "outputs": [],
   "properties": {
    "Node name for S&R": "Note"
   },
   "widgets_values": [
    "使い方\n1. 「人物画像」に顔と口がはっきり見える画像を入れる\n2. 「元の音声」に喋らせたい音声ファイルを選ぶ（音声は再生成されず、そのまま付く）\n3. 「動画の長さ（秒）」を音声の長さに合わせる（16fps固定、フレーム数は自動計算）\n   例: 3秒=49f / 5秒=81f / 8秒=129f / 10秒=161f\n4. 「サイズ（MP）」は0.4が標準。縦画像なら480x848くらいになる\n5. プロンプトは動きと表情だけ書く。セリフは書かなくてよい（音声が口を動かす）\n6. これはターボ版（Lightning LoRA、4ステップ・CFG1）。速い代わりに画質や口パク精度が通常版（20ステップ）より落ちることがある\n\n注意\n・音声は声だけのきれいなものがよい（BGM入りは口パクが乱れやすい）\n・長さが音声とずれると口の速さが合わなくなる\n・最初は5秒くらいの短い音声で試すのがおすすめ"
   ],
   "title": "使い方"
  },
  {
   "id": 21,
   "type": "LoraLoaderModelOnly",
   "pos": [
    -720,
    150
   ],
   "size": [
    390,
    90
   ],
   "flags": {},
   "order": 21,
   "mode": 0,
   "inputs": [
    {
     "name": "model",
     "type": "MODEL",
     "link": 1
    }
   ],
   "outputs": [
    {
     "name": "MODEL",
     "type": "MODEL",
     "links": [
      26
     ],
     "slot_index": 0
    }
   ],
   "properties": {
    "Node name for S&R": "LoraLoaderModelOnly"
   },
   "widgets_values": [
    "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
    1.0
   ],
   "title": "ターボLoRA（Lightning・強さ1.0）"
  }
 ],
 "links": [
  [
   1,
   1,
   0,
   21,
   0,
   "MODEL"
  ],
  [
   2,
   2,
   0,
   16,
   0,
   "MODEL"
  ],
  [
   3,
   3,
   0,
   11,
   0,
   "CLIP"
  ],
  [
   4,
   3,
   0,
   12,
   0,
   "CLIP"
  ],
  [
   5,
   4,
   0,
   15,
   2,
   "VAE"
  ],
  [
   6,
   4,
   0,
   17,
   1,
   "VAE"
  ],
  [
   7,
   5,
   0,
   10,
   0,
   "AUDIO_ENCODER"
  ],
  [
   8,
   6,
   0,
   7,
   0,
   "IMAGE"
  ],
  [
   9,
   7,
   0,
   8,
   0,
   "IMAGE"
  ],
  [
   10,
   7,
   0,
   15,
   4,
   "IMAGE"
  ],
  [
   11,
   8,
   0,
   15,
   7,
   "INT"
  ],
  [
   12,
   8,
   1,
   15,
   8,
   "INT"
  ],
  [
   13,
   9,
   0,
   10,
   1,
   "AUDIO"
  ],
  [
   14,
   9,
   0,
   18,
   1,
   "AUDIO"
  ],
  [
   15,
   10,
   0,
   15,
   3,
   "AUDIO_ENCODER_OUTPUT"
  ],
  [
   16,
   11,
   0,
   15,
   0,
   "CONDITIONING"
  ],
  [
   17,
   12,
   0,
   15,
   1,
   "CONDITIONING"
  ],
  [
   18,
   13,
   0,
   14,
   0,
   "FLOAT"
  ],
  [
   19,
   14,
   1,
   15,
   9,
   "INT"
  ],
  [
   20,
   15,
   0,
   16,
   1,
   "CONDITIONING"
  ],
  [
   21,
   15,
   1,
   16,
   2,
   "CONDITIONING"
  ],
  [
   22,
   15,
   2,
   16,
   3,
   "LATENT"
  ],
  [
   23,
   16,
   0,
   17,
   0,
   "LATENT"
  ],
  [
   24,
   17,
   0,
   18,
   0,
   "IMAGE"
  ],
  [
   25,
   18,
   0,
   19,
   0,
   "VIDEO"
  ],
  [
   26,
   21,
   0,
   2,
   0,
   "MODEL"
  ]
 ],
 "groups": [
  {
   "id": 1,
   "title": "モデル",
   "bounding": [
    -740,
    0,
    430,
    650
   ],
   "color": "#3f789e",
   "font_size": 24,
   "flags": {}
  },
  {
   "id": 2,
   "title": "入力（画像と音声）",
   "bounding": [
    -740,
    670,
    760,
    700
   ],
   "color": "#a1309b",
   "font_size": 24,
   "flags": {}
  },
  {
   "id": 3,
   "title": "プロンプトと長さ",
   "bounding": [
    -280,
    0,
    480,
    700
   ],
   "color": "#88a",
   "font_size": 24,
   "flags": {}
  },
  {
   "id": 4,
   "title": "生成",
   "bounding": [
    220,
    80,
    1300,
    780
   ],
   "color": "#b58b2a",
   "font_size": 24,
   "flags": {}
  }
 ],
 "config": {},
 "extra": {
  "ds": {
   "scale": 0.7,
   "offset": [
    760,
    60
   ]
  }
 },
 "version": 0.4
}
S2V_TURBO_WORKFLOW_JSON
cat > "$S2V_DIR/Wan22-S2V-API.json" <<'S2V_API_JSON'
{
  "1": {
    "class_type": "UNETLoader",
    "inputs": {
      "unet_name": "wan2.2_s2v_14B_fp8_scaled.safetensors",
      "weight_dtype": "default"
    }
  },
  "2": {
    "class_type": "ModelSamplingSD3",
    "inputs": {
      "model": [
        "20",
        0
      ],
      "shift": 8
    }
  },
  "3": {
    "class_type": "CLIPLoader",
    "inputs": {
      "clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
      "type": "wan",
      "device": "default"
    }
  },
  "4": {
    "class_type": "VAELoader",
    "inputs": {
      "vae_name": "wan_2.1_vae.safetensors"
    }
  },
  "5": {
    "class_type": "AudioEncoderLoader",
    "inputs": {
      "audio_encoder_name": "wav2vec2_large_english_fp16.safetensors"
    }
  },
  "6": {
    "class_type": "LoadImage",
    "inputs": {
      "image": "input.png"
    }
  },
  "7": {
    "class_type": "ImageScaleToTotalPixels",
    "inputs": {
      "image": [
        "6",
        0
      ],
      "upscale_method": "lanczos",
      "megapixels": 0.4,
      "resolution_steps": 16
    }
  },
  "8": {
    "class_type": "GetImageSize",
    "inputs": {
      "image": [
        "7",
        0
      ]
    }
  },
  "9": {
    "class_type": "LoadAudio",
    "inputs": {
      "audio": "audio.wav"
    }
  },
  "10": {
    "class_type": "AudioEncoderEncode",
    "inputs": {
      "audio_encoder": [
        "5",
        0
      ],
      "audio": [
        "9",
        0
      ]
    }
  },
  "11": {
    "class_type": "CLIPTextEncode",
    "inputs": {
      "clip": [
        "3",
        0
      ],
      "text": "A woman speaks naturally toward the camera."
    }
  },
  "12": {
    "class_type": "CLIPTextEncode",
    "inputs": {
      "clip": [
        "3",
        0
      ],
      "text": ""
    }
  },
  "13": {
    "class_type": "PrimitiveFloat",
    "inputs": {
      "value": 5.0
    }
  },
  "14": {
    "class_type": "ComfyMathExpression",
    "inputs": {
      "expression": "4 * max(1, round((a * 16 - 1) / 4)) + 1",
      "values.a": [
        "13",
        0
      ]
    }
  },
  "15": {
    "class_type": "WanSoundImageToVideo",
    "inputs": {
      "positive": [
        "11",
        0
      ],
      "negative": [
        "12",
        0
      ],
      "vae": [
        "4",
        0
      ],
      "audio_encoder_output": [
        "10",
        0
      ],
      "ref_image": [
        "7",
        0
      ],
      "width": [
        "8",
        0
      ],
      "height": [
        "8",
        1
      ],
      "length": [
        "14",
        1
      ],
      "batch_size": 1
    }
  },
  "16": {
    "class_type": "KSampler",
    "inputs": {
      "model": [
        "2",
        0
      ],
      "positive": [
        "15",
        0
      ],
      "negative": [
        "15",
        1
      ],
      "latent_image": [
        "15",
        2
      ],
      "seed": 42,
      "steps": 20,
      "cfg": 6.0,
      "sampler_name": "uni_pc",
      "scheduler": "simple",
      "denoise": 1.0
    }
  },
  "17": {
    "class_type": "VAEDecode",
    "inputs": {
      "samples": [
        "16",
        0
      ],
      "vae": [
        "4",
        0
      ]
    }
  },
  "18": {
    "class_type": "CreateVideo",
    "inputs": {
      "images": [
        "17",
        0
      ],
      "audio": [
        "9",
        0
      ],
      "fps": 16.0
    }
  },
  "19": {
    "class_type": "SaveVideo",
    "inputs": {
      "video": [
        "18",
        0
      ],
      "filename_prefix": "video/wan22_s2v",
      "format": "auto",
      "codec": "auto"
    }
  },
  "20": {
    "class_type": "LoraLoaderModelOnly",
    "inputs": {
      "model": [
        "1",
        0
      ],
      "lora_name": "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors",
      "strength_model": 1.0
    }
  }
}
S2V_API_JSON

cat > "$S2V_DIR/manage.py" <<'S2V_MANAGE_PY'
"""Restart only an idle ComfyUI on the requested port, preserving other services."""
import argparse,json,os,signal,socket,subprocess,time,urllib.request,urllib.error
from pathlib import Path


def process_table(proc=Path('/proc')):
    result={}
    for p in proc.iterdir():
        if not p.name.isdigit():continue
        try:
            args=(p/'cmdline').read_bytes().split(b'\0');args=[a.decode(errors='replace') for a in args if a]
            cwd=os.readlink(p/'cwd');ppid=int(next(x for x in (p/'status').read_text().splitlines() if x.startswith('PPid:')).split()[1])
            result[int(p.name)]=(args,cwd,ppid)
        except (OSError,ValueError,StopIteration):pass
    return result


def is_comfy(args,cwd):
    if not args:return False
    return any(Path(a).name=='main.py' for a in args[1:]) and ('comfy' in cwd.lower() or any('comfy' in a.lower() for a in args))


def port_of(args):
    try:
        if '--port' in args:return int(args[args.index('--port')+1])
        return int(next(a.split('=',1)[1] for a in args if a.startswith('--port='))) if any(a.startswith('--port=') for a in args) else 8188
    except (ValueError,IndexError):return None


def ancestors(pid,table):
    result=set()
    while pid in table and pid not in result:
        result.add(pid);pid=table[pid][2]
    return result


def check_idle(port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/queue',timeout=5) as r:d=json.load(r)
    except Exception:raise RuntimeError('Cannot confirm existing ComfyUI is idle; it was NOT stopped. Check its queue and retry.')
    if not isinstance(d.get('queue_running'),list) or not isinstance(d.get('queue_pending'),list):raise RuntimeError('Unrecognized ComfyUI queue response; no service was stopped.')
    if d.get('queue_running') or d.get('queue_pending'):
        raise RuntimeError('ComfyUI has running/queued work; it was NOT stopped. Finish it before retrying.')



def stop_irodori(port,table):
    # Irodori-TTS (gradio_app.py) shares public 8188 via internal 18188 on
    # the same Pod. Stop only that exact service so S2V can take the port
    # back after a TTS session; unrelated listeners are still refused below.
    pids=[]
    for pid,(args,cwd,ppid) in table.items():
        if not any(Path(a).name=='gradio_app.py' for a in args):continue
        sport=None
        for i,a in enumerate(args):
            if a=='--server-port' and i+1<len(args):
                try:sport=int(args[i+1])
                except ValueError:pass
            elif a.startswith('--server-port='):
                try:sport=int(a.split('=',1)[1])
                except ValueError:pass
        if sport==port:pids.append(pid)
    for pid in pids:
        print('Stopping Irodori-TTS on port '+str(port)+' so S2V ComfyUI can use 8188...',flush=True)
        try:os.kill(pid,signal.SIGTERM)
        except ProcessLookupError:pass
    for pid in pids:
        for _ in range(30):
            try:
                os.kill(pid,0)
                if Path('/proc/'+str(pid)+'/status').read_text().split('State:')[1].split()[0]=='Z':break
            except (ProcessLookupError,FileNotFoundError,IndexError):break
            time.sleep(1)
        else:
            try:os.kill(pid,signal.SIGKILL)
            except ProcessLookupError:pass

def is_runpod_template():
    start=Path('/start.sh')
    return Path('/opt/comfyui-auth-proxy/auth_proxy.py').is_file() and start.is_file() and 'COMFYUI_INTERNAL_PORT=18188' in start.read_text()


def connection_config(public_port):
    if public_port==8188 and is_runpod_template():return 18188,'127.0.0.1',True
    return public_port,'0.0.0.0',False


def check_proxy(public_port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{public_port}/',timeout=5) as r:pass
    except urllib.error.HTTPError as e:
        if e.code==401:return
        raise RuntimeError('Template password proxy is not ready; no service was stopped.')
    except Exception:
        raise RuntimeError('Template password proxy is unavailable. Set COMFYUI_PASSWORD in Pod settings and let template startup complete. No service was stopped.')
    raise RuntimeError('Expected the template password proxy on public8188. Refusing to bypass it.')


def wait_for_port(listen,port,seconds=15):
    # Match aiohttp's listener semantics. Without SO_REUSEADDR, TIME_WAIT
    # connections from the old server can look like a live port owner.
    deadline=time.monotonic()+seconds
    while True:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            try:
                probe.bind((listen,port))
                return
            except OSError:
                if time.monotonic()>=deadline:
                    raise RuntimeError('A live listener still occupies port '+str(port)+'. No unrelated service was stopped. Run: ss -ltnp | grep '+str(port)) from None
        time.sleep(1)


def restart(root,port):
    public_port=port;port,listen,preserve_proxy=connection_config(public_port)
    if preserve_proxy:check_proxy(public_port)
    table=process_table();pids=[pid for pid,(args,cwd,_) in table.items() if is_comfy(args,cwd) and port_of(args)==port]
    if len(pids)>1:raise RuntimeError('Multiple ComfyUI processes on the selected port; no service was stopped.')
    if pids:
        pid=pids[0]
        if pid==1:raise RuntimeError('ComfyUI is container PID1; it was not stopped to avoid stopping the Pod. Use S2V_PORT=8189 and expose that port instead.')
        check_idle(port);owned=ancestors(pid,table);supervised=False
        try:
            r=subprocess.run(['supervisorctl','status'],capture_output=True,text=True,timeout=15)
            for line in r.stdout.splitlines():
                words=line.split()
                if len(words)>3 and words[1]=='RUNNING' and words[2]=='pid':
                    parent=int(words[3].rstrip(','))
                    if parent in owned:
                        if 'comfy' not in words[0].lower() or any(parent in ancestors(child,table) and any('jupyter' in arg.lower() or 'filebrowser' in arg.lower() for arg in entry[0]) for child,entry in table.items()):
                            raise RuntimeError('ComfyUI is controlled by a shared/unknown service; no service was stopped.')
                        subprocess.run(['supervisorctl','stop',words[0]],check=True,timeout=60);supervised=True;break
        except FileNotFoundError:pass
        if not supervised:os.kill(pid,signal.SIGTERM)
        for _ in range(30):
            try:os.kill(pid,0)
            except ProcessLookupError:break
            time.sleep(1)
    stop_irodori(port,process_table())
    # Refuse to kill a respawned process or an unrelated listener.
    wait_for_port(listen,port)
    env=os.environ.copy();env.update(HF_HOME=str(root/'cache/hf'),PYTHONUNBUFFERED='1')
    command=[str(root/'venv/bin/python'),str(root/'ComfyUI/main.py'),'--listen',listen,'--port',str(port),
             '--disable-all-custom-nodes','--disable-auto-launch']
    log=root/'comfyui.log'
    with log.open('ab',buffering=0) as f:
        process=subprocess.Popen(command,cwd=root/'ComfyUI',env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    (root/'comfyui.pid').write_text(str(process.pid))
    for _ in range(180):
        if process.poll() is not None:raise RuntimeError('ComfyUI exited. See '+str(log))
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/object_info',timeout=3) as r:info=json.load(r)
            graph=json.loads((root/'Wan22-S2V-API.json').read_text())
            missing={n['class_type'] for n in graph.values()}-set(info)
            if missing:raise RuntimeError('Missing core nodes: '+', '.join(sorted(missing)))
            for n in graph.values():
                schema=info[n['class_type']]['input']
                for key,value in n['inputs'].items():
                    if isinstance(value,list):continue
                    spec=schema.get('required',{}).get(key) or schema.get('optional',{}).get(key)
                    if spec and isinstance(spec[0],list) and value not in spec[0]:
                        raise RuntimeError('Unavailable model/option: '+str(value))
            print('READY: ComfyUI on public port '+str(public_port)+'; S2V core nodes and selected model filenames verified. GPU generation remains untested on this Pod.',flush=True)
            return
        except (urllib.error.URLError,TimeoutError,ConnectionError):time.sleep(1)
    raise RuntimeError('ComfyUI did not become ready within 180s; see '+str(log))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--port',type=int,default=8188);a=p.parse_args()
    if not 1024<=a.port<=65535:raise SystemExit('Invalid port')
    restart(a.root,a.port)

S2V_MANAGE_PY

cat > "$S2V_DIR/setup.py" <<'S2V_SETUP_PY'
"""Download verified Wan2.2-S2V assets; no generation is submitted."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
from huggingface_hub import hf_hub_download
ROOT=Path(sys.argv[1]);COMFY=ROOT/'ComfyUI'
MANIFEST=json.loads((ROOT/'models.json').read_text())

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(16*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def matches(path,spec):
    if not path.is_file() or path.stat().st_size!=spec['size']:return False
    marker=ROOT/'verified'/ (spec['sha256']+'.json')
    fingerprint={'size':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns}
    if marker.exists() and json.loads(marker.read_text())==fingerprint:return True
    if digest(path)!=spec['sha256']:return False
    marker.parent.mkdir(parents=True,exist_ok=True);marker.write_text(json.dumps(fingerprint));return True


def main():
    missing=sum(spec['size'] for spec in MANIFEST['files'] if not (COMFY/'models'/spec['path']).is_file())
    if shutil.disk_usage(ROOT).free < missing+8*1024**3:raise RuntimeError('Insufficient container disk space for remaining model downloads plus8GiB headroom.')
    for spec in MANIFEST['files']:
        path=COMFY/'models'/spec['path']
        if matches(path,spec):print('Reuse verified: '+spec['path'],flush=True);continue
        print('Downloading '+spec['path']+' ('+str(round(spec['size']/1e9,2))+' GB)',flush=True)
        downloaded=Path(hf_hub_download(repo_id=spec['repo'],filename=spec.get('hf_path',spec['path']),revision=spec['revision'],local_dir=COMFY/'models',force_download=path.exists()))
        if downloaded.resolve()!=path.resolve():
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():path.unlink()
            downloaded.replace(path);downloaded=path
        if not matches(downloaded,spec):raise RuntimeError('Model integrity mismatch: '+spec['path'])
        print('SHA256 OK: '+spec['path'],flush=True)
    from PIL import Image,ImageDraw
    example=COMFY/'input/input.png';example.parent.mkdir(parents=True,exist_ok=True)
    if not example.exists():
        im=Image.new('RGB',(832,480),(190,204,210));d=ImageDraw.Draw(im)
        d.text((20,220),'Replace input.png with your person image',fill=(0,0,0));im.save(example)
    audio=COMFY/'input/audio.wav'
    if not audio.exists():
        import math,struct,wave
        with wave.open(str(audio),'wb') as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000)
            frames=b''.join(struct.pack('<h',int(6000*math.sin(2*math.pi*220*i/16000))) for i in range(16000*5))
            w.writeframes(frames)
    print('DOWNLOAD_COMPLETE: models installed. No GPU generation has been submitted.',flush=True)

if __name__=='__main__':main()

S2V_SETUP_PY

"$PYTHON" "$S2V_DIR/setup.py" "$S2V_DIR"
cat > "$S2V_DIR/restart-comfyui.sh" <<'RESTART'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$HERE/venv/bin/python" "$HERE/manage.py" --root "$HERE" --port "${S2V_PORT:-8188}"
RESTART
chmod +x "$S2V_DIR/restart-comfyui.sh"
if [[ "$S2V_NO_START" != 1 ]]; then
  "$S2V_DIR/restart-comfyui.sh"
else
  echo "Install complete. To start/restart only ComfyUI: bash $S2V_DIR/restart-comfyui.sh"
fi
printf '\nOpen the Pod HTTP service on port %s. In ComfyUI Workflows, open Wan22-S2V-LipSync.json (20 steps) or Wan22-S2V-LipSync-Turbo.json (4 steps).\n' "$S2V_PORT"
echo 'Set the person image, the original audio file, and seconds = audio length (16fps).'
echo 'Models: 25.2GB; output videos: '"$S2V_DIR/ComfyUI/output"
echo 'ComfyUI log: '"$S2V_DIR/comfyui.log"
echo 'Container disk is deleted when the Pod is terminated. Jupyter/FileBrowser were not restarted.'
