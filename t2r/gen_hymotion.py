"""Text -> human joints with HY-Motion 1.0 (Tencent). Same output interface as gen_momask.py.

Runs in the `hymotion` conda env:
    ~/anaconda3/envs/hymotion/bin/python t2r/gen_hymotion.py "a person waves" [more prompts...]
        [--model lite|full] [--length SECONDS (<=12)] [--seed N] [--cfg 5.0] [--out outputs]

Fits a 24 GB GPU by running the Qwen3-8B text encoder first, freeing it, then the motion model.
Writes outputs/<slug>_hy/joints.npy  (T, 22, 3) float32, y-up, metres, SMPL/HumanML3D joint order, 30 fps
"""
import argparse, json, os, re, sys, time
from os.path import join as pjoin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = pjoin(ROOT, 'third_party', 'hymotion')

ap = argparse.ArgumentParser()
ap.add_argument('prompts', nargs='+')
ap.add_argument('--model', choices=['lite', 'full'], default='lite')
ap.add_argument('--length', type=float, default=5.0, help='seconds, max 12')
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--cfg', type=float, default=None, help='text guidance scale (default: model config)')
ap.add_argument('--out', default=pjoin(ROOT, 'outputs'))
ap.add_argument('--tag', default='hy')
args = ap.parse_args()

os.chdir(REPO)  # text-encoder and body-model paths in the repo are relative
sys.path.insert(0, REPO)
os.environ.setdefault('USE_HF_MODELS', '0')

import numpy as np
import torch
import yaml
from hymotion.utils.loaders import load_object

model_dir = pjoin('ckpts', 'tencent', 'HY-Motion-1.0-Lite' if args.model == 'lite' else 'HY-Motion-1.0')
cfg = yaml.load(open(pjoin(model_dir, 'config.yml')), Loader=yaml.FullLoader)
pipe = load_object(cfg['train_pipeline'], cfg['train_pipeline_args'],
                   network_module=cfg['network_module'], network_module_args=cfg['network_module_args'])
pipe.load_in_demo(pjoin(model_dir, 'latest.ckpt'), build_text_encoder=False)

dev = torch.device('cuda:0')
t0 = time.time()
# 1) text encoding (Qwen3-8B + CLIP-L) on the GPU, then free it
te = load_object(pipe._text_encoder_module, pipe._text_encoder_cfg).to(dev)
hidden = []
with torch.no_grad():
    for p in args.prompts:
        v, c, n = te.encode(text=[p])
        hidden.append({'text_vec_raw': v, 'text_ctxt_raw': c, 'text_ctxt_raw_length': n})
del te
torch.cuda.empty_cache()
t1 = time.time()
# 2) motion generation
pipe.to(dev)
for p, hs in zip(args.prompts, hidden):
    with torch.no_grad():
        out = pipe.generate(text=p, seed_input=[args.seed], duration_slider=min(args.length, 12.0),
                            cfg_scale=args.cfg, hidden_state_dict=hs)
    k3d = out['keypoints3d'][0].float().numpy()  # (L, 52, 3)
    joints = k3d[:, :22].astype(np.float32)
    slug = re.sub(r'[^a-z0-9]+', '_', p.lower()).strip('_')[:60] + (f'_{args.tag}' if args.tag else '')
    d = pjoin(args.out, slug)
    os.makedirs(d, exist_ok=True)
    np.save(pjoin(d, 'joints.npy'), joints)
    json.dump({'prompt': p, 'model': f'hy-motion-1.0-{args.model}', 'fps': pipe.output_mesh_fps, 'frames': len(joints),
               'seed': args.seed, 'format': 'SMPL-H body joints 0-21 (HumanML3D order), y-up, metres'},
              open(pjoin(d, 'meta.json'), 'w'), indent=1)
    print(f'{d}  frames={len(joints)} ({len(joints) / pipe.output_mesh_fps:.1f}s)')
print(f'text encoding {t1 - t0:.1f}s, generation {time.time() - t1:.1f}s, '
      f'peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
