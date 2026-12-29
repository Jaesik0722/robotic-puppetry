"""Text -> human joints with MoMask (HumanML3D, 22 joints, 20 fps).

Runs in the `momask` conda env:
    conda run -n momask python t2r/gen_momask.py "a person waves with the right hand" [more prompts...]
        [--length SECONDS] [--seed N] [--out outputs]

For each prompt writes outputs/<slug>/joints.npy  (T, 22, 3) float32, y-up, metres, HumanML3D order
                    and outputs/<slug>/meta.json
"""
import argparse, json, os, re, sys
from os.path import join as pjoin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOMASK = pjoin(ROOT, 'third_party', 'momask')

ap = argparse.ArgumentParser()
ap.add_argument('prompts', nargs='+')
ap.add_argument('--length', type=float, default=0, help='seconds; 0 = let the length estimator decide')
ap.add_argument('--seed', type=int, default=10107)
ap.add_argument('--out', default=pjoin(ROOT, 'outputs'))
ap.add_argument('--tag', default='', help='optional suffix for the output folder names')
args = ap.parse_args()

os.chdir(MOMASK)
sys.path.insert(0, MOMASK)
sys.argv = [sys.argv[0], '--gpu_id', '0', '--ext', 'unused', '--seed', str(args.seed)]

import numpy as np
np.float = float  # MoMask uses the removed alias
import torch
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
from options.eval_option import EvalT2MOptions
from utils.get_opt import get_opt
from utils.fixseed import fixseed
from utils.motion_process import recover_from_ric
import types
for _m, _attr in (('visualization.joints2bvh', 'Joint2BVHConvertor'), ('utils.plot_script', 'plot_3d_motion')):
    sys.modules[_m] = types.SimpleNamespace(**{_attr: None})  # BVH/plot helpers unused here
import gen_t2m as G

opt = EvalT2MOptions().parse()
fixseed(opt.seed)
opt.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

root_dir = pjoin(opt.checkpoints_dir, opt.dataset_name, opt.name)
model_opt = get_opt(pjoin(root_dir, 'opt.txt'), device=opt.device)
vq_opt = get_opt(pjoin(opt.checkpoints_dir, opt.dataset_name, model_opt.vq_name, 'opt.txt'), device=opt.device)
vq_opt.dim_pose = 263
vq_model, vq_opt = G.load_vq_model(vq_opt)
model_opt.num_tokens = vq_opt.nb_code
model_opt.num_quantizers = vq_opt.num_quantizers
model_opt.code_dim = vq_opt.code_dim
res_opt = get_opt(pjoin(opt.checkpoints_dir, opt.dataset_name, opt.res_name, 'opt.txt'), device=opt.device)
res_model = G.load_res_model(res_opt, vq_opt, opt)
t2m = G.load_trans_model(model_opt, opt, 'latest.tar')
len_est = G.load_len_estimator(model_opt)
for m in (vq_model, res_model, t2m, len_est):
    m.eval().to(opt.device)

meta_dir = pjoin(opt.checkpoints_dir, opt.dataset_name, model_opt.vq_name, 'meta')
mean, std = np.load(pjoin(meta_dir, 'mean.npy')), np.load(pjoin(meta_dir, 'std.npy'))

prompts = args.prompts
with torch.no_grad():
    if args.length > 0:
        n_tok = min(int(round(args.length * 20)), 196) // 4
        token_lens = torch.full((len(prompts),), n_tok, dtype=torch.long, device=opt.device)
    else:
        probs = F.softmax(len_est(t2m.encode_text(prompts)), dim=-1)
        token_lens = Categorical(probs).sample()
    token_lens = token_lens.clamp(min=10)  # >= 2 s
    mids = t2m.generate(prompts, token_lens, timesteps=opt.time_steps, cond_scale=opt.cond_scale,
                        temperature=opt.temperature, topk_filter_thres=opt.topkr, gsample=opt.gumbel_sample)
    mids = res_model.generate(mids, prompts, token_lens, temperature=1, cond_scale=5)
    motions = vq_model.forward_decoder(mids).cpu().numpy() * std + mean

for k, p in enumerate(prompts):
    n = int(token_lens[k]) * 4
    joints = recover_from_ric(torch.from_numpy(motions[k, :n]).float(), 22).numpy().astype(np.float32)
    slug = re.sub(r'[^a-z0-9]+', '_', p.lower()).strip('_')[:60] + (f'_{args.tag}' if args.tag else '')
    d = pjoin(args.out, slug)
    os.makedirs(d, exist_ok=True)
    np.save(pjoin(d, 'joints.npy'), joints)
    json.dump({'prompt': p, 'model': 'momask', 'fps': 20, 'frames': n, 'seed': args.seed,
               'format': 'HumanML3D 22 joints, y-up, metres'}, open(pjoin(d, 'meta.json'), 'w'), indent=1)
    print(f'{d}  frames={n} ({n / 20:.1f}s)')
