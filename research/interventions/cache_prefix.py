import sys
import numpy as np
import torch
from cohort import CKPT, RUN, read_json
from src.compressors import build_compressor, load_compressor_state
from src.data import FeatureStore
from src.vqa_model import MLPProjector


@torch.inference_mode()
def main(model):
    ckpt = CKPT[model]
    args = read_json(ckpt.parent/'args.json')
    assert (args['compressor'],args['num_slots'],args['top_k']) == ('tcssa',8,2)
    assert not args['proj_norm'] and not args['proj_center']
    compressor = build_compressor('tcssa',num_slots=8, top_k=2, input_dim=512, num_evidence=0, q_dim=3584)
    missing, unexpected = load_compressor_state(compressor, str(ckpt/'compressor.pt'))
    assert not missing and not unexpected, (missing,unexpected)
    projector = MLPProjector(512,3584)
    projector.load_state_dict(torch.load(ckpt/'projector.pt',map_location='cpu',weights_only=True))
    projector.cuda().eval()
    compressor.cuda().eval()
    store = FeatureStore()
    slides = sorted({r['slide'] for r in read_json(RUN/'cohort.json')['questions']})
    assert len(slides) == 1425 and all(store.exists(s) for s in slides)
    vis = np.empty((len(slides),8,3584),np.float16)
    slot = np.empty((len(slides),8,512),np.float16)
    for i, s in enumerate(slides):
        f = store.load(s).cuda()[None]
        mask = torch.ones((1,f.shape[1]),dtype=torch.bool,device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            t, _ = compressor(f,mask)
            v = projector(t)
        slot[i] = t.float().cpu().numpy()[0]
        vis[i] = v.float().cpu().numpy()[0]
        if i % 250 == 0: print(model,i,flush=True)
    assert np.isfinite(vis).all() and np.isfinite(slot).all()
    with (RUN/f'prefix_{model}.npz').open('xb') as f:
        np.savez(f, slides=slides, slot=slot, vis=vis)


if __name__ == '__main__':
    main(sys.argv[1])
