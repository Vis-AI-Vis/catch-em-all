"""Dataset-level positive class attribution, using the existing ViT CAM convention."""
from pathlib import Path
import hashlib
import json
import os
import tempfile
import numpy as np
import torch
import cv2
from PIL import Image
from src.explain_saliency import encoder_blocks

EXT = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
SOURCES = {'Animals': ('animals',), 'AM-2k original': ('AM-2k-original',),
           'AM-2k cutout': ('AM-2k-bg-removed',),
           'AM-2k cartoon': ('AM-2k-bg-removed-cartoonized','AM-2k_bg-removed-cartoonized')}
VERSION = 'global-attribution-v2'


def files_in(root):
    return sorted(p.resolve() for p in Path(root).rglob('*') if p.is_file() and p.suffix.lower() in EXT) if Path(root).is_dir() else []


def inventory(bank, gallery, root, extra_animals=None):
    root = Path(root)
    groups = {'Pokémon': [], **{s: [] for s in SOURCES}}
    for r in bank.index.to_dict('records'):
        p = (root / str(r['image_path'])).resolve()
        if p.is_file(): groups['Pokémon'].append(dict(path=str(p), label=str(r['label']), source='Pokémon', origin='Dataset'))
    for source, folders in SOURCES.items():
        paths = set(p for f in folders for p in files_in(root/'images'/f))
        if source == 'Animals' and extra_animals:
            paths = set(files_in(extra_animals)) or paths
        groups[source] = [dict(path=str(p), label=p.parent.name, source=source, origin='Dataset') for p in sorted(paths)]
    # Use curated examples only when a full local dataset is not present; never mix silently.
    mapping = {'animals':'Animals','am2k_original':'AM-2k original','am2k_bg_removed':'AM-2k cutout','am2k_bg_removed_cartoonized':'AM-2k cartoon'}
    for source in SOURCES:
        if groups[source]: continue
        for r in gallery.to_dict('records'):
            if mapping.get(r.get('source_dataset')) != source: continue
            p = (root / str(r['path'])).resolve()
            if p.is_file(): groups[source].append(dict(path=str(p), label=str(r.get('true_label','')), source=source, origin='Curated gallery'))
    for s, rows in groups.items():
        groups[s] = list({r['path']:r for r in rows}.values())
    return groups


def sample_groups(groups, selected, n, seed=42):
    rng = np.random.default_rng(seed)
    result=[]
    for g in selected:
        rows=groups[g]
        if len(rows)>n: rows=[rows[i] for i in sorted(rng.choice(len(rows),n,replace=False))]
        result.extend(dict(r) for r in rows)
    return result


def attach_masks(records, root):
    """Only exact class/stem matches for original AM-2k photos; reject ambiguous matches."""
    root = Path(root)
    lookup={}
    for dirname in ('AM-2k_annotations','AM-2k-annotations','AM-2k_annotations_v1'):
        for p in files_in(root/'images'/dirname):
            if p.parent.name.lower() not in ('mask','masks','alpha','alphas'): continue
            lookup.setdefault((p.parent.parent.name.casefold(),p.stem.casefold()),[]).append(str(p))
    for r in records:
        if r['source']=='AM-2k original' and r['origin']=='Dataset':
            p=Path(r['path']); matches=lookup.get((p.parent.name.casefold(),p.stem.casefold()),[])
            if len(matches)==1: r['mask_path']=matches[0]
    return records


def region_mask(im, row, size, estimate=False):
    """Return binary foreground and provenance; None means no usable segmentation."""
    w,h=size
    rgb=np.array(im.convert('RGB').resize((w,h),Image.Resampling.BILINEAR))
    mask=None; kind='Unavailable'
    if row.get('mask_path'):
        with Image.open(row['mask_path']) as m:
            if m.size==im.size:
                mask=np.array(m.convert('L').resize((w,h),Image.Resampling.NEAREST))>=128; kind='Provided mask'
    if mask is None and ('A' in im.getbands() or 'transparency' in im.info):
        a=np.array(im.convert('RGBA').getchannel('A').resize((w,h),Image.Resampling.NEAREST))
        if a.min()<128 and a.max()>=128: mask=a>=128; kind='Alpha mask'
    if mask is None and row['source'] in ('Pokémon','AM-2k cutout','AM-2k cartoon'):
        near_white=(rgb.min(axis=2)>=235).astype(np.uint8)
        _,cc=cv2.connectedComponents(near_white)
        border=np.unique(np.r_[cc[0],cc[-1],cc[:,0],cc[:,-1]])
        bg=np.isin(cc,border[border>0]); mask=~bg; kind='White-border estimate'
    if mask is None and estimate:
        try:
            m=np.zeros((h,w),np.uint8); dx=max(2,w//20); dy=max(2,h//20)
            cv2.grabCut(rgb,m,(dx,dy,w-2*dx,h-2*dy),np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),3,cv2.GC_INIT_WITH_RECT)
            mask=np.isin(m,[cv2.GC_FGD,cv2.GC_PR_FGD]); kind='GrabCut estimate'
        except cv2.error: pass
    if mask is None or not .03 <= mask.mean() <= .97: return None,'Unavailable'
    return mask,kind


def normalize(grid):
    g=np.asarray(grid,dtype=np.float32)
    if not np.isfinite(g).all() or g.max()<=0: return None
    # Keep one unit of positive attribution per image; invalid zero maps excluded.
    return g/g.sum()


def metrics(grid, mask):
    g=normalize(grid)
    if g is None: return dict(valid=False)
    top=max(1,int(np.ceil(.2*g.size)))
    out=dict(valid=True,top20_mass=float(np.sort(g.ravel())[-top:].sum()),background_mass=np.nan,background_area=np.nan,background_enrichment=np.nan,foreground_mass=np.nan,interior_mass=np.nan,outline_mass=np.nan,outline_enrichment=np.nan)
    if mask is not None:
        # Area-weighted subpatch masks; do not treat every patch as fully foreground/background.
        gh,gw=g.shape
        def fraction(m): return cv2.resize(m.astype(np.float32),(gw,gh),interpolation=cv2.INTER_AREA)
        bg=fraction(~mask)
        # Inside silhouette band, roughly one patch wide on a 224 px input.
        k=max(3,round(min(mask.shape)/min(g.shape))|1)
        eroded=cv2.erode(mask.astype(np.uint8),np.ones((k,k),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
        edge=fraction(mask & ~eroded)
        b,a=float((g*bg).sum()),float(bg.mean())
        e,ea=float((g*edge).sum()),float(edge.mean())
        out.update(background_mass=b,background_area=a,background_enrichment=b/a if a>0 else np.nan,foreground_mass=1-b,interior_mass=max(0.,1-b-e),outline_mass=e,outline_enrichment=e/ea if ea>0 else np.nan)
    return out


def batch_cams(model, processor, images, layers, targets=None):
    """One forward/backward pass for all selected blocks, chosen target logit per image.
    Same token-wise gradient×activation convention as original dashboard's grad_cam.
    """
    device=next(model.parameters()).device
    pixels=processor(images=[im.convert('RGB') for im in images],return_tensors='pt')['pixel_values'].to(device)
    pixels.requires_grad_(True)
    activations={}; handles=[]
    def capture(l):
        def hook(_m,_i,out): activations[l]=out
        return hook
    try:
        for l in layers: handles.append(encoder_blocks(model)[l-1].layernorm_before.register_forward_hook(capture(l)))
        with torch.enable_grad():
            logits=model(pixel_values=pixels).logits
            pred=logits.detach().argmax(-1)
            target_ids = pred if targets is None else torch.as_tensor(targets, dtype=torch.long, device=device)
            if target_ids.shape != pred.shape: raise ValueError("One target id is required per image.")
            conf=logits.detach().softmax(-1).gather(1,target_ids[:,None]).squeeze(1)
            grads=torch.autograd.grad(logits.gather(1,target_ids[:,None]).sum(), [activations[l] for l in layers])
            ps=model.config.patch_size
            if isinstance(ps,int): ph=pw=ps
            else: ph,pw=ps
            gh,gw=pixels.shape[-2]//ph,pixels.shape[-1]//pw
            maps={}
            for l,grad in zip(layers,grads):
                cam=(activations[l].detach()[:,1:]*grad.detach()[:,1:]).sum(-1).relu()
                if cam.shape[1]!=gh*gw: raise ValueError('Unexpected ViT patch layout.')
                maps[l]=cam.reshape(-1,gh,gw).float().cpu().numpy()
        return pred.cpu().tolist(),conf.cpu().tolist(),maps,(int(pixels.shape[-1]),int(pixels.shape[-2]))
    finally:
        for h in handles: h.remove()


def scan(model, processor, records, layers, estimate=False, batch_size=4, progress=None):
    layers=sorted(set(layers)); rows=[]; maps={l:[] for l in layers}; masks=[]; skipped=[]
    if not layers: raise ValueError('Select at least one block.')
    for start in range(0,len(records),batch_size):
        imgs=[]; batch=[]
        for r in records[start:start+batch_size]:
            try:
                with Image.open(r['path']) as im: imgs.append(im.copy())
                batch.append(r)
            except (OSError,ValueError): skipped.append(r['path'])
        if imgs:
            pred,conf,grids,size=batch_cams(model,processor,imgs,layers)
            for i,(r,im,p,c) in enumerate(zip(batch,imgs,pred,conf)):
                try: mask,kind=region_mask(im,r,size,estimate)
                except (OSError,ValueError,cv2.error): mask,kind=None,'Unavailable'
                label=str(model.config.id2label[p]); group=('Pokémon: correct' if label.casefold()==r['label'].casefold() else 'Pokémon: incorrect') if r['source']=='Pokémon' else ('OOD: high confidence' if c>=.7 else 'OOD: low confidence' if c<=.3 else 'OOD: intermediate')
                rows.append(dict(r,predicted=label,confidence=c,behaviour=group,mask_kind=kind))
                masks.append(np.zeros((size[1],size[0]),np.uint8) if mask is None else mask.astype(np.uint8))
                for l in layers: maps[l].append(grids[l][i])
        if progress: progress(min(start+batch_size,len(records)),len(records))
    if not rows: raise ValueError('No readable images.')
    return dict(rows=rows,maps={l:np.stack(v) for l,v in maps.items()},masks=np.stack(masks),skipped=skipped)


def signature(model,processor,records,layers,estimate):
    def stat(path):
        p=Path(path); s=p.stat(); return [str(p),s.st_size,s.st_mtime_ns]
    files=[(r,stat(r['path']),stat(r['mask_path']) if r.get('mask_path') else None) for r in records]
    cfg=model.config.to_dict(); proc=processor.to_dict()
    payload=[VERSION,model.name_or_path,cfg,proc,torch.__version__,layers,estimate,files]
    return hashlib.sha256(json.dumps(payload,sort_keys=True,default=str).encode()).hexdigest()[:32]


def save_cache(path,result):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as f: tmp=f.name
    try:
        np.savez_compressed(tmp,meta=np.array(json.dumps({'rows':result['rows'],'skipped':result['skipped']})),masks=result['masks'],**{f'block_{l}':g for l,g in result['maps'].items()})
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def load_cache(path):
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z['meta'].item()))
        return dict(**meta,masks=z['masks'],maps={int(k[6:]):z[k] for k in z.files if k.startswith('block_')})
