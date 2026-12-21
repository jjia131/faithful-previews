"""Score saved previews and measure the quality of the teacher images they select."""
from __future__ import annotations
import argparse
from pathlib import Path
import math
import statistics


def pool_statistics(preview, teacher):
    import numpy as np
    from scipy.stats import spearmanr
    a,b = np.asarray(preview,dtype=float),np.asarray(teacher,dtype=float)
    if a.ndim != 1 or a.shape != b.shape or len(a) < 2:
        raise ValueError('Ranking requires at least two paired candidates')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Non-finite preference score')
    index = int(np.argmax(a))  # Stable candidate order resolves ties.
    rho = None if np.ptp(a) == 0 or np.ptp(b) == 0 else float(spearmanr(a,b).statistic)
    return dict(selected_candidate=index,selected_score=float(b[index]),
        regret=float(b.max()-b[index]),spearman=rho,
        random_score=float(b.mean()),oracle_score=float(b.max()))


def aggregate_pools(rows):
    result = {}
    for method in sorted({r['method'] for r in rows}):
        result[method] = {}
        for metric in sorted({r['metric'] for r in rows if r['method']==method}):
            group = [r for r in rows if r['method']==method and r['metric']==metric]
            entry = dict(prompts=len(group))
            for key in ('selected_score','regret','spearman','random_score','oracle_score'):
                values = [r[key] for r in group if r[key] is not None]
                entry[key] = statistics.mean(values) if values else None
                if key == 'spearman':
                    entry['spearman_defined_prompts'] = len(values)
            result[method][metric] = entry
    return result


class Scorer:
    def __init__(self,metric,device):
        self.metric,self.device = metric,device
        if metric=='pickscore':
            from transformers import AutoProcessor,AutoModel
            self.processor = AutoProcessor.from_pretrained('laion/CLIP-ViT-H-14-laion2B-s32B-b79K')
            self.model = AutoModel.from_pretrained('yuvalkirstain/PickScore_v1').to(device).eval().requires_grad_(False)
        else:
            import ImageReward as RM
            self.model = RM.load('ImageReward-v1.0',device=device)

    def score(self,path,prompt):
        import torch
        from PIL import Image
        with torch.inference_mode():
            if self.metric=='imagereward':
                score = self.model.score(prompt,str(path))
                return float(score)
            with Image.open(path) as source:
                image = source.convert('RGB')
            image_input = self.processor(images=image,return_tensors='pt').to(self.device)
            text_input = self.processor(text=prompt,return_tensors='pt',padding=True,truncation=True,max_length=77).to(self.device)
            a = self.model.get_image_features(**image_input)
            b = self.model.get_text_features(**text_input)
            a,b = a/a.norm(dim=-1,keepdim=True),b/b.norm(dim=-1,keepdim=True)
            return float((self.model.logit_scale.exp()*(b@a.T)).item())


def evaluate_records(records,score):
    """score(relative_path,prompt) can be a model or an audited score-cache lookup."""
    from collections import defaultdict
    grouped = defaultdict(list)
    for r in records:
        grouped[(r['method'],r['prompt_id'])].append(r)
    expected = {}
    pools,scores = [],[]
    for (method,prompt_id),group in sorted(grouped.items()):
        group.sort(key=lambda r:r['candidate'])
        ids = [r['candidate'] for r in group]
        if len(set(ids))!=len(ids):
            raise ValueError('Duplicate candidate in pool')
        identity = [(r['candidate'],r['seed'],r['teacher'],r['prompt']) for r in group]
        if prompt_id in expected and expected[prompt_id]!=identity:
            raise ValueError('Methods must select from the same teacher candidate pool')
        expected[prompt_id] = identity
        preview,teacher = [],[]
        for r in group:
            x,y = score(r['preview'],r['prompt']),score(r['teacher'],r['prompt'])
            preview.append(x);teacher.append(y)
            scores.append(dict(method=method,prompt_id=prompt_id,candidate=r['candidate'],seed=r['seed'],preview_score=x,teacher_score=y))
        stats = pool_statistics(preview,teacher)
        winner = group[stats.pop('selected_candidate')]
        pools.append(dict(method=method,prompt_id=prompt_id,selected_candidate=winner['candidate'],
            selected_seed=winner['seed'],selected_teacher=winner['teacher'],**stats))
    prompt_sets = [{p for m,p in grouped if m==method} for method in {m for m,p in grouped}]
    if prompt_sets and any(v!=prompt_sets[0] for v in prompt_sets):
        raise ValueError('Methods have different prompt coverage')
    return pools,scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True,help='Output of experiments.sd or experiments.flux')
    p.add_argument('--metrics',nargs='+',choices=['pickscore','imagereward'],default=['pickscore'])
    p.add_argument('--device',default='cuda')
    p.add_argument('--output',type=Path,help='Default: RUN/ranking')
    a = p.parse_args()
    import json
    import gc
    from .common import prepare_output,write_json,save_csv,sha256
    manifest_path = a.run/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    records = manifest['records']
    if not records:
        raise ValueError('No candidate records')
    counts = {}
    for r in records:
        key = (r['method'],r['prompt_id'])
        counts[key] = counts.get(key,0)+1
    if any(n!=manifest['candidate_count'] for n in counts.values()):
        raise ValueError('Incomplete candidate pools')
    out = prepare_output(a.output or a.run/'ranking',dict(metrics=a.metrics,device=a.device,
        manifest_sha256=sha256(manifest_path)))
    all_pools,all_scores = [],[]
    for metric in dict.fromkeys(a.metrics):
        scorer = Scorer(metric,a.device)
        cache = {}
        def score(relative,prompt):
            key = (relative,prompt)
            if key not in cache:
                cache[key] = scorer.score(a.run/relative,prompt)
            if not math.isfinite(cache[key]):
                raise ValueError(f'Non-finite {metric} score for {relative}')
            return cache[key]
        pools,scores = evaluate_records(records,score)
        all_pools.extend(dict(metric=metric,**r) for r in pools)
        all_scores.extend(dict(metric=metric,**r) for r in scores)
        save_csv(out/'per_candidate.csv',all_scores)
        save_csv(out/'per_prompt.csv',all_pools)
        del scorer
        gc.collect()
        import torch
        if str(a.device).startswith('cuda'):
            torch.cuda.empty_cache()
    write_json(out/'summary.json',dict(metrics=aggregate_pools(all_pools),
        workflow_nfe=manifest['workflow_nfe'],full_best_of_k_nfe=manifest['full_best_of_k_nfe']))


if __name__ == '__main__':
    main()
