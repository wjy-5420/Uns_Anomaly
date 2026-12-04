"""Run the existing R12 fill planner on a teammate's local Real-IAD installation."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2

from ..r12 import fill_category, group_inventory, save_mask, write_jobs
from ..r12_research import evidence_classifier, index_dataset
from ..r12_validation import Validator, require
from ..r13.jobs import load_manifest
from ..r13.store import machine_lock
from ..roi import file_sha


def generate(dataset, research, baseline, output, category, count, seed):
    dataset=Path(dataset).resolve()
    output=Path(output).resolve()
    require(count > 0 and dataset not in (output,*output.parents)
            and research.resolve() not in (output,*output.parents)
            and baseline.resolve().parent not in (output,*output.parents),'Invalid candidate output or count')
    output.mkdir(parents=True,exist_ok=True)
    with machine_lock(output/'.lock'):
        require(not (output/'candidates.jsonl').exists(),'Use a new candidate output directory')
        cv2.setNumThreads(2)
        jobs=load_manifest(baseline)
        _, normals, features=index_dataset(dataset,research/'results/r10h_mask_analysis_v2/mask_features.csv')
        _, classify=evidence_classifier(research/'inputs/r12_fill_evidence.json')
        groups,sources=group_inventory(normals,features)
        require(category in groups and category in sources,'Unknown category or missing R12 inventory')
        already=Counter(j['category'] for j in jobs)[category]
        settings=SimpleNamespace(target_per_class=already+count,seed=seed,max_source_reuse=3,max_normal_reuse=1,
                                 max_target_reuse=1,max_type_fraction=1,max_view_fraction=1,
                                 max_augmentations=6,max_attempts=30,max_placement_offset=64)
        staged=[]
        masks=output/'masks'
        masks.mkdir(exist_ok=True)

        def accept(job, mask):
            path=masks/f"{job['job_id']}.png"
            save_mask(path,mask)
            entry={**job,'guidance_mask':str(path.relative_to(output)),'guidance_mask_sha256':file_sha(path)}
            staged.append(entry)
            jobs.append(entry)
            write_jobs(output/'candidates.progress.jsonl',staged)

        rejects=fill_category(category,jobs,groups[category],sources[category],classify,
                              Validator(dataset,normals),settings,accept)
        write_jobs(output/'candidates.jsonl',staged)
        return {'manifest':str(output/'candidates.jsonl'),'added':len(staged),'requested':count,
                'rejected':dict(rejects)}
