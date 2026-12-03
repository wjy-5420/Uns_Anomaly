"""Aggregate stage manifests without treating compositions or historical images as new inference."""
import argparse
import json
from pathlib import Path
import re

from fiveview.output import write_json
from fiveview.roi import file_sha


def collect(root):
    manifest_paths = {
        'eraser_confirmation':'eraser-confirmation/manifest.json',
        'eraser_rating':'eraser-rating/manifest.json',
        'eraser_narrow':'eraser-narrow/manifest.json',
        'eraser_reload':'eraser-reload/manifest.json',
        'mint_reviewed_c2':'mint-reviewed-c2/manifest.json',
        'endcap_restored':'endcap-restored/manifest.json',
        'endcap_residual':'endcap-residual/manifest.json',
        'endcap_shapes':'endcap-shape/manifest.json',
        'endcap_other_products':'extra-pairs/manifest.json',
        'endcap_graph':'graph-screen.json',
        'endcap_auto_post':'endcap-auto-post/manifest.json'}
    results={}
    for name, file in manifest_paths.items():
        path=root/file
        if path.is_file():
            results[name]=json.loads(path.read_text())
    verified=0
    counts={}
    for name, file in manifest_paths.items():
        if name not in results:
            continue
        folder=(root/file).parent
        record=results[name]
        number=0
        for key,row in record.get('edits',{}).items():
            if ('generated_sha256' not in row or file_sha(folder/key/'generated.png')!=row['generated_sha256']):
                raise ValueError(f'Image checkpoint hash mismatch: {name}/{key}')
            number+=1
        for row in record.get('views',[]):
            if row.get('generation_status') != 'real_inference_success':
                continue
            if file_sha(folder/row['view']/'generated.png')!=row['generated_sha256']:
                raise ValueError(f'Generated view checkpoint mismatch: {name}/{row["view"]}')
            number+=1
        if name=='endcap_residual':
            variants=results[name]
            for var in ('V2','V4-A','V4-B','V4-C'):
                if var in variants and file_sha(folder/f'{var}.png')!=variants[var]['sha256']:
                    raise ValueError(f'Surface variant checkpoint mismatch: {var}')
            number+=int('V4-C' in variants)
        if number:
            counts[name]=number
            verified+=number
    runtime=[]
    for path in sorted((root/'runtime').glob('*/*.time')):
        entry={'stage':path.parent.name,'attempt':path.stem}
        if not path.with_suffix('.exit').exists():
            continue
        entry['exit_code']=int(path.with_suffix('.exit').read_text().strip())
        for line in path.read_text().splitlines():
            if 'Elapsed (wall clock)' in line:
                entry['elapsed']=line.rsplit('):',1)[1].strip()
            if 'Maximum resident set size' in line:
                entry['peak_rss_kib']=int(line.rsplit(':',1)[1])
        for suffix in ('memory-before','memory-after','memory-samples'):
            memfile=path.with_suffix('.'+suffix)
            if memfile.exists():
                lines=memfile.read_text()
                for label in ('MemAvailable','SwapFree'):
                    values=[int(m) for m in re.findall(fr'{label}:\s*(\d+)',lines)]
                    if values:
                        entry[f'{suffix}_{label}_min_kib']=min(values)
        runtime.append(entry)
    return {'actual_model_outputs_hash_verified':verified,'actual_output_counts':counts,
            'fiveview_approved_products':0,'model_runtime':runtime,'results':results}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    write_json(args.output,collect(args.root))
