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
        'endcap_auto_post':'endcap-auto-post/manifest.json',
        'endcap_auto_s0002':'endcap-auto-s0002/manifest.json'}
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
    graph=results.get('endcap_graph',{})
    accepted=results.get('endcap_auto_s0002',{})
    if accepted.get('status')=='generated_partial_pair' and accepted.get('generated_views')==2:
        for product in graph.get('products',[]):
            if product['source_id']==accepted['source_id']:
                for edge in product['edges']:
                    if {edge['anchor'],edge['target']}=={'C2','C4'}:
                        edge.update(outcome='VERIFIED_LOCAL_PAIR',physical_surface_verified=True,
                                    visibility='VISIBLE_REGISTERED',verification_scope='reviewed local patch only')
    runtime=[]
    for path in sorted((root/'runtime').glob('*/*.time')):
        entry={'stage':path.parent.name,'attempt':path.stem}
        timing=path.read_text()
        exit_file=path.with_suffix('.exit')
        exit_match=re.search(r'Exit status:\s*(\d+)',timing)
        if not exit_file.exists() and exit_match is None:
            continue
        entry['exit_code']=int(exit_file.read_text().strip() if exit_file.exists() else exit_match[1])
        for line in timing.splitlines():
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
