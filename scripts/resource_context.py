"""Record local resource state and the verified AnomalyAny input contract."""
import json
from pathlib import Path
import shutil
import subprocess


def snapshot():
    memory={}
    keys={'MemTotal','MemAvailable','SwapTotal','SwapFree'}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key,_,value=line.partition(':')
        if key in keys:
            memory[key]=int(value.split()[0])
    gpu=None
    if shutil.which('nvidia-smi'):
        gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.used',
                            '--format=csv,noheader'],capture_output=True,text=True,check=False)
    return {'memory_kib':memory,'disk_free_bytes':shutil.disk_usage('.').free,
            'gpu':gpu.stdout.strip() if gpu and gpu.returncode==0 else None,
            'gpu_probe_error':gpu.stderr.strip() if gpu and gpu.returncode else None,
            'execution_modes': {
                'B0':'single image model reload', 'B1':'one model, sequential forward calls',
                'B2':'UNSUPPORTED by pinned AnomalyAny adapter; single PIL image and mask',
                'B3':'UNSUPPORTED by pinned AnomalyAny adapter; single PIL image and mask',
                'B4':'UNSUPPORTED until independent image/mask tensor batching exists',
                'B5':'CPU single-image encoder release supported; sequential reuse requires retained encoder',
            }}


if __name__=='__main__':
    print(json.dumps(snapshot(),indent=2))
