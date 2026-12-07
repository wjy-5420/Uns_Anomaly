"""One resident CPU model with independent network heartbeats and a durable lease spool."""
from contextlib import contextmanager
from http.client import HTTPException as TransportError
import json
import os
from pathlib import Path
import platform
import signal
from threading import Event, Thread
from time import sleep
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.parse import urlsplit

from .artifacts import archive, MAX_PART
from ..roi import file_sha
from ..r12_validation import require, inside
from ..r13.__main__ import Events, process_job
from ..r13.engine import Editor, configure_runtime, footprint, resource_allowed, resource_sample
from ..r13.store import Store, durable_json, machine_lock, read_json


class HTTPProblem(RuntimeError):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.status = status


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Client:
    def __init__(self, url, token, worker=None, retries=3, backoff=.5):
        parts = urlsplit(url)
        require(parts.scheme in ('http','https') and parts.netloc and not parts.username and
                not parts.password and not parts.query and not parts.fragment,'Invalid coordinator URL')
        self.url = url.rstrip('/')
        self.headers = {'Authorization':f'Bearer {token}'}
        if worker:
            self.headers['X-Worker-ID']=worker
        self.retries = retries
        self.backoff = backoff
        self.opener = build_opener(NoRedirect())

    def call(self, method,path,body=None, *, binary=False,limit=MAX_PART):
        data = body if isinstance(body,bytes) else (json.dumps(body).encode() if body is not None else None)
        headers = {**self.headers,'Content-Type':'application/zip' if isinstance(body,bytes) else 'application/json'}
        for n in range(self.retries+1):
            try:
                with self.opener.open(Request(self.url+path,data=data,headers=headers,method=method),timeout=30) as r:
                    response = r.read(limit+1)
                    require(len(response)<=limit,'Coordinator response too large')
                    return response if binary else json.loads(response)
            except HTTPError as exc:
                if exc.code < 500 or n == self.retries:
                    raise HTTPProblem(exc.code,exc.read(4096).decode(errors='replace')) from None
            except (URLError,TimeoutError,OSError,TransportError) as exc:
                if n == self.retries:
                    raise HTTPProblem(0,str(exc)) from None
            sleep(min(15,self.backoff*(2**n)))


def config_runtime(path, threads):
    import tomllib
    cfg = tomllib.loads(Path(path).read_text())
    model, settings = cfg['model'],cfg['execution']
    for key in ('source','weights','clip_weights'):
        model[key]=Path(model[key]).expanduser().resolve()
    if threads is not None:
        settings['threads']=threads
    require(settings['threads']>=1 and settings['min_available_mib']>=0 and settings['min_disk_mib']>=0,
            'Invalid local Worker configuration')
    settings.setdefault('min_model_available_mib',7400)
    require(settings['min_model_available_mib']>=settings['min_available_mib'], 'Invalid model memory threshold')
    # Coordinator output contract matches the R13 reference-mode baseline.
    settings.update(storage='reference',change_threshold=2,restore_attention=True,reload_each_job=False)
    return model,settings


def heartbeat(client,lease,output,interval,stop,events):
    lost = Event()

    def ping():
        while not stop.is_set():
            try:
                client.call('POST','/heartbeat',{**lease_fields(lease),'status':'RUNNING',
                                                'resources':resource_sample(output)})
            except HTTPProblem as exc:
                events('HEARTBEAT_ERROR',status=exc.status)
                if exc.status in (401,403,409):
                    lost.set()
                    return
            if stop.wait(interval):
                return
    thread = Thread(target=ping,daemon=True)
    thread.start()
    return lost,thread


def lease_fields(lease):
    return {'id':lease['id'],'fence':lease['fence']}


def fetch_mask(client, job, output):
    path = inside(output, job['guidance_mask'])
    if not path.is_file() or file_sha(path)!=job['guidance_mask_sha256']:
        data=client.call('GET',f"/masks/{job['guidance_mask_sha256']}",binary=True)
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp')
        tmp.write_bytes(data)
        try:
            require(file_sha(tmp)==job['guidance_mask_sha256'],'Downloaded guidance hash mismatch')
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


@contextmanager
def graceful():
    stop = Event()
    old = {sig:signal.signal(sig,lambda *_:stop.set()) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:
        yield stop
    finally:
        for sig, handler in old.items():
            signal.signal(sig,handler)


def work(args, client, *, editor_factory=Editor):
    model,execution=config_runtime(args.config,args.threads)
    output=args.output.resolve()
    dataset=args.dataset.resolve()
    require(dataset.is_dir() and dataset not in (output,*output.parents),'Invalid dataset or output path')
    output.mkdir(parents=True,exist_ok=True)
    event=Events(output,args.worker_id)
    with machine_lock(Path('/tmp')/f'uns-anomaly-r13-{os.getuid()}.lock'), machine_lock(output/'.lock'), graceful() as stop:
        runtime=configure_runtime(execution['threads'])
        reference=footprint(model)
        info={'host':platform.node(),'os':platform.platform(),'cpu':cpu_model(),
              'python':platform.python_version(),'code':code_version(),'model':reference,
              'dataset_status':'PER_JOB_SHA256','ready':False,'resources':resource_sample(output),
              **runtime}
        import importlib.metadata
        info['diffusers']=importlib.metadata.version('diffusers')
        registration=client.call('POST','/workers',info)
        store=Store(output)
        editor=editor_factory(model,execution,event)
        local=SimpleNamespace(dataset=dataset,output=output,manifest=output/'lease.json',
                              worker_id=args.worker_id,max_retries=0)
        spool=output/'lease.json'
        completed=0
        while not stop.is_set() and (args.limit is None or completed<args.limit):
            try:
                if spool.exists():
                    lease=read_json(spool)
                else:
                    sample=resource_sample(output)
                    ready=resource_allowed(sample,execution) and not (output/'PAUSE').exists()
                    if ready and editor.editor is None:
                        # Loading safetensors/CLIP can have long GIL or disk stalls. Load before taking a lease.
                        ready=sample['ram_available_kib'] >= execution['min_model_available_mib']*1024
                        if ready:
                            editor.get()
                            ready=resource_allowed(resource_sample(output),execution) and not stop.is_set()
                        else:
                            event('MODEL_RESOURCES_BLOCKED',**sample)
                    lease=client.call('POST','/lease',{'ready':ready})
                    if lease is None:
                        if args.once:
                            break
                        stop.wait(min(5,registration['heartbeat_seconds']))
                        continue
                    durable_json(spool,lease)
                job,identity=lease['job'],lease['identity']
                folder=store.final/identity['generation_id']
                # On reconnect an already accepted result can be retransmitted even after its lease closes.
                if not (folder/'result.json').is_file():
                    if editor.editor is None:
                        sample=resource_sample(output)
                        if (not resource_allowed(sample,execution) or
                                sample['ram_available_kib'] < execution['min_model_available_mib']*1024):
                            event('MODEL_RESOURCES_BLOCKED',**sample)
                            client.call('POST','/fail',{**lease_fields(lease),'retry':True,
                                                        'reason':'insufficient resources to restore model'})
                            spool.unlink(missing_ok=True)
                            if args.once:
                                break
                            stop.wait(args.backoff)
                            continue
                        editor.get()
                    client.call('POST','/heartbeat',{**lease_fields(lease),'status':'RUNNING',
                                                    'resources':resource_sample(output)})
                done=Event()
                lost,thread=heartbeat(client,lease,output,registration['heartbeat_seconds'],done,event)
                try:
                    fetch_mask(client,job,output)
                    saved=store.state(identity['generation_id'])
                    local.max_retries=max(0,saved['attempts']-saved.get('budget_start',0))
                    input_error=[]

                    def report(kind,**fields):
                        if kind=='FAILED_PERMANENT' and fields.get('stage')=='input':
                            input_error.append(fields['reason'])
                        event(kind,**fields)

                    status=process_job(store,{'identity':identity},job,local,editor,report,execution)
                    if status=='SUCCEEDED':
                        metadata=read_json(folder/'result.json')
                        metadata.update(central_attempt=lease['attempt'],worker_id=args.worker_id)
                        durable_json(folder/'result.json',metadata)
                        ack=client.call('POST',f"/leases/{lease['id']}/artifact?fence={lease['fence']}",archive(folder))
                        event('CENTRAL_ACCEPTED',**ack)
                        completed+=1
                    elif not lost.is_set():
                        client.call('POST','/fail',{**lease_fields(lease),'retry':status!='FAILED_PERMANENT',
                                                  'incompatible':bool(input_error),
                                                  'reason':input_error[0][:400] if input_error else status})
                except (ValueError,OSError) as exc:
                    # Input corruption must never trigger inference or central completion.
                    if not lost.is_set():
                        client.call('POST','/fail',{**lease_fields(lease),'retry':False,'reason':str(exc)[:400]})
                    event('LOCAL_REJECTED',reason=str(exc))
                finally:
                    done.set()
                    thread.join()
                spool.unlink(missing_ok=True)
            except HTTPProblem as exc:
                event('COORDINATOR_RESPONSE',status=exc.status)
                if exc.status==409:
                    # Keep the generated directory for audit, but discard an assignment whose fence is stale.
                    spool.unlink(missing_ok=True)
                elif exc.status in (401,403):
                    raise
                elif exc.status in (400,413,422) and spool.exists():
                    try:
                        client.call('POST','/fail',{**lease_fields(read_json(spool)),'retry':False,
                                                    'reason':f'Coordinator rejected artifact ({exc.status})'})
                    except HTTPProblem as failure:
                        if failure.status!=409:
                            raise
                    finally:
                        spool.unlink(missing_ok=True)
                elif args.once:
                    break
                else:
                    stop.wait(args.backoff)
            if args.once:
                break
        event('DISTRIBUTED_END',completed=completed,model_loads=editor.loads,
              **resource_sample(output))
        return completed


def code_version():
    import subprocess
    from ..r12 import stable_key
    root=Path(__file__).parents[2]
    revision=subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True).stdout.strip()
    modules=[*sorted((root/'fiveview/r14').glob('*.py')),*sorted((root/'fiveview/r13').glob('*.py'))]
    return f'{revision[:12]}+{stable_key([file_sha(path) for path in modules])[:16]}'


def cpu_model():
    return next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                 if line.startswith('model name')),platform.machine())
