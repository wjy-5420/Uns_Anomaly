"""R14 coordinator administration and CPU Worker."""
from argparse import ArgumentParser
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sqlite3
from zipfile import ZipFile, ZIP_DEFLATED

from .artifacts import FILES
from .client import Client, config_runtime, work
from .server import load_config, service
from ..r12_validation import require
from ..r13.engine import generation_identity, footprint, resource_sample
from ..r13.jobs import load_manifest,prepare
from ..r13.store import audit_folder, durable_json, machine_lock, read_json
from ..roi import file_sha


def parser():
    p=ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest='command',required=True)
    for command in ('init','serve','seed','import-r13','backup','restore','audit-local'):
        sub=commands.add_parser(command)
        sub.add_argument('--server-config',type=Path,required=True)
        if command=='serve':
            sub.add_argument('--host',default='127.0.0.1')
            sub.add_argument('--port',type=int,default=8765)
        if command=='seed':
            sub.add_argument('--manifest',type=Path,required=True)
            sub.add_argument('--selection',type=Path)
            sub.add_argument('--validated-receipt',type=Path)
        if command=='import-r13':
            sub.add_argument('--output',type=Path,required=True)
        if command in ('backup','restore'):
            sub.add_argument('snapshot',type=Path)
        if command=='audit-local':
            sub.add_argument('--reconcile',action='store_true')
    for command in ('status','failures','target','cancel','audit','work','submit','diagnose','pin-model'):
        sub=commands.add_parser(command)
        if command not in ('diagnose','pin-model'):
            sub.add_argument('--url',default='http://127.0.0.1:8765')
            sub.add_argument('--worker-id')
            sub.add_argument('--retries',type=int,default=3)
            sub.add_argument('--backoff',type=float,default=.5)
        if command in ('work','diagnose','pin-model'):
            sub.add_argument('--config',type=Path,required=True)
            sub.add_argument('--threads',type=int)
            sub.add_argument('--output',type=Path,required=True)
        if command=='work':
            sub.add_argument('--dataset',type=Path,required=True)
            sub.add_argument('--once',action='store_true')
            sub.add_argument('--limit',type=int)
        if command=='target':
            sub.add_argument('category')
            sub.add_argument('count',type=int)
        if command=='cancel':
            sub.add_argument('job_id')
        if command=='submit':
            sub.add_argument('--manifest',type=Path,required=True)
            sub.add_argument('--job-id',required=True)
    candidate=commands.add_parser('make-candidate')
    for name in ('dataset','research','baseline','output'):
        candidate.add_argument('--'+name,type=Path,required=True)
    candidate.add_argument('--category',required=True)
    candidate.add_argument('--count',type=int,default=1)
    candidate.add_argument('--seed',type=int,default=42)
    return p


def seed(queue, artifacts, manifest, selection, receipt=None):
    jobs=load_manifest(manifest)
    if receipt:
        checked=read_json(receipt)
        require(checked.get('input_sha256')==file_sha(manifest) and checked.get('valid')==len(jobs)
                and checked.get('failures')==[],'Input validation receipt differs from manifest')
    enabled=None
    if selection:
        data=read_json(selection)
        enabled=set(data.get('ids') or [r['job_id'] for r in data['initial']])
        require(enabled <= {j['job_id'] for j in jobs},'Selection references unknown jobs')
    added=0
    for start in range(0,len(jobs),100):
        paths=[]
        with queue.transaction() as con:
            for job in jobs[start:start+100]:
                source=Path(job['guidance_mask'])
                if not source.is_absolute():
                    source=manifest.resolve().parent/source
                portable=artifacts.normalize(job)
                paths.append(artifacts.store_mask(source,job['guidance_mask_sha256'],sync=False))
                if receipt is None:
                    prepare(portable,artifacts.dataset,artifacts.root)
                added+=queue.insert_job(portable,enabled=enabled is None or job['job_id'] in enabled,
                                        transaction=con)
            artifacts.flush_masks(paths)
    return {'manifest_rows':len(jobs),'added':added,'selection_count':len(enabled) if enabled is not None else len(jobs),
            'prior_full_input_validation':str(receipt) if receipt else None}


def import_results(queue, artifacts, output):
    output=output.resolve()
    index=read_json(output/'run_manifest.json')
    # Match the R13 frozen identity as well as reconstructing it from the pinned coordinator model.
    by_gid={r['identity']['generation_id']:r['identity'] for r in index['initial']+index['replacements']}
    count=0
    for folder in sorted((output/'jobs').iterdir()):
        report=read_json(folder/'result.json')
        job=report['input']
        ident=by_gid[folder.name]
        expected=generation_identity(job,queue.model,queue.policy,
                 {'storage':'reference','threads':ident['threads'],'change_threshold':2,'restore_attention':True},None)
        require(expected==ident,'Imported identity differs from coordinator generation contract')
        audit_folder(folder,job,prepare(job,artifacts.dataset,output),ident)
        portable=artifacts.normalize(job)
        with queue.transaction() as con:
            row=con.execute('SELECT input FROM jobs WHERE id=?',(portable['job_id'],)).fetchone()
            require(row and json.loads(row['input'])==portable,'Import requires matching registered job')
        stage=artifacts.stage()
        try:
            report.update(input=portable,quality_status='QUALITY_REVIEW_REQUIRED',training_approval='BLOCKED')
            for f in FILES-{'result.json'}:
                shutil.copyfile(folder/f,stage/f)
            durable_json(stage/'result.json',report)
            artifacts.verify(stage,portable,ident)
            ack=artifacts.commit(queue,stage,portable,ident,report,worker=report['worker_id'])
            count+=not ack['idempotent']
        finally:
            shutil.rmtree(stage,ignore_errors=True)
    return {'imported':count}


def snapshot(queue, path, *, restore=False):
    path=path.resolve()
    require(path != queue.path.resolve(),'Snapshot must use a separate file')
    if restore:
        require(path.is_file(),'Snapshot does not exist')
        with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as original:
            require(original.execute('PRAGMA user_version').fetchone()[0]==2 and
                    original.execute('PRAGMA quick_check').fetchone()[0]=='ok','Invalid snapshot')
            with sqlite3.connect(queue.path) as destination:
                original.backup(destination)
    else:
        require(not path.exists(),'Refusing to overwrite snapshot')
        path.touch(exist_ok=False)
        with sqlite3.connect(queue.path) as original, sqlite3.connect(path) as destination:
            original.backup(destination)
    return {'snapshot':str(path),'restored':restore}


def main(argv=None):
    args=parser().parse_args(argv)
    command=args.command
    if command=='make-candidate':
        from .candidates import generate
        print(json.dumps(generate(args.dataset,args.research,args.baseline,args.output,
                                  args.category,args.count,args.seed),indent=2))
        return
    if command=='serve':
        import uvicorn
        os.environ['R14_SERVER_CONFIG']=str(args.server_config.resolve())
        uvicorn.run('fiveview.r14.server:from_environment',factory=True,host=args.host,port=args.port,
                    access_log=False)
        return
    if getattr(args,'server_config',None):
        queue,artifacts=service(load_config(args.server_config))
        with machine_lock(artifacts.root/'.server.lock'):
            queue.initialize()
            if command=='seed':
                result=seed(queue,artifacts,args.manifest,args.selection,args.validated_receipt)
            elif command=='import-r13':
                result=import_results(queue,artifacts,args.output)
            elif command in ('backup','restore'):
                result=snapshot(queue,args.snapshot,restore=command=='restore')
            elif command=='audit-local':
                result=artifacts.audit(queue,reconcile=args.reconcile)
            else:
                result={'db':str(queue.path)}
    elif command in ('diagnose','pin-model'):
        model,execution=config_runtime(args.config,args.threads)
        reference=footprint(model)
        if command=='pin-model':
            require(not args.output.exists(),'Refusing to overwrite pinned model')
            args.output.parent.mkdir(parents=True,exist_ok=True)
            durable_json(args.output,reference)
            result={'model':str(args.output),'fingerprint':reference['weights_fingerprint']}
        else:
            args.output.mkdir(parents=True,exist_ok=True)
            result={'model':reference,'resources':resource_sample(args.output),'execution':execution}
    else:
        is_worker=args.worker_id is not None
        if command in ('work','submit'):
            require(is_worker,'Worker ID required')
        require(args.retries>=0 and args.backoff>0,'Invalid network retries')
        cli=Client(args.url,os.environ['R14_WORKER_TOKEN' if is_worker else 'R14_ADMIN_TOKEN'],
                   args.worker_id,args.retries,args.backoff)
        if command=='work':
            result={'completed':work(args,cli)}
        elif command=='target':
            result=cli.call('POST','/targets',{'category':args.category,'target':args.count})
        elif command=='cancel':
            result=cli.call('POST','/cancel',{'job_id':args.job_id})
        elif command=='audit':
            result=cli.call('POST','/audit',{})
        elif command=='submit':
            job=next(j for j in load_manifest(args.manifest) if j['job_id']==args.job_id)
            path=Path(job['guidance_mask'])
            if not path.is_absolute():
                path=args.manifest.resolve().parent/path
            with BytesIO() as buffer:
                with ZipFile(buffer,'w',ZIP_DEFLATED) as z:
                    z.writestr('candidate.json',json.dumps(job))
                    z.write(path,'guidance_mask.png')
                result=cli.call('POST','/candidates',buffer.getvalue())
        else:
            result=cli.call('GET','/'+command)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
