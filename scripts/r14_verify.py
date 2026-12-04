"""Loopback verification with one real AnomalyAny model and controlled local faults."""
import argparse
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep
from urllib.parse import urlsplit

from fiveview.r14.client import Client, HTTPProblem, lease_fields, work
from fiveview.r13.store import durable_json, read_json


class FaultClient(Client):
    def __init__(self, *args, output, **kwargs):
        super().__init__(*args,**kwargs)
        self.output=output
        self.inject=True

    def call(self,method,path,body=None,**kwargs):
        if self.inject and method=='POST' and '/artifact?' in path:
            self.inject=False
            url=urlsplit(self.url)
            con=HTTPConnection(url.hostname,url.port,timeout=10)
            con.putrequest('POST',path)
            for name,value in self.headers.items():
                con.putheader(name,value)
            con.putheader('Content-Length',str(len(body)))
            con.putheader('Content-Type','application/zip')
            con.endheaders()
            half=body[:len(body)//2]
            con.send(half)
            con.close()
            sleep(.25)
            ack=super().call(method,path,body,**kwargs)
            # The sender discards the first acknowledgement, then retransmits the exact package.
            repeated=super().call(method,path,body,**kwargs)
            assert ack['generation_id']==repeated['generation_id'] and repeated['idempotent']
            durable_json(self.output/'upload_fault.json',{'bytes_before_disconnect':len(half),
                         'full_bytes':len(body),'after_retry':ack,'after_lost_response':repeated})
            return repeated
        return super().call(method,path,body,**kwargs)


def until(test,deadline=60):
    end=monotonic()+deadline
    while monotonic()<end:
        value=test()
        if value:
            return value
        sleep(.25)
    raise TimeoutError('Verification checkpoint was not reached')


def verify(args):
    secrets=read_json(args.credentials)
    env={**os.environ,'R14_ADMIN_TOKEN':secrets['admin'],'R14_WORKER_TOKENS':json.dumps(secrets['workers'])}
    worker_env={**env,'R14_WORKER_TOKEN':secrets['workers'][args.worker_id]}
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    base=out/'worker'
    args.url=f'http://127.0.0.1:{args.port}'
    admin=Client(args.url,secrets['admin'],retries=0)
    worker=Client(args.url,secrets['workers'][args.worker_id],args.worker_id,retries=0)
    env['PYTHONUNBUFFERED']='1'
    cpu=[sys.executable,'-m','fiveview.r14','work','--url',args.url,'--worker-id',args.worker_id,
         '--config',str(args.config),'--dataset',str(args.dataset),'--output',str(base),'--threads',str(args.threads)]
    server=None
    process=None
    with (out/'server.log').open('a') as server_log, (out/'worker.log').open('a') as worker_log:
        def online():
            try:
                return admin.call('GET','/status')
            except HTTPProblem:
                return None

        def start():
            p=subprocess.Popen([sys.executable,'-m','fiveview.r14','serve','--port',str(args.port),
                               '--server-config',str(args.server_config)],
                               env=env,stdout=server_log,stderr=subprocess.STDOUT)
            try:
                until(online)
            except BaseException:
                p.terminate()
                p.wait(timeout=30)
                raise
            return p

        try:
            server=start()
            before=admin.call('POST','/audit',{})
            assert before['passed']==5 and not before['failed']
            process=subprocess.Popen(cpu+['--once'],env=worker_env,stdout=worker_log,stderr=subprocess.STDOUT)

            def diffusing():
                path=base/'events.jsonl'
                if not path.exists():
                    return False
                return '"event": "DIFFUSION_BEGIN"' in path.read_text()
            until(diffusing,240)
            first=read_json(base/'lease.json')
            sleep(2)
            process.kill()
            assert process.wait(timeout=20)==-signal.SIGKILL
            server.terminate()
            server.wait(timeout=30)
            server=start()
            state=admin.call('GET','/status')
            assert state['states'].get('RUNNING',0)==1
            until(lambda: admin.call('GET','/status')['states'].get('INTERRUPTED',0)==1,90)
            try:
                worker.call('POST',f"/leases/{first['id']}/artifact?fence={first['fence']}",b'invalid')
            except HTTPProblem as exc:
                assert exc.status==409
            else:
                raise AssertionError('Stale artifact submission was accepted')
            durable_json(out/'fault_checkpoints.json',{
                'imported_independently':before['passed'],'killed_job':first['job']['job_id'],
                'old_lease':lease_fields(first),'kill_exit':-9,'restart_preserved_running':True,
                'expired_interrupted':True,'stale_upload_status':409})
            process=subprocess.Popen([sys.executable,'-m','scripts.r14_verify','--fault-worker','--url',args.url,
                    '--worker-id',args.worker_id,'--config',str(args.config),'--dataset',str(args.dataset),
                    '--output',str(base),'--threads',str(args.threads),'--limit','10'],
                  env=worker_env,stdout=worker_log,stderr=subprocess.STDOUT)
            result=process.wait(timeout=1800)
            assert result==0,result
            after=admin.call('POST','/audit',{})
            status=admin.call('GET','/status')
            assert after['passed']==15 and not after['failed'],after
            assert status['enabled_states'].get('SUCCEEDED')==15,status['enabled_states']
            durable_json(out/'summary.json',{'status':status,'independent_audit':after,
                          'imported':5,'new':10,'stored':15,
                          'upload_fault':read_json(base/'upload_fault.json')})
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if server is not None and server.poll() is None:
                server.terminate()
                server.wait(timeout=30)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--fault-worker',action='store_true')
    p.add_argument('--url')
    p.add_argument('--server-config',type=Path)
    p.add_argument('--credentials',type=Path)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--worker-id',default='cpu-local')
    p.add_argument('--port',type=int,default=8765)
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    args.once=False
    args.backoff=1
    if args.fault_worker:
        client=FaultClient(args.url,os.environ['R14_WORKER_TOKEN'],args.worker_id,output=args.output)
        raise SystemExit(work(args,client)!=args.limit)
    verify(args)


if __name__=='__main__':
    main()
