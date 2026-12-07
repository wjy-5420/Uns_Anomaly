"""Coordinator concurrency and loopback tests with lightweight, explicit fixtures."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep
import json
import socket
import unittest

import numpy as np
from PIL import Image
import uvicorn

from fiveview.r12_validation import CONFIG, READY, SCHEMA, VISIBILITY, mask_digest
from fiveview.r13.jobs import prepare
from fiveview.r13.store import Store, durable_json, write_stage
from fiveview.r14.artifacts import Artifacts, archive
from fiveview.r14.client import Client, HTTPProblem
from fiveview.r14.db import Queue, Conflict
from fiveview.r14.server import create_app
from fiveview.roi import file_sha


POLICY={'normal':'{category}','edit':'{normal} {phrase}','detailed':'{edit}','defects':{
    'HS':{'phrase':'scratch','token':'scratch','status':'RUNTIME','meaning':'scratch'}}}


def abstract_job(n, category='a', source=None):
    return dict(job_id=f'{n:024x}',category=category,defect_type='HS',target_view='C2',
                source_ng_mask_sha256=source or f'{n:064x}',normal_capture_id=f'set{n}',
                normal_image_hashes={'C2':f'{n:064x}'},guidance_pixel_sha256=f'{n:064x}',
                guidance_mask_sha256=f'{n:064x}',seed=42,crop=[0,0,256,256])


class QueueTests(unittest.TestCase):
    def setUp(self):
        temporary=TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path=Path(temporary.name)/'db'
        self.now=1000
        self.q=Queue(self.path,policy=POLICY,model={},clock=lambda:self.now)
        self.q.initialize()
        for user in ('one','two','three','four'):
            self.q.register(user,{'model':{},'threads':1,'host':user})

    def test_concurrent_claims_respect_quota_and_distinct_jobs(self):
        for n in range(8):
            self.q.insert_job(abstract_job(n),enabled=True)
        self.q.target('a',3)
        with ThreadPoolExecutor(max_workers=4) as pool:
            result=list(pool.map(lambda w:self.q.acquire(w,True),('one','two','three','four')))
        issued=[r for r in result if r]
        self.assertEqual(len(issued),3)
        self.assertEqual(len({r['job_id'] for r in issued}),3)
        self.assertEqual(self.q.status()['classes'][0]['deficit'],0)

    def test_largest_deficit_and_skip_inactive(self):
        self.q.insert_job(abstract_job(1,'a'),enabled=True)
        self.q.insert_job(abstract_job(2,'b'),enabled=False)
        self.q.insert_job(abstract_job(3,'b'),enabled=True)
        self.q.target('a',4)
        self.q.target('b',6)
        self.assertEqual(self.q.acquire('one',True)['job_id'],abstract_job(3)['job_id'])

    def test_renew_expire_fence_survive_restart(self):
        self.q.insert_job(abstract_job(1),enabled=True)
        a=self.q.acquire('one',True)
        self.now+=100
        expires=self.q.heartbeat('one',a['id'],a['fence'],'RUNNING',{})['expires']
        self.assertGreater(expires,a['expires'])
        restarted=Queue(self.path,policy=POLICY,model={},clock=lambda:self.now)
        restarted.initialize()
        self.assertEqual(restarted.acquire('one',True)['id'],a['id'])
        self.now=expires+1
        self.assertEqual(restarted.status()['states'],{'INTERRUPTED':1})
        b=restarted.acquire('two',True)
        self.assertEqual(b['job_id'],a['job_id'])
        self.assertGreater(b['fence'],a['fence'])
        with self.assertRaises(Conflict):
            restarted.heartbeat('one',a['id'],a['fence'],'RUNNING',{})

    def test_candidate_caps_are_global_under_concurrent_submission(self):
        self.q.target('a',20)
        def insert(n):
            try:
                return self.q.insert_job(abstract_job(n,source='same-source'),enabled=True,submitter='one')
            except Conflict:
                return False
        with ThreadPoolExecutor(max_workers=7) as pool:
            accepted=list(pool.map(insert,range(7)))
        self.assertEqual(sum(accepted),3)
        self.assertEqual(self.q.status()['classes'][0]['waiting'],3)

    def test_cancellation_fences_active_worker(self):
        job=abstract_job(1)
        self.q.insert_job(job,enabled=True)
        l=self.q.acquire('one',True)
        self.q.cancel(job['job_id'])
        with self.assertRaises(Conflict):
            self.q.heartbeat('one',l['id'],l['fence'],'RUNNING',{})
        self.assertEqual(self.q.status()['states'],{'CANCELLED':1})

    def test_incompatible_worker_does_not_poison_other_workers(self):
        self.q.insert_job(abstract_job(1),enabled=True)
        first=self.q.acquire('one',True)
        self.q.fail('one',first['id'],first['fence'],True,'hash',incompatible=True)
        self.assertIsNone(self.q.acquire('one',True))
        self.assertEqual(self.q.acquire('two',True)['job_id'],first['job_id'])

    def test_duplicate_content_identity_and_resource_gate(self):
        first=abstract_job(1)
        self.assertTrue(self.q.insert_job(first,enabled=True))
        self.assertFalse(self.q.insert_job(first,enabled=True))
        with self.assertRaises(Conflict):
            self.q.insert_job({**first,'job_id':'f'*24},enabled=True)
        self.assertIsNone(self.q.acquire('one',False))


class LoopbackTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base=Path(tmp.name)
        self.dataset=base/'dataset'
        self.art=Artifacts(base/'central',self.dataset)
        m=base/'model.json'
        m.write_text('{}')
        p=base/'prompts.toml'
        p.write_text("normal='{category}'\nedit='{normal} {phrase}'\ndetailed='{edit}'\n"
                     "[defects.HS]\nphrase='scratch'\ntoken='scratch'\nstatus='RUNTIME'\nmeaning='scratch'\n")
        self.config=dict(root=self.art.root,dataset=self.dataset,model=m,prompts=p)
        self.job=self.fixture(base)
        self.locals=base/'local'
        self.locals.mkdir()

    def fixture(self, base):
        normal={f'C{i}':f'eraser/OK/S0001/eraser_0001_OK_C{i}_20231021130235.jpg' for i in range(1,6)}
        raw='eraser/NG/HS/S0007/eraser_0007_NG_HS_C2_20231023093100.png'
        rgb=np.zeros((1024,1024,3),np.uint8)
        rgb[100:900,100:900]=100
        mask=np.zeros((1024,1024),bool)
        mask[496:520,496:520]=True
        for path in list(normal.values())+[str(Path(raw).with_suffix('.jpg'))]:
            target=self.dataset/path
            target.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(rgb).save(target)
        guidance=base/'mask.png'
        Image.fromarray(mask.astype(np.uint8)*255).save(guidance)
        shutil_path=self.dataset/raw
        shutil_path.write_bytes(guidance.read_bytes())
        digest=file_sha(guidance)
        self.art.store_mask(guidance,digest)
        return dict(job_id='f'*24,schema_version=SCHEMA,generation_config=CONFIG,
                    visibility_status=VISIBILITY,validation_status=READY,category='eraser',
                    defect_type='HS',target_view='C2',evidence_level='C',seed=42,
                    split_status='UNFILTERED_EXPLORATORY',normal_capture_id='eraser/OK/OK/S0001/20231021130235',
                    normal_images=normal,normal_image_hashes={v:file_sha(self.dataset/p) for v,p in normal.items()},
                    source_ng_mask=raw,source_ng_mask_sha256=digest,guidance_mask=f'masks/{digest}.png',
                    guidance_mask_sha256=digest,guidance_pixel_sha256=mask_digest(mask),mask_area=int(mask.sum()),
                    crop=[384,384,640,640],augmentation={'angle':0,'scale':1,'dx':0,'dy':0},
                    placement_offset=[0,0])

    @contextmanager
    def server(self):
        app=create_app(self.config,'admin-token',{'fixture':'worker-token'})
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0))
            url=f'http://127.0.0.1:{sock.getsockname()[1]}'
            server=uvicorn.Server(uvicorn.Config(app,log_level='critical',access_log=False))
            thread=Thread(target=server.run,kwargs={'sockets':[sock]})
            thread.start()
            for _ in range(400):
                if server.started:
                    break
                if not thread.is_alive():
                    break
                sleep(.01)
            try:
                self.assertTrue(server.started)
                yield app.state.queue,Client(url,'admin-token',retries=0),Client(url,'worker-token','fixture',retries=0)
            finally:
                server.should_exit=True
                thread.join(5)
                self.assertFalse(thread.is_alive())

    def test_auth_invalid_file_then_valid_idempotent_result_and_restart(self):
        with self.server() as (queue,admin,worker):
            queue.insert_job(self.job,enabled=True)
            with self.assertRaises(HTTPProblem) as failure:
                admin.call('POST','/lease',{'ready':True})
            self.assertEqual(failure.exception.status,403)
            with self.assertRaises(HTTPProblem) as failure:
                Client(admin.url,'fake',retries=0).call('GET','/status')
            self.assertEqual(failure.exception.status,401)
            worker.call('POST','/workers',{'threads':1,'model':{},'host':'fixture'})
            lease=worker.call('POST','/lease',{'ready':True})
            path=f"/leases/{lease['id']}/artifact?fence={lease['fence']}"
            with self.assertRaises(HTTPProblem) as failure:
                worker.call('POST',path,b'bad')
            self.assertEqual(failure.exception.status,422)
            prepared=prepare(self.job,self.dataset,self.art.root)
            edited=prepared.original.copy()
            edited[prepared.mask]=200
            stage,r=write_stage(Store(self.locals),lease['identity'],self.job,prepared,edited,
                        {'timings':{},'worker_id':'fixture','central_attempt':1,'execution_seconds':1},lambda _:None)
            durable_json(stage/'result.json',r)
            package=archive(stage)
            def upload(_):
                return Client(worker.url,'worker-token','fixture',retries=0).call('POST',path,package)
            with ThreadPoolExecutor(max_workers=2) as pool:
                committed=list(pool.map(upload,range(2)))
            self.assertEqual(sorted(r['idempotent'] for r in committed),[False,True])
            ack=committed[0]
            self.assertEqual(admin.call('POST','/audit',{})['passed'],1)
        with self.server() as (_, admin, _worker):
            self.assertEqual(admin.call('POST','/audit',{})['passed'],1)
        (self.art.results/ack['generation_id']/'changed_mask.png').unlink()
        with self.server() as (_, admin, _worker):
            self.assertEqual(admin.call('GET','/status')['states'],{'FAILED_RETRYABLE':1})

    def test_server_quarantines_orphan_output_and_partial_staging(self):
        orphan=self.art.results/'uncommitted'
        partial=self.art.staging/'partial-upload'
        orphan.mkdir()
        partial.mkdir()
        with self.server() as (_,admin,_worker):
            self.assertEqual(admin.call('POST','/audit',{})['passed'],0)
            self.assertFalse(orphan.exists())
            self.assertFalse(partial.exists())
            self.assertEqual(len(list(self.art.quarantine.iterdir())),2)

    def test_candidate_register_uses_real_r12_preflight_and_rejects_wrong_blob(self):
        from io import BytesIO
        from zipfile import ZipFile
        with self.server() as (queue,admin,worker):
            queue.target('eraser',1)
            def pack(binary):
                buffer=BytesIO()
                with ZipFile(buffer,'w') as z:
                    z.writestr('candidate.json',json.dumps(self.job))
                    z.writestr('guidance_mask.png',binary)
                return buffer.getvalue()
            with self.assertRaises(HTTPProblem) as failure:
                worker.call('POST','/candidates',pack(b'bad'))
            self.assertEqual(failure.exception.status,422)
            good=pack(self.art.mask(self.job['guidance_mask_sha256']).read_bytes())
            self.assertTrue(worker.call('POST','/candidates',good)['added'])
            self.assertFalse(worker.call('POST','/candidates',good)['added'])
            self.assertEqual(admin.call('GET','/status')['classes'][0]['waiting'],1)
