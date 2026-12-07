"""FastAPI endpoints for the local CPU coordinator."""
from contextlib import asynccontextmanager
import hmac
import io
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import SpooledTemporaryFile
import tomllib
from zipfile import BadZipFile
from PIL import Image

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from .artifacts import Artifacts, MAX_UPLOAD, MAX_PART, unpack
from .db import Queue, Conflict
from ..r12_validation import Validator, require
from ..r13.store import machine_lock
from ..r12_validation import read_mask
from ..roi import file_sha

ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}')


def load_config(path):
    config = tomllib.loads(Path(path).read_text())
    base = Path(path).resolve().parent
    for field in ('root', 'dataset', 'model', 'prompts'):
        config[field] = (base / Path(config[field]).expanduser()).resolve()
    return config


def service(config):
    artifacts = Artifacts(config['root'],config['dataset'])
    policy = tomllib.loads(config['prompts'].read_text())
    model = json.loads(config['model'].read_text())
    return Queue(artifacts.root/'queue.sqlite3',policy=policy,model=model,**config.get('queue',{})), artifacts


def compare_token(value, token):
    return isinstance(token,str) and bool(token) and hmac.compare_digest(value.encode(), token.encode())


def create_app(config, admin_token, worker_tokens):
    require(bool(admin_token) and bool(worker_tokens) and
            all(ID.fullmatch(k) and isinstance(t,str) and t and t != admin_token for k,t in worker_tokens.items()) and
            len(set(worker_tokens.values()))==len(worker_tokens), 'Configure distinct admin and per-worker tokens')
    queue, artifacts = service(config)

    @asynccontextmanager
    async def lifespan(app):
        with machine_lock(artifacts.root/'.server.lock'):
            queue.initialize()
            queue.status()  # Expire stale assignments; keep still-valid leases across restart.
            artifacts.recover_startup(queue)
            yield

    app = FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
    app.state.queue = queue

    def auth(authorization: str = Header(default=''), x_worker_id: str = Header(default='')):
        token = authorization[7:] if authorization.startswith('Bearer ') else ''
        if compare_token(token,admin_token):
            return None
        if compare_token(token,worker_tokens.get(x_worker_id)):
            return x_worker_id
        raise HTTPException(401,'Invalid credentials')

    def worker(identity=Depends(auth)):
        if identity is None:
            raise HTTPException(403,'Worker role required')
        return identity

    def admin(identity=Depends(auth)):
        if identity is not None:
            raise HTTPException(403,'Administrator role required')

    @app.exception_handler(Conflict)
    async def conflict(request, exc):
        return JSONResponse(status_code=409,content={'detail':str(exc)})

    @app.exception_handler(ValueError)
    async def bad_value(request, exc):
        return JSONResponse(status_code=422,content={'detail':str(exc)})

    @app.exception_handler(KeyError)
    @app.exception_handler(TypeError)
    @app.exception_handler(BadZipFile)
    async def bad_structure(request, exc):
        return JSONResponse(status_code=422,content={'detail':'Invalid artifact or request fields'})

    async def stream(request, dest, limit):
        length = request.headers.get('content-length')
        if length is not None and (not length.isdecimal() or int(length)>limit):
            raise HTTPException(413,'Body exceeds configured limit')
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > limit:
                raise HTTPException(413,'Body exceeds configured limit')
            dest.write(chunk)
        if length is not None and total != int(length):
            raise ValueError('Incomplete body')
        dest.seek(0)

    @app.middleware('http')
    async def limit_json(request, next_call):
        # Route-level archive streaming handles chunked and ordinary uploads.
        if request.method == 'POST' and not (
                request.url.path.endswith('/artifact') or request.url.path == '/candidates'):
            try:
                with io.BytesIO() as dest:
                    await stream(request,dest,256*1024)
                    request._body = dest.getvalue()
            except HTTPException as exc:
                return JSONResponse(status_code=exc.status_code,content={'detail':exc.detail})
            except ValueError as exc:
                return JSONResponse(status_code=422,content={'detail':str(exc)})
        return await next_call(request)

    @app.get('/status')
    def status(identity=Depends(auth)):
        return queue.status()

    @app.get('/failures')
    def failures(identity=Depends(auth)):
        with queue.transaction() as con:
            return [dict(r) for r in con.execute("SELECT * FROM attempts WHERE status IN "
                    "('FAILED_PERMANENT','FAILED_RETRYABLE','INTERRUPTED') ORDER BY finished DESC LIMIT 300")]

    @app.post('/workers')
    def register(info: dict, identity=Depends(worker)):
        queue.register(identity,info)
        return {'heartbeat_seconds':queue.heartbeat_seconds,'lease_seconds':queue.lease_seconds}

    @app.post('/lease')
    def acquire(body: dict, identity=Depends(worker)):
        return queue.acquire(identity,body.get('ready') is True)

    @app.post('/heartbeat')
    def heartbeat(body: dict, identity=Depends(worker)):
        return queue.heartbeat(identity,body.get('id'),body.get('fence'),body.get('status'),body.get('resources',{}))

    @app.post('/fail')
    def fail(body: dict, identity=Depends(worker)):
        incompatible=body.get('incompatible') is True
        queue.fail(identity,body['id'],body['fence'],incompatible or body.get('retry') is True,
                   str(body['reason'])[:500],incompatible=incompatible)
        return {'ok':True}

    @app.get('/masks/{digest}')
    def guidance(digest: str, identity=Depends(worker)):
        path = artifacts.mask(digest)
        if not path.is_file():
            raise HTTPException(404,'Unknown guidance')
        return FileResponse(path,media_type='image/png')

    @app.post('/targets')
    def target(body: dict, identity=Depends(admin)):
        category, count = body['category'],body['target']
        require(isinstance(category,str) and ID.fullmatch(category) and type(count) is int
                and 0<=count<=100000,'Invalid target')
        queue.target(category,count)
        return {'ok':True}

    @app.post('/cancel')
    def cancel(body: dict, identity=Depends(admin)):
        queue.cancel(body['job_id'])
        return {'ok':True}

    def process_candidate(payload, worker_id):
        # R12 fill output derives directly from its local NG source; no user-supplied base path is opened.
        stage = artifacts.stage()
        try:
            from zipfile import ZipFile
            with ZipFile(payload) as zip_file:
                entries = zip_file.infolist()
                require(len(entries)==2 and {x.filename for x in entries}=={'candidate.json','guidance_mask.png'}
                        and all(x.file_size<=(256*1024 if x.filename=='candidate.json' else MAX_PART)
                                and not x.flag_bits & 1 for x in entries),
                        'Invalid candidate archive')
                job = json.loads(zip_file.read('candidate.json'))
                path = stage/'guidance_mask.png'
                path.write_bytes(zip_file.read('guidance_mask.png'))
            require(not job.get('placement_base'), 'Candidates must be direct R12 NG placements')
            portable = artifacts.normalize(job)
            require(portable['split_status']=='UNFILTERED_EXPLORATORY','Candidate requires exploratory split')
            require(file_sha(path)==portable['guidance_mask_sha256'],'Candidate guidance hash mismatch')
            with Image.open(path) as im:
                require(im.format=='PNG' and im.mode=='L' and im.size==(1024,1024),'Invalid guidance PNG')
            validator = Validator(artifacts.dataset,{portable['normal_capture_id']:portable['normal_images']})
            validated = validator.validate(portable,read_mask(path))
            artifacts.store_mask(path,validated['guidance_mask_sha256'])
            return {'added':queue.insert_job(validated,enabled=True,submitter=worker_id)}
        finally:
            shutil.rmtree(stage,ignore_errors=True)

    @app.post('/candidates')
    async def candidates(request: Request, identity=Depends(worker)):
        with SpooledTemporaryFile(max_size=1024**2) as payload:
            await stream(request,payload,MAX_UPLOAD)
            return await run_in_threadpool(process_candidate,payload,identity)

    def verify_lease(worker_id,lid,fence):
        with queue.transaction() as con:
            # Committed retries use the recorded original lease, for response-loss idempotence.
            previous = con.execute('SELECT * FROM results WHERE lease_id=? AND worker=? AND fence=?',
                                   (lid,worker_id,fence)).fetchone()
            if previous:
                row = con.execute('SELECT input FROM jobs WHERE id=?',(previous['job_id'],)).fetchone()
                saved = json.loads((artifacts.results/previous['generation_id']/'result.json').read_text())
                return json.loads(row['input']), saved['identity'], None
            lease = queue.current(con,worker_id,lid,fence)
            package = queue.package(con,lease)
            con.execute("UPDATE jobs SET status='UPLOADING' WHERE id=?",(lease['job_id'],))
            con.execute("UPDATE attempts SET status='UPLOADING' WHERE job_id=? AND number=?",
                        (lease['job_id'],package['attempt']))
            return package['job'],package['identity'],package['attempt']

    def process_result(payload, worker_id, lid, fence, job, identity, attempt):
        stage = artifacts.stage()
        try:
            try:
                unpack(payload,stage)
            except OSError as exc:
                raise ValueError('Invalid PNG upload') from exc
            report = json.loads((stage/'result.json').read_text())
            require(report.get('worker_id')==worker_id and
                    (attempt is None or report.get('central_attempt')==attempt), 'Worker or attempt mismatch')
            require(report.get('quality_status')=='QUALITY_REVIEW_REQUIRED' and
                    report.get('training_approval')=='BLOCKED','Worker cannot approve results')
            try:
                artifacts.verify(stage,job,identity)
            except FileNotFoundError as exc:
                with queue.transaction() as con:
                    queue.event(con,'INDEPENDENT_UNAVAILABLE',worker_id,job['job_id'])
                raise HTTPException(503,'Independent verification inputs unavailable') from exc
            return artifacts.commit(queue,stage,job,identity,report,worker=worker_id,lid=lid,fence=fence)
        finally:
            shutil.rmtree(stage,ignore_errors=True)

    @app.post('/leases/{lid}/artifact')
    async def upload(lid: str, fence: int, request: Request, identity=Depends(worker)):
        require(re.fullmatch('[0-9a-f]{32}',lid) and fence>0,'Invalid lease')
        job,expected,attempt = await run_in_threadpool(verify_lease,identity,lid,fence)
        with SpooledTemporaryFile(max_size=1024**2) as payload:
            try:
                await stream(request,payload,MAX_UPLOAD)
            except ClientDisconnect:
                await run_in_threadpool(note_disconnect,identity,job['job_id'],fence)
                return JSONResponse(status_code=499,content={'detail':'Upload interrupted'})
            return await run_in_threadpool(process_result,payload,identity,lid,fence,job,expected,attempt)

    def note_disconnect(identity,job_id,fence):
        with queue.transaction() as con:
            queue.event(con,'UPLOAD_INTERRUPTED',identity,job_id,fence=fence)

    @app.post('/audit')
    def audit(identity=Depends(admin)):
        return artifacts.audit(queue)

    return app


def from_environment():
    return create_app(load_config(os.environ['R14_SERVER_CONFIG']),os.environ['R14_ADMIN_TOKEN'],
                      json.loads(os.environ['R14_WORKER_TOKENS']))
