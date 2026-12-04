"""Content-addressed masks and independently verified R13 result packages."""
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from .db import Conflict
from ..r12_validation import inside, read_mask, require
from ..r13.jobs import prepare, validate_record
from ..r13.store import audit_folder, read_json, sha_fields, sync_dir
from ..roi import file_sha

FILES = {'generated.png', 'guidance_mask.png', 'changed_mask.png', 'comparison.png', 'result.json'}
MAX_UPLOAD = 16 * 1024**2
MAX_PART = 8 * 1024**2
HASH = re.compile(r'[0-9a-f]{64}')


def archive(folder):
    buffer = BytesIO()
    with ZipFile(buffer, 'w', ZIP_DEFLATED) as z:
        for name in sorted(FILES):
            z.write(folder / name, name)
    data = buffer.getvalue()
    require(len(data) <= MAX_UPLOAD, 'Result exceeds compressed size limit')
    return data


def unpack(payload, stage):
    with ZipFile(payload) as z:
        files = z.infolist()
        require(len(files) == len(FILES) and {x.filename for x in files} == FILES,
                'Unexpected ZIP paths or duplicate members')
        require(sum(x.file_size for x in files) <= MAX_UPLOAD and
                all(x.file_size <= MAX_PART and not x.flag_bits & 1 for x in files),
                'Expanded ZIP exceeds limit or is encrypted')
        for item in files:
            data = z.read(item)
            require(len(data) == item.file_size, 'Truncated ZIP member')
            with (stage / item.filename).open('xb') as stream:
                stream.write(data)
    dimensions = {'generated.png': ('RGB', (1024,1024)), 'guidance_mask.png': ('L', (1024,1024)),
                  'changed_mask.png': ('L', (1024,1024)), 'comparison.png': ('RGB', (1024,296))}
    for name, (mode, size) in dimensions.items():
        with Image.open(stage/name) as im:
            require(im.format == 'PNG' and im.mode == mode and im.size == size, f'Invalid {name}')
            im.verify()


class Artifacts:
    def __init__(self, root, dataset):
        self.root = root.resolve()
        self.dataset = dataset.resolve()
        self.masks = self.root/'masks'
        self.results = self.root/'results'
        self.staging = self.root/'staging'
        self.quarantine = self.root/'quarantine'
        for folder in (self.masks, self.results, self.staging, self.quarantine):
            folder.mkdir(parents=True, exist_ok=True)

    def mask(self, digest):
        require(isinstance(digest,str) and HASH.fullmatch(digest), 'Invalid mask digest')
        return self.masks/f'{digest}.png'

    def normalize(self, job):
        validate_record(job)
        portable = {k:v for k,v in job.items() if k not in
                    {'placement_base', 'placement_base_sha256', 'placement_anchor'}}
        return {**portable, 'guidance_mask': f"masks/{job['guidance_mask_sha256']}.png"}

    def store_mask(self, source, digest, *, sync=True):
        destination = self.mask(digest)
        require(file_sha(source) == digest, 'Guidance file hash mismatch')
        with Image.open(source) as im:
            require(im.format == 'PNG' and im.mode == 'L' and im.size == (1024,1024),
                    'Guidance must be a 1024-square L PNG')
        if destination.exists():
            require(file_sha(destination) == digest, 'Existing guidance artifact is corrupt')
            return destination
        tmp = self.staging/f'{uuid4().hex}.png'
        try:
            shutil.copyfile(source,tmp)
            if sync:
                self.sync_file(tmp)
            try:
                destination.hardlink_to(tmp)
            except FileExistsError:
                require(file_sha(destination) == digest, 'Concurrent guidance artifact is corrupt')
            if sync:
                sync_dir(self.masks)
        finally:
            tmp.unlink(missing_ok=True)
        return destination

    def flush_masks(self, paths):
        import ctypes
        import os
        syncfs = getattr(ctypes.CDLL(None,use_errno=True),'syncfs',None)
        fd=os.open(self.masks,os.O_RDONLY | os.O_DIRECTORY)
        try:
            if syncfs is not None:
                if syncfs(fd) != 0:
                    raise OSError(ctypes.get_errno(),'Mask filesystem flush failed')
                return
        finally:
            os.close(fd)
        for path in paths:
            self.sync_file(path)
        sync_dir(self.masks)

    @staticmethod
    def sync_file(path):
        import os
        with path.open('rb') as stream:
            os.fsync(stream.fileno())

    def stage(self):
        p = self.staging/uuid4().hex
        p.mkdir()
        return p

    def verify(self, stage, job, identity):
        prepared = prepare(job, self.dataset, self.root)
        return audit_folder(stage, job, prepared, identity)

    def isolate(self, path):
        if path.exists():
            path.rename(self.quarantine/f'{path.name}-{uuid4().hex}')
            sync_dir(self.quarantine)
            sync_dir(path.parent)

    def commit(self, queue, stage, job, identity, result, *, worker, lid=None, fence=None):
        gid = identity['generation_id']
        require(re.fullmatch('[0-9a-f]{32}', gid), 'Invalid generation ID')
        destination = self.results/gid
        duration = result.get('execution_seconds')
        require(type(duration) in (int,float) and 0 <= duration < 86400, 'Invalid duration')
        fingerprint = result['output_image_sha256']
        for f in stage.iterdir():
            self.sync_file(f)
        sync_dir(stage)
        with queue.transaction() as con:
            previous = con.execute('SELECT * FROM results WHERE job_id=?', (job['job_id'],)).fetchone()
            if previous:
                if (previous['generation_id'],previous['fingerprint'],previous['worker'],
                    previous['lease_id'],previous['fence']) == (gid,fingerprint,worker,lid,fence):
                    return {'generation_id': gid, 'idempotent': True}
                raise Conflict('A valid result already exists for this job')
            entry = con.execute('SELECT * FROM jobs WHERE id=?', (job['job_id'],)).fetchone()
            if lid is not None:
                lease = queue.current(con,worker,lid,fence)
                require(lease['job_id']==job['job_id'] and json.loads(lease['identity'])==identity,
                        'Result does not belong to this lease')
            elif entry['status'] in ('LEASED','RUNNING','UPLOADING'):
                raise Conflict('Cannot import during a current assignment')
            category = next(r for r in queue.classes(con) if r['category']==job['category'])
            if category['integrity_passed'] >= category['target'] or (
                    lid is None and category['integrity_passed']+category['active'] >= category['target']):
                raise Conflict('Class target is already fulfilled or reserved')
            if destination.exists():
                # No committed DB result exists. A previous publication may have crashed before commit.
                self.isolate(destination)
            stage.rename(destination)
            sync_dir(self.results)
            sync_dir(self.staging)
            con.execute('INSERT INTO results VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',
                        (gid, job['job_id'], worker, lid, fence, 'PASSED', 'QUALITY_REVIEW_REQUIRED',
                         'BLOCKED', f'results/{gid}', fingerprint, queue.clock(), duration))
            if lid:
                queue.release(con,lease,'SUCCEEDED')
            else:
                con.execute("UPDATE jobs SET status='SUCCEEDED',enabled=1 WHERE id=?", (job['job_id'],))
                queue.event(con,'IMPORTED',worker,job['job_id'],generation_id=gid)
            return {'generation_id': gid, 'idempotent': False}

    def audit(self, queue, *, reconcile=False, independent=True):
        con = queue.connect()
        try:
            entries = con.execute('SELECT r.*,j.input FROM results r JOIN jobs j ON r.job_id=j.id').fetchall()
        finally:
            con.close()
        failures = []
        for entry in entries:
            path = inside(self.root,entry['artifact'])
            try:
                result = read_json(path/'result.json')
                require(result['generation_id']==entry['generation_id'] and
                        result['output_image_sha256']==entry['fingerprint'] and
                        result['files']['generated.png']==entry['fingerprint'] and
                        sha_fields(path)==result['files'], 'Stored result differs from DB')
                if independent:
                    self.verify(path,json.loads(entry['input']),result['identity'])
            except (OSError,ValueError,TypeError,KeyError) as exc:
                failures.append({'id':entry['generation_id'],'reason':str(exc)})
                if reconcile:
                    with queue.transaction() as con:
                        current = con.execute('SELECT * FROM results WHERE generation_id=?',
                                              (entry['generation_id'],)).fetchone()
                        if current and current['committed']==entry['committed']:
                            self.isolate(path)
                            con.execute('DELETE FROM results WHERE generation_id=?',(entry['generation_id'],))
                            con.execute("UPDATE jobs SET status=CASE WHEN attempt>=? THEN 'FAILED_PERMANENT' "
                                        "ELSE 'FAILED_RETRYABLE' END WHERE id=?", (queue.max_attempts,entry['job_id']))
                            queue.event(con,'RESULT_QUARANTINED',job=entry['job_id'],reason=str(exc))
        return {'passed':len(entries)-len(failures),'failed':failures,'independent':independent}

    def recover_startup(self, queue):
        audit=self.audit(queue,reconcile=True,independent=False)
        with queue.transaction() as con:
            known={r[0] for r in con.execute('SELECT generation_id FROM results')}
            for path in self.results.iterdir():
                if path.name not in known:
                    self.isolate(path)
                    queue.event(con,'UNCOMMITTED_ARTIFACT_QUARANTINED',generation_id=path.name)
            for path in self.staging.iterdir():
                self.isolate(path)
        return audit
