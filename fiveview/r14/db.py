"""Coordinator state. Every scheduling and quota decision holds BEGIN IMMEDIATE."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
import json
import math
import sqlite3
from time import time
from uuid import uuid4
from collections import Counter

from ..r12 import encode
from ..r13.engine import generation_identity

ACTIVE = ('LEASED', 'RUNNING', 'UPLOADING')
REUSABLE = ('PENDING', 'FAILED_RETRYABLE', 'INTERRUPTED')
QACTIVE = "'LEASED','RUNNING','UPLOADING'"
QREADY = "'PENDING','FAILED_RETRYABLE','INTERRUPTED'"
MIN_SAMPLES = 3
RESOURCE_KEYS = {'logical_cpus','cpu_quota','ram_total_kib','ram_available_kib','system_swap_used_kib',
                 'process_swap_kib','rss_kib','peak_rss_kib','cpu_seconds','disk_available_bytes'}


def telemetry(data):
    if not isinstance(data, dict):
        raise ValueError('Invalid resource sample')
    return {k: v for k, v in data.items() if k in RESOURCE_KEYS and
            (v is None or type(v) in (float,int) and math.isfinite(v) and v >= 0)}

DDL = """
CREATE TABLE IF NOT EXISTS class_targets(category TEXT PRIMARY KEY, target INTEGER NOT NULL CHECK(target>=0));
CREATE TABLE IF NOT EXISTS workers(id TEXT PRIMARY KEY, info TEXT NOT NULL, seen REAL NOT NULL, ready INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS jobs(
 id TEXT PRIMARY KEY, category TEXT NOT NULL REFERENCES class_targets(category),
 type TEXT NOT NULL, view TEXT NOT NULL, source TEXT NOT NULL, capture TEXT NOT NULL,
 target_hash TEXT NOT NULL, pixel_hash TEXT NOT NULL, input TEXT NOT NULL, enabled INTEGER NOT NULL,
 status TEXT NOT NULL, fence INTEGER NOT NULL DEFAULT 0, attempt INTEGER NOT NULL DEFAULT 0,
 UNIQUE(target_hash,pixel_hash));
CREATE INDEX IF NOT EXISTS jobs_by_status ON jobs(category,enabled,status);
CREATE TABLE IF NOT EXISTS candidates(job_id TEXT PRIMARY KEY REFERENCES jobs(id), submitted_by TEXT NOT NULL,
 submitted_at REAL NOT NULL, mask_hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS attempts(job_id TEXT REFERENCES jobs(id), number INTEGER, worker TEXT NOT NULL,
 status TEXT NOT NULL, started REAL NOT NULL, finished REAL, reason TEXT,
 PRIMARY KEY(job_id,number));
CREATE TABLE IF NOT EXISTS leases(id TEXT PRIMARY KEY, job_id TEXT UNIQUE REFERENCES jobs(id),
 worker TEXT NOT NULL REFERENCES workers(id), fence INTEGER NOT NULL, expires REAL NOT NULL,
 identity TEXT NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS worker_one_lease ON leases(worker);
CREATE TABLE IF NOT EXISTS results(
 generation_id TEXT PRIMARY KEY, job_id TEXT UNIQUE REFERENCES jobs(id), worker TEXT NOT NULL,
 lease_id TEXT, fence INTEGER, integrity TEXT NOT NULL, quality TEXT NOT NULL, training TEXT NOT NULL,
 artifact TEXT NOT NULL, fingerprint TEXT NOT NULL, committed REAL NOT NULL, duration REAL);
CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, at REAL NOT NULL, kind TEXT NOT NULL,
 worker TEXT, job_id TEXT, details TEXT NOT NULL);
"""

class Conflict(ValueError):
    pass


class Queue:
    def __init__(self, path, *, lease_seconds=120, heartbeat_seconds=10, max_attempts=4,
                 max_source=3, max_capture=1, max_target=1, policy=None, model=None, clock=time):
        self.path = Path(path)
        self.lease_seconds = lease_seconds
        self.heartbeat_seconds = heartbeat_seconds
        self.max_attempts = max_attempts
        self.caps = dict(source=max_source, capture=max_capture, target_hash=max_target)
        self.policy = policy
        self.model = model
        self.clock = clock

    def connect(self):
        con = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        con.row_factory = sqlite3.Row
        con.execute('PRAGMA foreign_keys=ON')
        con.execute('PRAGMA synchronous=FULL')
        return con

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.transaction() as con:
            version = con.execute('PRAGMA user_version').fetchone()[0]
            if version not in (0, 1, 2):
                raise ValueError('Unsupported R14 DB schema')
            if version == 0:
                for statement in DDL.split(';'):
                    if statement.strip():
                        con.execute(statement)
            if version < 2:
                con.execute('CREATE TABLE IF NOT EXISTS incompatible(worker TEXT, job_id TEXT REFERENCES jobs(id), '
                            'reason TEXT NOT NULL, PRIMARY KEY(worker,job_id))')
                con.execute('PRAGMA user_version=2')
        con = self.connect()
        try:
            con.execute('PRAGMA journal_mode=WAL')
        finally:
            con.close()

    @contextmanager
    def transaction(self):
        con = self.connect()
        try:
            con.execute('BEGIN IMMEDIATE')
            yield con
            con.commit()
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()

    def event(self, con, kind, worker=None, job=None, **details):
        con.execute('INSERT INTO events(at,kind,worker,job_id,details) VALUES(?,?,?,?,?)',
                    (self.clock(), kind, worker, job, encode(details)))

    def register(self, worker, info):
        if self.model is not None and info.get('model') != self.model:
            raise Conflict('Model or model code fingerprint does not match the coordinator')
        if type(info.get('threads')) is not int or not 1 <= info['threads'] <= 128:
            raise ValueError('Invalid worker thread count')
        fields = ('host','os','cpu','python','code','dataset_status','torch_version','diffusers','gradient_mode')
        info = {**{k:str(info[k])[:200] for k in fields if isinstance(info.get(k),str)},
                'threads':info['threads'],'resources':telemetry(info.get('resources',{})),
                'model':self.model,'ready':info.get('ready') is True}
        with self.transaction() as con:
            old = con.execute('SELECT info FROM workers WHERE id=?', (worker,)).fetchone()
            active = con.execute('SELECT 1 FROM leases WHERE worker=? AND expires>?',
                                 (worker, self.clock())).fetchone()
            if active and old:
                previous = json.loads(old['info'])
                if (previous.get('host'),previous['threads']) != (info.get('host'),info['threads']):
                    raise Conflict('Cannot change host or execution settings during an active lease')
            con.execute('INSERT INTO workers VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET '
                        'info=excluded.info,seen=excluded.seen,ready=excluded.ready',
                        (worker, encode(info), self.clock(), bool(info.get('ready'))))
            self.event(con, 'WORKER_REGISTERED', worker)

    def target(self, category, n):
        with self.transaction() as con:
            counts = next((r for r in self.classes(con) if r['category'] == category), None)
            if counts and n < counts['integrity_passed'] + counts['active']:
                raise Conflict('Target is below already accepted and reserved jobs')
            con.execute('INSERT INTO class_targets VALUES(?,?) ON CONFLICT(category) DO UPDATE SET target=?',
                        (category, n, n))
            self.event(con, 'TARGET', category=category, target=n)

    def insert_job(self, job, *, enabled, submitter=None, transaction=None):
        jid, category = job['job_id'], job['category']
        keys = dict(source=job['source_ng_mask_sha256'], capture=job['normal_capture_id'],
                    target_hash=job['normal_image_hashes'][job['target_view']])
        with (self.transaction() if transaction is None else nullcontext(transaction)) as con:
            old = con.execute('SELECT input FROM jobs WHERE id=?', (jid,)).fetchone()
            if old:
                if json.loads(old['input']) != job:
                    raise Conflict('Existing job ID has different content')
                if enabled:
                    con.execute('UPDATE jobs SET enabled=1 WHERE id=?', (jid,))
                return False
            if submitter:
                t = con.execute('SELECT target FROM class_targets WHERE category=?', (category,)).fetchone()
                if not t:
                    raise Conflict('No class target exists')
                inventory = con.execute("SELECT count(*) FROM jobs WHERE category=? AND enabled=1 AND "
                                        "status NOT IN ('CANCELLED','FAILED_PERMANENT')", (category,)).fetchone()[0]
                if inventory >= t['target']:
                    raise Conflict('Enough enabled inventory for this class')
                # Count all known baseline inputs too; legacy imports may already exceed a cap.
                for column, cap in self.caps.items():
                    if con.execute(f'SELECT count(*) FROM jobs WHERE {column}=?', (keys[column],)).fetchone()[0] >= cap:
                        raise Conflict(f'Global reuse limit for {column}')
            else:
                con.execute('INSERT OR IGNORE INTO class_targets VALUES(?,50)', (category,))
            try:
                con.execute('INSERT INTO jobs(id,category,type,view,source,capture,target_hash,pixel_hash,'
                            'input,enabled,status) VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                            (jid, category, job['defect_type'], job['target_view'], *keys.values(),
                             job['guidance_pixel_sha256'], encode(job), int(enabled), 'PENDING'))
            except sqlite3.IntegrityError as exc:
                raise Conflict('Duplicate target and guidance pixels') from exc
            if submitter:
                con.execute('INSERT INTO candidates VALUES(?,?,?,?)',
                            (jid, submitter, self.clock(), job['guidance_mask_sha256']))
            self.event(con, 'JOB_REGISTERED', submitter, jid)
            return True

    def classes(self, con):
        now = self.clock()
        return [dict(r) for r in con.execute(f"""
          SELECT t.category,t.target,
            sum(CASE WHEN r.integrity='PASSED' THEN 1 ELSE 0 END) integrity_passed,
            sum(CASE WHEN r.integrity='PASSED' AND r.quality='QUALITY_ACCEPTED' THEN 1 ELSE 0 END) quality_accepted,
            sum(CASE WHEN l.expires>? AND j.status IN ({QACTIVE}) THEN 1 ELSE 0 END) active,
            sum(CASE WHEN j.enabled AND j.status IN ({QREADY}) AND j.attempt<? THEN 1 ELSE 0 END) waiting
          FROM class_targets t LEFT JOIN jobs j ON t.category=j.category
          LEFT JOIN results r ON r.job_id=j.id LEFT JOIN leases l ON l.job_id=j.id
          GROUP BY t.category ORDER BY t.category
        """, (now, self.max_attempts))]

    def expire(self, con):
        for lease in con.execute('SELECT * FROM leases WHERE expires<=?', (self.clock(),)).fetchall():
            self.release(con, lease, 'INTERRUPTED', 'lease expired')

    def release(self, con, lease, status, reason=None):
        job = con.execute('SELECT attempt FROM jobs WHERE id=?', (lease['job_id'],)).fetchone()
        if status not in ('SUCCEEDED','CANCELLED') and job['attempt'] >= self.max_attempts:
            status = 'FAILED_PERMANENT'
        con.execute('UPDATE jobs SET status=? WHERE id=?', (status, lease['job_id']))
        con.execute('UPDATE attempts SET status=?,finished=?,reason=? WHERE job_id=? AND number=?',
                    (status, self.clock(), reason, lease['job_id'], job['attempt']))
        con.execute('DELETE FROM leases WHERE id=?', (lease['id'],))
        self.event(con, status, lease['worker'], lease['job_id'], reason=reason, fence=lease['fence'])

    def acquire(self, worker, ready):
        with self.transaction() as con:
            self.expire(con)
            w = con.execute('SELECT * FROM workers WHERE id=?', (worker,)).fetchone()
            if not w:
                raise Conflict('Register worker first')
            con.execute('UPDATE workers SET ready=?,seen=? WHERE id=?', (bool(ready), self.clock(), worker))
            previous = con.execute('SELECT * FROM leases WHERE worker=?', (worker,)).fetchone()
            if previous:
                return self.package(con, previous)
            if not ready:
                return None
            classes = self.classes(con)
            pending_all = con.execute(f'SELECT * FROM jobs j WHERE enabled AND status IN ({QREADY}) '
                                      'AND attempt<? AND NOT EXISTS (SELECT 1 FROM incompatible x WHERE '
                                      'x.job_id=j.id AND x.worker=?)', (self.max_attempts, worker)).fetchall()
            eligible = {j['category'] for j in pending_all}
            available = [x for x in classes if x['category'] in eligible and self.deficit(x) > 0]
            if not available:
                return None
            category = min(available, key=lambda c: (-self.deficit(c), c['category']))['category']
            used = con.execute(f'SELECT * FROM jobs WHERE status IN (\'SUCCEEDED\',{QACTIVE})').fetchall()
            local = [r for r in used if r['category'] == category]
            types = Counter(r['type'] for r in local)
            views = Counter(r['view'] for r in local)
            masks = Counter(r['source'] for r in used)
            captures = Counter(r['capture'] for r in used)
            pending = [j for j in pending_all if j['category']==category]
            job = min(pending, key=lambda j: (types[j['type']], views[j['view']], masks[j['source']],
                                               captures[j['capture']], j['status']!='INTERRUPTED',j['attempt'],j['id']))
            number = job['attempt'] + 1
            fence = job['fence'] + 1
            ident = generation_identity(json.loads(job['input']), self.model, self.policy, {
                'storage': 'reference', 'threads': json.loads(w['info'])['threads'],
                'change_threshold': 2, 'restore_attention': True}, None)
            lease = dict(id=uuid4().hex, job_id=job['id'], worker=worker, fence=fence,
                         expires=self.clock()+self.lease_seconds, identity=encode(ident))
            con.execute('UPDATE jobs SET status=?,attempt=?,fence=? WHERE id=?',
                        ('LEASED', number, fence, job['id']))
            con.execute('INSERT INTO attempts(job_id,number,worker,status,started) VALUES(?,?,?,?,?)',
                        (job['id'], number, worker, 'LEASED', self.clock()))
            con.execute('INSERT INTO leases VALUES(:id,:job_id,:worker,:fence,:expires,:identity)', lease)
            self.event(con, 'LEASED', worker, job['id'], attempt=number, fence=fence)
            return self.package(con, lease)

    @staticmethod
    def deficit(row):
        return max(0, row['target'] - row['integrity_passed'] - row['active'])

    @staticmethod
    def package(con, lease):
        job = con.execute('SELECT * FROM jobs WHERE id=?', (lease['job_id'],)).fetchone()
        return {**dict(lease), 'attempt': job['attempt'], 'identity': json.loads(lease['identity']),
                'job': json.loads(job['input'])}

    def current(self, con, worker, lid, fence):
        lease = con.execute('SELECT * FROM leases WHERE id=? AND worker=? AND fence=? AND expires>?',
                            (lid, worker, fence, self.clock())).fetchone()
        if not lease:
            raise Conflict('Lease expired or fencing token is stale')
        return lease

    def heartbeat(self, worker, lid, fence, status, resources):
        with self.transaction() as con:
            w = con.execute('SELECT info FROM workers WHERE id=?', (worker,)).fetchone()
            if not w:
                raise Conflict('Register worker first')
            info = json.loads(w['info'])
            info['resources'] = telemetry(resources)
            con.execute('UPDATE workers SET seen=?,info=? WHERE id=?', (self.clock(), encode(info), worker))
            if lid is None:
                return {'ok': True}
            lease = self.current(con, worker, lid, fence)
            expires = self.clock() + self.lease_seconds
            con.execute('UPDATE leases SET expires=? WHERE id=?', (expires, lid))
            # Heartbeat can advance LEASED to RUNNING but an in-flight heartbeat must not regress UPLOADING.
            if status == 'RUNNING':
                con.execute("UPDATE jobs SET status='RUNNING' WHERE id=? AND status='LEASED'", (lease['job_id'],))
                con.execute("UPDATE attempts SET status='RUNNING' WHERE job_id=? AND status='LEASED'",
                            (lease['job_id'],))
            return {'expires': expires}

    def fail(self, worker, lid, fence, retry, reason, *, incompatible=False):
        with self.transaction() as con:
            lease = self.current(con, worker, lid, fence)
            if incompatible:
                con.execute('INSERT OR REPLACE INTO incompatible VALUES(?,?,?)',(worker,lease['job_id'],reason))
            self.release(con, lease, 'FAILED_RETRYABLE' if retry else 'FAILED_PERMANENT', reason)

    def cancel(self, jid):
        with self.transaction() as con:
            job = con.execute('SELECT status FROM jobs WHERE id=?', (jid,)).fetchone()
            if not job or job['status']=='SUCCEEDED':
                raise Conflict('Can cancel an existing uncompleted job only')
            lease=con.execute('SELECT * FROM leases WHERE job_id=?',(jid,)).fetchone()
            if lease:
                self.release(con,lease,'CANCELLED','administrative cancellation')
            con.execute("UPDATE jobs SET status='CANCELLED',enabled=0 WHERE id=?",(jid,))
            self.event(con,'CANCELLED',job=jid)

    def status(self):
        with self.transaction() as con:
            self.expire(con)
            classes = self.classes(con)
            for row in classes:
                row['deficit'] = self.deficit(row)
                row['inventory_shortfall'] = max(0, row['deficit'] - row['waiting'])
            workers = []
            for worker in con.execute('SELECT * FROM workers ORDER BY id'):
                completions = con.execute("SELECT committed,duration FROM results WHERE worker=? AND lease_id IS NOT NULL "
                                          "AND integrity='PASSED' ORDER BY committed DESC LIMIT 20",
                                          (worker['id'],)).fetchall()
                duration = [r['duration'] for r in completions if r['duration'] is not None]
                throughput = None
                if len(completions) >= MIN_SAMPLES:
                    window = completions[0]['committed'] - completions[-1]['committed']
                    if 0 < window and self.clock() - completions[0]['committed'] < 1800:
                        throughput = (len(completions)-1)*3600/window
                assignment = con.execute('SELECT job_id FROM leases WHERE worker=?', (worker['id'],)).fetchone()
                workers.append({**dict(worker), 'info': json.loads(worker['info']),
                                'online': worker['seen'] >= self.clock()-self.lease_seconds,
                                'job_id': assignment[0] if assignment else None,
                                'mean_seconds': sum(duration)/len(duration) if duration else None,
                                'recent_per_hour': throughput})
            rate = sum(w['recent_per_hour'] or 0 for w in workers if w['online'])
            remaining = sum(max(0, c['target']-c['integrity_passed']) for c in classes)
            enabled_remaining = sum(c['active'] + min(c['deficit'], c['waiting']) for c in classes)
            counts = {row[0]: row[1] for row in con.execute('SELECT status,count(*) FROM jobs GROUP BY status')}
            enabled = {row[0]: row[1] for row in con.execute(
                'SELECT status,count(*) FROM jobs WHERE enabled GROUP BY status')}
            return {'workers': workers, 'registered_workers': len(workers),
                    'online_workers': sum(w['online'] for w in workers), 'classes': classes,
                    'states': counts, 'enabled_states': enabled,
                    'eta_hours': remaining/rate if rate and not any(c['inventory_shortfall'] for c in classes) else None,
                    'enabled_eta_hours': enabled_remaining/rate if rate else None}
