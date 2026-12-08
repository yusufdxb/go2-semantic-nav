"""Pure-logic tests: limits, geofence prediction, heartbeat, the one-at-a-time state machine."""

import json
import math
import threading

import pytest

from go2_autolab import primitive_logic as pl


def req(kind, args=None, rid='r1', **kw):
    return json.dumps({'v': 1, 'id': rid, 'kind': kind, 'args': args or {}, **kw})


# -- limits (contract table, docs/autonomous_lab.md) --

def test_limit_constants_pinned():
    assert pl.TURN_MAX_RAD == pytest.approx(math.pi / 2)
    assert (pl.WALK_MIN_M, pl.WALK_MAX_M) == (0.10, 1.0)
    assert pl.BACKUP_MAX_M == 0.3
    assert pl.HOLD_MAX_S == 900.0
    assert pl.HEARTBEAT_TIMEOUT_S == 1.5
    assert pl.GEOFENCE_M_DEFAULT == 2.5


@pytest.mark.parametrize('kind,args,ok', [
    ('turn', {'rad': 0.785}, True), ('turn', {'rad': -1.5707}, True),
    ('turn', {'rad': 1.6}, False), ('turn', {'rad': 0.0}, False), ('turn', {}, False),
    ('turn', {'rad': float('nan')}, False), ('turn', {'rad': True}, False),
    ('walk', {'m': 0.1}, True), ('walk', {'m': 1.0}, True), ('walk', {'m': 1.01}, False),
    ('walk', {'m': 0.05}, False), ('walk', {'m': -0.5}, False),
    ('backup', {'m': 0.3}, True), ('backup', {'m': 0.31}, False), ('backup', {'m': 0.05}, False),
    ('hold', {'s': 900}, True), ('hold', {'s': 901}, False), ('hold', {'s': 0}, False),
    ('stand', {}, True), ('sit', {}, True),
    ('nav_goal', {'x': 1, 'y': 0, 'yaw': 0}, True), ('nav_goal', {'x': 1}, False),
])
def test_limits(kind, args, ok):
    r, err = pl.parse_request(req(kind, args))
    assert (r is not None) == ok, err


def test_parse_rejects_malformed():
    assert pl.parse_request('nope')[1] == (None, 'bad_json')
    assert pl.parse_request(json.dumps({'v': 1, 'kind': 'sit'}))[1][1] == 'bad_id'
    assert pl.parse_request(json.dumps({'v': 2, 'id': 'a', 'kind': 'sit'}))[1][1].startswith(
        'bad_version')
    assert pl.parse_request(req('fly'))[1][1].startswith('bad_kind')


def test_deadline_default_and_clamp():
    r, _ = pl.parse_request(req('turn', {'rad': 0.5}))
    assert r.deadline_s == pl.DEFAULT_DEADLINE_S['turn']
    r, _ = pl.parse_request(req('turn', {'rad': 0.5}, deadline_s=999))
    assert r.deadline_s == pl.MAX_DEADLINE_S['turn']
    r, _ = pl.parse_request(req('hold', {'s': 100}))
    assert r.deadline_s == 100 + pl.HOLD_DEADLINE_SLACK_S
    assert pl.parse_request(req('turn', {'rad': 0.5}, deadline_s=-1))[1][1] == 'bad_deadline'


# -- geofence --

def test_predict_end():
    assert pl.predict_end('walk', {'m': 1.0}, (0, 0, math.pi / 2)) == pytest.approx((0, 1))
    assert pl.predict_end('backup', {'m': 0.3}, (1, 1, 0)) == pytest.approx((0.7, 1))
    assert pl.predict_end('turn', {'rad': 1}, (2, 3, 0)) == (2, 3)
    assert pl.predict_end('nav_goal', {'x': 5, 'y': 6, 'yaw': 0}, (0, 0, 0)) == (5, 6)


def test_geofence_needs_origin_then_refuses_outside():
    g = pl.Geofence(2.5)
    assert g.check('walk', {'m': 1.0}, (1.0, 0.0, 0.0)) == 'geofence: no origin'
    assert g.origin is None                       # never implied from a pose
    g.set_origin(1.0, 0.0, 'S')
    assert g.check('walk', {'m': 1.0}, (1.0, 0.0, 0.0)) is None
    assert g.check('walk', {'m': 1.0}, (2.0, 0.0, 0.0)) is None    # ends 2.0 from origin
    assert g.check('walk', {'m': 1.0}, (3.0, 0.0, 0.0)).startswith('geofence')  # 3.0 > 2.5
    assert g.check('walk', {'m': 1.0}, (3.0, 0.0, math.pi)) is None  # walking back in
    assert g.check('walk', {'m': 1.0}, None).startswith('odom_unavailable')


# -- heartbeat --

def test_heartbeat():
    h = pl.Heartbeat(1.5)
    assert not h.fresh(10.0)
    h.beat(10.0, 'S')
    assert h.fresh(11.5) and not h.fresh(11.51)


def test_heartbeat_session_binding():
    h = pl.Heartbeat(1.5)
    assert not h.beat(10.0, None)                  # no session: ignored
    assert h.beat(10.0, 'A') and h.session == 'A' and not h.bound   # provisional
    assert not h.beat(11.0, 'B') and h.age(11.0) == 1.0              # other session: ignored
    h.bind('B')                                    # the origin message names B
    assert h.bound and h.last is None and not h.fresh(11.0)
    assert not h.beat(11.2, 'A') and not h.fresh(11.2)
    assert h.beat(11.3, 'B') and h.fresh(11.3) and h.ignored == 3
    assert pl.heartbeat_session('{"session": "B", "t": 1}') == 'B'
    assert pl.heartbeat_session('{}') is None and pl.heartbeat_session('x') is None


def test_parse_origin():
    o, why = pl.parse_origin(json.dumps({'v': 1, 'session': 's1', 'x': 1, 'y': 2, 'yaw': 0.1}))
    assert why is None and o == {'session': 's1', 'x': 1.0, 'y': 2.0, 'yaw': 0.1}
    assert pl.parse_origin(json.dumps({'v': 1, 'x': 1, 'y': 2, 'yaw': 0}))[1] == 'bad_session'
    assert pl.parse_origin(json.dumps({'v': 1, 'session': 's', 'x': 1, 'yaw': 0}))[1] == \
        'bad_pose'
    assert pl.parse_origin('nope')[1] == 'bad_json'


def test_odom_watch():
    w = pl.OdomWatch()
    assert w.update('odom', 1.00, (0, 0, 0), False) is None
    assert w.update('odom', 1.02, (0.01, 0, 0.01), False) is None
    assert w.update('odom', 1.04, (0.5, 0, 0.01), False).startswith('odom jumped')
    assert w.update('odom', 1.06, (0.5, 0, 0.5), False).startswith('odom yaw jumped')
    assert w.update('odom', 1.08, (0.5, 0, 0.5), False) is None
    assert w.update('odom', 1.00, (0.5, 0, 0.5), False).startswith('odom stamp went back')
    assert w.update('odom2', 1.10, (0.5, 0, 0.5), False).startswith('odom frame changed')
    # while a primitive runs, what the robot can cover between samples is allowed
    assert w.update('odom2', 1.30, (0.75, 0, 0.5), True) is None
    assert w.update('odom2', 1.32, (1.2, 0, 0.5), True).startswith('odom jumped')


# -- runner with a fake backend --

class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def sleep(self, dt):
        self.t += dt


class FakeHandle:
    def __init__(self, clock, dur, res):
        self.clock, self.t_end, self.res = clock, clock() + dur, res
        self.cancelled = None

    def done(self):
        return self.cancelled is not None or self.clock() >= self.t_end

    def result(self):
        if self.cancelled:
            return {'ok': False, 'reason': f'cancelled: {self.cancelled}'}
        return dict(self.res)

    def cancel(self, reason):
        self.cancelled = reason
        return True

    def settled(self):
        return True


class FakeBackend:
    def __init__(self, clock):
        self.clock = clock
        self.block = None
        self.arm_why = None
        self.sup = None
        self.stop = None
        self.posture = None
        self.calls = []
        self.armed = False
        self.handle = None
        self.dur = 1.0
        self.res = {'ok': True, 'reason': 'done', 'turned_rad': 0.5}

    def motion_block(self):
        return self.block

    def arm(self, rid, kind):
        self.calls.append(('arm', kind))
        if self.arm_why:
            return self.arm_why
        self.armed = True

    def start(self, kind, args):
        self.calls.append(('start', kind))
        self.handle = FakeHandle(self.clock, self.dur, self.res)
        return self.handle

    def beat(self):
        pass

    def supervision_problem(self):
        return self.sup

    def begin(self, kind):
        self.calls.append(('begin', kind))

    def posture_problem(self, kind):
        return self.posture

    def bridge_flags(self):
        return {}

    def safety_stop(self, since):
        return self.stop

    def release(self, handle, kind):
        self.calls.append(('release', kind))
        self.armed = False

    def shutdown(self):
        self.calls.append(('shutdown',))


def make(pose=(0.0, 0.0, 0.0)):
    c = Clock()
    b = FakeBackend(c)
    holder = {'pose': pose}
    r = pl.Runner(backend=b, odom_pose=lambda: holder['pose'], clock=c, sleep=c.sleep)
    r.geofence.set_origin(0.0, 0.0, 'S')
    r.heartbeat.bind('S')
    r.heartbeat.beat(c(), 'S')
    return r, b, c, holder


def test_request_to_result_and_lease_released():
    r, b, c, _ = make()
    q, rej = r.try_begin(req('turn', {'rad': 0.5}))
    assert rej is None and r.active is q
    res = r.run(q)
    assert res['ok'] and res['turned_rad'] == 0.5 and res['odom_start'] == res['odom_end']
    assert [x[0] for x in b.calls] == ['arm', 'begin', 'start', 'release'] and r.active is None
    assert r.phase == 'idle'


def test_busy_rejected():
    r, b, c, _ = make()
    q, _ = r.try_begin(req('turn', {'rad': 0.5}))
    _, rej = r.try_begin(req('walk', {'m': 0.5}, rid='r2'))
    assert not rej['ok'] and rej['reason'] == 'rejected: busy: r1' and rej['id'] == 'r2'


def test_over_limit_rejected_without_backend_call():
    r, b, c, _ = make()
    _, rej = r.try_begin(req('walk', {'m': 2.0}))
    assert rej['reason'].startswith('rejected: limit') and b.calls == []


def test_geofence_rejection_in_runner():
    r, b, c, h = make(pose=(0.0, 0.0, 0.0))
    h['pose'] = (2.0, 0.0, 0.0)
    _, rej = r.try_begin(req('walk', {'m': 1.0}, rid='w'))
    assert 'geofence' in rej['reason']


def test_stale_heartbeat_rejects_and_loss_cancels():
    r, b, c, _ = make()
    c.t += 2.0
    _, rej = r.try_begin(req('turn', {'rad': 0.5}))
    assert rej['reason'] == 'rejected: heartbeat_stale'
    r.heartbeat.beat(c(), 'S')
    b.dur = 10.0
    q, _ = r.try_begin(req('turn', {'rad': 0.5}))
    res = r.run(q)           # no beats during the run: lost after 1.5 s
    assert not res['ok'] and res['reason'].startswith('autolab: heartbeat lost')
    assert b.handle.cancelled == 'autolab: heartbeat lost' and b.calls[-1][0] == 'release'
    assert 1.5 <= res['seconds'] <= 1.7


@pytest.mark.parametrize('attr,value,cancel_prefix', [
    ('stop', 'estop_latched', 'autolab: safety stop: estop_latched'),
    ('sup', 'guardian fired: lease expired', 'supervision: guardian fired'),
    ('sup', 'guardian no longer bound to this process', 'supervision: guardian no longer'),
])
def test_safety_events_end_primitive(attr, value, cancel_prefix):
    r, b, c, _ = make()
    b.dur = 10.0
    q, _ = r.try_begin(req('walk', {'m': 0.5}))
    orig_beat = b.beat

    def beat():
        r.heartbeat.beat(c(), 'S')
        if c.t > 101.0:
            setattr(b, attr, value)
        orig_beat()
    b.beat = beat
    res = r.run(q)
    assert not res['ok'] and res['safety'] and b.handle.cancelled.startswith(cancel_prefix)
    assert r.last_safety


def test_shield_stop_result_forced_not_ok():
    r, b, c, _ = make()
    b.res = {'ok': True, 'reason': 'shield_walk_stop: front:hard', 'walked_m': 0.2}
    q, _ = r.try_begin(req('walk', {'m': 0.5}))
    res = r.run(q)
    assert not res['ok'] and res['safety'].startswith('shield') and res['walked_m'] == 0.2


def test_motion_block_refuses_and_never_arms():
    r, b, c, _ = make()
    b.block = 'estop_latched'
    q, _ = r.try_begin(req('turn', {'rad': 0.5}))
    res = r.run(q)
    assert not res['ok'] and res['reason'] == 'blocked: estop_latched' and b.calls == []


def test_lease_refusal():
    r, b, c, _ = make()
    b.arm_why = 'guardian is bound to another MOSAIC process'
    q, _ = r.try_begin(req('turn', {'rad': 0.5}))
    res = r.run(q)
    assert res['reason'].startswith('lease: guardian is bound') and ('start', 'turn') not in b.calls


def test_hold_keeps_lease_and_ends_ok():
    r, b, c, _ = make()
    q, _ = r.try_begin(req('hold', {'s': 3}))
    orig = b.beat
    b.beat = lambda: (r.heartbeat.beat(c(), 'S'), orig())
    res = r.run(q)
    assert res['ok'] and res['held_s'] >= 3
    assert b.calls == [('arm', 'hold'), ('begin', 'hold'), ('release', 'hold')]


def test_deadline_cancels():
    r, b, c, _ = make()
    b.dur = 100.0
    q, _ = r.try_begin(req('turn', {'rad': 0.5}, deadline_s=2))
    b.beat = lambda: r.heartbeat.beat(c(), 'S')
    res = r.run(q)
    assert not res['ok'] and res['reason'].startswith('autolab: deadline')


def test_nav_goal_disabled_by_default():
    r, b, c, _ = make()
    _, rej = r.try_begin(req('nav_goal', {'x': 0.5, 'y': 0, 'yaw': 0}))
    assert rej['reason'] == 'rejected: nav_goal_disabled'


def test_backend_exception_releases():
    r, b, c, _ = make()

    def boom(kind, args):
        raise RuntimeError('x')
    b.start = boom
    q, _ = r.try_begin(req('turn', {'rad': 0.5}))
    res = r.run(q)
    assert not res['ok'] and 'backend error' in res['reason'] and b.calls[-1][0] == 'release'


def test_shutdown_flag_cancels():
    r, b, c, _ = make()
    b.dur = 100.0
    q, _ = r.try_begin(req('turn', {'rad': 0.5}))
    b.beat = lambda: (r.heartbeat.beat(c(), 'S'), c.t > 101 and r.stopping.set())
    res = r.run(q)
    assert res['reason'].startswith('autolab: shutdown')
    _, rej = r.try_begin(req('turn', {'rad': 0.5}, rid='after'))
    assert rej['reason'] == 'rejected: shutting_down'


def test_threads_one_at_a_time():
    r, b, c, _ = make()
    results = []
    barrier = threading.Barrier(8)

    def go(i):
        barrier.wait()
        results.append(r.try_begin(req('turn', {'rad': 0.5}, rid=f'r{i}')))
    ts = [threading.Thread(target=go, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sum(1 for q, rej in results if q is not None) == 1


def test_no_origin_refuses_translating_allows_in_place():
    c = Clock()
    b = FakeBackend(c)
    r = pl.Runner(backend=b, odom_pose=lambda: (0.0, 0.0, 0.0), clock=c, sleep=c.sleep)
    r.heartbeat.beat(c(), 'S')
    for kind, args in (('walk', {'m': 0.5}), ('backup', {'m': 0.2})):
        _, rej = r.try_begin(req(kind, args))
        assert rej['reason'] == 'rejected: geofence: no origin'
    r.nav_goal_enabled = True
    _, rej = r.try_begin(req('nav_goal', {'x': 0.1, 'y': 0, 'yaw': 0}))
    assert rej['reason'] == 'rejected: geofence: no origin'
    for kind, args in (('turn', {'rad': 0.5}), ('stand', {}), ('sit', {}), ('hold', {'s': 1})):
        q, rej = r.try_begin(req(kind, args, rid=kind))
        assert rej is None, rej
        r.active = None


def test_discontinuity_refuses_until_new_origin():
    r, b, c, h = make()
    r.geofence.mark_discontinuity('odom jumped 0.80 m')
    _, rej = r.try_begin(req('walk', {'m': 0.5}))
    assert rej['reason'] == 'rejected: geofence: odom discontinuity'
    q, rej = r.try_begin(req('turn', {'rad': 0.5}, rid='t'))
    assert rej is None
    r.active = None
    r.geofence.set_origin(0.0, 0.0, r.geofence.session)   # runner resume republishes the same session
    _, rej = r.try_begin(req('walk', {'m': 0.5}, rid='w2'))
    assert rej['reason'] == 'rejected: geofence: odom discontinuity'
    r.geofence.set_origin(0.0, 0.0, 'S2')                   # only a new session starts clean
    q, rej = r.try_begin(req('walk', {'m': 0.5}, rid='w3'))
    assert rej is None


def test_other_session_heartbeat_does_not_keep_motion_alive():
    r, b, c, _ = make()
    b.dur = 10.0
    q, _ = r.try_begin(req('walk', {'m': 0.5}))
    b.beat = lambda: r.heartbeat.beat(c(), 'OTHER')
    res = r.run(q)
    assert res['reason'].startswith('autolab: heartbeat lost') and r.heartbeat.ignored > 0


def test_posture_unsafe_aborts_watched_kind():
    r, b, c, _ = make()
    b.dur = 10.0
    q, _ = r.try_begin(req('walk', {'m': 0.5}))
    phases = []

    def beat():
        r.heartbeat.beat(c(), 'S')
        phases.append(r.phase)
        if c.t > 101.0:
            b.posture = 'POSTURE_UNKNOWN'
    b.beat = beat
    res = r.run(q)
    assert not res['ok'] and res['safety'] == 'posture_unsafe: POSTURE_UNKNOWN'
    assert b.handle.cancelled == 'posture_unsafe: POSTURE_UNKNOWN'
    assert ('begin', 'walk') in b.calls and 'running' in phases
