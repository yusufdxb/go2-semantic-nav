"""The real motion backend: the installed MOSAIC Go2Robot and its guardian lease, unmodified.

Wiring mirrors mosaic_node's tool-agent setup (mosaic_ros/system_runtime.py, cand/1207
a93bdec05, lines 262-358) minus everything language-, perception- and Nav2-related:
  - Supervision(node, SupervisionConfig(required=True))       mosaic_ros/supervision.py
  - make_go2_robot(node, cfg, per=None, speak=False)          adapters/go2_primitives.py:416
  - sup.logic.renewal_check = go2_renewal_check(robot, ...)    system_runtime.py:352-357
  - sup.logic.stopped_check = robot.motions_settled           system_runtime.py:358
and the lease protocol of SupervisedSkill (agent_runtime.py:209-358): authority gate, arm,
poll with beats, cancel with 'supervision: <why>' on a supervision problem, release only via
release_when_settled. Nothing here publishes a velocity; Go2Robot does, on its qualified loop.
"""

from __future__ import annotations

import threading
from typing import Optional

# SupervisedSkill leaves the posture guard off for MotionClass NONE and POSTURE
# (agent_runtime.POSTURE_UNWATCHED): sit and stand. Every other kind is locomotion, or (hold)
# standing still under a locomotion lease, and is watched.
POSTURE_UNWATCHED_KINDS = ('sit', 'stand')
POSTURE_TOPIC = '/mosaic/posture'


def _dry(v) -> Optional[bool]:
    return {'true': True, 'false': False}.get(str(v).strip().lower())


class MosaicBackend:
    def __init__(self, node, expect_dry_run='any', turn_fallback: bool = False,
                 cancel_confirm_s: float = 2.0) -> None:
        # imported here: the MOSAIC install is a runtime dependency (overlay underneath)
        from mosaic_ros.adapters.go2_primitives import make_go2_robot
        from mosaic_ros.adapters.go2_primitives_logic import Go2Config
        from mosaic_ros.agent_runtime import (POSTURE_ABORT_GRACE_S, POSTURE_CANCEL_CONFIRM_S,
                                              PostureCache, beating, install_posture_guard,
                                              release_when_settled)
        from std_msgs.msg import String
        from mosaic_ros.lease_renewal import RenewalConfig, go2_renewal_check
        from mosaic_ros.supervision import Supervision
        from mosaic_ros.supervision_logic import SupervisionConfig

        self._release_when_settled = release_when_settled
        self._beating = beating
        # release_when_settled and shutdown never overlap (both end the lease)
        self._end_lock = threading.Lock()
        self._posture_confirm_s = POSTURE_CANCEL_CONFIRM_S
        self.cancel_confirm_s = float(cancel_confirm_s)
        self.turn_fallback = bool(turn_fallback)
        log = node.get_logger()
        self.sup = Supervision(node, SupervisionConfig(required=True))
        # mosaic_node's defaults (mosaic_node.py:728-830) and the MOSAIC launch's
        # grounded_scan values: LiDAR obstacle stop on, wall stop on, no person detector
        # (none runs here), motion-authority attestation required.
        cfg = Go2Config(walk_vx=0.5, walk_fast=False, turn_fallback=self.turn_fallback,
                        step_first=False, clearance_m=0.6, obstacle_stop=True,
                        obstacle_clearance_m=None, wall_stop=True, wall_stop_m=0.66,
                        expect_dry_run=_dry(expect_dry_run), require_motion_authority=True,
                        person_detector=False)
        self.robot = make_go2_robot(node, cfg, per=None, speak=False)
        self.sup.logic.renewal_check = go2_renewal_check(
            self.robot, self.sup.cfg.liveness_s,
            RenewalConfig(runner_beat_s=None, scan_max_age_s=1.0, posture_max_age_s=1.0))
        self.sup.logic.stopped_check = self.robot.motions_settled
        self.sup.logic.on_renewal_withheld = lambda why: log.warning(f'lease withheld: {why}')
        # the posture guard, wired as mosaic_node.py:1368-1369 and :1450 do (grace 0.5 s,
        # mosaic_node's posture.abort_grace_s default)
        self.posture = PostureCache()
        self.guard = install_posture_guard(self.sup, self.posture, POSTURE_ABORT_GRACE_S)
        node.create_subscription(String, POSTURE_TOPIC, lambda m: self.posture.on_msg(m.data), 10)
        log.info('MosaicBackend: Go2Robot + Supervision constructed (no mosaic_node)')

    # -- Backend protocol --

    def motion_block(self) -> Optional[str]:
        r = self.robot
        with r.lock:
            why = r._safety_stop_reason()
        return why or r.authority_violation()

    def arm(self, req_id: str, kind: str) -> Optional[str]:
        return self.sup.arm(f'autolab-{req_id}', f'autolab_{kind}')

    def begin(self, kind: str) -> None:
        if kind not in POSTURE_UNWATCHED_KINDS:
            self.guard.begin()

    def posture_problem(self, kind: str) -> Optional[str]:
        if kind in POSTURE_UNWATCHED_KINDS:
            return None
        return self.guard.check()

    def start(self, kind: str, args: dict):
        # SupervisedSkill.start: a start can block (_await_posture up to posture_wait_s, the
        # scan prechecks); the lease is beaten meanwhile, only while the robot is measured
        # stopped and the supervision check is clear (START_BEAT_MAX_S bound)
        with self._beating(self.sup, only_while=self.robot.motions_settled):
            return self._start(kind, args)

    def _start(self, kind: str, args: dict):
        r = self.robot
        if kind == 'turn':
            # fallback False: the plain closed-loop cmd_rotate turn, no step-out walk inside it
            return r.start_turn(args['rad'], fallback=self.turn_fallback)
        if kind == 'walk':
            return r.start_walk(args['m'])
        if kind == 'backup':
            return r.start_backup(args['m'])
        if kind == 'stand':
            return r.start_stand()
        if kind == 'sit':
            return r.start_sit()
        if kind == 'nav_goal':
            raise RuntimeError('nav_goal: no qualified Nav2 path is wired in autolab_safety')
        raise ValueError(kind)

    def beat(self) -> None:
        self.sup.beat()

    def supervision_problem(self) -> Optional[str]:
        return self.sup.check()

    def safety_stop(self, since: float) -> Optional[str]:
        r = self.robot
        with r.lock:
            return r._safety_stop_reason(since=since)

    def release(self, handle, kind: str) -> None:
        settled = None if handle is None else getattr(handle, 'settled', None)
        confirm = self._posture_confirm_s if kind in ('sit', 'stand') else self.cancel_confirm_s
        with self._end_lock:
            self._release_when_settled(self.sup, settled, f'autolab_{kind}', confirm)

    def bridge_flags(self) -> dict:
        r = self.robot
        with r.lock:
            b, bt, est = dict(r.bridge or {}), r.bridge_t, bool(r.estop_value)
        now = r.clock()
        return {'age_s': None if bt is None else round(now - bt, 2),
                'estop_topic': est,
                **{k: b.get(k) for k in ('estopped', 'estop_latched', 'start_latched',
                                         'rearm_required', 'inhibited', 'inhibit_reason',
                                         'first_motion_hold', 'dry_run', 'shield_estopped')}}

    def shutdown(self) -> None:
        with self._end_lock:
            self._shutdown()

    def _shutdown(self) -> None:
        try:
            self.robot.shutdown_stop()  # zero + e-stop latch if moving; never sits
        finally:
            self.sup.release()
