"""Low-level controller for the robot dog: walking, crouching, high-stepping,
jumping, tricks and looking around.

The AI decides; this turns each decision into a trotting gait (gait.py),
uses the inertial unit to turn the right amount, and uses the depth camera to
stop before walking into anything that wouldn't fit the dog's current posture.
"""
import base64
import math

import cv2
import numpy as np

from gait import Gait, LEGS, ik, Z0, ABD

TS = 16
VIEWS = {'front': 'camera wide', 'left': 'left flank camera', 'right': 'right flank camera', 'back': 'rear camera'}
SIT = {'front left': (-0.20, -0.40, -0.19), 'front right': (0.20, -0.40, -0.19),
       'rear left': (-0.40, -0.90, 1.18), 'rear right': (0.40, -0.90, 1.18)}
PAW = {'front left': (-0.20, -0.30, 0.05), 'front right': (0.20, -0.40, -0.19),       # from Webots' own demo for this robot
       'rear left': (-0.40, -0.90, 1.18), 'rear right': (0.49, -0.90, 0.80)}
LIE = {'front left': (-0.40, -0.99, 1.59), 'front right': (0.40, -0.99, 1.59),
       'rear left': (-0.40, -0.99, 1.59), 'rear right': (0.40, -0.99, 1.59)}
# Which heights (m above the floor) count as "in the way" for each posture.
JUMP_H, JUMP_Z, JUMP_T = 0.64, 0.0, 0.22
BAND = {'normal': (0.05, 0.82), 'crouch': (0.05, 0.56), 'high_step': (0.13, 0.82)}


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Dog:
    def __init__(self, robot):
        self.r = robot
        self.gps = robot.getDevice('gps')
        self.gps.enable(TS)
        self.imu = robot.getDevice('inertial unit')
        self.imu.enable(TS)
        self.depth = robot.getDevice('depth')
        self.depth.enable(32)
        self.cams = {}
        for view, name in VIEWS.items():
            c = robot.getDevice(name)
            c.enable(64)
            self.cams[view] = c
        self.g = Gait(robot)
        self.pose_name = 'standing'        # standing / sitting / lying
        self.style = 'normal'
        self.odo = 0.0                     # metres walked so far
        self.duck_until = 0.0              # stay crouched until the odometer passes this
        self.notice = ''
        # depth camera height above the body's reference point, from the robot model:
        # front extension slot 0.1118 m up + camera mount 0.03 m up
        self.cam_off = 0.1418
        self.step()
        for i in range(60):                # rise smoothly into the standing pose
            self.g.stance(0.59 - (0.59 - self.g.h) * (i + 1) / 60)
            self.step()

    # ---------- basics ----------
    def step(self, n=1):
        for _ in range(n):
            if self.r.step(TS) == -1:
                raise SystemExit

    def t(self):
        return self.r.getTime()

    def hold(self, seconds):
        for _ in range(max(1, int(seconds * 1000 / TS))):
            if self.pose_name == 'standing':
                self.g.update(TS / 1000, moving=False)
            self.step()

    def pose(self):
        x, y, _ = self.gps.getValues()
        return x, y, self.imu.getRollPitchYaw()[2]

    def body_z(self):
        return self.gps.getValues()[2]

    # ---------- senses ----------
    @np.errstate(invalid='ignore')                                       # pixels with nothing in range are infinite
    def clearance(self, style=None, half_width=0.3):
        """Nearest thing in the way (m) for a posture: straight ahead within the dog's
        width, ahead-left and ahead-right. Also says if there is something low to step
        over or something high enough to duck under."""
        style = style or self.style
        d = np.array(self.depth.getRangeImageArray(), float)            # rows x cols
        h, w = d.shape
        f = (w / 2) / math.tan(self.depth.getFov() / 2)
        pitch, cam_h = self._floor_fit(d, f)
        rows = (np.arange(h) - h / 2)[:, None] / f
        cols = (np.arange(w) - w / 2)[None, :] / f
        z_c = -d * rows
        rel = -d * math.sin(pitch) + z_c * math.cos(pitch)                # height relative to the camera
        fwd = d * math.cos(pitch) + z_c * math.sin(pitch)
        side = d * cols
        above = rel + cam_h                                              # height above the floor
        valid = np.isfinite(d) & (d < 5.9) & (fwd > 0.35)                # ignore the dog's own nose
        lo, hi = BAND[style]
        solid = valid & (above > lo) & (above < hi)
        rng = np.hypot(fwd, side)
        lane = np.abs(side) < half_width

        def near(mask, values):
            m = solid & mask
            return round(float(values[m].min()), 1) if m.any() else 6.0
        # "low to step over" only if the whole object is low: check the tallest point near it
        low = np.zeros_like(valid)
        cand = valid & lane & (above > 0.04) & (above < 0.13) & (fwd < 2.0)
        if cand.any():
            near_pts = valid & (above > 0.04) & (fwd < 2.3) & (np.abs(side) < half_width + 0.3)
            gi = np.clip((fwd[near_pts] / 0.1).astype(int), 0, 25)
            gj = np.clip(((side[near_pts] + 0.9) / 0.1).astype(int), 0, 18)
            tall = np.zeros((26, 19))
            np.maximum.at(tall, (gi, gj), above[near_pts])
            ci = np.clip((fwd / 0.1).astype(int), 0, 25)
            cj = np.clip(((side + 0.9) / 0.1).astype(int), 0, 18)
            pad = np.maximum.reduce([np.roll(np.roll(tall, a, 0), b, 1) for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2)])
            low = cand & (pad[ci, cj] < 0.13)
        # "something to duck under" only if there's open space beneath it (a table, not a tall box):
        # a few pixels lower in the image we must see something much further away and low down
        below_f = np.full_like(fwd, np.nan)
        below_h = np.full_like(above, np.nan)
        below_f[:-3], below_h[:-3] = fwd[3:], above[3:]
        open_beneath = (below_f > fwd + 0.2) & (below_h < 0.3)
        over = valid & lane & (above > 0.56) & (above < 0.82) & (fwd < 2.5) & open_beneath
        if over.sum() < 20 or np.count_nonzero(over.any(axis=0)) < 6:   # a few edge pixels of a box don't count
            over = np.zeros_like(over)
        return {'ahead': near(lane, fwd), 'left': near(side < -half_width, rng),
                'right': near(side > half_width, rng),
                'low_obstacle': round(float(fwd[low].min()), 1) if low.any() else None,
                'overhead': round(float(fwd[over].min()), 1) if over.any() else None,
                'overhead_far': round(float(fwd[over].max()), 2) if over.any() else None}

    def _floor_fit(self, d, f):
        """Camera tilt and height, measured from the floor it can see (robust to body pitch)."""
        h, w = d.shape
        rows = np.arange(int(h * 0.55), int(h * 0.88))                  # below the horizon, above the nose
        block = d[rows, int(w * 0.35):int(w * 0.65)]
        dv = np.array([np.median(r[np.isfinite(r)]) if np.isfinite(r).any() else np.nan for r in block])
        rr = (rows - h / 2) / f
        best = None
        for p in np.arange(0.15, 0.46, 0.003):
            hs = dv * (np.sin(p) + rr * np.cos(p))
            ok = np.isfinite(hs) & (dv > 0.3)
            if ok.sum() < 8:
                continue
            med = float(np.median(hs[ok]))
            spread = float(np.median(np.abs(hs[ok] - med)))
            if best is None or spread < best[0]:
                best = (spread, float(p), med)
        if best and best[0] < 0.01 and 0.3 < best[2] < 0.9:
            self.cal = (best[1], best[2])                               # floor in view: trust it
            self.cal_z = self.body_z()
        if getattr(self, 'cal', None):
            p, hc = self.cal
            return p, hc + (self.body_z() - getattr(self, 'cal_z', self.body_z()))
        return 0.3, self.body_z() + self.cam_off

    def look(self, view='front', width=768):
        c = self.cams[view]
        for _ in range(5):                                               # let the camera refresh
            self.hold(0.03)
        img = np.frombuffer(c.getImage(), np.uint8).reshape((c.getHeight(), c.getWidth(), 4))[:, :, :3]
        if view == 'front':
            img = img[:int(img.shape[0] * 0.9)]                          # crop the dog's own nose
        small = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.standard_b64encode(buf.tobytes()).decode('ascii'), img

    # ---------- whole-body poses ----------
    def _pose_to(self, target, seconds):
        """Blend all 12 joints to a pose (None = standing at the gait's height)."""
        start = {k: m.getTargetPosition() for k, m in self.g.m.items()}
        goal = {}
        for leg in LEGS:
            if target is None:
                q1, q2 = ik(-self.g.h, Z0)
                a = ABD[leg]
            else:
                a, q1, q2 = target[leg]
            goal[(leg, 'shoulder abduction')], goal[(leg, 'shoulder rotation')], goal[(leg, 'elbow')] = a, q1, q2
        n = max(1, int(seconds * 1000 / TS))
        for i in range(n):
            u = (i + 1) / n
            u = u * u * (3 - 2 * u)
            for k, m in self.g.m.items():
                m.setPosition(start[k] + (goal[k] - start[k]) * u)
            self.step()

    def stand(self):
        if self.pose_name != 'standing':
            self._pose_to(None, 1.6)
            self.pose_name = 'standing'

    def sit(self):
        if self.under_something():
            self.notice = 'No headroom here: move out from under it first.'
            return 0
        if self.pose_name != 'sitting':
            self.stand() if self.pose_name == 'lying' else None
            self._pose_to(SIT, 1.6)
            self.pose_name = 'sitting'

    def lie_down(self):
        if self.under_something():
            self.notice = 'No headroom here: move out from under it first.'
            return 0
        if self.pose_name != 'lying':
            self._pose_to(LIE, 1.8)
            self.pose_name = 'lying'

    def give_paw(self, seconds=3.5):
        if self.under_something():
            self.notice = 'No headroom here: move out from under it first.'
            return 0
        self.sit()
        self._pose_to(PAW, 1.5)
        m_rot, m_elb = self.g.m[('front right', 'shoulder rotation')], self.g.m[('front right', 'elbow')]
        t0 = self.t()
        while self.t() - t0 < seconds:
            s = math.sin(2.5 * (self.t() - t0))
            m_rot.setPosition(0.2 * s + 0.6)
            m_elb.setPosition(0.4 * s)
            self.step()
        self._pose_to(SIT, 1.5)
        self.pose_name = 'sitting'

    def jump(self):
        if self.under_something():
            self.notice = 'No headroom here: move out from under it first.'
            return 0
        """Crouch, then push all four legs straight as fast as the motors allow.
        Returns how many centimetres the body rose above its normal standing height."""
        self.set_style('normal')
        self.stand()
        self.hold(0.3)
        stand_z = self.body_z()
        self.g.h_target = self.g.h = 0.40
        self._pose_to(None, 0.35)                                        # wind up
        self.g.h = JUMP_H                                                # explode
        for leg in LEGS:
            q1, q2 = ik(-JUMP_H, Z0 + JUMP_Z)
            self.g.m[(leg, 'shoulder abduction')].setPosition(ABD[leg])
            self.g.m[(leg, 'shoulder rotation')].setPosition(q1)
            self.g.m[(leg, 'elbow')].setPosition(q2)
        peak = stand_z
        for _ in range(int(JUMP_T * 1000 / TS)):
            self.step()
            peak = max(peak, self.body_z())
        self.g.h = self.g.h_target = 0.47                                # land soft, knees bent
        self._pose_to(None, 0.15)
        self.hold(0.4)
        self.g.h = self.g.h_target = 0.53
        self._pose_to(None, 0.5)
        self.hold(0.5)
        return round(100 * (peak - stand_z))

    # ---------- moving ----------
    def under_something(self):
        return self.style == 'crouch' and self.odo < self.duck_until

    def set_style(self, style):
        """Change posture (normal / crouch / high_step) and wait for the body to settle."""
        if style not in BAND:
            style = 'normal'
        if style != 'crouch' and self.under_something():
            self.notice = f'Stayed crouched: something is still above you for about {self.duck_until - self.odo:.1f} m more.'
            style = 'crouch'
        self.stand()
        if style != self.style:
            self.style = style
            self.g.set_style(style)
            for _ in range(int(0.9 * 1000 / TS)):
                self.g.update(TS / 1000, moving=False)
                self.step()

    def turn(self, degrees, timeout=20.0):
        self.stand()                                                     # keeps the current posture
        target = wrap(self.pose()[2] + math.radians(degrees))
        t_end = self.t() + timeout
        while self.t() < t_end:
            err = wrap(target - self.pose()[2])
            if abs(err) < math.radians(3):
                break
            self.g.fwd = 0.0
            self.g.turn = math.copysign(min(0.09, max(0.035, 0.12 * abs(err))), err)
            self.g.update(TS / 1000)
            self.step()
        self.g.fwd = self.g.turn = 0.0
        self.hold(0.6)
        start_yaw = target - math.radians(degrees)
        return round(math.degrees(wrap(self.pose()[2] - start_yaw)))

    def walk(self, meters, style='normal', stop_at=0.5, timeout=60.0):
        """Trot forward `meters` in a posture, holding the heading. Stops if something
        that wouldn't fit this posture is closer than stop_at."""
        self.set_style(style)
        x0, y0, heading = self.pose()
        t_end = self.t() + timeout
        moved, blocked, n = 0.0, False, 0
        fast = {'normal': 0.13, 'crouch': 0.09, 'high_step': 0.07}[self.style]
        while self.t() < t_end:
            x, y, yaw = self.pose()
            moved = math.hypot(x - x0, y - y0)
            if moved >= meters - 0.03:
                break
            if n % 4 == 0:
                c = self.clearance()
                if c['overhead_far'] is not None and self.style == 'crouch':
                    # the camera is at the nose: the dog's back end is ~1.0 m behind it
                    self.duck_until = max(self.duck_until, self.odo + moved + c['overhead_far'] + 1.1)
                if c['ahead'] < stop_at:
                    blocked = True
                    break
            n += 1
            self.g.fwd = fast if meters - moved > 0.25 else 0.07
            self.g.turn = max(-0.05, min(0.05, 1.0 * wrap(heading - yaw)))     # hold the heading firmly
            self.g.update(TS / 1000)
            self.step()
        self.g.fwd = self.g.turn = 0.0
        self.odo += moved
        self.hold(0.6)
        return round(moved, 2), blocked
