"""A trotting gait for the four-legged robot (real physics, no shortcuts).

Each leg: shoulder abduction (roll), shoulder rotation (pitch) and elbow (pitch).
Leg geometry from the robot's model file (R2027a), in the leg's own frame where +y is up
and +z is backward:
  shoulder -> elbow   ( y -0.319729, z +0.182338 )   0.368 m
  elbow    -> foot    ( y -0.271321, z -0.225038 )   0.353 m (foot ball centre)
With every joint at 0 the foot is 0.591 m below the shoulder and 4 cm forward.
A trot moves diagonal pairs together: front-left + rear-right, then front-right + rear-left.
"""
import math

LEGS = ('front left', 'front right', 'rear left', 'rear right')
U_Y, U_Z = -0.319729, 0.182338
L_Y, L_Z = -0.271321, -0.225038
LU, LL = math.hypot(U_Y, U_Z), math.hypot(L_Y, L_Z)
AU, AL = math.atan2(U_Z, U_Y), math.atan2(L_Z, L_Y)
D0 = (AL - AU) % (2 * math.pi)            # knee angle between the links at zero pose (~69 deg)
Z0 = U_Z + L_Z                            # foot's fore/aft offset at zero pose (-0.043 m)
ABD = {'front left': -0.1, 'front right': 0.1, 'rear left': -0.1, 'rear right': 0.1}   # stance splay
PHASE = {'front left': 0.0, 'rear right': 0.0, 'front right': 0.5, 'rear left': 0.5}


def ik(y, z):
    """Foot centre (y up, z back, metres from the shoulder pitch axis) -> (shoulder, elbow) angles."""
    d = min(math.hypot(y, z), LU + LL - 1e-4)
    c = (d * d - LU * LU - LL * LL) / (2 * LU * LL)
    delta = math.acos(max(-1.0, min(1.0, c)))                 # 0..pi, same branch as the zero pose
    q2 = delta - D0
    q1 = math.atan2(z, y) - AU - math.atan2(LL * math.sin(delta), LU + LL * math.cos(delta))
    q1 = math.atan2(math.sin(q1), math.cos(q1))
    return q1, q2


class Gait:
    def __init__(self, robot, height=0.53, period=0.6, lift=0.075):
        self.r = robot
        self.h, self.T, self.lift = height, period, lift
        self.m = {}
        for leg in LEGS:
            for j in ('shoulder abduction', 'shoulder rotation', 'elbow'):
                self.m[(leg, j)] = robot.getDevice(f'{leg} {j} motor')
        self.phase = 0.0
        self.fwd = 0.0      # stride, metres per step (+ = forward)
        self.turn = 0.0     # differential stride (+ = turn left)
        self.h_target = height
        self.splay = 1.0                   # how far the feet are set out to the sides
        self.splay_target = 1.0

    def set_style(self, style):
        """normal / crouch (body low, to fit under things) / high_step (lift feet high, to step over things)."""
        if style == 'crouch':
            self.h_target, self.lift, self.T, self.splay_target = 0.40, 0.06, 0.6, 1.0
        elif style == 'high_step':                         # wider, slower, higher steps: steadier over things
            self.h_target, self.lift, self.T, self.splay_target = 0.55, 0.15, 0.9, 1.7
        else:
            self.h_target, self.lift, self.T, self.splay_target = 0.53, 0.075, 0.6, 1.0

    def _set_leg(self, leg, y, z, lat=0.0):
        """lat: sideways foot offset in metres (+ = toward the robot's left)."""
        q1, q2 = ik(y, z)
        abd = ABD[leg] * self.splay - math.asin(max(-0.5, min(0.5, lat / max(0.3, -y))))   # + abduction swings the foot right
        self.m[(leg, 'shoulder abduction')].setPosition(abd)
        self.m[(leg, 'shoulder rotation')].setPosition(q1)
        self.m[(leg, 'elbow')].setPosition(q2)

    def stance(self, h=None):
        for leg in LEGS:
            self._set_leg(leg, -(h or self.h), Z0)

    def update(self, dt, moving=True):
        """Advance the trot by dt seconds and command all 12 motors."""
        if abs(self.splay - self.splay_target) > 1e-3:    # widen / narrow the stance smoothly
            st = 1.2 * dt
            self.splay += max(-st, min(st, self.splay_target - self.splay))
        if abs(self.h - self.h_target) > 1e-4:            # bend down / stand up smoothly
            step = 0.35 * dt
            self.h += max(-step, min(step, self.h_target - self.h))
        if moving:
            self.phase = (self.phase + dt / self.T) % 1.0
        for leg in LEGS:
            left, front = 'left' in leg, 'front' in leg
            # turning: front feet sweep one way and rear feet the other, plus a little left/right stride difference
            stride = self.fwd + 0.4 * (-self.turn if left else self.turn)
            side = -self.turn if front else self.turn
            p = (self.phase + PHASE[leg]) % 1.0
            if not moving or (abs(self.fwd) < 1e-4 and abs(self.turn) < 1e-4):
                self._set_leg(leg, -self.h, Z0)
                continue
            if p < 0.5:                                   # stance: foot slides along the ground
                s = p / 0.5
                z = Z0 - stride / 2 + stride * s
                lat = -side / 2 + side * s
                y = -self.h
            else:                                         # swing: lift and bring the foot back to the start
                s = (p - 0.5) / 0.5
                e = 0.5 - 0.5 * math.cos(math.pi * s)
                z = Z0 + stride / 2 - stride * e
                lat = side / 2 - side * e
                y = -self.h + self.lift * math.sin(math.pi * s)
            self._set_leg(leg, y, z, lat)
