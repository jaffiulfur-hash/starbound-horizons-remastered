"""The articulated explorer (gfx/humanoid.py) and the surface gravity layer (sim/surface/body.py)."""

from __future__ import annotations

import math

import pytest

from starbound_remastered.gfx import humanoid as H
from starbound_remastered.gfx import mathx
from starbound_remastered.sim.surface.body import (
    G_UNITS,
    JUMP_SPEED,
    Body,
    Jumped,
    Landed,
    LeftGround,
)

DT = 1 / 60


def _origin(m: mathx.Mat4) -> tuple[float, float, float]:
    return (m[12], m[13], m[14])


def _dist(a, b) -> float:  # type: ignore[no-untyped-def]
    return math.dist(a, b)


# Skeleton -----------------------------------------------------------------------------------------------
def test_every_part_builds_a_valid_mesh():
    for name in H.PARTS:
        mesh = H.build_part(name)
        assert mesh.vertex_count > 0
        assert len(mesh.indices) % 3 == 0
        assert max(mesh.indices) < mesh.vertex_count


def test_rest_pose_stands_on_the_ground_at_human_height():
    pose = H.rest_pose()
    assert {name for name, _ in pose.parts} == set(H.PARTS)
    for sole in pose.feet:
        assert abs(sole[1]) < 0.05  # both feet on flat ground
    assert 3.5 < pose.head[1] < 4.0  # helmet centre; its top is about 4 units up
    left, right = pose.feet
    assert left[2] < 0 < right[2]  # left foot on the left (-Z)


def _limb_lengths(pose: H.PoseResult) -> dict[str, float]:
    parts = dict(pose.parts)
    out = {}
    for tag in ("l", "r"):
        out[f"thigh_{tag}"] = _dist(_origin(parts[f"thigh_{tag}"]), _origin(parts[f"shin_{tag}"]))
        out[f"shin_{tag}"] = _dist(_origin(parts[f"shin_{tag}"]), _origin(parts[f"foot_{tag}"]))
        out[f"upper_{tag}"] = _dist(_origin(parts[f"upper_arm_{tag}"]), _origin(parts[f"forearm_{tag}"]))
        out[f"fore_{tag}"] = _dist(_origin(parts[f"forearm_{tag}"]), _origin(parts[f"hand_{tag}"]))
    return out


@pytest.mark.parametrize("speed", [0.0, 6.0, 20.0, 45.0])
def test_limb_lengths_never_stretch(speed):
    a = H.HumanAnimator(scale=1.0)
    expected = {"thigh": H.THIGH, "shin": H.SHIN, "upper": H.UPPER_ARM, "fore": H.FOREARM}
    for i in range(90):
        a.update(DT, (speed, 0.0), (1.0, 0.0), True, 0.0)
        if i % 10 == 0:
            for name, length in _limb_lengths(a.pose(0.5, (0, 0, 0), (0, 0), 0.0)).items():
                assert length == pytest.approx(expected[name.split("_")[0]], abs=1e-4)


def test_ik_reaches_a_target_in_range():
    roll, pitch, knee = H.solve_leg((0.3, -1.5, 0.1))
    thigh = mathx.mul(mathx.rotate_x(roll), mathx.rotate_z(pitch))
    shin = mathx.mul(thigh, mathx.mul(mathx.translate(0, -H.THIGH, 0), mathx.rotate_z(knee)))
    ankle = mathx.transform(shin, (0.0, -H.SHIN, 0.0))[:3]
    assert ankle == pytest.approx((0.3, -1.5, 0.1), abs=1e-4)
    assert knee < 0  # the knee bends forward


def test_planted_foot_does_not_skate():
    """A foot in stance stays at one world spot while the body walks over it."""
    a = H.HumanAnimator(scale=1.0)
    x = 0.0
    speed = 8.0
    for _ in range(60):
        a.update(DT, (speed, 0.0), (1.0, 0.0), True, 0.0)
        x += speed * DT
    runs: list[list[float]] = [[]]
    for _ in range(40):
        a.update(DT, (speed, 0.0), (1.0, 0.0), True, 0.0)
        x += speed * DT
        gx, lift, _, _ = a._gait(a.params(1.0), 0.0)
        if (a.cur["phase"] % 1.0) < a.cur["duty"]:  # stance (the heel may roll up; the foot stays put)
            runs[-1].append(x + gx)  # heading +X: pose x plus the body's travel
        elif runs[-1]:
            runs.append([])
    stance = max(runs, key=len)
    assert len(stance) >= 5
    assert max(stance) - min(stance) < 0.03


def test_walk_and_run_strike_the_heels_alternately():
    a = H.HumanAnimator(scale=1.0)
    strikes = []
    for _ in range(240):
        strikes += a.update(DT, (30.0, 0.0), (1.0, 0.0), True, 0.0)
    assert len(strikes) >= 6
    assert all(strikes[i] != strikes[i + 1] for i in range(len(strikes) - 1))


def test_turning_faces_the_direction_of_travel():
    a = H.HumanAnimator(scale=1.0, yaw=0.0)
    for _ in range(120):
        a.update(DT, (0.0, 20.0), (0.0, 1.0), True, 0.0)
    assert a.cur["yaw"] == pytest.approx(mathx.heading_to_yaw(math.pi / 2), abs=0.02)


def test_crouch_and_landing_lower_the_pelvis():
    a = H.HumanAnimator(scale=1.0)
    for _ in range(20):
        a.update(DT, (0.0, 0.0), (1.0, 0.0), True, 0.0)
    standing = dict(a.pose(1.0, (0, 0, 0), (0, 0), 0.0).parts)["pelvis"][13]
    a.landed(1.0)
    a.update(DT, (0.0, 0.0), (1.0, 0.0), True, 0.0)
    a.update(DT, (0.0, 0.0), (1.0, 0.0), True, 0.0)
    landed = dict(a.pose(1.0, (0, 0, 0), (0, 0), 0.0).parts)["pelvis"][13]
    assert landed < standing - 0.2


def test_feet_follow_a_slope():
    a = H.HumanAnimator(scale=1.0)
    for _ in range(10):
        a.update(DT, (0.0, 0.0), (0.0, 1.0), True, 0.0)  # facing +y on the plane
    # Ground rising to the right of the explorer... the right foot (+Z) stands higher.
    pose = a.pose(1.0, (0, 0, 0), (0.0, 0.0), 0.0, lambda x, y: -0.5 * x)
    left, right = pose.feet
    assert abs(left[1] - right[1]) > 0.1


# Gravity ------------------------------------------------------------------------------------------------
def _jump(gravity: float) -> tuple[float, float, list]:
    body = Body(gravity)
    body.place(0.0, 0.0, 0.0)
    assert body.request_jump()
    assert not body.request_jump()  # not twice
    events = []
    apex = 0.0
    t = 0.0
    for _ in range(5000):
        events += body.step(0.0, 0.0, lambda x, y: 0.0, DT)
        t += DT
        apex = max(apex, body.h)
        if any(isinstance(e, Landed) for e in events):
            break
    return apex, t, events


def test_jump_apex_scales_with_one_over_gravity():
    apex_1, time_1, events = _jump(1.0)
    assert isinstance(events[0], Jumped)
    assert isinstance(events[-1], Landed)
    assert apex_1 == pytest.approx(JUMP_SPEED ** 2 / (2 * G_UNITS), rel=0.05)
    apex_moon, time_moon, _ = _jump(0.17)
    apex_heavy, time_heavy, _ = _jump(2.0)
    assert apex_moon / apex_1 == pytest.approx(1 / 0.17, rel=0.08)
    assert apex_heavy / apex_1 == pytest.approx(0.5, rel=0.08)
    assert time_moon > 4 * time_1 and time_heavy < time_1


def test_landings_feel_heavier_on_heavy_worlds():
    *_, moon = _jump(0.17)
    *_, heavy = _jump(2.0)
    assert moon[-1].severity < heavy[-1].severity


def test_walking_follows_the_ground_and_falls_off_ledges():
    body = Body(1.0)
    body.place(0.0, 0.0, 10.0)
    slope = lambda x, y: 10.0 - x * 0.5  # noqa: E731 - gentle downhill: stays on the ground
    for i in range(1, 30):
        assert body.step(i * 1.0, 0.0, slope, DT) == []
        assert body.grounded and body.h == pytest.approx(slope(i * 1.0, 0.0))
    cliff = lambda x, y: 0.0 if x > 40 else 10.0  # noqa: E731
    body.place(39.0, 0.0, 10.0)
    events = body.step(41.0, 0.0, cliff, DT)
    assert isinstance(events[0], LeftGround) and not body.grounded
    for _ in range(200):
        events = body.step(41.0, 0.0, cliff, DT)
        if events:
            break
    assert isinstance(events[0], Landed) and body.h == 0.0


def test_a_teleport_stands_the_body_on_the_new_ground():
    body = Body(1.0)
    body.place(0.0, 0.0, 0.0)
    body.step(500.0, 0.0, lambda x, y: 25.0, DT)
    assert body.grounded and body.h == 25.0


def test_visor_shading_hand_follows_gesture_side():
    """The cutscene camera picks which hand shades the visor, so it is the one facing the camera."""
    from starbound_remastered.gfx import humanoid, mathx

    heights = {}
    for side in (1, -1):
        a = humanoid.HumanAnimator(scale=1.0)
        a.gesture_side = side
        a.cine["reach"] = 1.0
        for _ in range(120):
            a.update(1 / 60, (0.0, 0.0), (1.0, 0.0), True, 0.0)
        parts = dict(a.pose(1.0, (0.0, 0.0, 0.0), (0.0, 0.0), 0.0).parts)
        heights[side] = {tag: mathx.transform(parts[f"hand_{tag}"], (0.0, 0.0, 0.0))[1]
                         for _, tag in humanoid.SIDES}
    (right_tag, left_tag) = [tag for s, tag in sorted(humanoid.SIDES, key=lambda x: -x[0])]
    assert heights[1][right_tag] > heights[1][left_tag] + 0.3
    assert heights[-1][left_tag] > heights[-1][right_tag] + 0.3
