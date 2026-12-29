"""`CorrectionAdapter` / `CorrectionClient`: the correction block out, the plan back (no ZMQ traffic)."""

import numpy as np
import pytest

pytest.importorskip("msgpack_numpy")
pytest.importorskip("cv2")
pytest.importorskip("draccus")

from bmh.dagger.correction_link import (  # noqa: E402
    CORRECTION_KEY,
    Chunk,
    CorrectionAdapter,
    CorrectionClient,
    groups_to_joints,
    joints_to_groups,
)
from bmh.scripts.bmh_policy_client import BiSoBimanualAdapter  # noqa: E402
from tests.bmh.test_policy_client_adapter import _fake_obs  # noqa: E402
from tests.bmh.test_policy_client_layout import BMH_101_16_NAMES  # noqa: E402

CONTROLLED_GROUPS = {"left_single_arm", "left_gripper", "right_single_arm", "right_gripper"}
HORIZON = 6


class _FakePolicyClient:
    """A `PolicyClient` stand-in: records what was sent, answers a fixed chunk and `info`."""

    def __init__(self, groups, info: dict):
        self.groups = groups
        self.info = info
        self.calls: list[tuple[str, dict]] = []
        self.closed = False

    def _chunk(self) -> dict:
        return {
            g.key: np.arange(HORIZON * len(g.names), dtype=np.float32).reshape(1, HORIZON, len(g.names))
            for g in self.groups
        }

    def get_action(self, observation, options=None):
        self.calls.append(("get_action", {"observation": observation, "options": options}))
        return self._chunk(), dict(self.info)

    def call_endpoint(self, endpoint, data=None, requires_input=True):
        self.calls.append((endpoint, data))
        return [self._chunk(), dict(self.info)]

    def close(self) -> None:
        self.closed = True


def _rig(info: dict | None = None) -> tuple[CorrectionAdapter, _FakePolicyClient]:
    adapter = CorrectionAdapter(None, jpeg_quality=80, joint_names=list(BMH_101_16_NAMES))
    fake = _FakePolicyClient(adapter.groups, info if info is not None else {})
    adapter.policy = CorrectionClient(fake)
    return adapter, fake


def _block() -> dict:
    offset = dict.fromkeys(BMH_101_16_NAMES, 0.0)
    offset["left_shoulder_pan.pos"] = 0.35
    return {
        "v": 1,
        "attempt_id": "5e5510a1-2",
        "mode": "practice",
        "tick": 37,
        "seq": 11,
        "target": {"left_shoulder_pan.pos": 0.5},
        "offset": offset,
        "last_action": {name: float(i) for i, name in enumerate(BMH_101_16_NAMES)},
    }


def test_the_block_is_popped_and_sent_in_group_form():
    adapter, fake = _rig()
    obs = _fake_obs()
    obs[CORRECTION_KEY] = _block()
    adapter.get_action(obs)
    assert CORRECTION_KEY not in obs
    ((endpoint, data),) = fake.calls
    assert endpoint == "get_action"
    assert set(data) == {"observation", "options", "correction"}
    block = data["correction"]
    assert (block["attempt_id"], block["mode"], block["tick"], block["seq"]) == (
        "5e5510a1-2",
        "practice",
        37,
        11,
    )
    for key in ("target", "offset", "last_action"):
        assert set(block[key]) == CONTROLLED_GROUPS  # the head is never reported
    assert block["target"]["left_single_arm"] == [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert block["offset"]["left_single_arm"][0] == 0.35
    assert block["last_action"]["right_gripper"] == [15.0]  # column 15


def test_without_a_block_the_request_is_the_plain_one():
    adapter, fake = _rig()
    adapter.get_action(_fake_obs())
    ((endpoint, data),) = fake.calls
    assert endpoint == "get_action" and "correction" not in data["observation"]


def test_the_chunk_equals_the_base_adapters_and_carries_info():
    info = {
        "correction": {
            "v": 1,
            "seq": 12,
            "state": "ready",
            "points": [
                {
                    "left_single_arm": [0.5, -0.4, 0, 0, 0, 0],
                    "left_gripper": [0.0],
                    "right_single_arm": [0] * 6,
                    "right_gripper": [1.5],
                },
                {
                    "left_single_arm": [0.5, -0.75, 0, 0, 0, 0],
                    "left_gripper": [0.0],
                    "right_single_arm": [0] * 6,
                    "right_gripper": [2.0],
                },
            ],
        },
        "other": 1,
    }
    adapter, fake = _rig(info)
    obs = _fake_obs()
    obs[CORRECTION_KEY] = _block()
    chunk = adapter.get_action(obs)

    base = BiSoBimanualAdapter(None, jpeg_quality=80, joint_names=list(BMH_101_16_NAMES))
    base.policy = _FakePolicyClient(base.groups, {})
    assert isinstance(chunk, Chunk) and list(chunk) == base.get_action(_fake_obs())

    points = chunk.info["correction"]["points"]
    assert chunk.info["other"] == 1 and chunk.info["correction"]["seq"] == 12
    assert points[0]["left_shoulder_lift.pos"] == -0.4 and points[1]["left_shoulder_lift.pos"] == -0.75
    assert points[1]["right_gripper.pos"] == 2.0
    assert "left_head_pan.pos" not in points[0]


def test_a_malformed_plan_is_dropped_from_info():
    info = {"correction": {"v": 1, "seq": 3, "points": [{"left_gripper": [1.0, 2.0]}]}}
    adapter, _ = _rig(info)
    chunk = adapter.get_action(_fake_obs())
    assert "correction" not in chunk.info


def test_a_plain_client_gives_a_chunk_without_info():
    adapter = CorrectionAdapter(None, jpeg_quality=80, joint_names=list(BMH_101_16_NAMES))
    adapter.policy = _FakePolicyClient(adapter.groups, {"x": 1})  # not wrapped
    chunk = adapter.get_action(_fake_obs())
    assert isinstance(chunk, Chunk) and chunk.info is None and len(chunk) == HORIZON


def test_the_client_passes_everything_else_through():
    _, fake = _rig()
    client = CorrectionClient(fake)
    client.close()
    assert fake.closed


def test_group_conversion_round_trips():
    adapter = CorrectionAdapter(None, jpeg_quality=80, joint_names=list(BMH_101_16_NAMES))
    values = {name: float(i) for i, name in enumerate(BMH_101_16_NAMES)}
    groups = joints_to_groups(values, adapter.groups)
    assert set(groups) == CONTROLLED_GROUPS
    back = groups_to_joints(groups, adapter.groups)
    assert back == {k: v for k, v in values.items() if "head" not in k}
