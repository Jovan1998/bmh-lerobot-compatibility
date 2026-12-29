"""Carries the correction block out with a policy request and the pod's plan back with its chunk.

The correction policy (BMHAPP-32) rides on the ordinary ``get_action`` request: a
``correction`` block next to ``observation`` reports the attempt, the robot's applied
offset and its last command; the reply's ``info["correction"]`` holds the next one or two
target offsets (platform ``bmh-runner-common/PROTOCOL.md``, "Correction (v1)").

Neither the policy client script nor its adapter and transport change
(``bmh_policy_client.py`` and ``server_client.py`` stay as they are); two wrappers do it:

- `CorrectionClient` wraps the `PolicyClient` that ``connect`` returns. Its `get_action`
  sends the block when one is set and keeps the reply's ``info`` (the base adapter drops it).
- `CorrectionAdapter` subclasses `BiSoBimanualAdapter`. Its `get_action` pops the block
  the session put into the observation under `CORRECTION_KEY`, converts its joint dicts to
  the group lists the pod knows, hands it to the client, runs the unchanged base method and
  returns a `Chunk`: the base adapter's steps plus the reply's ``info``, with
  ``correction.points`` converted back to joint keys.

Everything runs on the inference worker thread: the block travels with its observation
through the request queue and ``info`` with its chunk through the reply queue, so there is
no shared slot between threads.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from bmh.policy_client.layout import JointGroup
from bmh.scripts.bmh_policy_client import BiSoBimanualAdapter

logger = logging.getLogger(__name__)

# Reserved observation key: the session's block for the next request. The base adapter
# only reads the camera, state and `lang` keys, so it never sees this one.
CORRECTION_KEY = "__bmh_correction__"
HEAD_SUFFIX = "_head"


class Chunk(list):
    """A decoded action chunk (one dict per step) that also carries the reply's ``info``."""

    def __init__(self, steps: list[dict[str, float]], info: dict[str, Any] | None):
        """The steps, and the reply's ``info`` (``None`` when there was none)."""
        super().__init__(steps)
        self.info = info


def controlled_groups(groups: list[JointGroup]) -> list[JointGroup]:
    """The groups a correction may change: every group not ending in ``_head``."""
    return [g for g in groups if not g.key.endswith(HEAD_SUFFIX)]


def joints_to_groups(values: Mapping[str, float], groups: list[JointGroup]) -> dict[str, list[float]]:
    """``{joint: value}`` → ``{group: [values in joint order]}`` for the controlled groups (missing = 0)."""
    return {g.key: [float(values.get(name, 0.0)) for name in g.names] for g in controlled_groups(groups)}


def groups_to_joints(values: Mapping[str, Any], groups: list[JointGroup]) -> dict[str, float]:
    """``{group: [values]}`` → ``{joint: value}`` for the controlled groups.

    Raises:
        ValueError: If a group's list does not have one value per joint.
    """
    out: dict[str, float] = {}
    for g in controlled_groups(groups):
        if g.key not in values:
            continue
        row = list(values[g.key])
        if len(row) != len(g.names):
            raise ValueError(f"correction group {g.key!r} has {len(row)} values, expected {len(g.names)}")
        for name, value in zip(g.names, row, strict=True):
            out[name] = float(value)
    return out


class CorrectionClient:
    """A `PolicyClient` that sends the correction block when one is set and keeps ``info``."""

    def __init__(self, client: Any):
        """Wrap ``client``; no block is set."""
        self.client = client
        self.block: dict[str, Any] | None = None
        self.last_info: dict[str, Any] | None = None

    def get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """`PolicyClient.get_action`, with the block (sent once, then cleared) when one is set."""
        block, self.block = self.block, None
        if block is None:
            action, info = self.client.get_action(observation, options)
        else:
            response = self.client.call_endpoint(
                "get_action", {"observation": observation, "options": options, "correction": block}
            )
            action, info = tuple(response)
        self.last_info = info if isinstance(info, dict) else None
        return action, info

    def __getattr__(self, name: str) -> Any:
        """Everything else is the wrapped client's."""
        # ping, close, set_timeout_ms, get_modality_config, call_endpoint, ...
        return getattr(self.client, name)


class CorrectionAdapter(BiSoBimanualAdapter):
    """`BiSoBimanualAdapter` whose `get_action` carries the correction block and returns a `Chunk`."""

    def get_action(self, obs: dict) -> Chunk:
        """The base adapter's chunk for ``obs``, sent with the block it carries, plus ``info``."""
        block = obs.pop(CORRECTION_KEY, None)
        client = self.policy
        if isinstance(client, CorrectionClient):
            client.block = None if block is None else self._block_to_groups(block)
            client.last_info = None
        steps = super().get_action(obs)
        info = client.last_info if isinstance(client, CorrectionClient) else None
        return Chunk(steps, self._info_to_joints(info))

    def _block_to_groups(self, block: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(block)
        for key in ("target", "offset", "last_action"):
            out[key] = joints_to_groups(block.get(key) or {}, self.groups)
        return out

    def _info_to_joints(self, info: dict[str, Any] | None) -> dict[str, Any] | None:
        if info is None:
            return None
        correction = info.get("correction")
        if not isinstance(correction, dict):
            return info
        try:
            points = [groups_to_joints(p, self.groups) for p in correction.get("points") or []]
        except (TypeError, ValueError) as e:
            logger.warning("correction reply ignored: %s", e)
            return {key: value for key, value in info.items() if key != "correction"}
        return {**info, "correction": {**correction, "points": points}}
