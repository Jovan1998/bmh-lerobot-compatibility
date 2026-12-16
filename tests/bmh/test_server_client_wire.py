"""``MsgSerializer.from_bytes`` decodes real replies as before and refuses object arrays.

The robot decodes every policy-server reply that arrives over plain TCP. msgpack-numpy's own
decoder would ``pickle.loads`` an array of kind ``b"O"`` (code chosen by the sender runs) and
build pointer arrays from any other object dtype. The refusal tests check that a pickle payload
is never run: it would set ``FIRED``. The control test shows the old decode path does run it.
Needs the ``bmh_network`` extra (``msgpack-numpy``, ``pyzmq``); skipped otherwise.
Run with ``uv run pytest tests/bmh/test_server_client_wire.py -q``.
"""

import pickle
import socket
import threading

import numpy as np
import pytest

mnp = pytest.importorskip("msgpack_numpy")
zmq = pytest.importorskip("zmq")

import msgpack  # noqa: E402

from bmh.policy_client.server_client import MsgSerializer, PolicyClient  # noqa: E402
from bmh.policy_client.types import ModalityConfig  # noqa: E402

FIRED: list[str] = []


def _fire() -> str:
    FIRED.append("unpickled")
    return "fired"


class _Payload:
    """Unpickling this calls ``_fire``: it stands in for code chosen by the sender."""

    def __reduce__(self):
        return (_fire, ())


@pytest.fixture(autouse=True)
def _reset_fired():
    FIRED.clear()
    yield
    FIRED.clear()


def _old_from_bytes(data: bytes):
    """The decode path before this fix."""
    return mnp.unpackb(data, object_hook=MsgSerializer._decode_custom, raw=False)


def _reply_with(array_map: dict) -> bytes:
    """A ``get_action`` reply whose action group is a hand-built msgpack-numpy array map."""
    return msgpack.packb([{"left_single_arm": array_map}, {}], use_bin_type=True)


def _action_reply() -> list:
    return [
        {
            "left_single_arm": np.ones((1, 24, 6), dtype=np.float32),
            "left_gripper": np.zeros((1, 24, 1), dtype=np.float32),
            "feedback_done": np.full((1, 24, 4), 0.25, dtype=np.float32),
        },
        {},
    ]


# --------------------------------------------------------------------------
# valid replies decode as before
# --------------------------------------------------------------------------


def test_action_reply_decodes_like_before():
    # Packed the way both pod servers pack it (`mnp.packb`).
    raw = mnp.packb(_action_reply())
    new, old = MsgSerializer.from_bytes(raw), _old_from_bytes(raw)
    assert isinstance(new, list) and len(new) == 2 and new[1] == {}
    assert list(new[0]) == list(old[0])
    for key, arr in new[0].items():
        assert isinstance(arr, np.ndarray) and arr.dtype == np.float32
        np.testing.assert_array_equal(arr, old[0][key])
        np.testing.assert_array_equal(arr, _action_reply()[0][key])


def test_plain_replies_and_numpy_scalars_decode():
    raw = mnp.packb({"status": "ok", "message": "Server is running", "n": np.int64(3), "x": np.float32(0.5)})
    out = MsgSerializer.from_bytes(raw)
    assert out["status"] == "ok" and out["message"] == "Server is running"
    assert out["n"] == 3 and type(out["n"]) is np.int64
    assert out["x"] == np.float32(0.5) and type(out["x"]) is np.float32


def test_groot_modality_config_envelope_still_becomes_a_modality_config():
    # GR00T's server packs each section as {"__ModalityConfig__": True, "as_json": {...}}.
    envelope = {"__ModalityConfig__": True, "as_json": {"delta_indices": [0], "modality_keys": ["front"]}}
    out = MsgSerializer.from_bytes(mnp.packb({"video": envelope, "state": {"modality_keys": ["a"]}}))
    assert isinstance(out["video"], ModalityConfig)
    assert out["video"].modality_keys == ["front"] and out["video"].delta_indices == [0]
    # A `PolicyProtocolServer` section is a plain dict and stays one.
    assert out["state"] == {"modality_keys": ["a"]}


def test_round_trip_through_to_bytes():
    cfg = ModalityConfig(delta_indices=[0], modality_keys=["left_single_arm"])
    out = MsgSerializer.from_bytes(MsgSerializer.to_bytes({"state": cfg, "arr": np.arange(3, dtype=np.float32)}))
    assert out["state"].modality_keys == ["left_single_arm"]
    np.testing.assert_array_equal(out["arr"], np.arange(3, dtype=np.float32))


# --------------------------------------------------------------------------
# object arrays are refused before anything is built
# --------------------------------------------------------------------------


def _object_kind_map() -> dict:
    return {b"nd": True, b"type": "|O", b"kind": b"O", b"shape": (1,), b"data": pickle.dumps(_Payload())}


def test_control_the_old_decoder_runs_the_payload():
    _old_from_bytes(_reply_with(_object_kind_map()))
    assert FIRED == ["unpickled"]


def test_object_kind_is_refused_and_never_unpickled():
    with pytest.raises(ValueError, match="refused"):
        MsgSerializer.from_bytes(_reply_with(_object_kind_map()))
    assert FIRED == []


def test_object_array_packed_by_msgpack_numpy_is_refused():
    raw = mnp.packb([{"left_single_arm": np.array([_Payload()], dtype=object)}, {}])
    with pytest.raises(ValueError, match="refused"):
        MsgSerializer.from_bytes(raw)
    assert FIRED == []


@pytest.mark.parametrize("nd", [True, False])
def test_object_type_without_the_kind_marker_is_refused(nd):
    # msgpack-numpy would build an ndarray of pointers from these 8 bytes.
    array_map = {b"nd": nd, b"type": "|O", b"kind": b"", b"shape": (1,), b"data": b"\x41" * 8}
    with pytest.raises(ValueError, match="refused"):
        MsgSerializer.from_bytes(_reply_with(array_map))


@pytest.mark.parametrize("kind", [b"V", b""])
def test_structured_type_with_an_object_field_is_refused(kind):
    array_map = {
        b"nd": True,
        b"type": [["a", "<f8"], ["b", "|O"]],
        b"kind": kind,
        b"shape": (1,),
        b"data": b"\x00" * 16,
    }
    with pytest.raises(ValueError, match="refused"):
        MsgSerializer.from_bytes(_reply_with(array_map))


@pytest.mark.parametrize("type_", [None, "not-a-dtype", [["a"]]])
def test_unreadable_array_type_is_refused(type_):
    array_map = {b"nd": True, b"kind": b"", b"shape": (1,), b"data": b"\x00" * 8}
    if type_ is not None:
        array_map[b"type"] = type_
    with pytest.raises(ValueError, match="refused"):
        MsgSerializer.from_bytes(_reply_with(array_map))


# --------------------------------------------------------------------------
# PolicyClient against a server that answers with an object array
# --------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_policy_client_refuses_a_malicious_reply_and_keeps_working():
    port = _free_port()
    replies = [_reply_with(_object_kind_map()), mnp.packb(_action_reply())]
    ready = threading.Event()

    def server():
        sock = zmq.Context.instance().socket(zmq.REP)
        sock.setsockopt(zmq.LINGER, 0)
        sock.bind(f"tcp://127.0.0.1:{port}")
        ready.set()
        try:
            for reply in replies:
                sock.recv()
                sock.send(reply)
        finally:
            sock.close()

    thread = threading.Thread(target=server, daemon=True)
    thread.start()
    ready.wait(2)
    client = PolicyClient(host="127.0.0.1", port=port, timeout_ms=3000, api_token="tok")
    try:
        with pytest.raises(ValueError, match="refused"):
            client.get_action({"state": {}})
        assert FIRED == []
        # The REQ socket got its reply, so the next request goes through.
        action, info = client.get_action({"state": {}})
        assert action["left_single_arm"].shape == (1, 24, 6) and info == {}
    finally:
        client.close()
        thread.join(2)
