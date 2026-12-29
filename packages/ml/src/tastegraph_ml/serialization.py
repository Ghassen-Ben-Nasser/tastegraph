"""JSON-compatible encodings for arrays, RNG state, events and strategy state.

Formats (frozen in Phase 0; changing one requires bumping the affected ``schema_version``):

* **Array** -> ``{"dtype": "float32", "shape": [n, d], "b64": "..."}``. The payload is the
  C-order buffer in **little-endian** byte order, base64-encoded (RFC 4648, with padding).
* **RNG** -> :class:`RngState` dict ``{"bit_generator": "PCG64", "state": "<int>", "inc":
  "<int>", "has_uint32": 0|1, "uinteger": "<int>"}``. 128-bit integers are written as decimal
  strings so they survive JavaScript clients and any JSON parser that uses IEEE doubles.
* **Event** -> ``{"kind": "<kind>", ...fields}``; ``kind`` is the discriminator. Kinds
  (:data:`~tastegraph_ml.types.EVENT_KINDS`): ``swipe``, ``pair``, ``grid``, ``feed``,
  ``remove_item``, ``mute_facet``, ``unmute_facet``, ``boost_facet``, ``set_exploration``,
  ``undo`` (``{"kind": "undo", "target_seq": n}``) and ``served`` (``{"kind": "served",
  "call", "mode", "strategy", "item_ids", "k", "diversity"}``).
* **State** -> ``{"strategy": "<name>", "schema_version": <int>, "catalog_fingerprint",
  "seed", "rng", "payload"}`` produced by :meth:`StrategyState.to_dict`.

Decoders are strict: unknown keys, missing keys and wrong types raise
:class:`~tastegraph_ml.errors.SerializationError`, because persisted payloads and API inputs are
untrusted.
"""

from __future__ import annotations

import base64
import binascii
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Self

import numpy as np
from numpy.typing import NDArray

from tastegraph_ml.catalog import CatalogView
from tastegraph_ml.errors import CatalogMismatchError, SerializationError, StateSchemaError
from tastegraph_ml.types import (
    BoostFacetEvent,
    FeedEvent,
    FeedVerdict,
    GridEvent,
    InteractionEvent,
    InteractionMode,
    LogEvent,
    MuteFacetEvent,
    PairEvent,
    PairOutcome,
    RemoveItemEvent,
    ServedCall,
    ServedEvent,
    SetExplorationEvent,
    SwipeEvent,
    SwipeVerdict,
    UndoEvent,
    UnmuteFacetEvent,
)

__all__ = [
    "SERVED_RNG_DOMAIN",
    "SUPPORTED_DTYPES",
    "JSONValue",
    "RngState",
    "StrategyState",
    "decode_array",
    "encode_array",
    "event_from_dict",
    "event_to_dict",
    "log_event_from_dict",
    "require_keys",
]

type JSONValue = str | int | float | bool | list[JSONValue] | dict[str, JSONValue] | None
"""Any value ``json.dumps`` accepts without a custom encoder."""

SUPPORTED_DTYPES: frozenset[str] = frozenset(
    {"bool", "int8", "int16", "int32", "int64", "uint8", "float32", "float64"}
)
"""Dtypes allowed in an encoded array (no object / string dtypes: they are not byte-stable)."""

SERVED_RNG_DOMAIN = 0x5E7FED
"""Domain-separation key for :meth:`RngState.for_served` (keeps served streams independent of
``PCG64(seed)``, the stream ``init_state`` starts with)."""

_MAX_ELEMENTS = 64_000_000
"""Defensive cap on decoded array size (64M elements) for untrusted payloads."""


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def require_keys(
    data: Mapping[str, Any], required: set[str], optional: set[str] | None = None, *, what: str
) -> None:
    """Check that ``data`` has exactly the ``required`` keys plus any of ``optional``.

    Raises:
        SerializationError: On a non-mapping, a missing key or an unexpected key.
    """
    if not isinstance(data, Mapping):
        raise SerializationError(f"{what}: expected an object, got {type(data).__name__}")
    keys = set(data)
    missing = required - keys
    extra = keys - required - (optional or set())
    if missing:
        raise SerializationError(f"{what}: missing keys {sorted(missing)}")
    if extra:
        raise SerializationError(f"{what}: unexpected keys {sorted(extra)}")


def _str(data: Mapping[str, Any], key: str, what: str) -> str:
    value = data[key]
    if not isinstance(value, str):
        raise SerializationError(f"{what}.{key}: expected a string")
    return value


def _str_tuple(data: Mapping[str, Any], key: str, what: str) -> tuple[str, ...]:
    value = data[key]
    if not isinstance(value, list | tuple) or not all(isinstance(v, str) for v in value):
        raise SerializationError(f"{what}.{key}: expected a list of strings")
    return tuple(value)


def _opt_int(data: Mapping[str, Any], key: str, what: str) -> int | None:
    value = data.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise SerializationError(f"{what}.{key}: expected an integer or null")
    return value


def _number(data: Mapping[str, Any], key: str, what: str) -> float:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SerializationError(f"{what}.{key}: expected a number")
    return float(value)


def _int_from_str(value: object, what: str) -> int:
    if isinstance(value, bool):
        raise SerializationError(f"{what}: expected a decimal integer string")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.lstrip("-").isdigit():
        return int(value)
    raise SerializationError(f"{what}: expected a decimal integer string")


# --------------------------------------------------------------------------------------------
# Arrays
# --------------------------------------------------------------------------------------------


def encode_array(arr: NDArray[Any]) -> dict[str, JSONValue]:
    """Encode a numpy array as ``{"dtype", "shape", "b64"}`` (little-endian, C order).

    Raises:
        SerializationError: If the dtype is not in :data:`SUPPORTED_DTYPES`.
    """
    a = np.asarray(arr)
    name = a.dtype.name
    if name not in SUPPORTED_DTYPES:
        raise SerializationError(f"unsupported dtype for encoding: {a.dtype}")
    le = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
    return {
        "dtype": name,
        "shape": [int(s) for s in a.shape],
        "b64": base64.b64encode(le.tobytes(order="C")).decode("ascii"),
    }


def decode_array(data: Mapping[str, Any]) -> NDArray[Any]:
    """Decode the output of :func:`encode_array` into a native-endian, writable array.

    Raises:
        SerializationError: On malformed input, unsupported dtype or a size mismatch.
    """
    require_keys(data, {"dtype", "shape", "b64"}, what="array")
    dtype_name = data["dtype"]
    if not isinstance(dtype_name, str) or dtype_name not in SUPPORTED_DTYPES:
        raise SerializationError(f"array.dtype: unsupported {dtype_name!r}")
    shape = data["shape"]
    if not isinstance(shape, list | tuple) or not all(
        isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in shape
    ):
        raise SerializationError("array.shape: expected a list of non-negative integers")
    count = int(np.prod(shape, dtype=np.int64)) if shape else 1
    if count > _MAX_ELEMENTS:
        raise SerializationError(f"array too large: {count} elements")
    b64 = data["b64"]
    if not isinstance(b64, str):
        raise SerializationError("array.b64: expected a string")
    try:
        raw = base64.b64decode(b64.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError) as exc:
        raise SerializationError(f"array.b64: invalid base64 ({exc})") from None
    dtype = np.dtype(dtype_name).newbyteorder("<")
    if len(raw) != count * dtype.itemsize:
        raise SerializationError(
            f"array.b64: {len(raw)} bytes does not match shape {list(shape)} of {dtype_name}"
        )
    out = np.frombuffer(raw, dtype=dtype).reshape(tuple(shape))
    return out.astype(np.dtype(dtype_name), copy=True)


# --------------------------------------------------------------------------------------------
# RNG
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RngState:
    """Immutable snapshot of a PCG64 ``numpy.random.Generator``.

    Strategies never keep a live ``Generator`` in their state; they call :meth:`generator`,
    draw, and store :meth:`from_generator` of the advanced generator in the *new* state. This
    makes ``select_next`` / ``recommend`` deterministic functions of the input state and
    guarantees they cannot mutate it.
    """

    state: int
    inc: int
    has_uint32: int = 0
    uinteger: int = 0

    BIT_GENERATOR: ClassVar[str] = "PCG64"

    @classmethod
    def from_seed(cls, seed: int) -> RngState:
        """Create the state of ``numpy.random.Generator(PCG64(seed))``.

        Raises:
            ValueError: If ``seed`` is negative or not an int.
        """
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be a non-negative int, got {seed!r}")
        return cls.from_generator(np.random.Generator(np.random.PCG64(seed)))

    @classmethod
    def derive(cls, seed: int, *keys: int) -> RngState:
        """Create an independent PCG64 stream from ``SeedSequence([seed, *keys])``.

        Building block of :meth:`for_served`.

        Raises:
            ValueError: If ``seed`` or any key is negative or not an int.
        """
        for value in (seed, *keys):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"seed and keys must be non-negative ints, got {value!r}")
        seq = np.random.SeedSequence([seed, *keys])
        return cls.from_generator(np.random.Generator(np.random.PCG64(seq)))

    @classmethod
    def for_served(cls, seed: int, seq: int) -> RngState:
        """The RNG a state holds right after applying the ``served`` event with ``seq``.

        ``= derive(seed, SERVED_RNG_DOMAIN, seq)``: a pure function of the session seed and the
        event's position, independent of how many draws the serving call made. This is what
        lets a replay of the log reproduce the live RNG position exactly (ADR-0005).
        """
        return cls.derive(seed, SERVED_RNG_DOMAIN, seq)

    @classmethod
    def from_generator(cls, gen: np.random.Generator) -> RngState:
        """Snapshot a PCG64-backed generator (the generator is not modified)."""
        st = gen.bit_generator.state
        if st.get("bit_generator") != cls.BIT_GENERATOR:
            raise SerializationError(f"only PCG64 is supported, got {st.get('bit_generator')}")
        return cls(
            state=int(st["state"]["state"]),
            inc=int(st["state"]["inc"]),
            has_uint32=int(st["has_uint32"]),
            uinteger=int(st["uinteger"]),
        )

    def generator(self) -> np.random.Generator:
        """Return a fresh ``Generator`` positioned exactly at this state."""
        bg = np.random.PCG64()
        bg.state = {
            "bit_generator": self.BIT_GENERATOR,
            "state": {"state": self.state, "inc": self.inc},
            "has_uint32": self.has_uint32,
            "uinteger": self.uinteger,
        }
        return np.random.Generator(bg)

    def to_dict(self) -> dict[str, JSONValue]:
        """Encode as a JSON-compatible dict (big integers as decimal strings)."""
        return {
            "bit_generator": self.BIT_GENERATOR,
            "state": str(self.state),
            "inc": str(self.inc),
            "has_uint32": int(self.has_uint32),
            "uinteger": str(self.uinteger),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RngState:
        """Decode :meth:`to_dict` output.

        Raises:
            SerializationError: On malformed input or a non-PCG64 bit generator.
        """
        require_keys(data, {"bit_generator", "state", "inc", "has_uint32", "uinteger"}, what="rng")
        if data["bit_generator"] != cls.BIT_GENERATOR:
            raise SerializationError(f"rng.bit_generator: only {cls.BIT_GENERATOR} is supported")
        has_uint32 = _int_from_str(data["has_uint32"], "rng.has_uint32")
        if has_uint32 not in (0, 1):
            raise SerializationError("rng.has_uint32 must be 0 or 1")
        state = _int_from_str(data["state"], "rng.state")
        inc = _int_from_str(data["inc"], "rng.inc")
        uinteger = _int_from_str(data["uinteger"], "rng.uinteger")
        for name, value in (("state", state), ("inc", inc)):
            if not 0 <= value < 2**128:
                raise SerializationError(f"rng.{name} out of range")
        if not 0 <= uinteger < 2**32:
            raise SerializationError("rng.uinteger out of range")
        return cls(state=state, inc=inc, has_uint32=has_uint32, uinteger=uinteger)


# --------------------------------------------------------------------------------------------
# Events
# --------------------------------------------------------------------------------------------


def event_to_dict(event: LogEvent) -> dict[str, JSONValue]:  # noqa: PLR0911 (dispatch)
    """Encode any event as a JSON-compatible dict with a ``kind`` key."""
    match event:
        case SwipeEvent():
            return {
                "kind": event.kind,
                "item_id": event.item_id,
                "verdict": event.verdict.value,
                "dwell_ms": event.dwell_ms,
            }
        case PairEvent():
            return {
                "kind": event.kind,
                "left_id": event.left_id,
                "right_id": event.right_id,
                "outcome": event.outcome.value,
                "dwell_ms": event.dwell_ms,
            }
        case GridEvent():
            return {
                "kind": event.kind,
                "shown_ids": list(event.shown_ids),
                "picked_ids": list(event.picked_ids),
                "dwell_ms": event.dwell_ms,
            }
        case FeedEvent():
            return {
                "kind": event.kind,
                "item_id": event.item_id,
                "verdict": event.verdict.value,
                "dwell_ms": event.dwell_ms,
            }
        case RemoveItemEvent():
            return {"kind": event.kind, "item_id": event.item_id}
        case MuteFacetEvent() | UnmuteFacetEvent():
            return {"kind": event.kind, "facet_id": event.facet_id}
        case UndoEvent():
            return {"kind": event.kind, "target_seq": event.target_seq}
        case BoostFacetEvent():
            return {"kind": event.kind, "facet_id": event.facet_id, "factor": event.factor}
        case SetExplorationEvent():
            return {"kind": event.kind, "value": event.value}
        case ServedEvent():
            return {
                "kind": event.kind,
                "call": event.call.value,
                "mode": event.mode.value,
                "strategy": event.strategy,
                "item_ids": list(event.item_ids),
                "k": event.k,
                "diversity": event.diversity,
            }
    raise SerializationError(f"not an InteractionEvent: {event!r}")  # pragma: no cover


def _req_int(data: Mapping[str, Any], key: str, what: str) -> int:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise SerializationError(f"{what}.{key}: expected an integer")
    return value


def _decode_event(kind: str, data: Mapping[str, Any]) -> LogEvent:  # noqa: PLR0911
    what = f"event[{kind}]"
    dwell = {"dwell_ms"}
    match kind:
        case "swipe":
            require_keys(data, {"kind", "item_id", "verdict"}, dwell, what=what)
            return SwipeEvent(
                item_id=_str(data, "item_id", what),
                verdict=SwipeVerdict(_str(data, "verdict", what)),
                dwell_ms=_opt_int(data, "dwell_ms", what),
            )
        case "pair":
            require_keys(data, {"kind", "left_id", "right_id", "outcome"}, dwell, what=what)
            return PairEvent(
                left_id=_str(data, "left_id", what),
                right_id=_str(data, "right_id", what),
                outcome=PairOutcome(_str(data, "outcome", what)),
                dwell_ms=_opt_int(data, "dwell_ms", what),
            )
        case "grid":
            require_keys(data, {"kind", "shown_ids", "picked_ids"}, dwell, what=what)
            return GridEvent(
                shown_ids=_str_tuple(data, "shown_ids", what),
                picked_ids=_str_tuple(data, "picked_ids", what),
                dwell_ms=_opt_int(data, "dwell_ms", what),
            )
        case "feed":
            require_keys(data, {"kind", "item_id", "verdict"}, dwell, what=what)
            return FeedEvent(
                item_id=_str(data, "item_id", what),
                verdict=FeedVerdict(_str(data, "verdict", what)),
                dwell_ms=_opt_int(data, "dwell_ms", what),
            )
        case "remove_item":
            require_keys(data, {"kind", "item_id"}, what=what)
            return RemoveItemEvent(item_id=_str(data, "item_id", what))
        case "mute_facet":
            require_keys(data, {"kind", "facet_id"}, what=what)
            return MuteFacetEvent(facet_id=_str(data, "facet_id", what))
        case "unmute_facet":
            require_keys(data, {"kind", "facet_id"}, what=what)
            return UnmuteFacetEvent(facet_id=_str(data, "facet_id", what))
        case "undo":
            require_keys(data, {"kind", "target_seq"}, what=what)
            return UndoEvent(target_seq=_req_int(data, "target_seq", what))
        case "boost_facet":
            require_keys(data, {"kind", "facet_id", "factor"}, what=what)
            return BoostFacetEvent(
                facet_id=_str(data, "facet_id", what), factor=_number(data, "factor", what)
            )
        case "set_exploration":
            require_keys(data, {"kind", "value"}, what=what)
            return SetExplorationEvent(value=_number(data, "value", what))
        case "served":
            require_keys(
                data, {"kind", "call", "mode", "strategy", "item_ids", "k", "diversity"}, what=what
            )
            diversity = None if data["diversity"] is None else _number(data, "diversity", what)
            return ServedEvent(
                call=ServedCall(_str(data, "call", what)),
                mode=InteractionMode(_str(data, "mode", what)),
                strategy=_str(data, "strategy", what),
                item_ids=_str_tuple(data, "item_ids", what),
                k=_req_int(data, "k", what),
                diversity=diversity,
            )
    raise SerializationError(f"event: unknown kind {kind!r}")


def event_from_dict(data: Mapping[str, Any]) -> InteractionEvent:
    """Decode any event (use when reading the ``events`` table or an API body).

    Raises:
        SerializationError: On an unknown ``kind``, bad keys/types, or values that fail the
            event's own validation (e.g. ``picked_ids`` not a subset of ``shown_ids``).
    """
    if not isinstance(data, Mapping) or "kind" not in data:
        raise SerializationError("event: expected an object with a 'kind' key")
    kind = data["kind"]
    if not isinstance(kind, str):
        raise SerializationError("event.kind: expected a string")
    try:
        return _decode_event(kind, data)
    except SerializationError:
        raise
    except ValueError as exc:  # enum values and __post_init__ validation
        raise SerializationError(f"event[{kind}]: {exc}") from None


log_event_from_dict = event_from_dict
"""Alias of :func:`event_from_dict` (every logged kind is an ``update`` input)."""


# --------------------------------------------------------------------------------------------
# Strategy state
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True, eq=False)
class StrategyState(ABC):
    """Base class for every strategy's immutable state.

    Subclasses are ``@dataclass(frozen=True, kw_only=True, eq=False)`` classes (``eq=False`` so
    they inherit the serialization-based ``__eq__`` below) that set the class attributes
    ``STRATEGY`` and ``SCHEMA_VERSION`` and implement :meth:`_payload` / :meth:`_from_payload`.
    The ``catalog`` field is bound at runtime and is *not* serialized; the catalog fingerprint
    is, so a state cannot be silently loaded against a different catalog.

    Attributes:
        catalog: The catalog view this state refers to (excluded from equality and repr).
        seed: The session seed passed to ``init_state`` (needed by
            :meth:`RngState.for_served` when a ``served`` event is applied).
        rng: The PCG64 RNG snapshot used by the next stochastic call.
    """

    STRATEGY: ClassVar[str]
    SCHEMA_VERSION: ClassVar[int]

    catalog: CatalogView = field(repr=False, compare=False)
    seed: int
    rng: RngState

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative int, got {self.seed!r}")

    def __eq__(self, other: object) -> bool:
        """States are equal if they have the same type and serialized form."""
        if type(other) is not type(self):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    # States are value objects compared by serialized form; they are deliberately unhashable.
    __hash__ = None  # type: ignore[assignment]

    @property
    def schema_version(self) -> int:
        """The schema version of this state's serialized form."""
        return self.SCHEMA_VERSION

    @property
    @abstractmethod
    def event_count(self) -> int:
        """Number of log events applied so far (= ``seq`` of the last one; 0 when fresh)."""

    @abstractmethod
    def _payload(self) -> dict[str, JSONValue]:
        """Return the strategy-specific JSON-compatible fields (without the envelope)."""

    @classmethod
    @abstractmethod
    def _from_payload(
        cls, payload: Mapping[str, Any], *, catalog: CatalogView, seed: int, rng: RngState
    ) -> Self:
        """Rebuild a state from :meth:`_payload` output."""

    def to_dict(self) -> dict[str, JSONValue]:
        """Serialize to a JSON-compatible dict (suitable for a Postgres ``jsonb`` column)."""
        return {
            "strategy": self.STRATEGY,
            "schema_version": self.SCHEMA_VERSION,
            "catalog_fingerprint": self.catalog.fingerprint,
            "seed": str(self.seed),
            "rng": self.rng.to_dict(),
            "payload": self._payload(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], catalog: CatalogView) -> Self:
        """Deserialize :meth:`to_dict` output and bind it to ``catalog``.

        Raises:
            StateSchemaError: Wrong strategy name or unsupported schema version.
            CatalogMismatchError: The state was produced against a different catalog.
            SerializationError: Any other malformed input.
        """
        require_keys(
            data,
            {"strategy", "schema_version", "catalog_fingerprint", "seed", "rng", "payload"},
            what="state",
        )
        if data["strategy"] != cls.STRATEGY:
            raise StateSchemaError(
                f"state.strategy: expected {cls.STRATEGY!r}, got {data['strategy']!r}"
            )
        if data["schema_version"] != cls.SCHEMA_VERSION:
            raise StateSchemaError(
                f"state.schema_version: {data['schema_version']!r} is not supported "
                f"(expected {cls.SCHEMA_VERSION})"
            )
        if data["catalog_fingerprint"] != catalog.fingerprint:
            raise CatalogMismatchError("state was produced against a different catalog")
        payload = data["payload"]
        if not isinstance(payload, Mapping):
            raise SerializationError("state.payload: expected an object")
        seed = _int_from_str(data["seed"], "state.seed")
        if seed < 0:
            raise SerializationError("state.seed must be non-negative")
        try:
            return cls._from_payload(
                payload, catalog=catalog, seed=seed, rng=RngState.from_dict(data["rng"])
            )
        except SerializationError:
            raise
        except (ValueError, TypeError, KeyError) as exc:
            raise SerializationError(f"state.payload: {exc}") from None
