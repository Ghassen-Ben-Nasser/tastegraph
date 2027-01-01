"""Pydantic v2 models of the HTTP contract (``docs/api/openapi.yaml``).

Model names equal the component schema names of the frozen draft, so the OpenAPI document that
FastAPI generates from them is structurally equivalent to the draft (checked by
``tests/test_openapi_equivalence.py``). Inline objects of the draft (``SessionStats.by_mode``,
``StageProgress.stages[]``, ``Readiness.checks``, ``Problem.errors[]``) become small named
helper models here; primitive aliases of the draft (``ItemId``, ``FacetId``, ``DwellMs``) are
inlined as constrained types.

Every path of the draft has its models here. The Phase 2 additions to the draft (additive only,
ADR-0005 amendment 2026-12-29 "Phase 2 API completion") are ``ClusterSummary`` /
``CatalogMap.clusters`` / ``CatalogMap.thumbnail_urls``, ``Explanation.score_parts`` and the
Lab comparison (``POST .../lab``: ``LabCompareRequest``, ``LabComparison``,
``StrategyComparison``).
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    StringConstraints,
    model_validator,
)

from tastegraph_ml.defaults import DEFAULT_DIVERSITY

__all__ = [
    "CatalogMap",
    "ClusterSummary",
    "CreateExampleSessionRequest",
    "CreateSessionRequest",
    "EarlyResultsChoice",
    "EarlyResultsChoiceEvent",
    "EmbeddingModelName",
    "EmbeddingSpace",
    "EvalReport",
    "EventAccepted",
    "ExampleOrigin",
    "Explanation",
    "Facet",
    "FeedEvent",
    "GridEvent",
    "Health",
    "ImageVariant",
    "InteractionEvent",
    "InteractionMode",
    "ItemDetail",
    "ItemImage",
    "ItemReaction",
    "ItemSummary",
    "JourneyEventAccepted",
    "JourneyEventKind",
    "JourneyEventRequest",
    "LabCompareRequest",
    "LabComparison",
    "LabState",
    "LabelCandidate",
    "LatencySample",
    "LatencyStat",
    "MapRegion",
    "NeighbourEvidence",
    "PairEvent",
    "PostEventRequest",
    "Problem",
    "ProfileEdit",
    "ProfilePatchRequest",
    "ProfilePatchResponse",
    "Readiness",
    "Recommendations",
    "ScoredItem",
    "SelectedItem",
    "Selection",
    "SelectionSlot",
    "Session",
    "SessionCreated",
    "SessionStats",
    "SetStrategyRequest",
    "StageProgress",
    "StrategyComparison",
    "StrategyInfo",
    "StrategyName",
    "StrategySwitched",
    "SwipeEvent",
    "TasteProfile",
]

MAX_SAFE_INT = 9_007_199_254_740_991

# ----------------------------------------------------------------------------------- enums


class StrategyName(StrEnum):
    """Canonical strategy names (mirrors ``tastegraph_ml.STRATEGY_NAMES``)."""

    RANDOM = "random"
    POPULARITY = "popularity"
    ROCCHIO_MMR = "rocchio_mmr"
    BAYES_BT = "bayes_bt"
    MULTIFACET = "multifacet"
    HYBRID = "hybrid"


class InteractionMode(StrEnum):
    """UI surface a selection is made for (mirrors ``tastegraph_ml.InteractionMode``)."""

    SWIPE = "swipe"
    PAIR = "pair"
    GRID = "grid"
    FEED = "feed"


class EmbeddingModelName(StrEnum):
    """Logical embedding-space name (ADR-0002)."""

    SIGLIP2_BASE = "siglip2-base"
    DINOV2_BASE = "dinov2-base"
    HYBRID = "hybrid"


class SelectionSlot(StrEnum):
    """Why an item occupies its slot (mirrors ``tastegraph_ml.SelectionSlot``)."""

    COVERAGE = "coverage"
    UNCERTAINTY = "uncertainty"
    EXPLOIT = "exploit"
    EXPLORE = "explore"


ItemId = Annotated[str, StringConstraints(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]
FacetId = Annotated[str, StringConstraints(min_length=1, max_length=64)]
DwellMs = Annotated[int, Field(ge=0, le=3_600_000)]


def _unique(values: list[str]) -> list[str]:
    if len(set(values)) != len(values):
        raise ValueError("items must be unique")
    return values


UniqueItemIds = Annotated[list[ItemId], AfterValidator(_unique)]

_FORBID = ConfigDict(extra="forbid")

# ----------------------------------------------------------------------------------- errors


class ProblemFieldError(BaseModel):
    """One field-level validation error (``Problem.errors[]``)."""

    loc: list[str | int]
    msg: str
    type: str


class Problem(BaseModel):
    """RFC 9457 problem details, with Tastegraph extension members."""

    model_config = ConfigDict(extra="allow")

    type: str = Field(description="`urn:tastegraph:problem:<slug>` or `about:blank`.")
    title: str
    status: int = Field(ge=400, le=599)
    detail: str | None = None
    instance: str | None = None
    request_id: str | None = None
    errors: list[ProblemFieldError] | None = Field(
        default=None, description="Field-level validation errors (422 only)."
    )
    current_state_version: int | None = Field(
        default=None, ge=1, description="Present on `version-conflict`."
    )


# --------------------------------------------------------------------------------- sessions


class CreateSessionRequest(BaseModel):
    """Body of ``POST /v1/sessions`` (all fields optional)."""

    model_config = _FORBID

    strategy: StrategyName | None = Field(
        default=None, description="Defaults to the server's default strategy."
    )
    embedding_model: EmbeddingModelName | None = None
    seed: int | None = Field(
        default=None,
        ge=0,
        le=MAX_SAFE_INT,
        description="RNG seed; random if omitted. Stored so replays are deterministic.",
    )


class EmbeddingSpace(BaseModel):
    """The concrete embedding space a session runs in."""

    name: EmbeddingModelName
    model: str = Field(description="Hugging Face model id (verified in ADR-0002).")
    model_version: str = Field(description="Pinned revision / weights hash.")
    dim: int = Field(ge=1)


class ModeCounts(BaseModel):
    """Accepted, not undone, evidence events per mode (``SessionStats.by_mode``)."""

    swipe: int = Field(ge=0)
    pair: int = Field(ge=0)
    grid: int = Field(ge=0)
    feed: int = Field(ge=0)


class SessionStats(BaseModel):
    """Interaction counters of a session."""

    interactions_total: int = Field(ge=0)
    by_mode: ModeCounts
    edits_total: int = Field(ge=0)


class StageEntry(BaseModel):
    """One onboarding stage (``StageProgress.stages[]``)."""

    stage: int = Field(ge=1, le=3)
    mode: InteractionMode
    target: int = Field(
        ge=1, description="Minimum interactions (stage 3 counts grid rounds) before moving on."
    )
    completed: int = Field(ge=0)


class StageProgress(BaseModel):
    """Onboarding progress for the UI's progress line (targets are server configuration)."""

    current_stage: int = Field(ge=1, le=4, description="1 swipe, 2 pair, 3 grid, 4 feed.")
    stages: list[StageEntry] = Field(min_length=3, max_length=3)


class Session(BaseModel):
    """Session summary (resume / inspect)."""

    id: str = Field(json_schema_extra={"format": "uuid"})
    created_at: datetime
    updated_at: datetime
    strategy: StrategyName
    embedding: EmbeddingSpace
    state_version: int = Field(ge=1)
    schema_version: int = Field(ge=1)
    stats: SessionStats
    suggested_mode: InteractionMode
    progress: StageProgress


class SessionCreated(BaseModel):
    """Response of ``POST /v1/sessions``; the token is shown once."""

    session: Session
    resume_token: str = Field(
        min_length=32,
        description="Shown once. Send as `Authorization: Bearer <token>` on session endpoints.",
    )


class ExampleOrigin(StrEnum):
    """Where a visitor asked for an example session (logged with ``example_session_created``)."""

    LANDING = "landing"


class CreateExampleSessionRequest(BaseModel):
    """Body of ``POST /v1/sessions/example`` (optional)."""

    model_config = _FORBID

    origin: ExampleOrigin = Field(
        default=ExampleOrigin.LANDING, description="The page the visitor came from."
    )


# ---------------------------------------------------------------------------------- journey


class JourneyEventKind(StrEnum):
    """Funnel events, logged apart from the strategy log (never replayed; ADR-0005)."""

    EARLY_RESULTS_CHOICE = "early_results_choice"
    EXAMPLE_SESSION_CREATED = "example_session_created"


class EarlyResultsChoice(StrEnum):
    """The action taken on the early-results screen after stage 1."""

    REFINE = "refine"
    SKIP = "skip"


class EarlyResultsChoiceEvent(BaseModel):
    """The visitor chose to refine with comparisons or to skip to recommendations."""

    model_config = _FORBID

    kind: Literal["early_results_choice"]
    choice: EarlyResultsChoice


class JourneyEventRequest(BaseModel):
    """Body of ``POST /v1/sessions/{session_id}/journey``."""

    model_config = _FORBID

    event: EarlyResultsChoiceEvent
    client_ts: datetime | None = Field(default=None, description="Client clock time.")


class JourneyEventAccepted(BaseModel):
    """A logged funnel event (no strategy state changed)."""

    event_id: int = Field(ge=1)
    kind: JourneyEventKind


# ------------------------------------------------------------------------------------ items


class ImageVariant(BaseModel):
    """One pre-generated thumbnail variant (ADR-0008)."""

    format: Literal["avif", "webp", "jpeg"]
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    url: str


class ItemImage(BaseModel):
    """Main image of an item with its variants and blur placeholder."""

    url: str = Field(description="Fallback URL (largest JPEG/WebP variant).")
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    alt: str = Field(description="Alt text derived from the item title and category.")
    blur_data_url: str | None = Field(default=None, description="Tiny base64 blur-up placeholder.")
    variants: list[ImageVariant]


class ItemSummary(BaseModel):
    """Compact item payload embedded in selections, recommendations and profiles."""

    id: ItemId
    title: str
    category: str
    image: ItemImage


class ItemDetail(ItemSummary):
    """Item detail (``GET /v1/items/{item_id}``)."""

    product_type: str | None = None
    brand: str | None = None
    color: str | None = None
    material: str | None = None
    style: str | None = None
    attributes: dict[str, Any] | None = Field(
        default=None, description="Remaining normalised ABO metadata."
    )
    source: Literal["abo"]
    license: str
    attribution: str


# ------------------------------------------------------------------------------- selections


class SelectedItem(BaseModel):
    """One selected item with the strategy's reasoning."""

    item: ItemSummary
    slot: SelectionSlot
    reasoning: str
    score: float | None = None
    facet_id: FacetId | None = None


class Selection(BaseModel):
    """Items to show next for one interaction mode."""

    selection_id: str
    mode: InteractionMode
    k: int = Field(ge=1)
    strategy: StrategyName
    state_version: int = Field(ge=1)
    items: list[SelectedItem]
    latency_ms: float = Field(ge=0, description="Server-side strategy latency.")
    served_seq: int = Field(ge=1)
    progress: StageProgress


# ----------------------------------------------------------------------------------- events


class SwipeEvent(BaseModel):
    """Like / dislike / skip on one card."""

    model_config = _FORBID

    kind: Literal["swipe"]
    item_id: ItemId
    verdict: Literal["like", "dislike", "skip"]
    dwell_ms: DwellMs | None = None


class PairEvent(BaseModel):
    """Left / right / both / neither on a side-by-side pair."""

    model_config = _FORBID

    kind: Literal["pair"]
    left_id: ItemId
    right_id: ItemId
    outcome: Literal["left", "right", "both", "neither"]
    dwell_ms: DwellMs | None = None


class GridEvent(BaseModel):
    """A "pick any you love" grid submission (``picked_ids`` within ``shown_ids``)."""

    model_config = _FORBID

    kind: Literal["grid"]
    # At most 12 cells, as served (review SEC-P4-01: grid k <= 12).
    shown_ids: UniqueItemIds = Field(
        min_length=1, max_length=12, json_schema_extra={"uniqueItems": True}
    )
    picked_ids: UniqueItemIds = Field(max_length=12, json_schema_extra={"uniqueItems": True})
    dwell_ms: DwellMs | None = None

    @model_validator(mode="after")
    def _picked_subset(self) -> GridEvent:
        if not set(self.picked_ids) <= set(self.shown_ids):
            raise ValueError("picked_ids must be a subset of shown_ids")
        return self


class FeedEvent(BaseModel):
    """Feedback on a recommended item."""

    model_config = _FORBID

    kind: Literal["feed"]
    item_id: ItemId
    verdict: Literal["like", "dislike", "save"]
    dwell_ms: DwellMs | None = None


class InteractionEvent(
    RootModel[
        Annotated[SwipeEvent | PairEvent | GridEvent | FeedEvent, Field(discriminator="kind")]
    ]
):
    """Frozen interaction event kinds (stored with ``events.mode == kind``)."""


class PostEventRequest(BaseModel):
    """Body of ``POST /v1/sessions/{session_id}/events``."""

    model_config = _FORBID

    event: InteractionEvent
    selection_id: str | None = Field(
        default=None, max_length=128, description="The Selection the event responds to."
    )
    client_ts: datetime | None = Field(default=None, description="Client clock time.")
    expected_state_version: int | None = Field(default=None, ge=1)


class EventAccepted(BaseModel):
    """Result of an accepted (or idempotently replayed) interaction."""

    event_id: int = Field(ge=1)
    seq: int = Field(ge=1, description="1-based position of the event in the session log.")
    kind: Literal["swipe", "pair", "grid", "feed"]
    strategy: StrategyName
    state_version: int = Field(ge=1, description="State version after applying the event.")
    replayed: bool = Field(description="True when this response is an idempotent replay.")
    latency_ms: float = Field(ge=0, description="Server-side `update()` latency.")
    next: Selection | None = Field(default=None, description="Present when `next_mode` was set.")


# ---------------------------------------------------------------------------------- profile


class MapRegion(BaseModel):
    """Facet region on the catalog UMAP map."""

    x: float
    y: float
    radius: float = Field(ge=0)


class LabelCandidate(BaseModel):
    """One zero-shot label guess."""

    text: str
    score: float


class Facet(BaseModel):
    """One mode of the learned taste."""

    id: FacetId
    label: str | None = Field(description="Best-guess words for this facet (a label only).")
    label_candidates: list[LabelCandidate]
    weight: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    supporting_interactions: int = Field(ge=0)
    representative_items: list[ItemSummary]
    muted: bool
    boost: float = Field(gt=0)
    region: MapRegion | None = None


class ItemReaction(BaseModel):
    """An item the user reacted to (plotted on the map)."""

    item_id: ItemId
    reaction: Literal[
        "liked", "disliked", "saved", "pair_won", "pair_lost", "grid_picked", "grid_passed"
    ]


class TasteProfile(BaseModel):
    """The learned, inspectable taste profile."""

    session_id: str = Field(json_schema_extra={"format": "uuid"})
    strategy: StrategyName
    state_version: int = Field(ge=1)
    interaction_count: int = Field(ge=0)
    exploration: float = Field(ge=0, le=1)
    facets: list[Facet]
    reactions: list[ItemReaction]
    removed_item_ids: list[ItemId]
    label_disclaimer: str


class RemoveItemEdit(BaseModel):
    """Remove an item's evidence from the profile."""

    model_config = _FORBID

    kind: Literal["remove_item"]
    item_id: ItemId


class MuteFacetEdit(BaseModel):
    """Stop recommending from a facet (keeps its boost)."""

    model_config = _FORBID

    kind: Literal["mute_facet"]
    facet_id: FacetId


class UnmuteFacetEdit(BaseModel):
    """Resume recommending from a muted facet (no-op if it is not muted)."""

    model_config = _FORBID

    kind: Literal["unmute_facet"]
    facet_id: FacetId


class BoostFacetEdit(BaseModel):
    """Multiply a facet's current boost (1 = no change)."""

    model_config = _FORBID

    kind: Literal["boost_facet"]
    facet_id: FacetId
    factor: float = Field(gt=0, le=4)


class SetExplorationEdit(BaseModel):
    """Set the exploration slider (0 = precision, 1 = exploration)."""

    model_config = _FORBID

    kind: Literal["set_exploration"]
    value: float = Field(ge=0, le=1)


class UndoEdit(BaseModel):
    """Retract the session's earlier evidence or edit event with this ``seq``."""

    model_config = _FORBID

    kind: Literal["undo"]
    target_seq: int = Field(ge=1, le=MAX_SAFE_INT)


class ProfileEdit(
    RootModel[
        Annotated[
            RemoveItemEdit
            | MuteFacetEdit
            | UnmuteFacetEdit
            | BoostFacetEdit
            | SetExplorationEdit
            | UndoEdit,
            Field(discriminator="kind"),
        ]
    ]
):
    """Frozen profile-edit and undo event kinds (stored with ``events.mode`` NULL)."""


class ProfilePatchRequest(BaseModel):
    """Body of ``PATCH /v1/sessions/{session_id}/profile``."""

    model_config = _FORBID

    edits: list[ProfileEdit] = Field(min_length=1, max_length=20)
    expected_state_version: int | None = Field(default=None, ge=1)


class ProfilePatchResponse(BaseModel):
    """Result of an applied (or idempotently replayed) profile edit batch."""

    profile: TasteProfile
    event_ids: list[Annotated[int, Field(ge=1)]]
    seqs: list[Annotated[int, Field(ge=1)]] = Field(
        description="Session `seq` of each applied edit, in request order (targets for `undo`)."
    )
    replayed: bool


# -------------------------------------------------------------------------- recommendations


class ScoredItem(BaseModel):
    """One ranked recommendation."""

    rank: int = Field(ge=1)
    item: ItemSummary
    score: float
    slot: Literal["exploit", "explore"]
    facet_id: FacetId | None = None
    reasoning: str
    because_item_ids: list[ItemId] = Field(max_length=3)


class Recommendations(BaseModel):
    """A page of recommendations."""

    strategy: StrategyName
    state_version: int = Field(ge=1)
    n: int = Field(ge=1)
    diversity: float = Field(ge=0, le=1)
    items: list[ScoredItem]
    latency_ms: float = Field(ge=0)


Reaction = Literal[
    "liked", "disliked", "saved", "pair_won", "pair_lost", "grid_picked", "grid_passed"
]


class NeighbourEvidence(BaseModel):
    """A liked (or otherwise reacted-to) item close to the explained item."""

    item: ItemSummary
    similarity: float = Field(
        ge=-1, le=1, description="Cosine similarity in the session's embedding space."
    )
    reaction: Reaction
    event_seq: int | None = Field(default=None, ge=1)


class ExplanationFacet(BaseModel):
    """The facet an explained item belongs to (``Explanation.facet``)."""

    id: FacetId
    label: str | None = None


class Explanation(BaseModel):
    """Why an item is recommended: nearest liked neighbours, facet and score parts."""

    item: ItemSummary
    strategy: StrategyName
    state_version: int = Field(ge=1)
    score: float | None = None
    facet: ExplanationFacet | None = None
    reasoning: str
    because: list[NeighbourEvidence] = Field(max_length=5)
    embedding: EmbeddingSpace
    score_parts: dict[str, float] | None = Field(
        default=None,
        description="Additive parts of `score` as reported by the strategy (the "
        "`score_part:<name>=<value>` entries of `Scored.tags`), when the item is in the current "
        "recommendation page. They add up to `score` (to rounding). Null otherwise.",
    )


# -------------------------------------------------------------------------------------- lab


class StrategyInfo(BaseModel):
    """A strategy the session can switch to."""

    name: StrategyName
    description: str


class LatencyStat(BaseModel):
    """Latency summary of one strategy call over the session's log."""

    count: int = Field(ge=0)
    p50_ms: float | None
    p95_ms: float | None


class LatencySample(BaseModel):
    """One timed strategy call (from the session's log)."""

    call: Literal["select_next", "update", "recommend", "profile"]
    strategy: StrategyName
    ms: float = Field(ge=0)
    ts: datetime


class LabState(BaseModel):
    """Evaluator view: strategy internals, last selection reasoning, latencies."""

    session_id: str = Field(json_schema_extra={"format": "uuid"})
    strategy: StrategyName
    available_strategies: list[StrategyInfo]
    embedding: EmbeddingSpace
    state_version: int = Field(ge=1)
    schema_version: int = Field(ge=1)
    state_size_bytes: int = Field(ge=0)
    state_summary: dict[str, Any] = Field(
        description="Output of `Strategy.diagnostics(state)` (never the raw serialized state)."
    )
    last_selection: Selection | None
    recent_latencies: list[LatencySample] = Field(max_length=50)
    latency_by_call: dict[str, LatencyStat]


class LabCompareRequest(BaseModel):
    """Body of ``POST /v1/sessions/{session_id}/lab`` (side-by-side "what would X recommend")."""

    model_config = _FORBID

    strategies: list[StrategyName] | None = Field(
        default=None,
        min_length=1,
        max_length=6,
        description="Strategies to compare (default: every registered one, active first).",
        json_schema_extra={"uniqueItems": True},
    )
    n: int = Field(default=12, ge=1, le=48)
    diversity: float = Field(
        default=DEFAULT_DIVERSITY,
        ge=0,
        le=1,
        description="Rounded to 0.01 before ranking and caching; the response echoes it.",
    )

    @model_validator(mode="after")
    def _unique(self) -> LabCompareRequest:
        if self.strategies is not None and len(set(self.strategies)) != len(self.strategies):
            raise ValueError("strategies must be unique")
        return self


class StrategyComparison(BaseModel):
    """What one strategy would recommend now, given the session's whole log."""

    strategy: StrategyName
    active: bool = Field(description="True for the session's active strategy.")
    items: list[ScoredItem]
    overlap_with_active: float = Field(
        ge=0, le=1, description="Share of these items that the active strategy also ranks."
    )
    replayed_events: int = Field(
        ge=0, description="Log events applied for this call (0 = state was cached or active)."
    )
    replay_ms: float = Field(ge=0)
    recommend_ms: float = Field(ge=0)
    cached: bool = Field(description="True when the whole result came from the cache.")
    state_summary: dict[str, Any]


class LabComparison(BaseModel):
    """Side-by-side recommendations of several strategies for one session (read-only)."""

    session_id: str = Field(json_schema_extra={"format": "uuid"})
    active_strategy: StrategyName
    event_count: int = Field(ge=0, description="Log length the comparison is computed at.")
    n: int = Field(ge=1)
    diversity: float = Field(ge=0, le=1)
    results: list[StrategyComparison]


class SetStrategyRequest(BaseModel):
    """Body of ``PUT /v1/sessions/{session_id}/strategy``."""

    model_config = _FORBID

    strategy: StrategyName


class StrategySwitched(BaseModel):
    """Result of a (possibly no-op) strategy switch."""

    session: Session
    previous_strategy: StrategyName
    replayed_events: int = Field(
        ge=0, description="Events applied to bring the target strategy's state up to date."
    )


# ---------------------------------------------------------------------------------- catalog


class ClusterSummary(BaseModel):
    """One k-medoids cluster of the served projection (for map labels / legends)."""

    id: int = Field(ge=-1)
    size: int = Field(ge=1)
    x: float = Field(description="Mean UMAP x of the cluster's points.")
    y: float = Field(description="Mean UMAP y of the cluster's points.")
    medoid_item_id: ItemId | None = None
    top_category: str


class CatalogMap(BaseModel):
    """Precomputed UMAP points of the whole catalog (columnar, index-aligned arrays)."""

    embedding: EmbeddingSpace
    projection_version: str
    item_ids: list[ItemId]
    x: list[float]
    y: list[float]
    cluster: list[Annotated[int, Field(ge=-1)]]
    category_index: list[Annotated[int, Field(ge=0)]]
    categories: list[str]
    thumbnail_url_template: str | None = None
    thumbnail_urls: list[str] | None = Field(
        default=None,
        description="Smallest image variant per point (index-aligned). Object keys are "
        "content-addressed, so no `{item_id}` template exists.",
    )
    clusters: list[ClusterSummary] | None = None


# ------------------------------------------------------------------------------------- eval


EvalReportView = Literal["full", "summary"]
"""``GET /v1/eval/report?view=``: the whole file, or the Evaluation page's summary of it."""


class EvalReport(BaseModel):
    """The evaluation harness output, served verbatim (only provenance fields are fixed)."""

    model_config = ConfigDict(extra="allow")

    schema_version: int = Field(ge=1)
    generated_at: datetime
    command: str = Field(description="Exact command that produced the report.")
    git_sha: str | None = None


# -------------------------------------------------------------------------------------- ops


class Health(BaseModel):
    """Liveness payload."""

    status: Literal["ok"]
    version: str


class ReadinessChecks(BaseModel):
    """Individual readiness checks (``Readiness.checks``)."""

    database: Literal["ok", "fail"]
    migrations: Literal["ok", "fail"] = Field(description="Alembic revision equals head.")
    catalog: Literal["ok", "fail"] = Field(
        description="CatalogView for every enabled embedding space is loaded in memory."
    )


class Readiness(BaseModel):
    """Readiness payload (200 ready / 503 not ready)."""

    status: Literal["ready", "not_ready"]
    checks: ReadinessChecks
