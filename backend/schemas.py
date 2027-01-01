"""API schemas for the recommendation backend."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints

from backend.domains import get_registry

# Content types are declared in config/domains.yaml, not here: a Literal would
# have to be edited every time a vertical is added, which is the coupling the
# domain registry exists to remove. Validation happens in the recommender via
# ``normalize_content_type``, which raises with the list of valid aliases.
ContentType = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
DomainName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

InteractionType = Literal[
    "view",
    "click",
    "like",
    "bookmark",
    "watch_later",
    "rating",
    "skip",
    "complete",
]


class RecommendRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural-language search query.")
    user_id: str | None = Field(None, description="Optional user id for personalization.")
    top_k: int = Field(10, ge=1, le=50, description="Number of results to return.")
    content_type: ContentType | None = Field(
        None,
        description="Optional filter for a single content type (movie, book, health, ...).",
    )
    domain: DomainName | None = Field(
        None,
        description="Optional filter for a whole vertical (entertainment, health, industry).",
    )
    age: int | None = Field(
        None,
        ge=0,
        le=120,
        description="Viewer age. Drives the audience eligibility pre-filter.",
    )
    safe_mode: bool = Field(
        False,
        description="Cap results at family-appropriate content regardless of age.",
    )
    spellcheck: bool = Field(
        True,
        description=(
            "Fix near-miss typos before searching. The response's corrected_query "
            "says what was searched; send false to search the query exactly as typed."
        ),
    )


class ItemRecommendRequest(BaseModel):
    global_id: str = Field(..., min_length=1, description="Catalog item id to recommend from.")
    user_id: str | None = Field(None, description="Optional user id for personalization.")
    top_k: int = Field(10, ge=1, le=50, description="Number of results to return.")
    content_type: ContentType | None = Field(
        None,
        description="Optional filter for a single content type (movie, book, health, ...).",
    )
    domain: DomainName | None = Field(
        None,
        description="Optional filter for a whole vertical (entertainment, health, industry).",
    )
    age: int | None = Field(
        None,
        ge=0,
        le=120,
        description="Viewer age. Drives the audience eligibility pre-filter.",
    )
    safe_mode: bool = Field(
        False,
        description="Cap results at family-appropriate content regardless of age.",
    )


class RecommendationItem(BaseModel):
    global_id: str
    content_type: str
    source: str
    source_id: str
    title: str = ""
    description: str = ""
    creators: str = ""
    categories: str = ""
    release_date: str = ""
    popularity: float | str = ""
    backdrop_url: str = ""
    rating: float | str = ""
    image_url: str = ""
    domain: str = ""
    maturity: str = ""
    audience_min_age: int | str = ""
    risk_tier: int | str = ""
    # ISO 639 code of the language it was made in, and its title there when that differs.
    language: str = ""
    original_title: str = ""
    score: float
    # How this row was retrieved, when it was not the vector search: "creator"
    # for a cast/director hit, "title" for an exact or contained title, and
    # "keyword" for a token or phrase match. Absent on a purely semantic result.
    # Declared here or Pydantic drops it before the client ever sees it.
    match_kind: str | None = None
    # Fixed score of a creator or title match (weight 1); None on a semantic result.
    match_score: float | None = None
    semantic_score: float | None = None
    # Prominence in [0, 1] (backend/prominence.py), weighted by POPULARITY_WEIGHT.
    popularity_score: float | None = None
    # Category / content-type affinity and repeat-item penalties from the
    # interaction history; already included in "score".
    preference_bonus: float | None = None
    graph_score: float | None = None
    ema_score: float | None = None
    kg_score: float | None = None
    # Best knowledge-graph path behind kg_score, e.g. item -DIRECTED_BY-> person
    # <-DIRECTED_BY- liked item, and the same path as one readable sentence.
    kg_path: list[dict[str, Any]] | None = None
    kg_explanation: str | None = None
    # How often people buy this close to the user's likes, and the like behind most of it.
    purchase_score: float | None = None
    purchase_with: str | None = None
    profile_score: float | None = None
    # Per-signal weight overrides for this result, e.g. {"kg": 0.8} on
    # "more like this", where the graph weighs more than on a text query.
    signal_weights: dict[str, float] | None = None
    # Set when the query was "movies like X": the title the results resemble.
    similar_to: str | None = None


class RecommendResponse(BaseModel):
    query: str
    # Set when a typo was fixed before searching: the results answer this
    # query, not the one typed, and the UI has to say so.
    corrected_query: str | None = None
    top_k: int
    content_type: str | None
    domain: str | None = None
    # Set when the request targets a regulated domain, so the UI can show it.
    advisory: str | None = None
    # Set when the exact title searched for exists but the audience filter
    # withholds it, so an empty or substituted page is never unexplained.
    notice: str | None = None
    results: list[RecommendationItem]


class ItemRecommendResponse(BaseModel):
    global_id: str
    top_k: int
    content_type: str | None
    domain: str | None = None
    advisory: str | None = None
    results: list[RecommendationItem]


class InteractionRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    entity_id: str = Field(..., min_length=1)
    event_type: InteractionType
    event_value: float | None = None
    context: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class InteractionResponse(BaseModel):
    status: str
    user_id: str
    entity_id: str
    event_type: str


class UserInteractionState(BaseModel):
    """Current interaction state for a user+entity pair."""
    user_id: str
    entity_id: str
    # Boolean flags for toggle-able interactions
    view: bool = False
    like: bool = False
    bookmark: bool = False
    watch_later: bool = False
    skip: bool = False
    complete: bool = False
    # Last rating (1-5), or 0 if none
    rating: float = 0


class SuggestItem(BaseModel):
    """A single autocomplete suggestion."""
    label: str
    hint: str
    kind: str  # "title" | "person" | "hidden"
    query: str  # text to place in the search box when chosen
    image_url: str | None = None
    # On a "hidden" title only: the age that would show it.
    min_age: int | None = None


class SuggestResponse(BaseModel):
    q: str
    suggestions: list[SuggestItem]
    # Titles that match but need an age this viewer has not given.
    hidden: list[SuggestItem] = []


class BrowseItem(RecommendationItem):
    """A catalogue item shown for browsing: nothing was searched, so it may have no score."""

    score: float | None = None


class BrowseRow(BaseModel):
    title: str
    content_type: str
    ranked: bool = False
    # The liked item a "Because you liked ..." row starts from.
    seed: BrowseItem | None = None
    items: list[BrowseItem]


class LanguageSummary(BaseModel):
    """A language with a page of its own, and how many titles it has there."""

    code: str
    name: str
    titles: int
    # The kinds of title that fill a row there.
    types: list[str]


class BrowseResponse(BaseModel):
    hero: list[BrowseItem] = []
    rows: list[BrowseRow]
    languages: list[LanguageSummary] = []


class Shelf(BaseModel):
    """Titles someone keeps for one reason, latest first."""

    items: list[BrowseItem]
    # How many more there are for someone who sets an age; 0 when one is set.
    hidden: int = 0


class LibraryResponse(BaseModel):
    liked: Shelf
    saved: Shelf
    watch_later: Shelf
    finished: Shelf


class DomainSummary(BaseModel):
    """One vertical the engine can serve, as advertised by GET /domains."""

    name: str
    label: str
    description: str
    content_types: list[str]
    risk_tier: int
    advisory: str | None = None


class DomainsResponse(BaseModel):
    domains: list[DomainSummary]
    content_types: list[str]


# Accounts. Lengths are capped here; the rules a person can act on (a valid
# email, an 8-character password) are checked in backend.auth so the client
# gets one readable sentence back instead of a validation error list.

class SignupRequest(BaseModel):
    email: str = Field(..., max_length=254)
    password: str = Field(..., max_length=128)
    display_name: str = Field(..., max_length=120)


class LoginRequest(BaseModel):
    email: str = Field(..., max_length=254)
    password: str = Field(..., max_length=128)


class GoogleLoginRequest(BaseModel):
    # The ID token (a JWT) that Sign in with Google hands the page.
    credential: str = Field(..., min_length=1, max_length=8192)


class AccountResponse(BaseModel):
    user_id: str
    email: str
    display_name: str
    has_password: bool
    has_google: bool
    # Zero for a new account, which is how the client knows to offer the
    # "pick a few things you like" step before the first search.
    interaction_count: int = 0


class WatchProvider(BaseModel):
    name: str
    logo_url: str = ""


class WatchGroup(BaseModel):
    kind: str
    label: str
    providers: list[WatchProvider]


class CastMember(BaseModel):
    # Opens their page through GET /people/{ref}; empty when they have none.
    ref: str = ""
    name: str
    role: str = ""
    photo_url: str = ""


class StudioSummary(BaseModel):
    # Opens its page through GET /studios/{ref}.
    ref: str
    name: str
    logo_url: str = ""
    # ISO code of where it is based.
    country: str = ""


class WatchOptionsResponse(BaseModel):
    global_id: str
    country: str
    # TMDB's own page for this title's offers; empty when it lists none here.
    link: str = ""
    groups: list[WatchGroup]
    # The title's own lettering, the studio's trailer on YouTube, and who is in it.
    logo_url: str = ""
    trailer_key: str = ""
    tagline: str = ""
    runtime: int | None = None
    seasons: int | None = None
    episodes: int | None = None
    # TMDB's word for it: "Released", "Ended", "Returning Series".
    status: str = ""
    language: str = ""
    # US dollars, as TMDB records them.
    budget: int | None = None
    revenue: int | None = None
    # The director of a film, the creators of a show.
    made_by: list[CastMember] = []
    studios: list[StudioSummary] = []
    cast: list[CastMember] = []


class WebLink(BaseModel):
    name: str
    url: str


class PersonSummary(BaseModel):
    """An actor, director, author or musician."""

    ref: str
    # "screen", "author" or "artist".
    kind: str
    name: str
    jobs: list[str] = []
    photo_url: str = ""
    # As the source writes it: "1962-07-03", but also "8 October 1920" or "1947".
    born: str = ""
    died: str = ""
    place: str = ""
    bio: str = ""
    # Where the text comes from, which has to be credited.
    source: WebLink | None = None
    links: list[WebLink] = []


class CreditsResponse(BaseModel):
    people: list[PersonSummary]


class PersonResponse(PersonSummary):
    items: list[BrowseItem]
    # How many more there are for someone who sets an age; 0 when one is set.
    hidden: int = 0


class StudioResponse(StudioSummary):
    # "Studio" or "Channel".
    kind: str
    items: list[BrowseItem]
    hidden: int = 0


class StarterItem(BaseModel):
    global_id: str
    content_type: str
    title: str
    creators: str = ""
    image_url: str = ""
    # The genre this item was picked to stand for, shown on its card.
    genre: str = ""


class StarterItemsResponse(BaseModel):
    items: list[StarterItem]


class AuthConfigResponse(BaseModel):
    # Null when GOOGLE_CLIENT_ID is unset; the login page then hides the button.
    google_client_id: str | None = None
