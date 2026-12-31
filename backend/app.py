"""FastAPI backend for semantic cross-media recommendations.

Run locally:
    uvicorn backend.app:app --reload
"""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from backend import auth, browse, library, people, suggest
from backend.audience import AudienceContext
from backend.domains import get_registry
from backend.ema_recommender import EMAEmbeddingStore
from backend.languages import NAMES
from backend.mysql_store import TOGGLE_EVENTS, AccountExistsError, MySQLStore
from backend.qdrant_recommender import QdrantRecommender
from backend.schemas import (
    AccountResponse,
    AuthConfigResponse,
    BrowseResponse,
    CreditsResponse,
    DomainSummary,
    DomainsResponse,
    GoogleLoginRequest,
    InteractionRequest,
    InteractionResponse,
    ItemRecommendRequest,
    ItemRecommendResponse,
    LibraryResponse,
    LoginRequest,
    PersonResponse,
    RecommendRequest,
    RecommendResponse,
    SignupRequest,
    StarterItem,
    StarterItemsResponse,
    StudioResponse,
    SuggestResponse,
    UserInteractionState,
    WatchOptionsResponse,
)
from backend.settings import get_settings
from backend.watch import WatchLookup, WatchUnavailable
from backend.web_lookup import LookupUnavailable


def _audience_for(payload: RecommendRequest | ItemRecommendRequest) -> AudienceContext:
    """Build the eligibility context for this request.

    Always builds one, including when the caller declares nothing. A request
    that says nothing about its viewer is not a request from an adult, and
    ``AudienceContext.effective_age`` already encodes that: an absent age
    resolves to ``UNKNOWN_AGE_CEILING`` (teen) rather than to unrestricted.

    Returning None here skipped that policy entirely, so an undeclared viewer
    was served 18+ items - while the UI sat above them stating "it caps at the
    teen ceiling and fails closed". The constraint layer was right; this was
    the only thing standing between it and the request.
    """
    return AudienceContext(
        age=payload.age,
        domain=payload.domain,
        safe_mode=payload.safe_mode,
    )


def _viewer(age: int | None, safe_mode: bool, domain: str | None = None) -> AudienceContext:
    """The same policy for the GET endpoints, whose viewer arrives as query parameters."""
    try:
        return AudienceContext(age=age, domain=domain, safe_mode=safe_mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _browse_type(content_type: str | None) -> str | None:
    if content_type is not None and content_type not in browse.TYPE_ROWS:
        raise HTTPException(status_code=400, detail=f"Unknown content type: {content_type}")
    return content_type


# ---------------------------------------------------------------------------
# Lifespan: initialize heavy singletons ONCE per worker process and clean up.
# This avoids the "qdrant_storage already locked" error that occurs when
# --reload spawns multiple processes and each tries to open the local DB.
# ---------------------------------------------------------------------------

def _look_up_heroes(recommender: QdrantRecommender) -> None:
    """Ask TMDB about today's front-page titles, so their lettering is there for the first visitor."""
    lookup = get_watch_lookup()
    for age in (None, 18):
        for content_type in (None, *browse.VISUAL_TYPES):
            for item in browse.hero_items(recommender, _viewer(age, False), content_type):
                try:
                    lookup.options(item["global_id"])
                except WatchUnavailable:
                    return


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---- startup ----
    app.state.recommender = QdrantRecommender()
    app.state.recommender.warm_up()
    browse.warm_up(app.state.recommender)
    suggest.warm_up(app.state.recommender)
    # One search loads the text model and the taste model, 4 s the first visitor used to wait.
    app.state.recommender.recommend("a quiet film about friendship", top_k=1)
    threading.Thread(target=_look_up_heroes, args=(app.state.recommender,), daemon=True).start()

    app.state.mysql_store = MySQLStore()

    # The recommender's own copy; a second one is another 185 MB. None when the files are missing.
    app.state.ema_store = app.state.recommender.ema_store

    yield  # server is running

    # ---- shutdown: release Qdrant file lock cleanly ----
    try:
        app.state.recommender.client.close()
    except Exception:
        pass


app = FastAPI(
    title="Cross-Media Recommendation API",
    version="0.2.0",
    description="Semantic recommendation API backed by Sentence-BERT and Qdrant.",
    lifespan=lifespan,
)

# A page of rows is 320 KB of JSON and about 80 KB compressed.
app.add_middleware(GZipMiddleware, minimum_size=2000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        "http://127.0.0.1:5175",
        "http://127.0.0.1:3000",
    ],
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Dependency helpers â€” read singletons from app.state (set in lifespan)
# ---------------------------------------------------------------------------

def get_recommender(request: Request) -> QdrantRecommender:
    return request.app.state.recommender


def get_mysql_store(request: Request) -> MySQLStore:
    # Every endpoint that takes a user id now needs the store for the account
    # check, including /recommend. A client that skipped the lifespan (a bare
    # TestClient) gets a fresh one; it opens a connection per call, so it costs
    # nothing until a request actually names an account.
    store = getattr(request.app.state, "mysql_store", None)
    return store if store is not None else MySQLStore()


def get_ema_store(request: Request) -> EMAEmbeddingStore | None:
    return request.app.state.ema_store


@lru_cache(maxsize=1)
def get_watch_lookup() -> WatchLookup:
    settings = get_settings()
    return WatchLookup(settings.tmdb_api_key, settings.watch_country)


@lru_cache(maxsize=1)
def get_people_lookup() -> people.PeopleLookup:
    return people.PeopleLookup(get_settings().tmdb_api_key)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Welcome to Cross-Media Recommendation API",
        "docs": "http://127.0.0.1:8000/docs",
        "health": "http://127.0.0.1:8000/health",
    }


@app.get("/search/suggest", response_model=SuggestResponse, response_model_exclude_none=True)
def search_suggest(
    q: str,
    limit: int = 8,
    age: int | None = Query(None, ge=0, le=120),
    safe_mode: bool = False,
    domain: str | None = None,
    recommender: QdrantRecommender = Depends(get_recommender),
) -> SuggestResponse:
    """Autocomplete over titles and people, under the same audience policy as /recommend."""
    return SuggestResponse(q=q, **suggest.suggest(recommender, q, _viewer(age, safe_mode, domain), limit))


@app.get("/browse", response_model=BrowseResponse, response_model_exclude_none=True)
def browse_catalogue(
    content_type: str | None = None,
    language: str | None = None,
    age: int | None = Query(None, ge=0, le=120),
    safe_mode: bool = False,
    recommender: QdrantRecommender = Depends(get_recommender),
) -> BrowseResponse:
    """The front page, or the page of one type, one language or both: a hero and rows of well-known titles."""
    audience = _viewer(age, safe_mode)
    content_type = _browse_type(content_type)
    if language is not None and language not in NAMES:
        raise HTTPException(status_code=400, detail=f"Unknown language: {language}")
    return BrowseResponse(
        hero=browse.hero_items(recommender, audience, content_type, language=language),
        rows=browse.browse_rows(recommender, audience, content_type, language),
        languages=browse.languages(recommender, audience, content_type),
    )


@app.get("/browse/liked/{user_id}", response_model=BrowseResponse, response_model_exclude_none=True)
def browse_liked(
    user_id: str,
    request: Request,
    content_type: str | None = None,
    age: int | None = Query(None, ge=0, le=120),
    safe_mode: bool = False,
    recommender: QdrantRecommender = Depends(get_recommender),
    store: MySQLStore = Depends(get_mysql_store),
) -> BrowseResponse:
    """"Because you liked ..." rows, from the live engine. Empty for someone with no likes yet."""
    auth.require_user_access(user_id, request, store)
    audience = _viewer(age, safe_mode)
    return BrowseResponse(rows=browse.because_you_liked(recommender, user_id, audience, _browse_type(content_type)))


@app.get("/domains", response_model=DomainsResponse)
def domains() -> DomainsResponse:
    """Advertise the verticals this deployment serves.

    Read straight from config/domains.yaml, so a client discovers new domains
    without a code change on either side.
    """
    registry = get_registry()
    return DomainsResponse(
        domains=[
            DomainSummary(
                name=spec.name,
                label=spec.label,
                description=spec.description,
                content_types=list(spec.content_types),
                risk_tier=spec.risk_tier,
                advisory=spec.advisory,
            )
            for spec in sorted(registry.domains.values(), key=lambda d: d.name)
        ],
        content_types=list(registry.content_type_names()),
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/kg/stats")
def kg_stats(recommender: QdrantRecommender = Depends(get_recommender)) -> dict[str, Any]:
    """Node and edge counts of the typed knowledge graph, by type."""
    return recommender.knowledge_graph.graph.stats()


# ---------------------------------------------------------------------------
# Accounts (see backend/auth.py)
# ---------------------------------------------------------------------------

@app.get("/auth/config", response_model=AuthConfigResponse)
def auth_config(store: MySQLStore = Depends(get_mysql_store)) -> AuthConfigResponse:
    return AuthConfigResponse(google_client_id=store.settings.google_client_id)


@app.post("/auth/signup", response_model=AccountResponse, status_code=201)
def signup(
    payload: SignupRequest,
    response: Response,
    store: MySQLStore = Depends(get_mysql_store),
) -> AccountResponse:
    email = auth.normalize_email(payload.email)
    display_name = payload.display_name.strip()
    if not display_name:
        raise HTTPException(status_code=400, detail="Enter your name.")
    auth.check_password(payload.password)

    try:
        existing = store.get_account_by_email(email)
        if existing is not None:
            raise _account_exists(existing)
        account = store.create_account(
            auth.new_account_id(),
            email,
            display_name,
            password_hash=auth.hash_password(payload.password),
        )
        return _start_session(response, store, account)
    except HTTPException:
        raise
    except AccountExistsError as exc:
        raise _account_exists(None) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Could not create the account: {exc}") from exc


@app.post("/auth/login", response_model=AccountResponse)
def login(
    payload: LoginRequest,
    response: Response,
    store: MySQLStore = Depends(get_mysql_store),
) -> AccountResponse:
    email = payload.email.strip().lower()
    throttle = auth.throttle_for(store)
    wait = throttle.retry_after_minutes(email)
    if wait:
        raise HTTPException(
            status_code=429,
            detail=f"Too many wrong passwords. Try again in {wait} minute{'s' if wait != 1 else ''}.",
        )

    try:
        account = store.get_account_by_email(email)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Could not check the account: {exc}") from exc

    if account is not None and not account.get("password_hash"):
        raise HTTPException(
            status_code=400,
            detail="This email signs in with Google. Use the Google button.",
        )
    if not auth.verify_password(account["password_hash"] if account else None, payload.password):
        throttle.fail(email)
        raise HTTPException(status_code=401, detail="Wrong email or password.")
    throttle.reset(email)

    try:
        return _start_session(response, store, account)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Could not start the session: {exc}") from exc


@app.post("/auth/google", response_model=AccountResponse)
def login_with_google(
    payload: GoogleLoginRequest,
    response: Response,
    store: MySQLStore = Depends(get_mysql_store),
) -> AccountResponse:
    client_id = store.settings.google_client_id
    if not client_id:
        raise HTTPException(status_code=503, detail="Google sign-in is not set up on this server.")
    try:
        claims = auth.verify_google_credential(payload.credential, client_id)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail="Google sign-in could not be verified.") from exc
    if not claims.get("email_verified"):
        raise HTTPException(status_code=401, detail="This Google account's email is not verified.")

    google_sub = str(claims["sub"])
    email = str(claims["email"]).strip().lower()
    display_name = (str(claims.get("name") or "").strip() or email.split("@")[0])[:120]

    try:
        account = store.get_account_by_google_sub(google_sub)
        if account is None:
            account = store.get_account_by_email(email)
            if account is None:
                account = store.create_account(
                    auth.new_account_id(), email, display_name, google_sub=google_sub
                )
            elif account.get("google_sub"):
                # Same address, different Google identity: the address was
                # reassigned, and the account belongs to its previous owner.
                raise HTTPException(
                    status_code=409,
                    detail="This email is linked to a different Google account.",
                )
            else:
                # Someone signed up with this email and a password. Google has
                # now proven who owns the address, so it becomes the same
                # account - see MySQLStore.link_google_account for why the
                # password goes.
                store.link_google_account(account["user_id"], google_sub)
                account = store.get_account(account["user_id"])
        return _start_session(response, store, account)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Could not sign in with Google: {exc}") from exc


@app.post("/auth/logout")
def logout(
    request: Request,
    response: Response,
    store: MySQLStore = Depends(get_mysql_store),
) -> dict[str, str]:
    token = request.cookies.get(auth.SESSION_COOKIE)
    if token:
        try:
            store.delete_session(auth.hash_token(token))
        except Exception:
            pass  # the cookie is cleared regardless; the row expires on its own
    auth.clear_session_cookie(response, store.settings)
    return {"status": "logged_out"}


@app.get("/auth/me", response_model=AccountResponse)
def me(request: Request, store: MySQLStore = Depends(get_mysql_store)) -> AccountResponse:
    try:
        account = auth.session_account(request, store)
        if account is None:
            raise HTTPException(status_code=401, detail="Not logged in.")
        return auth.account_response(account, store.count_interactions(account["user_id"]))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Could not check the session: {exc}") from exc


@app.delete("/auth/me")
def delete_me(
    request: Request,
    response: Response,
    store: MySQLStore = Depends(get_mysql_store),
) -> dict[str, str]:
    """Delete the logged-in account and everything recorded about it.

    Only the session's own account can be deleted - there is no user_id in the
    request to get wrong or to forge.
    """
    try:
        account = auth.session_account(request, store)
        if account is None:
            raise HTTPException(status_code=401, detail="Not logged in.")
        store.delete_account(account["user_id"])
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Could not delete the account: {exc}") from exc
    auth.clear_session_cookie(response, store.settings)
    return {"status": "deleted"}


@app.get("/onboarding/items", response_model=StarterItemsResponse)
def onboarding_items(
    recommender: QdrantRecommender = Depends(get_recommender),
) -> StarterItemsResponse:
    """Items a new account can pick from, so its first results are already its own."""
    return StarterItemsResponse(
        items=[
            StarterItem(**{key: str(value) for key, value in item.items() if key in StarterItem.model_fields})
            for item in recommender.starter_items()
        ]
    )


def _start_session(response: Response, store: MySQLStore, account: dict[str, Any]) -> AccountResponse:
    token, token_hash = auth.new_session_token()
    store.create_session(token_hash, account["user_id"], store.settings.session_days)
    auth.set_session_cookie(response, token, store.settings)
    return auth.account_response(account, store.count_interactions(account["user_id"]))


def _account_exists(account: dict[str, Any] | None) -> HTTPException:
    if account is not None and not account.get("password_hash"):
        detail = "An account with this email signs in with Google. Use the Google button."
    else:
        detail = "An account with this email already exists. Log in instead."
    return HTTPException(status_code=409, detail=detail)


# ---------------------------------------------------------------------------
# Recommendations and interactions
# ---------------------------------------------------------------------------

@app.post("/recommend", response_model=RecommendResponse)
def recommend(
    payload: RecommendRequest,
    request: Request,
    recommender: QdrantRecommender = Depends(get_recommender),
    store: MySQLStore = Depends(get_mysql_store),
) -> RecommendResponse:
    auth.require_user_access(payload.user_id, request, store)
    # Deliberately no retry without ``audience``. A fallback used to catch
    # TypeError and call recommend(query, top_k, content_type) again, so any
    # TypeError raised *inside* the recommender re-ran the search with no
    # eligibility gate and served the unfiltered page with a 200. An internal
    # error has to surface as a 500, never as unfiltered results.
    try:
        audience = _audience_for(payload)
        corrected = recommender.correct_query(payload.query) if payload.spellcheck else None
        results = recommender.recommend(
            corrected or payload.query,
            top_k=payload.top_k,
            content_type=payload.content_type,
            user_id=payload.user_id,
            audience=audience,
        )
        explain_hidden = getattr(recommender, "hidden_title_notice", None)
        notice = (
            explain_hidden(corrected or payload.query, payload.content_type, audience, results)
            if callable(explain_hidden)
            else None
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return RecommendResponse(
        query=payload.query,
        corrected_query=corrected,
        top_k=payload.top_k,
        content_type=payload.content_type,
        domain=payload.domain,
        advisory=audience.advisory(results) if audience else None,
        notice=notice if isinstance(notice, str) else None,
        results=results,
    )


@app.post("/recommend/item", response_model=ItemRecommendResponse)
def recommend_from_item(
    payload: ItemRecommendRequest,
    request: Request,
    recommender: QdrantRecommender = Depends(get_recommender),
    store: MySQLStore = Depends(get_mysql_store),
) -> ItemRecommendResponse:
    auth.require_user_access(payload.user_id, request, store)
    # No retry without ``audience`` - see recommend() above.
    try:
        audience = _audience_for(payload)
        results = recommender.recommend_from_item(
            payload.global_id,
            top_k=payload.top_k,
            content_type=payload.content_type,
            user_id=payload.user_id,
            audience=audience,
            # A type picked in the "Find similar" drawer: only what is linked
            # to the item or reads close to it, even if that is fewer than top_k.
            close_only=payload.content_type is not None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return ItemRecommendResponse(
        global_id=payload.global_id,
        top_k=payload.top_k,
        content_type=payload.content_type,
        domain=payload.domain,
        advisory=audience.advisory(results) if audience else None,
        results=results,
    )


@app.get("/watch/{global_id:path}", response_model=WatchOptionsResponse)
def watch_options(global_id: str, lookup: WatchLookup = Depends(get_watch_lookup)) -> WatchOptionsResponse:
    """Where to watch a film or show in the configured country, with its lettering, trailer and cast."""
    try:
        options = lookup.options(global_id)
    except WatchUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if options is None:
        raise HTTPException(status_code=404, detail="Only films and shows have watch options.")
    return WatchOptionsResponse(**options)


@app.get("/credits/{global_id:path}", response_model=CreditsResponse)
def title_credits(
    global_id: str,
    recommender: QdrantRecommender = Depends(get_recommender),
    lookup: people.PeopleLookup = Depends(get_people_lookup),
) -> CreditsResponse:
    """Who wrote a book or performs a song. Films and shows list their people in /watch."""
    position = recommender._catalog_position().get(global_id)
    if position is None:
        raise HTTPException(status_code=404, detail=f"Unknown item: {global_id}")
    row = recommender.catalog.iloc[position].fillna("")
    try:
        return CreditsResponse(people=lookup.credits(global_id, str(row["content_type"]).lower(), str(row["creators"])))
    except LookupUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/people/{ref:path}", response_model=PersonResponse, response_model_exclude_none=True)
def person_page(
    ref: str,
    age: int | None = Query(None, ge=0, le=120),
    safe_mode: bool = False,
    recommender: QdrantRecommender = Depends(get_recommender),
    lookup: people.PeopleLookup = Depends(get_people_lookup),
) -> PersonResponse:
    """One actor, director, author or musician, and their titles this viewer may see."""
    try:
        person = lookup.person(ref)
    except LookupUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if person is None:
        raise HTTPException(status_code=404, detail="Nobody is known by that reference.")
    ids = people.titles_by(recommender, person)
    return PersonResponse(**person, **people.page_items(recommender, ids, _viewer(age, safe_mode)))


@app.get("/studios/{ref}", response_model=StudioResponse, response_model_exclude_none=True)
def studio_page(
    ref: str,
    age: int | None = Query(None, ge=0, le=120),
    safe_mode: bool = False,
    recommender: QdrantRecommender = Depends(get_recommender),
    lookup: people.PeopleLookup = Depends(get_people_lookup),
) -> StudioResponse:
    """One production company or channel, and its titles this viewer may see."""
    try:
        studio = lookup.studio(ref)
    except LookupUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if studio is None:
        raise HTTPException(status_code=404, detail="No studio has that reference.")
    return StudioResponse(**studio, **people.page_items(recommender, studio["credits"], _viewer(age, safe_mode)))


@app.get("/library/{user_id}", response_model=LibraryResponse, response_model_exclude_none=True)
def user_library(
    user_id: str,
    request: Request,
    age: int | None = Query(None, ge=0, le=120),
    safe_mode: bool = False,
    recommender: QdrantRecommender = Depends(get_recommender),
    store: MySQLStore = Depends(get_mysql_store),
) -> LibraryResponse:
    """What this person liked, saved, put off for later and finished, as far as this viewer may see it."""
    auth.require_user_access(user_id, request, store)
    try:
        kept = store.get_kept_ids(user_id, library.SHELVES.values())
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Could not read the library: {exc}") from exc
    return LibraryResponse(**library.shelves(recommender, kept, _viewer(age, safe_mode)))


@app.post("/interactions", response_model=InteractionResponse)
def log_interaction(
    payload: InteractionRequest,
    request: Request,
    store: MySQLStore = Depends(get_mysql_store),
    ema_store: EMAEmbeddingStore | None = Depends(get_ema_store),
) -> InteractionResponse:
    auth.require_user_access(payload.user_id, request, store)
    try:
        if not store.content_exists(payload.entity_id):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unknown entity_id: {payload.entity_id}. Use a real global_id "
                    "from /recommend results and make sure scripts.load_catalog_mysql ran."
                ),
            )
        store.log_interaction(payload.model_dump())
        # The buttons are toggles, so the same event logged a second time switches
        # it off. Un-liking must not pull the taste vector toward the item again.
        switched_off = (
            ema_store is not None
            and payload.event_type in TOGGLE_EVENTS
            and not store.get_user_interaction_state(payload.user_id, payload.entity_id)[payload.event_type]
        )
        if ema_store is not None and not switched_off:
            current_vector = store.get_user_ema_vector(payload.user_id)
            updated_vector = ema_store.update_profile_vector(
                current_vector,
                payload.entity_id,
                payload.event_type,
                payload.event_value,
                alpha=store.settings.ema_alpha,
            )
            if updated_vector is not None:
                store.update_user_ema_vector(payload.user_id, updated_vector)
    except HTTPException:
        raise
    except ImportError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Could not log interaction: {exc}",
        ) from exc

    return InteractionResponse(
        status="ok",
        user_id=payload.user_id,
        entity_id=payload.entity_id,
        event_type=payload.event_type,
    )


@app.get("/interactions/{user_id}/{entity_id:path}", response_model=UserInteractionState)
def get_interaction_state(
    user_id: str,
    entity_id: str,
    request: Request,
    store: MySQLStore = Depends(get_mysql_store),
) -> UserInteractionState:
    """Return the current interaction state (likes, bookmarks, rating, etc.) for
    a specific user + content entity combination."""
    auth.require_user_access(user_id, request, store)
    try:
        state = store.get_user_interaction_state(user_id, entity_id)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Could not fetch interaction state: {exc}",
        ) from exc

    return UserInteractionState(
        user_id=user_id,
        entity_id=entity_id,
        view=state["view"],
        like=state["like"],
        bookmark=state["bookmark"],
        watch_later=state["watch_later"],
        skip=state["skip"],
        complete=state["complete"],
        rating=state["rating"],
    )
