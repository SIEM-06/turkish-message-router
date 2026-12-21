"""FastAPI service: ``/health``, ``/route`` and a single-page web UI at ``/``."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib import resources
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from message_router import __version__
from message_router.labels import INTENTS
from message_router.model import RouterModel

MAX_TEXT_LENGTH = 1000


class RouteRequest(BaseModel):
    """A message to route."""

    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH, examples=["transkript lazım"])


class FeatureWeight(BaseModel):
    feature: str
    kind: str = Field(..., description="'word' (stemmed word or bigram) or 'char' (n-gram)")
    weight: float


class RouteResponse(BaseModel):
    """Routing decision with the evidence behind it."""

    label: str | None
    label_title: str | None
    label_title_tr: str | None
    unit: str
    confidence: float
    decision: str = Field(..., description="'auto' or 'human_review'")
    threshold: float
    probabilities: dict[str, float]
    top_features: list[FeatureWeight]


def create_app(model_path: Path | str | None = None) -> FastAPI:
    """Build the application. The model is loaded once at start-up.

    If the artefact is missing the service still starts, ``/health`` reports
    ``model_loaded: false`` and ``/route`` answers 503, so a deployment problem is
    visible instead of crashing in a restart loop.
    """
    path = Path(model_path or os.environ.get("MESSAGE_ROUTER_MODEL", "models/router.joblib"))
    state: dict[str, Any] = {"model": None, "error": None}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            state["model"] = RouterModel.load(path)
        except FileNotFoundError as exc:
            state["error"] = str(exc)
        yield

    app = FastAPI(
        title="Turkish message router",
        version=__version__,
        description="Routes short Turkish messages to a unit, or to a human when unsure.",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        model: RouterModel | None = state["model"]
        return {
            "status": "ok" if model else "no_model",
            "model_loaded": model is not None,
            "version": __version__,
            "model": model.metadata.get("config_name") if model else None,
            "trained_at": model.metadata.get("trained_at") if model else None,
            "threshold": round(model.threshold, 4) if model else None,
            "detail": state["error"],
        }

    @app.get("/intents")
    def intents() -> list[dict[str, str]]:
        return [
            {"name": i.name, "title": i.title, "title_tr": i.title_tr, "unit": i.unit}
            for i in INTENTS
        ]

    @app.post("/route", response_model=RouteResponse)
    def route(request: RouteRequest) -> dict[str, Any]:
        model: RouterModel | None = state["model"]
        if model is None:
            raise HTTPException(status_code=503, detail=state["error"] or "model not loaded")
        # The message text is not logged or stored anywhere.
        result = model.route(request.text).to_dict()
        result.pop("text")
        return result

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return resources.files("message_router").joinpath("static/index.html").read_text("utf-8")

    return app
