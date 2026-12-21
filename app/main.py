"""Demo entry point: ``uvicorn app.main:app --port 8000`` (or ``message-router serve``).

The model path comes from the MESSAGE_ROUTER_MODEL environment variable
(default ``models/router.joblib``). Train one first with ``message-router train``.
"""

from message_router.api import create_app

app = create_app()
