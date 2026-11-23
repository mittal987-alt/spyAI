"""
app/api/v1/router.py
Aggregates all v1 endpoint routers.

ARCHITECTURE NOTE
-----------------
app/main.py already defines all existing /api/v1/* routes inline (legacy style).
This new router is registered under /api/v1/arch/* to provide the clean
repository-backed architecture layer without conflicting with existing routes.

Migration path: once each legacy inline route is validated against its arch
counterpart, it will be removed from main.py and the arch prefix dropped.
"""
from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.endpoints.alerts import router as alerts_router
from app.api.v1.endpoints.health import router as health_router
from app.api.v1.endpoints.models import router as models_router
from app.api.v1.endpoints.rag import router as rag_router
from app.api.v1.endpoints.rules import router as rules_router
from app.api.v1.endpoints.traces import router as traces_router

# Using /api/v1/arch prefix to avoid conflicts with legacy main.py inline routes.
# This will be changed to /api/v1 once legacy routes are migrated.
v1_router = APIRouter(prefix="/api/v1/arch")

v1_router.include_router(health_router)
v1_router.include_router(alerts_router)
v1_router.include_router(models_router)
v1_router.include_router(rag_router)
v1_router.include_router(rules_router)
v1_router.include_router(traces_router)
