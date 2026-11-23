"""
app/llmops/prompt_manager.py
Prompt Templates, Strict Versioning, Schema Validation, Testing, Diffing, Rollback & Credential Redaction.
"""
from __future__ import annotations

import difflib
import json
import logging
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import PROJECT_ROOT
from app.llmops.models import (
    PromptTemplateRecord,
    PromptTestRequest,
    PromptTestResult,
    PromptVersion,
)
from app.llmops.observability import record_trace
from app.llmops.provider_adapters import get_llm_adapter

logger = logging.getLogger(__name__)

PROMPT_DB_PATH = PROJECT_ROOT / "artifacts" / "llmops.db"

# Regex patterns for sanitizing sensitive credentials in prompt text
CREDENTIAL_PATTERNS = [
    (re.compile(r"sk-[a-zA-Z0-9_-]{20,}"), "[REDACTED_OPENAI_KEY]"),
    (re.compile(r"ghp_[a-zA-Z0-9]{30,}"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"AIza[0-9A-Za-z-_]{35}"), "[REDACTED_GEMINI_KEY]"),
    (re.compile(r"bearer\s+[a-zA-Z0-9_\-\.]{25,}", re.IGNORECASE), "Bearer [REDACTED_BEARER_TOKEN]"),
    (re.compile(r"(password|secret|apikey)\s*[:=]\s*['\"][^'\"]{6,}['\"]", re.IGNORECASE), r"\1: '[REDACTED_SECRET]'"),
]


def _resolve_db_path(db_path: str | Path | None = None) -> Path:
    p = Path(db_path) if db_path is not None else PROMPT_DB_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def sanitize_prompt_text(text: str) -> str:
    """Never expose credentials or API keys in stored prompt records."""
    sanitized = text
    for pattern, replacement in CREDENTIAL_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


def extract_template_variables(template: str) -> list[str]:
    """Extract variable names enclosed in {var} or {{var}}."""
    # Matches {{var}} or {var}
    vars_found = re.findall(r"\{\{?\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}?\}", template)
    return sorted(list(set(vars_found)))


def render_prompt_template(template: str, variables: dict[str, Any]) -> str:
    """Safely render template substituting variables."""
    rendered = template
    # Double curly braces first
    for k, v in variables.items():
        rendered = re.sub(r"\{\{\s*" + re.escape(k) + r"\s*\}\}", str(v), rendered)
        rendered = re.sub(r"\{\s*" + re.escape(k) + r"\s*\}", str(v), rendered)
    return rendered


def initialize_prompt_tables(db_path: str | Path | None = None) -> None:
    path = _resolve_db_path(db_path)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prompt_templates (
                name TEXT PRIMARY KEY,
                description TEXT NOT NULL DEFAULT '',
                current_version TEXT NOT NULL DEFAULT 'v1',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prompt_versions (
                version_id TEXT PRIMARY KEY,
                template_name TEXT NOT NULL,
                version TEXT NOT NULL,
                template TEXT NOT NULL,
                variables_json TEXT NOT NULL DEFAULT '[]',
                author TEXT NOT NULL DEFAULT 'engineer',
                commit_message TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (template_name) REFERENCES prompt_templates(name) ON DELETE CASCADE
            )
            """
        )
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_prompt_ver ON prompt_versions(template_name, version)")


def create_prompt_template(
    name: str,
    template: str,
    description: str = "",
    author: str = "engineer",
    commit_message: str = "Initial version",
    db_path: str | Path | None = None,
) -> PromptTemplateRecord:
    """Create a new prompt template with version 'v1'."""
    initialize_prompt_tables(db_path)
    path = _resolve_db_path(db_path)

    clean_name = name.strip()
    clean_template = sanitize_prompt_text(template)
    variables = extract_template_variables(clean_template)
    now = datetime.now(timezone.utc).isoformat()

    v1 = PromptVersion(
        version="v1",
        template=clean_template,
        variables=variables,
        author=author,
        commit_message=commit_message,
        created_at=now,
    )

    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT INTO prompt_templates (name, description, current_version, created_at, updated_at)
            VALUES (?, ?, 'v1', ?, ?)
            """,
            (clean_name, description, now, now),
        )
        conn.execute(
            """
            INSERT INTO prompt_versions (version_id, template_name, version, template, variables_json, author, commit_message, created_at)
            VALUES (?, ?, 'v1', ?, ?, ?, ?, ?)
            """,
            (
                f"{clean_name}-v1",
                clean_name,
                clean_template,
                json.dumps(variables),
                author,
                commit_message,
                now,
            ),
        )

    return PromptTemplateRecord(
        name=clean_name,
        description=description,
        current_version="v1",
        versions=[v1],
        created_at=now,
        updated_at=now,
    )


def add_prompt_version(
    name: str,
    template: str,
    author: str = "engineer",
    commit_message: str = "Update template",
    db_path: str | Path | None = None,
) -> PromptVersion:
    """Commit a new version (v2, v3, ...) to an existing prompt template."""
    initialize_prompt_tables(db_path)
    path = _resolve_db_path(db_path)

    clean_template = sanitize_prompt_text(template)
    variables = extract_template_variables(clean_template)
    now = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        tmpl = conn.execute("SELECT * FROM prompt_templates WHERE name = ?", (name,)).fetchone()
        if not tmpl:
            raise ValueError(f"Prompt template '{name}' does not exist.")

        # Determine next version
        rows = conn.execute("SELECT version FROM prompt_versions WHERE template_name = ?", (name,)).fetchall()
        versions = [r["version"] for r in rows]
        nums = [int(v.replace("v", "")) for v in versions if v.startswith("v") and v.replace("v", "").isdigit()]
        next_num = max(nums or [0]) + 1
        new_version_str = f"v{next_num}"

        pv = PromptVersion(
            version=new_version_str,
            template=clean_template,
            variables=variables,
            author=author,
            commit_message=commit_message,
            created_at=now,
        )

        conn.execute(
            """
            INSERT INTO prompt_versions (version_id, template_name, version, template, variables_json, author, commit_message, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                f"{name}-{new_version_str}",
                name,
                new_version_str,
                clean_template,
                json.dumps(variables),
                author,
                commit_message,
                now,
            ),
        )

        conn.execute(
            "UPDATE prompt_templates SET current_version = ?, updated_at = ? WHERE name = ?",
            (new_version_str, now, name),
        )

    return pv


def rollback_prompt_version(
    name: str,
    target_version: str,
    db_path: str | Path | None = None,
) -> PromptTemplateRecord:
    """Roll back active current_version to target_version."""
    initialize_prompt_tables(db_path)
    path = _resolve_db_path(db_path)
    now = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(path) as conn:
        ver = conn.execute(
            "SELECT * FROM prompt_versions WHERE template_name = ? AND version = ?",
            (name, target_version),
        ).fetchone()
        if not ver:
            raise ValueError(f"Version '{target_version}' for template '{name}' does not exist.")

        conn.execute(
            "UPDATE prompt_templates SET current_version = ?, updated_at = ? WHERE name = ?",
            (target_version, now, name),
        )

    return get_prompt_template(name, db_path=path)  # type: ignore[return-value]


def get_prompt_template(name: str, db_path: str | Path | None = None) -> PromptTemplateRecord | None:
    """Retrieve template and full version history."""
    initialize_prompt_tables(db_path)
    path = _resolve_db_path(db_path)

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        tmpl = conn.execute("SELECT * FROM prompt_templates WHERE name = ?", (name,)).fetchone()
        if not tmpl:
            return None

        v_rows = conn.execute(
            "SELECT * FROM prompt_versions WHERE template_name = ? ORDER BY created_at ASC", (name,)
        ).fetchall()

    versions = [
        PromptVersion(
            version=vr["version"],
            template=vr["template"],
            variables=json.loads(vr["variables_json"]),
            author=vr["author"],
            commit_message=vr["commit_message"],
            created_at=vr["created_at"],
        )
        for vr in v_rows
    ]

    return PromptTemplateRecord(
        name=tmpl["name"],
        description=tmpl["description"],
        current_version=tmpl["current_version"],
        versions=versions,
        created_at=tmpl["created_at"],
        updated_at=tmpl["updated_at"],
    )


def list_prompt_templates(db_path: str | Path | None = None) -> list[PromptTemplateRecord]:
    """List all prompt templates."""
    initialize_prompt_tables(db_path)
    path = _resolve_db_path(db_path)

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT name FROM prompt_templates ORDER BY updated_at DESC").fetchall()

    results = []
    for r in rows:
        record = get_prompt_template(r["name"], db_path=path)
        if record:
            results.append(record)
    return results


def diff_prompt_versions(
    name: str,
    v_a: str,
    v_b: str,
    db_path: str | Path | None = None,
) -> str:
    """Compute unified diff text between two prompt versions."""
    tmpl = get_prompt_template(name, db_path=db_path)
    if not tmpl:
        raise ValueError(f"Prompt template '{name}' not found.")

    v_map = {v.version: v.template for v in tmpl.versions}
    if v_a not in v_map:
        raise ValueError(f"Version '{v_a}' not found.")
    if v_b not in v_map:
        raise ValueError(f"Version '{v_b}' not found.")

    lines_a = v_map[v_a].splitlines(keepends=True)
    lines_b = v_map[v_b].splitlines(keepends=True)
    diff = difflib.unified_diff(lines_a, lines_b, fromfile=f"{name}:{v_a}", tofile=f"{name}:{v_b}")
    return "".join(diff)


def execute_prompt_test(req: PromptTestRequest, db_path: str | Path | None = None) -> PromptTestResult:
    """Render prompt template with test variables, execute via adapter, record trace."""
    rendered = render_prompt_template(req.template, req.variables)
    adapter = get_llm_adapter(req.provider, req.model)

    res = adapter.generate(rendered, temperature=req.temperature)
    in_tok = res["input_tokens"]
    out_tok = res["output_tokens"]
    lat = res["latency_ms"]

    # Record trace for test execution
    record_trace(
        provider=req.provider,
        model=req.model,
        prompt=rendered,
        completion=res["completion"],
        input_tokens=in_tok,
        output_tokens=out_tok,
        latency_ms=lat,
        status=res["status"],
        errors=res["errors"],
        metadata={"prompt_testing": True},
        db_path=db_path,
    )

    from app.llmops.observability import calculate_llm_cost
    cost = calculate_llm_cost(req.provider, req.model, in_tok, out_tok, db_path=db_path)

    return PromptTestResult(
        rendered_prompt=rendered,
        completion=res["completion"],
        input_tokens=in_tok,
        output_tokens=out_tok,
        estimated_cost_usd=cost,
        latency_ms=lat,
    )
