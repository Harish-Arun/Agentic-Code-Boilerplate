# NNP-AI — Production Readiness Changes Required

> **Database strategy**: MongoDB (local dev) → AWS DocumentDB (production).
> SQLite and PostgreSQL are optional fallbacks via config switch.
> All changes below follow a dependency-ordered structure — each section builds on the previous.

---

## Table of Contents

1. [Modular Code Split — Reduce Cognitive Complexity](#1-modular-code-split--reduce-cognitive-complexity)
2. [ORM Strategy — Beanie (MongoDB) + SQLAlchemy (SQL Fallback)](#2-orm-strategy--beanie-mongodb--sqlalchemy-sql-fallback)
3. [Database — MongoDB as Primary](#3-database--mongodb-as-primary)
4. [Checkpointers — LangGraph State Persistence (MongoDB)](#4-checkpointers--langgraph-state-persistence-mongodb)
5. [ISV Mock System — MCP Tool](#5-isv-mock-system--mcp-tool)
6. [Container Infrastructure](#6-container-infrastructure)
7. [Configuration Changes](#7-configuration-changes)
8. [Code Quality & Cleanup](#8-code-quality--cleanup)
9. [Testing Pyramid](#9-testing-pyramid)
10. [Security](#10-security)
11. [Junk & Dead Code Removal](#11-junk--dead-code-removal)

---

## 1. Modular Code Split — Reduce Cognitive Complexity

### Why this comes first

Every subsequent change (ORM adoption, database rewrite, testing) becomes **dramatically simpler** when files have a single responsibility. Splitting first means each ORM migration, bug fix, or test targets one small focused file — not a 900-line monolith.

Tools like SonarQube, Pylint, and Radon flag:
- **Single Responsibility Principle** — one file, one reason to change
- **McCabe Cyclomatic Complexity** — too many branches per function
- **LOC thresholds** — >300 lines per file triggers a warning

### Current violations

| File | Lines | Responsibilities | Severity |
|------|-------|-----------------|----------|
| `shared/adapters/database.py` | 891 | ABC + 3 adapter implementations + factory | Critical |
| `agents/main.py` | 587 | Request models + response models + serialization utils + lifespan + 6 endpoint groups | Critical |
| `shared/config/loader.py` | 481 | 15+ config model classes + env substitution + loader | High |
| `shared/models/schemas.py` | 449 | 12 conceptual model groups in one file | Medium |
| `api-service/routers/documents.py` | 441 | CRUD + ISV stub + operations + reference blobs | Medium |

---

### 1.1 — Split `agents/main.py` (587 lines → 5 files)

**Current** — everything in one file:
```
agents/main.py  (587 lines)
  ├── Request/Response models      (lines 48–118)
  ├── _safe_serialize()            (lines 120–141)
  ├── _collect_thinking_traces()   (lines 144–162)
  ├── _build_signature_payload()   (lines 165–183)
  ├── lifespan()                   (lines 189–214)
  ├── App factory + middleware      (lines 220–233)
  ├── Health endpoints             (lines 239–257)
  ├── /run, /resume, /status       (lines 263–410)
  ├── /run/extraction, /run/sig    (lines 416–457)
  └── /run/verify                  (lines 460–570)
```

**Target**:
```
agents/
  main.py                         # App factory + lifespan + middleware only (~50 lines)
  models/
    __init__.py
    requests.py                   # RunWorkflowRequest, ResumeWorkflowRequest, VerifySignatureRequest
    responses.py                  # WorkflowResult, WorkflowStateResponse, VerifySignatureResponse
  routers/
    __init__.py
    workflow.py                   # GET /health, GET /, POST /run, POST /resume, GET /status/{id}
    verification.py               # POST /run/verify
    debug.py                      # POST /run/extraction, POST /run/signature (dev/debug only)
  services/
    __init__.py
    serialization.py              # _safe_serialize(), _collect_thinking_traces(), _build_signature_payload()
    scoring_details.py            # build_scoring_details() — deduplicated from verification.py
```

**`agents/main.py` after split** (~50 lines):
```python
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routers import workflow, verification, debug

@asynccontextmanager
async def lifespan(app: FastAPI):
    # checkpointer + workflow init only
    ...
    yield

app = FastAPI(title="NNP-AI Agents", lifespan=lifespan)
app.add_middleware(CORSMiddleware, ...)
app.include_router(workflow.router)
app.include_router(verification.router, prefix="/run")
app.include_router(debug.router, prefix="/run", tags=["Debug"])
```

---

### 1.2 — Split `shared/adapters/database.py` (891 lines → 5 files)

**Target**:
```
shared/adapters/
  __init__.py                     # Re-exports DatabaseAdapter + get_database_adapter (unchanged API)
  database/
    __init__.py                   # exports get_database_adapter factory
    base.py                       # DatabaseAdapter ABC + DOCUMENT_MUTABLE_FIELDS constants
    beanie_adapter.py             # BeanieAdapter (MongoDB primary — ~80 lines after §2)
    sqlalchemy_adapter.py         # SQLAlchemyAdapter (SQLite + Postgres — ~100 lines after §2)
    mongo_raw_adapter.py          # MongoAdapter raw Motor fallback (keep temporarily during migration)
```

Each adapter file has **one class, one responsibility**.

---

### 1.3 — Split `shared/config/loader.py` (481 lines → 7 files)

**Target**:
```
shared/config/
  __init__.py                     # exports get_config, load_config, clear_config_cache
  loader.py                       # load_config(), get_config(), _substitute_env_vars() only (~80 lines)
  models/
    __init__.py                   # exports AppConfig + all sub-models
    database.py                   # SQLiteConfig, PostgresConfig, MongoConfig, DynamoDBConfig, DatabaseConfig
    llm.py                        # GeminiConfig, OpenAIConfig, AzureConfig, LLMConfig
    agents.py                     # RetryConfig, CheckpointConfig, AgentConfig
    mcp.py                        # MCPServerConfig, MCPToolsConfig, MCPConfig
    infrastructure.py             # ServicesConfig, StorageConfig, IngestionConfig, FeatureConfig, LoggingConfig
    business.py                   # MetricThresholdsConfig, DecisionThresholdsConfig, ExtractionRulesConfig,
                                  # AuthenticationConfig, HITLConfig, PromptsConfig, BusinessConfig
    isv.py                        # ISVConfig (new — from §7.4)
    app.py                        # AppConfig (top-level, imports all above)
```

**Why**: `business.py` changes (threshold tweaks) don't require touching `database.py` or `llm.py`. Each file is ~30–60 lines.

---

### 1.4 — Split `shared/models/schemas.py` (449 lines → 6 files)

**Target**:
```
shared/models/
  __init__.py                     # unchanged — re-exports everything
  schemas/                        # replace single schemas.py with a package
    __init__.py                   # re-exports all (keeps backward compatibility)
    documents.py                  # DocumentStatus enum, Document, DocumentCreate,
                                  # DocumentUpdate, OperationEntry
    extraction.py                 # FieldBoundingBox, PaymentField, ExtractedPayment
    signatures.py                 # BoundingBox, SignatureDetection, SimilarityFactors,
                                  # ReferenceSignature, SignatureVerification
    agent_state.py                # AgentState, StateHistoryEntry, ExtractionAttempt,
                                  # SignatureDetectionAttempt, VerificationAttempt
    processing.py                 # ProcessingRequest, ProcessingResult,
                                  # LLMThinkingMetadata, LLMResponse
    api.py                        # HealthResponse, ErrorResponse
    isv.py                        # ISVLookupRequest, ISVSignatory, ISVLookupResponse
  metrics.py                      # unchanged (already separate and clean)
  scoring.py                      # unchanged — but remove print() statements
```

---

### 1.5 — Split `api-service/routers/documents.py`

**Target**:
```
api-service/routers/
  __init__.py
  documents.py                    # CRUD only: list, get, create, upload, update, delete, status-history
  operations.py                   # /operations/list endpoint
  isv.py                          # /isv/lookup — delegates to MCP ISV tool
```

---

### 1.6 — Split `mcp-tools/main.py`

Currently clean at 161 lines. Minor improvement — extract tool registration:

```
mcp-tools/
  main.py                         # MCP server init + custom routes (/health, /, /tools) only
  tool_registry.py                # register_all_tools(mcp, config, enabled_tools)
  tools/
    ...existing tools...
    isv_mock_tool.py              # NEW (§5.1)
```

---

### 1.7 — Complexity Targets After Split

| File | Current Lines | Target Lines | Responsibilities |
|------|--------------|--------------|-----------------|
| `agents/main.py` | 587 | ~50 | 1: app factory |
| `agents/routers/workflow.py` | — | ~120 | 1: workflow endpoints |
| `agents/routers/verification.py` | — | ~80 | 1: /run/verify |
| `agents/services/serialization.py` | — | ~60 | 1: response building |
| `shared/adapters/database/base.py` | — | ~90 | 1: ABC + constants |
| `shared/adapters/database/beanie_adapter.py` | — | ~80 | 1: Beanie implementation |
| `shared/config/loader.py` | 481 | ~80 | 1: load + cache |
| `shared/config/models/business.py` | — | ~80 | 1: business rules |
| `shared/models/schemas/documents.py` | — | ~60 | 1: document models |

Every file under 150 lines. Every file with one reason to change.

---

### 1.8 — Backward Compatibility

All splits use the `__init__.py` re-export pattern. No consumer code needs to change:

```python
# This import still works after the split
from models import AgentState, DocumentStatus, ExtractedPayment

# Because shared/models/__init__.py re-exports from the new subpackages
```

Same applies to `shared/config`, `shared/adapters`, and `agents/models`.

---

## 2. ORM Strategy — Beanie (MongoDB) + SQLAlchemy (SQL Fallback)

### Python equivalents of Hibernate / Spring JPA

| Java | Python equivalent | Role |
|------|-------------------|------|
| Spring Data MongoDB + `@Document` | **Beanie** | Async MongoDB ODM — primary choice |
| JPA / Hibernate + `@Entity` | **SQLAlchemy 2.0 async** | SQL ORM — SQLite/Postgres fallback |
| Flyway / Liquibase | **Alembic** (SQLAlchemy) / **Beanie migrations** | Schema migrations |
| `@Repository` interface | Beanie's built-in `.find()`, `.save()`, `.delete()` | Repository pattern |
| `@Indexed` | `Indexed(str)` field type in Beanie | MongoDB index declaration |
| `@PrePersist` / `@PostUpdate` | Beanie `before_event` / `after_event` hooks | Lifecycle callbacks |

---

### 2.1 — Primary: Beanie ODM for MongoDB

**Beanie** is an async ODM built on **Motor** (already in use) and **Pydantic v2** (already in use).

**Install**:
```
beanie>=1.26.0    # add to shared/requirements.txt
```

**Beanie document models** — replace the custom `MongoAdapter`:

```python
# shared/models/documents.py  (new Beanie version)
from beanie import Document, Indexed, before_event, Replace, Insert
from pymongo import IndexModel, ASCENDING, DESCENDING
from typing import Optional
from datetime import datetime

class DocumentRecord(Document):
    """Beanie document — replaces MongoAdapter.create/get/update/delete."""

    source: str
    uploaded_by: str
    status: Indexed(str)                    # auto-indexed, like @Indexed in Spring
    raw_file_path: Optional[str] = None
    extracted_data: dict = {}
    signature_result: dict = {}
    authentication_result: dict = {}
    feedback: dict = {}
    metadata: dict = {}
    thinking_traces: list = []
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    @before_event(Replace)                  # like @PreUpdate in JPA
    def set_updated_at(self):
        self.updated_at = datetime.utcnow()

    class Settings:
        name = "documents"                  # MongoDB collection name
        indexes = [
            IndexModel([("status", ASCENDING), ("created_at", DESCENDING)]),
            IndexModel([("uploaded_by", ASCENDING)]),
            IndexModel([("created_at", DESCENDING)]),
        ]


class StatusHistoryRecord(Document):
    """Append-only audit of every status transition."""

    document_id: Indexed(str)
    from_status: Optional[str] = None
    to_status: str
    changed_at: datetime = Field(default_factory=datetime.utcnow)
    changed_by: Optional[str] = None
    reason: Optional[str] = None

    class Settings:
        name = "document_status_history"
        indexes = [
            IndexModel([("document_id", ASCENDING)]),
            IndexModel([("to_status", ASCENDING)]),
        ]


class AuditLogRecord(Document):
    """Field-level audit trail."""

    document_id: Indexed(str)
    changed_by: str
    change_type: str           # field_edit | status_transition | ai_extraction | human_override
    field_changes: dict = {}
    reason: str = ""
    changed_at: datetime = Field(default_factory=datetime.utcnow)

    class Settings:
        name = "audit_log"
```

**Beanie init** in service lifespan:
```python
from beanie import init_beanie
from motor.motor_asyncio import AsyncIOMotorClient
from models.documents import DocumentRecord, StatusHistoryRecord, AuditLogRecord

@asynccontextmanager
async def lifespan(app: FastAPI):
    client = AsyncIOMotorClient(config.database.mongo.uri)
    await init_beanie(
        database=client.get_default_database(),
        document_models=[DocumentRecord, StatusHistoryRecord, AuditLogRecord]
    )
    app.state.db_client = client
    yield
    client.close()
```

**CRUD with Beanie** (replaces ~400 lines of `MongoAdapter` boilerplate):

```python
# CREATE
doc = DocumentRecord(source="manual", uploaded_by="ops", status="INGESTED")
await doc.insert()                             # like repository.save()

# READ
doc = await DocumentRecord.get(document_id)    # like repository.findById()

# FIND with filter
docs = await DocumentRecord.find(
    DocumentRecord.status == "PENDING_KEYER"
).sort(-DocumentRecord.created_at).skip(offset).limit(limit).to_list()

# UPDATE (partial)
await doc.set({DocumentRecord.status: "PROCESSING"})   # like repository.save()

# DELETE
await doc.delete()                             # like repository.delete()

# COUNT
total = await DocumentRecord.find(DocumentRecord.status == status).count()
```

---

### 2.2 — SQL Fallback: SQLAlchemy 2.0 Async + Alembic

For SQLite (local no-Docker dev) and PostgreSQL (optional), use SQLAlchemy 2.0 with async.

**Install**:
```
sqlalchemy[asyncio]>=2.0.0   # add to shared/requirements.txt
alembic>=1.13.0               # add to shared/requirements.txt
aiosqlite>=0.19.0             # already present
asyncpg>=0.29.0               # already present
```

**Model definition** (replaces raw `CREATE TABLE` SQL):
```python
# shared/db/sql_models.py
from sqlalchemy import Column, String, DateTime, Text, func
from sqlalchemy.orm import DeclarativeBase

class Base(DeclarativeBase):
    pass

class DocumentTable(Base):
    __tablename__ = "documents"

    id                   = Column(String, primary_key=True)
    source               = Column(String)
    uploaded_by          = Column(String)
    status               = Column(String, index=True)
    raw_file_path        = Column(String)
    extracted_data       = Column(Text, default="{}")
    signature_result     = Column(Text, default="{}")
    authentication_result= Column(Text, default="{}")
    feedback             = Column(Text, default="{}")
    metadata             = Column(Text, default="{}")
    thinking_traces      = Column(Text, default="[]")
    created_at           = Column(DateTime(timezone=True), server_default=func.now())
    updated_at           = Column(DateTime(timezone=True), onupdate=func.now())
```

**Migrations with Alembic** (replaces inline `ALTER TABLE` hacks):
```bash
alembic init alembic/
alembic revision --autogenerate -m "add_feedback_and_auth_result"
alembic upgrade head
```

---

### 2.3 — Adapter Layer After ORM Adoption

The `DatabaseAdapter` ABC stays as the interface. Implementations simplify dramatically:

| Current | After ORM |
|---------|-----------|
| `MongoAdapter` — 350 lines of raw Motor queries | `BeanieAdapter` — ~80 lines delegating to Beanie document methods |
| `SQLiteAdapter` — 320 lines of raw aiosqlite | `SQLAlchemyAdapter` — ~100 lines delegating to async session |
| `PostgresAdapter` — 280 lines of raw asyncpg | Shares `SQLAlchemyAdapter` (same ORM, different engine URL) |

The factory simplifies to:
```python
def get_database_adapter(config) -> DatabaseAdapter:
    if config.database.type == "mongo":
        return BeanieAdapter()       # init_beanie called in lifespan
    elif config.database.type in ("sqlite", "postgres"):
        return SQLAlchemyAdapter(engine)
```

---

## 3. Database — MongoDB as Primary

### 3.1 — Fix `DOCUMENT_MUTABLE_FIELDS` (Blocking Bug — Fix Immediately)

**File**: `shared/adapters/database.py` — line 12

**Problem**: `feedback` and `authentication_result` are written by `documents.py` (line 244–247) and `processing.py` (`resume_document_async`), but they are **not in `DOCUMENT_MUTABLE_FIELDS`**. They are silently dropped on every `update_document` call across all adapters.

> **Note**: This bug must be fixed immediately regardless of ORM migration timeline. The ORM migration (§2) will eventually eliminate `DOCUMENT_MUTABLE_FIELDS` entirely, but until then this blocks correct operation.

```python
# BEFORE
DOCUMENT_MUTABLE_FIELDS = {
    "source", "uploaded_by", "status", "raw_file_path",
    "extracted_data", "signature_result", "thinking_traces",
}

DOCUMENT_JSON_FIELDS = {"extracted_data", "signature_result", "thinking_traces"}

# AFTER
DOCUMENT_MUTABLE_FIELDS = {
    "source", "uploaded_by", "status", "raw_file_path",
    "extracted_data", "signature_result", "thinking_traces",
    "authentication_result",   # ADD
    "feedback",                # ADD
    "metadata",                # ADD
}

DOCUMENT_JSON_FIELDS = {
    "extracted_data", "signature_result", "thinking_traces",
    "authentication_result",   # ADD
    "feedback",                # ADD
    "metadata",                # ADD
}
```

---

### 3.2 — MongoDB Adapter Fixes (Pre-ORM / Transitional)

These fixes apply to the current raw `MongoAdapter` and keep it working correctly until Beanie replaces it (§2). If you do the ORM migration first, skip this section.

**File**: `shared/adapters/database.py` — `MongoAdapter` class (line 716)

**Problems**:
- `create_document` missing `thinking_traces`, `feedback`, `authentication_result`, `metadata`
- `connect()` creates no indexes — full collection scans
- No TLS / auth support for AWS DocumentDB
- `_id` vs `id` mapping inconsistent (datetime objects not serialized)
- `get_document_status_history` returns raw `ObjectId` — crashes serialization

**Fix `connect()`** — add indexes + TLS:
```python
async def connect(self) -> None:
    from motor.motor_asyncio import AsyncIOMotorClient

    kwargs = {}
    if self.tls_ca_file:
        kwargs["tls"] = True
        kwargs["tlsCAFile"] = self.tls_ca_file
    if self.retry_writes is False:
        kwargs["retryWrites"] = False      # DocumentDB requires retryWrites=false

    self.client = AsyncIOMotorClient(self.uri, **kwargs)
    self.db = self.client.get_default_database()

    # Create indexes
    await self.db.documents.create_index("status")
    await self.db.documents.create_index("created_at")
    await self.db.documents.create_index("uploaded_by")
    await self.db.documents.create_index([("status", 1), ("created_at", -1)])
    await self.db.document_status_history.create_index("document_id")
    await self.db.audit_log.create_index("document_id")
```

**Fix `create_document()`** — add all missing fields:
```python
doc = {
    "_id":                  document.get("id", str(uuid.uuid4())),
    "source":               document.get("source", "manual"),
    "uploaded_by":          document.get("uploaded_by", "system"),
    "status":               initial_status,
    "raw_file_path":        document.get("raw_file_path", ""),
    "extracted_data":       document.get("extracted_data", {}),
    "signature_result":     document.get("signature_result", {}),
    "authentication_result":document.get("authentication_result", {}),
    "feedback":             document.get("feedback", {}),
    "metadata":             document.get("metadata", {}),
    "thinking_traces":      document.get("thinking_traces", []),
    "created_at":           datetime.utcnow(),
    "updated_at":           datetime.utcnow(),
}
```

**Fix `_row_to_dict()` → `_doc_to_dict()`**:
```python
def _doc_to_dict(self, doc: dict) -> dict:
    doc["id"] = str(doc.pop("_id"))
    doc.setdefault("thinking_traces", [])
    doc.setdefault("authentication_result", {})
    doc.setdefault("feedback", {})
    doc.setdefault("metadata", {})
    for field in ("created_at", "updated_at"):
        if isinstance(doc.get(field), datetime):
            doc[field] = doc[field].isoformat()
    return doc
```

**New `__init__` signature** for DocumentDB TLS:
```python
def __init__(self, uri: str, tls_ca_file: str = None, retry_writes: bool = True):
    self.uri = uri
    self.tls_ca_file = tls_ca_file
    self.retry_writes = retry_writes
    self.client = None
    self.db = None
```

---

### 3.3 — Add `audit_log` Collection

Add a new abstract method to `DatabaseAdapter` and implement in MongoDB:

```python
@abstractmethod
async def log_audit(
    self,
    document_id: str,
    changed_by: str,
    change_type: str,         # 'field_edit' | 'status_transition' | 'ai_extraction' | 'human_override'
    field_changes: dict,      # {"field_name": {"old": ..., "new": ...}}
    reason: str = ""
) -> None: ...
```

> With Beanie (§2.1), this becomes simply `await AuditLogRecord(...).insert()`.

---

### 3.4 — Fix SQLite Adapter (Fallback)

**File**: `shared/adapters/database.py` — `SQLiteAdapter`

- Add `feedback TEXT DEFAULT '{}'`, `authentication_result TEXT DEFAULT '{}'`, `metadata TEXT DEFAULT '{}'` to `CREATE TABLE`
- Enable WAL mode: `PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;`
- Use column names (not positional indexes) in `_row_to_dict` — use `cursor.description` or row factory
- Replace inline `ALTER TABLE` migration with versioned migration check

> With SQLAlchemy + Alembic (§2.2), all of this becomes ORM-managed migrations.

---

### 3.5 — Update `get_database_adapter` Factory

```python
def get_database_adapter(config) -> DatabaseAdapter:
    db_config = config.database
    if db_config.type == "mongo":
        return MongoAdapter(
            uri=db_config.mongo.uri,
            tls_ca_file=db_config.mongo.tls_ca_file or None,
            retry_writes=db_config.mongo.retry_writes,
        )
    elif db_config.type == "postgres":
        pg = db_config.postgres
        return PostgresAdapter(pg.host, pg.port, pg.database, pg.user, pg.password)
    elif db_config.type == "sqlite":
        return SQLiteAdapter(db_config.sqlite.path)
    else:
        raise ValueError(f"Unsupported database type: {db_config.type!r}. Use: mongo, postgres, sqlite")
```

---

### 3.6 — Update `MongoConfig` in Config Loader

**File**: `shared/config/loader.py` — line 33

```python
class MongoConfig(BaseModel):
    uri: str = "mongodb://localhost:27017/nnp_ai"
    tls_ca_file: str = ""              # path to CA bundle for DocumentDB
    retry_writes: bool = True          # set False for DocumentDB
    min_pool_size: int = 5
    max_pool_size: int = 50
    server_selection_timeout_ms: int = 5000
```

---

## 4. Checkpointers — LangGraph State Persistence (MongoDB)

### 4.1 — MongoDB as the Checkpointer Backend (Primary)

LangGraph has an **official MongoDB checkpointer** package: `langgraph-checkpoint-mongodb`.
No custom implementation needed.

**Install**:
```
pip install langgraph-checkpoint-mongodb
```

Add to `agents/requirements.txt`:
```
langgraph-checkpoint-mongodb>=0.1.0
```

**Async usage** (required for FastAPI + Motor):
```python
from langgraph.checkpoint.mongodb.aio import AsyncMongoDBSaver
from motor.motor_asyncio import AsyncIOMotorClient

# In agents/main.py lifespan:
@asynccontextmanager
async def lifespan(app: FastAPI):
    config = get_config()
    mongo_client = AsyncIOMotorClient(config.database.mongo.uri)

    async with AsyncMongoDBSaver.from_conn_string(config.database.mongo.uri) as checkpointer:
        workflow, _ = create_workflow(config, checkpointer=checkpointer)
        app.state.workflow    = workflow
        app.state.mongo_client = mongo_client
        yield

    mongo_client.close()
```

**Sync usage** (for reference / scripts):
```python
from langgraph.checkpoint.mongodb import MongoDBSaver
from pymongo import MongoClient

client = MongoClient("<connection-string>")
checkpointer = MongoDBSaver(client)
app = graph.compile(checkpointer=checkpointer)
```

**Collections created automatically**:

| Collection | Contents |
|------------|----------|
| `checkpoints` | One document per `thread_id` — full serialized `AgentState` snapshot |
| `checkpoint_writes` | Pending writes buffer between graph steps |
| `checkpoint_blobs` | Large binary state (if any channel value is oversized) |

All collections live in the same database as `documents` and `document_status_history` — single connection, single backup, single monitoring.

**DocumentDB compatibility**:
The package uses PyMongo under the hood. Supply the DocumentDB URI with TLS flags:
```
mongodb://user:pass@cluster.docdb.amazonaws.com:27017/nnp_ai?tls=true&tlsCAFile=/certs/global-bundle.pem&replicaSet=rs0&retryWrites=false
```

**Why MongoDB checkpointer over SQLite**:

| | SQLite checkpointer (current) | MongoDB checkpointer |
|-|-------------------------------|---------------------|
| Survives container restart | Only if volume mounted | Yes — same DB as documents |
| HA / multi-replica agents | No (file lock) | Yes (DocumentDB replica set) |
| Same connection pool | No (separate file handle) | Yes (shared Motor client) |
| Backup / restore | Manual `.db` file copy | Same MongoDB backup |
| Works on DocumentDB (prod) | No | Yes |
| Separate volume needed | Yes | No — stored in MongoDB |

---

### 4.2 — Fix Fallback Behavior

**File**: `agents/main.py` — line 206

**Problem**: Falls back to `MemorySaver` silently. HITL state lost on any restart.

**Change**: In production (`ENVIRONMENT=production`), raise a startup error instead of falling back:

```python
if not checkpointer and os.environ.get("ENVIRONMENT") == "production":
    raise RuntimeError(
        "MongoDB checkpointer required in production. "
        "Ensure MONGO_URI is configured and langgraph-checkpoint-mongodb is installed."
    )
```

In development, log a loud WARNING if falling back to `MemorySaver`.

---

### 4.3 — Add Checkpoint Namespace (Environment Isolation)

**File**: `agents/main.py`

```python
# BEFORE
thread_id = f"doc_{document_id}"

# AFTER
env = os.environ.get("ENVIRONMENT", "development")
thread_id = f"{env}:doc_{document_id}"
```

---

### 4.4 — Update `app_config.yaml` Checkpointing Section

```yaml
agents:
  checkpointing:
    enabled: true
    backend: "mongo"           # primary: mongo | fallback: memory (dev only)
```

---

### 4.5 — Remove SQLite Checkpointer Dependencies

Remove from `agents/requirements.txt`:
```
# REMOVE — no longer needed
langgraph-checkpoint-sqlite
aiosqlite  # (if only used for checkpointer)
```

Remove `get_checkpoint_db_path()` from `agents/graph/workflow.py` — checkpoints are now in MongoDB, no file path needed.

Remove the `nnp_checkpoints` volume from `docker-compose.yml` if it was only for SQLite checkpoints.

---

## 5. ISV Mock System — MCP Tool

### 5.1 — Create `mcp-tools/tools/isv_mock_tool.py`

**New file** — full ISV mock implementing the `ISVLookupRequest / ISVLookupResponse` contract from `shared/models/schemas.py`.

**Data source**: A seeded JSON file at `data/isv/accounts.json` (or MongoDB `isv_accounts` collection). Loaded at startup.

**Schema for `accounts.json`**:
```json
{
  "60-01-01:12345678": {
    "sort_code": "60-01-01",
    "account_number": "12345678",
    "account_name": "Acme Ltd",
    "account_type": "T9",
    "rule_code": "99",
    "freeform_rule": "Any one to sign",
    "signatories": [
      {
        "sigId": "SIG001",
        "signerName": "MS VALERIE HANDO",
        "signerRole": "AUTHORISED_SIGNATORY",
        "groupCode": "A",
        "desCode": 0,
        "reference_image": "ref_1.txt"
      }
    ]
  }
}
```

**MCP tools to register**:

| Tool name | Description |
|-----------|-------------|
| `isv_lookup` | Look up account by `account_number` + `sort_code` → `ISVLookupResponse` |
| `isv_get_signatory` | Get single signatory by `sigId` → `ISVSignatory` |
| `isv_list_accounts` | List all seeded accounts (admin/test use) |
| `isv_add_account` | Seed a new test account at runtime |

**Important**: `isv_lookup` must load the actual base64 signature blob from `data/reference/<reference_image>` and embed it in `ISVSignatory.signatureGif`.

---

### 5.2 — Remove ISV Logic from `documents.py`

**File**: `api-service/routers/documents.py` — lines 362–440

The `_load_reference_blobs()` helper and `isv_lookup` endpoint currently hardcode stub data. Once the ISV MCP tool is live, the API endpoint delegates to it:

```python
@router.post("/isv/lookup", response_model=ISVLookupResponse)
async def isv_lookup(body: ISVLookupRequest, request: Request):
    """Proxy to ISV MCP tool — or real ISV in production."""
    mcp_url = os.environ.get("MCP_SERVICE_URL", "http://mcp-tools:8002")
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(f"{mcp_url}/tools/isv_lookup", json=body.model_dump())
        resp.raise_for_status()
        return ISVLookupResponse(**resp.json())
```

---

### 5.3 — Register ISV Tool in `mcp-tools/main.py`

```python
from tools.isv_mock_tool import register_isv_tools

if "isv" in enabled_tools:
    register_isv_tools(mcp, config)
```

---

### 5.4 — Add ISV Accounts Seed Data

**New file**: `data/isv/accounts.json`

Seed at least 3 test accounts with different signing rules:
- Single signatory
- Any one of two signatories
- Both must sign (joint)

---

## 6. Container Infrastructure

### 6.1 — Add MongoDB to `docker-compose.yml`

```yaml
mongo:
  image: mongo:7.0
  restart: unless-stopped
  ports:
    - "27017:27017"
  environment:
    MONGO_INITDB_DATABASE: nnp_ai
  volumes:
    - mongo_data:/data/db
  networks:
    - nnp-network
  healthcheck:
    test: ["CMD", "mongosh", "--eval", "db.adminCommand('ping')"]
    interval: 30s
    timeout: 10s
    retries: 5
    start_period: 20s
```

Add `mongo_data` to the top-level `volumes:` section.

All Python services should `depends_on: mongo` with `condition: service_healthy`.

---

### 6.2 — Fix `VITE_API_URL` for Container Builds

**Problem**: `VITE_API_URL=http://localhost:${API_PORT:-8000}` is baked into Vite at build time. Inside a browser hitting containerised Nginx, the API must be reached via reverse proxy.

**Fix**: Configure Nginx as reverse proxy:

```nginx
# frontend/nginx.conf
location /api/ {
    proxy_pass http://api-service:8000/;
}
```

Remove `VITE_API_URL` build arg. In frontend, use relative paths:
```js
const BASE_URL = import.meta.env.VITE_API_URL || '';
```

---

### 6.3 — Add `restart: unless-stopped` to All Services

Every service in `docker-compose.yml` needs:
```yaml
restart: unless-stopped
```

---

### 6.4 — Add Resource Limits

```yaml
deploy:
  resources:
    limits:
      cpus: "1.0"
      memory: 1G
    reservations:
      memory: 256M
```

---

### 6.5 — Use Named Volumes

```yaml
volumes:
  mongo_data:
  nnp_data:          # replaces bind-mount ./data:/data
```

Keep bind-mounts for development via `docker-compose.override.yml`.

---

### 6.6 — Remove Direct Port Exposure for Internal Services

In production, only frontend/nginx and api-service need external ports. `agents` (8001) and `mcp-tools` (8002) should be internal:

```yaml
agents:
  expose:
    - "8001"
  # No "ports:" — internal only
```

---

### 6.7 — Multi-Stage Dockerfiles

Rewrite all three Python service Dockerfiles:

```dockerfile
# Stage 1 — install deps
FROM python:3.11-slim AS builder
WORKDIR /install
COPY requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

# Stage 2 — runtime
FROM python:3.11-slim
COPY --from=builder /root/.local /root/.local
WORKDIR /app
COPY . .
ENV PATH=/root/.local/bin:$PATH
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Files: `api-service/Dockerfile`, `agents/Dockerfile`, `mcp-tools/Dockerfile`

---

### 6.8 — Add `.dockerignore` Files

Each service needs:
```
**/__pycache__
**/*.pyc
**/.env
**/data/
**/scripts/
**/.git
**/*.db
**/*.db-wal
**/*.db-shm
```

---

## 7. Configuration Changes

### 7.1 — Default Database to MongoDB

**File**: `config/app_config.yaml`

```yaml
database:
  type: "${DATABASE_TYPE:-mongo}"    # CHANGE default from sqlite to mongo

  mongo:
    uri: "${MONGO_URI:-mongodb://mongo:27017/nnp_ai}"
    tls_ca_file: "${MONGO_TLS_CA_FILE:-}"
    retry_writes: ${MONGO_RETRY_WRITES:-true}
```

---

### 7.2 — Update `.env.example`

```bash
# DATABASE — Primary: MongoDB (local) / DocumentDB (prod)
DATABASE_TYPE=mongo
MONGO_URI=mongodb://mongo:27017/nnp_ai

# DocumentDB (prod) — uncomment and fill in
# MONGO_URI=mongodb://user:pass@cluster.docdb.amazonaws.com:27017/nnp_ai?tls=true&tlsCAFile=/certs/global-bundle.pem&replicaSet=rs0&retryWrites=false
# MONGO_TLS_CA_FILE=/certs/global-bundle.pem
# MONGO_RETRY_WRITES=false

# SQLite fallback (local no-docker dev only)
# DATABASE_TYPE=sqlite
# DATABASE_PATH=./data/nnp_ai.db

# Postgres fallback
# DATABASE_TYPE=postgres
# POSTGRES_HOST=localhost
# POSTGRES_DB=nnp_ai
# POSTGRES_USER=admin
# POSTGRES_PASSWORD=changeme
```

---

### 7.3 — Remove Legacy Config Shims

**File**: `shared/config/loader.py` — lines 327–331

```python
# REMOVE these legacy top-level fields from AppConfig
prompts: PromptsConfig = Field(default_factory=PromptsConfig)
document_states: List[str] = Field(...)
```

Migrate all consumers to `config.business.prompts` and `config.business.document_states`.

---

### 7.4 — Add ISV Section to App Config

**File**: `config/app_config.yaml`

```yaml
isv:
  mode: "${ISV_MODE:-mock}"          # mock | live
  mock_accounts_file: "${DATA_DIR:-./data}/isv/accounts.json"
  live_url: "${ISV_LIVE_URL:-}"
  live_api_key: "${ISV_API_KEY:-}"
```

Add `ISVConfig` model to `shared/config/loader.py` (or `shared/config/models/isv.py` after §1.3 split).

---

### 7.5 — Add ISV Tool to MCP Enabled List

**File**: `config/app_config.yaml`

```yaml
mcp:
  tools:
    enabled:
      - extraction
      - signature_detection
      - signature_verification
      - ocr
      - pdf_utils
      - signature_provider
      - isv                 # ADD
```

---

## 8. Code Quality & Cleanup

### 8.1 — Remove `sys.path.insert` Hacks

The Dockerfiles already set `ENV PYTHONPATH=/app/shared:$PYTHONPATH`.
Remove all `sys.path.insert(0, ...)` from:
- `agents/main.py`
- `agents/graph/nodes/extraction.py`
- `agents/graph/nodes/signature_detection.py`
- `agents/graph/nodes/verification.py`
- `mcp-tools/main.py`
- `mcp-tools/tools/*.py`
- `api-service/main.py`
- `api-service/routers/*.py`

For local dev without Docker, add a `pyproject.toml` with editable install of `shared`.

---

### 8.2 — Replace `print()` with Structured Logging

**All files** — replace `print(f"...")` with Python `logging`:

```python
import logging
logger = logging.getLogger(__name__)

# Replace
print(f"✅ MCP connection established...")
# With
logger.info("mcp_connection_established", extra={"document_id": ...})
```

Add structured JSON logging in each service:
```python
import logging
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format='{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}'
)
```

---

### 8.3 — Fix CORS in Agents Service

**File**: `agents/main.py` — line 228

```python
# BEFORE — security vulnerability
allow_origins=["*"],
allow_credentials=True,

# AFTER
ALLOWED_ORIGINS = os.environ.get(
    "CORS_ORIGINS",
    "http://localhost:3000,http://localhost:5173,http://api-service:8000"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    ...
)
```

---

### 8.4 — Deduplicate `scoring_details` Builder

Same `scoring_details` dict construction in two places:
- `agents/main.py` — line 508
- `agents/graph/nodes/verification.py` — line 316

**Fix**: Extract into `shared/models/scoring.py`:
```python
def build_scoring_details(metrics_score: dict) -> dict:
    """Build scoring details dict from FIV metrics_score response."""
    ...
```

Import and call from both locations.

---

### 8.5 — Fix `lru_cache` on `load_config` for Test Isolation

**File**: `shared/config/loader.py`

`@lru_cache()` causes config to bleed between tests. Add:
```python
def clear_config_cache():
    """Call in test teardown to reset cached config."""
    load_config.cache_clear()
```

---

### 8.6 — Remove Dead Code in Workflow Conditional Edge

**File**: `agents/graph/workflow.py` — line 41

```python
# DEAD: extracted_payment can only be non-None if extraction_attempts[-1].success == True
return "continue" if extracted_payment else "end"
```

Simplify based on `extraction_attempts` check.

---

### 8.7 — Deduplicate `PyMuPDF` in agents requirements

**File**: `agents/requirements.txt` — lines 21 and 31

Remove the duplicate `PyMuPDF>=1.23.0` entry.

---

## 9. Testing Pyramid

### 9.1 — Add `pytest` Configuration

**New file**: `pytest.ini`
```ini
[pytest]
testpaths = tests
asyncio_mode = auto
python_files = test_*.py
python_classes = Test*
python_functions = test_*
```

**New file**: `pyproject.toml`
```toml
[tool.coverage.run]
source = ["shared", "api-service", "agents", "mcp-tools"]
omit = ["tests/*", "scripts/*", "*/__pycache__/*"]

[tool.coverage.report]
fail_under = 75
```

---

### 9.2 — Unit Tests

```
tests/
  unit/
    shared/
      test_config_loader.py          # load_config() with yaml + env override + cache clear
      test_document_status.py        # DocumentStatus transitions, enum values
      test_schemas.py                # AgentState.add_history, add_extraction_attempt
      test_scoring.py                # FIV scoring, M1-M7 metric thresholds, veto logic
      test_database_mongo.py         # MongoAdapter / BeanieAdapter CRUD with mongomock
      test_database_sqlite.py        # SQLiteAdapter / SQLAlchemyAdapter CRUD with in-memory
    agents/
      test_extraction_node.py        # extraction_node() with mocked MCP client
      test_detection_node.py         # signature_detection_node() with mocked MCP client
      test_verification_node.py      # verification_node() with mocked MCP client
      test_workflow_edges.py         # should_continue_after_extraction/detection logic
    mcp_tools/
      test_isv_mock.py               # isv_lookup() with seeded accounts.json
      test_signature_provider.py     # get_reference_signature() file scan
      test_pdf_utils.py              # crop_region, pdf_to_images with sample PDF
```

---

### 9.3 — Integration Tests

```
tests/
  integration/
    test_api_documents.py            # Full CRUD via FastAPI TestClient
    test_api_upload.py               # File upload → document created
    test_api_processing.py           # /process/document → PENDING_KEYER flow
    test_api_resume_keyer.py         # /process/resume human_role=keyer
    test_api_resume_auth.py          # /process/resume human_role=authenticator
    test_api_resume_verifier.py      # /process/resume human_role=verifier accept/reject
    test_api_verify.py               # /process/verify single signature
    test_api_isv_lookup.py           # /documents/isv/lookup with mock data
    test_workflow_full.py            # Full LangGraph run with MemorySaver + mocked MCP
```

---

### 9.4 — E2E Tests

```
tests/
  e2e/
    test_happy_path.py               # Upload → AI extract → keyer → auth → verifier accept
    test_rejection_cycle.py          # Verifier rejects → doc returns to PENDING_KEYER
    test_isv_real_flow.py            # ISV lookup → signatory select → verify
```

---

### 9.5 — Shared Test Fixtures

**New file**: `tests/conftest.py`

```python
import pytest
from mongomock_motor import AsyncMongoMockClient

@pytest.fixture
async def mongo_db():
    """In-memory MongoDB mock for unit tests."""
    client = AsyncMongoMockClient()
    db = client["nnp_ai_test"]
    yield db
    client.close()

@pytest.fixture
def sample_pdf_path(tmp_path):
    """Copy a tiny test PDF to a temp directory."""
    ...

@pytest.fixture
def mock_mcp_client():
    """Mock MCP client that returns pre-canned extraction/verification results."""
    ...
```

---

### 9.6 — Test Dependencies

**New file**: `tests/requirements.txt`
```
pytest>=8.0.0
pytest-asyncio>=0.23.0
pytest-cov>=4.1.0
httpx>=0.26.0           # AsyncClient for FastAPI tests
mongomock-motor>=0.0.21 # In-memory MongoDB for unit tests
respx>=0.20.0           # HTTP mock for httpx calls
```

---

## 10. Security

### 10.1 — Add API Key Middleware (Internal Services)

All three Python services should validate a shared internal API key for service-to-service calls:

```python
# shared/middleware/api_key.py
from fastapi import Request, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware

class APIKeyMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.url.path in ("/health", "/"):
            return await call_next(request)
        key = request.headers.get("X-API-Key")
        expected = os.environ.get("INTERNAL_API_KEY", "")
        if expected and key != expected:
            raise HTTPException(status_code=401, detail="Unauthorized")
        return await call_next(request)
```

Add `INTERNAL_API_KEY` to `.env.example` and all service environments in `docker-compose.yml`.

---

### 10.2 — Restrict CORS Origins

See §8.3 — remove `allow_origins=["*"]` from `agents/main.py`.

---

### 10.3 — File Upload Validation

**File**: `api-service/routers/documents.py` — `upload_document()`

```python
ALLOWED_EXTENSIONS = {".pdf"}
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB

if not file.filename or Path(file.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
    raise HTTPException(status_code=400, detail="Only PDF files are accepted")
```

---

### 10.4 — Update `.gitignore`

```gitignore
# Runtime databases
data/*.db
data/*.db-wal
data/*.db-shm
data/checkpoints/

# Generated data
data/debug/
data/signatures/

# Credentials
.env
*.pem
*.key
```

---

## 11. Junk & Dead Code Removal

| What | Where | Action |
|------|-------|--------|
| All `data/signatures/*.png` UUIDs | `data/signatures/` | Delete, add to `.gitignore` |
| `data/debug/` directory | `data/debug/` | Delete, add to `.gitignore` |
| Sample PDFs in `data/uploads/` | `data/uploads/` | Delete, use fixtures in tests |
| `data/mmp_ai.db`, `data/checkpoints.db*` | `data/` | Delete, add to `.gitignore` |
| `scripts/test_*.py` | `scripts/` | Migrate to `tests/`, delete originals |
| Legacy `DocumentStatus` enum aliases | `shared/models/schemas.py:23` | Remove `EXTRACTED`, `AUTHENTICATED`, `VERIFIED`, `AWAITING_APPROVAL`, `REVIEW_PENDING`, `APPROVED`, `DISPATCHED` — keep HITL states only |
| Legacy `prompts` + `document_states` on `AppConfig` | `shared/config/loader.py:327` | Remove after migrating consumers to `config.business.*` |
| Duplicate `PyMuPDF` entry | `agents/requirements.txt:31` | Remove second entry |
| `data/reference/ref_1.txt` hardcoded stub | `api-service/routers/documents.py:396` | Replace with ISV accounts seed file |

---

## Implementation Phases

### Phase 0 — Foundation (do this before any feature work)

**Goal**: Clean architecture. Every file has one responsibility. No behavior changes.

- [ ] §1.1 Split `agents/main.py` → `routers/`, `models/`, `services/`
- [ ] §1.2 Split `shared/adapters/database.py` → per-adapter files
- [ ] §1.3 Split `shared/config/loader.py` → `config/models/` package
- [ ] §1.4 Split `shared/models/schemas.py` → `schemas/` package
- [ ] §1.5 Split `api-service/routers/documents.py` → extract ISV + operations
- [ ] §3.1 Fix `DOCUMENT_MUTABLE_FIELDS` (critical bug — do immediately)
- [ ] §8.1 Remove all `sys.path.insert` hacks
- [ ] §8.7 Deduplicate `PyMuPDF` dep

### Phase 1 — ORM + Database (MongoDB-first)

**Goal**: Type-safe database layer with Beanie. MongoDB is production-ready.

- [ ] §2.1 Install Beanie, define `DocumentRecord`, `StatusHistoryRecord`, `AuditLogRecord`
- [ ] §2.2 Install SQLAlchemy 2.0 async + Alembic for SQL fallback
- [ ] §2.3 Replace raw adapters with `BeanieAdapter` + `SQLAlchemyAdapter`
- [ ] §3.2 Fix MongoDB adapter (indexes, TLS, missing fields) — transitional if Beanie not yet done
- [ ] §3.3 Add `audit_log` collection
- [ ] §3.5 Update `get_database_adapter` factory
- [ ] §3.6 Update `MongoConfig` with TLS/pool settings

### Phase 2 — Checkpointer + ISV + Containers

**Goal**: MongoDB checkpointing, ISV mock tool, fully containerized.

- [ ] §4.1 Install `langgraph-checkpoint-mongodb`, wire `AsyncMongoDBSaver`
- [ ] §4.2 Fix MemorySaver fallback behavior (error in prod, warn in dev)
- [ ] §4.3 Add checkpoint namespace for environment isolation
- [ ] §4.4 Update checkpointing config to `backend: "mongo"`
- [ ] §4.5 Remove SQLite checkpointer dependencies
- [ ] §5.1 Create ISV mock MCP tool (`isv_mock_tool.py`)
- [ ] §5.2 Refactor ISV endpoint to delegate to MCP
- [ ] §5.3 Register ISV tool in `mcp-tools/main.py`
- [ ] §5.4 Add ISV seed data
- [ ] §6.1 Add MongoDB to `docker-compose.yml`
- [ ] §6.2 Fix `VITE_API_URL` / Nginx reverse proxy
- [ ] §6.3–§6.8 Docker improvements (restart, limits, volumes, multi-stage, dockerignore)

### Phase 3 — Configuration + Code Quality

**Goal**: Clean config, structured logging, no dead code.

- [ ] §7.1 Default database to `mongo` in config
- [ ] §7.2 Update `.env.example`
- [ ] §7.3 Remove legacy config shims
- [ ] §7.4 Add ISV config section
- [ ] §7.5 Add ISV to MCP enabled tools
- [ ] §8.2 Replace `print()` with structured logging
- [ ] §8.3 Fix CORS in agents service
- [ ] §8.4 Deduplicate `scoring_details` builder
- [ ] §8.5 Fix `lru_cache` for test isolation
- [ ] §8.6 Remove dead workflow edge code
- [ ] §11 Remove all junk files and dead code

### Phase 4 — Testing

**Goal**: Full testing pyramid with 75%+ coverage.

- [ ] §9.1 Add `pytest.ini` + `pyproject.toml`
- [ ] §9.5 Add `conftest.py` with shared fixtures
- [ ] §9.6 Install test dependencies
- [ ] §9.2 Unit tests (all modules)
- [ ] §9.3 Integration tests (API + workflow)
- [ ] §9.4 E2E smoke tests

### Phase 5 — Security Hardening

**Goal**: Production-ready security posture.

- [ ] §10.1 API key middleware for internal services
- [ ] §10.2 Restrict CORS origins
- [ ] §10.3 File upload validation
- [ ] §10.4 Update `.gitignore`
