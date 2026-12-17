# NNP-AI - Manual Payments AI Platform

A modular, containerized, config-driven boilerplate for intelligent document processing with agentic AI.

## 🚀 Quick Start

```bash
# Clone and navigate
cd mmp-ai

# Copy environment template
cp .env.example .env

# Start all services with Docker
docker-compose up -d

# Check status
docker-compose ps
```

**Access Points:**
- Frontend: http://localhost:3000
- API Docs: http://localhost:8000/docs
- Agents API: http://localhost:8001
- MCP Tools: http://localhost:8002

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Frontend (React+Vite)                     │
│                     :3000 - OPS Portal                       │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│                   API Service (FastAPI)                      │
│                    :8000 - REST API                          │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│                  Agents (LangGraph)                          │
│                :8001 - Workflow Orchestration                │
└─────────────────────────┬───────────────────────────────────┘
                          │
┌─────────────────────────▼───────────────────────────────────┐
│                  MCP Tools (FastMCP)                         │
│              :8002 - Tool Server (OCR, PDF, Sig)             │
└─────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
mmp-ai/
├── docker-compose.yml      # Container orchestration
├── .env.example            # Environment template
├── config/
│   └── app_config.yaml     # Central configuration
│
├── shared/                 # Shared Python package
│   ├── config/             # Config loader
│   ├── models/             # Pydantic schemas
│   └── adapters/           # Pluggable DB/LLM adapters
│
├── frontend/               # Container 1: OPS Portal
├── api-service/            # Container 2: FastAPI
├── agents/                 # Container 3: LangGraph
└── mcp-tools/              # Container 4: FastMCP
```

---

## 🔌 Swappability (Lego Blocks)

### Change Database
```yaml
# config/app_config.yaml
database:
  type: "postgres"  # sqlite, postgres, mongo
```

### Change LLM Provider
```yaml
# config/app_config.yaml
llm:
  provider: "gemini"  # gemini, openai, azure
  gemini:
    api_key: "${GEMINI_API_KEY}"
```

### Enable/Disable Agents
```yaml
# config/app_config.yaml
agents:
  enabled:
    - extraction
    - signature_detection
    # - verification  # Disabled
```

### Customize Prompts
```yaml
# config/app_config.yaml
prompts:
  extraction: |
    Your custom extraction prompt here...
```

---

## 🐳 Container Commands

```bash
# Build all containers
docker-compose build

# Start all services
docker-compose up -d

# View logs
docker-compose logs -f api-service
docker-compose logs -f agents

# Stop all services
docker-compose down

# Rebuild single service
docker-compose up -d --build api-service
```

---

## 🧪 Local Development (Without Docker)

Run the following services from separate PowerShell terminals. Start them in this order:

1. MCP Tools
2. Agents
3. API Service
4. Frontend

### 1. Prepare environment

From the project root, create the local environment file if it does not exist:

```powershell
Copy-Item .env.example .env
```

Set your Gemini credentials in `.env`:

```dotenv
LLM_PROVIDER=gemini
GEMINI_MODEL=gemini-3-flash-preview
GENAI_SERVICE_ACCOUNT=your-service-account
GENAI_SERVICE_ACCOUNT_PASSWORD=your-password
```

For local development without Docker, service URLs must use `localhost`, not the Docker container names:

```dotenv
AGENTS_SERVICE_URL=http://localhost:8001
MCP_SERVICE_URL=http://localhost:8002
```

### 2. MCP Tools — Terminal 1

```powershell
cd "e:\NatWest\Engineering Practice\langchain\nnp-ai\mcp-tools"
python -m pip install -r requirements.txt
python main.py --transport sse --host 0.0.0.0 --port 8002
```

Health check: http://localhost:8002/health

### 3. Agents — Terminal 2

```powershell
cd "e:\NatWest\Engineering Practice\langchain\nnp-ai\agents"
python -m pip install -r requirements.txt
python main.py
```

Health check: http://localhost:8001/health

### 4. API Service — Terminal 3

```powershell
cd "e:\NatWest\Engineering Practice\langchain\nnp-ai\api-service"
python -m pip install -r requirements.txt
python main.py
```

API documentation: http://localhost:8000/docs

Health check: http://localhost:8000/health

### 5. Frontend — Terminal 4

```powershell
cd "e:\NatWest\Engineering Practice\langchain\nnp-ai\frontend"
pm install
npm run dev
```

Frontend: http://localhost:5173

### Optional: run MCP with the HTTP transport

The MCP client currently expects an SSE endpoint. Use the default command below unless the client configuration has been changed:

```powershell
python main.py --transport sse --host 0.0.0.0 --port 8002
```

### Local service ports

| Service | URL |
|---|---|
| Frontend | http://localhost:5173 |
| API | http://localhost:8000 |
| Agents | http://localhost:8001 |
| MCP Tools | http://localhost:8002 |

To stop a service, press `Ctrl+C` in its terminal. Keep the MCP Tools, Agents, API, and Frontend terminals running while using the application.

---

## 📚 API Endpoints

### Documents
- `GET /documents` - List all documents
- `POST /documents` - Create document
- `GET /documents/{id}` - Get document
- `PATCH /documents/{id}` - Update document
- `DELETE /documents/{id}` - Delete document
- `GET /documents/{id}/status-history` - Get document status timeline
- `GET /documents/{id}/operation` - Get latest software operation event
- `GET /documents/operations/list` - List software operation events

### Processing
- `POST /process/document` - Start processing
- `GET /process/status/{id}` - Get status
- `POST /process/rerun/{id}` - Re-run processing

### Agents
- `POST /run` - Run full workflow
- `POST /run/extraction` - Run extraction only
- `POST /run/signature` - Run signature only

---

## 📝 License

MIT
