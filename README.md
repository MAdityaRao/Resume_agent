# Resume Voice Agent

A real-time voice assistant that introduces Aditya's background, answers questions using structured resume evidence, and compares role requirements with his documented skills. It runs on [LiveKit Agents](https://docs.livekit.io/agents/) and saves visitor names and conversation transcripts to PostgreSQL when a session shuts down gracefully.

## What it does

- Greets each visitor and asks what name to use before handling resume questions.
- Answers questions about Aditya's background, experience, education, skills, and projects.
- Checks role or job-description requirements against structured resume evidence.
- Keeps the role and conversation context for follow-up questions.
- Uses Sarvam for speech recognition and speech generation, Silero for voice activity detection, and OpenAI GPT-5.4 mini through LiveKit Inference.
- Saves the visitor name and user/assistant turns to PostgreSQL at graceful session shutdown.

## Architecture

```mermaid
flowchart LR
    Visitor[Visitor microphone] <-->|WebRTC audio| Room[LiveKit room]

    subgraph Worker[LiveKit voice-agent worker]
        VAD[Silero VAD]
        STT[Sarvam Saaras v3]
        Agent[LiveKit AgentSession]
        LLM[LiveKit Inference<br/>OpenAI GPT-5.4 mini]
        Tools[Resume tools<br/>skills, experience, projects, summary]
        TTS[Sarvam Bulbul v3<br/>voice: ishita]

        VAD --> STT --> Agent
        Agent <--> LLM
        Agent <--> Tools
        Agent --> TTS
    end

    Room <--> Worker
    Tools --> ResumeData[src/resume_data.py]
    Agent -->|graceful shutdown| Transcript[Transcript writer]
    Transcript -->|asyncpg| Postgres[(PostgreSQL / Neon)]
```

### Conversation lifecycle

1. The worker connects to a LiveKit room and starts a voice session.
2. The assistant asks for the visitor's name. After it is captured, the assistant continues with any question included in that response or asks what the visitor wants to know.
3. Resume questions are answered using the corresponding resume tools. Role requirements are checked together and the fit assessment is grounded in the tool results.
4. On graceful shutdown, the worker extracts user and assistant messages from session history and inserts the transcript and visitor name into PostgreSQL.

Transcript persistence happens on graceful shutdown, not immediately when the name is spoken. If the database is unavailable, the agent logs the save failure; voice conversations can still run.

## Components

| Component | Configuration | Responsibility |
| --- | --- | --- |
| Voice framework | LiveKit Agents | Connects to the room and manages the audio conversation |
| Speech-to-text | Sarvam `saaras:v3` | Converts visitor audio to text |
| Language model | LiveKit Inference `openai/gpt-5.4-mini` | Follows the persona instructions and calls resume tools |
| Text-to-speech | Sarvam `bulbul:v3`, speaker `ishita` | Speaks assistant responses |
| Voice activity detection | Silero VAD | Detects speech activity; dynamic endpointing allows pauses |
| Resume knowledge | `src/resume_data.py` and tools in `src/persona.py` | Supplies verified facts for answers and role-fit checks |
| Transcript storage | PostgreSQL via `asyncpg` | Stores the visitor name and completed conversation |

The agent uses LiveKit credentials for LiveKit Inference; it does not require an `OPENAI_API_KEY`. GPT-5 models do not support the `temperature` option, so the configuration uses low reasoning effort instead. See [LiveKit's OpenAI model documentation](https://docs.livekit.io/agents/models/llm/openai/).

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- A LiveKit Cloud project or compatible LiveKit server
- A Sarvam API key
- PostgreSQL (optional for running the voice conversation, required for transcript persistence)
- Docker for container builds, or the LiveKit CLI for LiveKit Cloud deployment

## Setup

### 1. Install dependencies

From the repository root:

```bash
uv sync --locked
```

### 2. Configure environment variables

Create a `.env` file in the repository root. Do not commit it.

```dotenv
LIVEKIT_URL=wss://your-project.livekit.cloud
LIVEKIT_API_KEY=your-livekit-api-key
LIVEKIT_API_SECRET=your-livekit-api-secret
SARVAM_API_KEY=your-sarvam-api-key
NEON_DATABASE_URL=postgresql://user:password@host/database?sslmode=require
```

`LIVEKIT_URL`, `LIVEKIT_API_KEY`, and `LIVEKIT_API_SECRET` are used by the LiveKit worker. `SARVAM_API_KEY` is used by Sarvam speech services. `NEON_DATABASE_URL` is used for transcript storage. The database setting can be omitted for a conversation-only run, but transcript writes will fail and be logged.

### 3. Prepare the transcript table

Create the table in the PostgreSQL database before enabling transcript persistence:

```sql
CREATE TABLE IF NOT EXISTS resume_agent_logs (
    session_id UUID PRIMARY KEY,
    visitor_name TEXT,
    conversation JSONB NOT NULL DEFAULT '[]'::jsonb
);
```

The application inserts one row per session at shutdown. Each `conversation` item contains a `role`, `content`, and `interrupted` flag. System prompts and internal handoff/configuration events are excluded.

### 4. Start locally

```bash
uv run src/agent.py dev
```

The worker uses the LiveKit credentials from `.env`. Connect a participant to the configured LiveKit project/room to test the voice interaction.

## Deployment

### LiveKit Cloud

The repository includes a `livekit.toml` configuration. Confirm its project and agent identifiers point to the intended LiveKit Cloud project. Configure the runtime secrets in LiveKit Cloud, including `SARVAM_API_KEY` and `NEON_DATABASE_URL`, then deploy from the repository root with the [LiveKit CLI](https://docs.livekit.io/deploy/agents/managing-deployments/):

```bash
lk agent deploy
```

The registered agent name is `Aditya_Agent`; any dispatch configuration must use that exact name.

### Docker

Build and run the included production image:

```bash
docker build -t resume-agent .
docker run --rm --env-file .env resume-agent
```

The container starts the worker with `src/agent.py start`. Pass secrets at runtime; do not bake `.env` into the image.

## Project layout

```text
.
├── src/
│   ├── agent.py          # LiveKit worker, voice session, and transcript persistence
│   ├── persona.py        # Conversation instructions and resume/role-fit tools
│   ├── resume_data.py    # Structured resume facts and skill evidence
│   └── resume.txt        # Resume source material
├── .github/
│   └── workflows/
│       └── keep-warm.yml # Scheduled LiveKit agent warm-up dispatch
├── Dockerfile            # Production container build
├── livekit.toml          # LiveKit Cloud project/agent configuration
├── pyproject.toml        # Dependencies and Python version
└── uv.lock               # Locked dependency versions
```

## Updating resume information

Edit `src/resume_data.py` to update contact details, summary, skills, experience, projects, or education. The assistant only uses facts returned by the tools in `src/persona.py`; keep skill aliases and evidence lines in sync when changing skill data.

Edit the `prompt()` function in `src/persona.py` to adjust the conversation flow or speaking style. Model ID and inference parameters are configured near the top of `src/agent.py`.

## Development checks

Run the unit tests and parse the Python source for syntax errors:

```bash
uv run python -m unittest discover -s tests -v
uv run python -m compileall -q src
```

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Worker cannot connect | Verify `LIVEKIT_URL`, `LIVEKIT_API_KEY`, and `LIVEKIT_API_SECRET` |
| No speech recognition or synthesis | Verify `SARVAM_API_KEY` and the Sarvam account's access to the configured models |
| Transcript is not saved | Verify `NEON_DATABASE_URL`, network access, and that `resume_agent_logs` exists with the documented columns |
| Agent is not dispatched | Confirm dispatch uses the registered name `Aditya_Agent` and the correct LiveKit project |
| Resume answer is inaccurate | Check the structured evidence and corresponding tool in `src/resume_data.py` and `src/persona.py` |

## References

- [LiveKit Agents documentation](https://docs.livekit.io/agents/)
- [LiveKit agent deployment](https://docs.livekit.io/deploy/agents/managing-deployments/)
- [LiveKit OpenAI models](https://docs.livekit.io/agents/models/llm/openai/)
- [Sarvam documentation](https://docs.sarvam.ai/)
- [Aditya's portfolio](https://madityarao.github.io/Resume_web/)
- [GitHub profile](https://github.com/MAdityaRao)
