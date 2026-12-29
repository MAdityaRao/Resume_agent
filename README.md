# Resume AI Voice Agent

A real-time voice assistant built with LiveKit Agents. It answers questions about Aditya's resume and assesses roles against his documented skills and experience.

## Overview

The assistant handles spoken questions and pasted job descriptions, gives an evidence-based fit summary, and uses the same conversation context for follow-up questions.

## Features

- **Real-Time Voice Interaction**: LiveKit Agents with Sarvam speech recognition and speech synthesis
- **Resume-Based Intelligence**: Answers strictly based on your resume content
- **Job Fit Analysis**: Checks role requirements against resume evidence
- **Name-First Greeting**: Collects the visitor's name before handling resume questions and stores it with the session transcript
- **Context-Aware Follow-Ups**: Does not ask visitors to resubmit a JD they already shared
- **Pause-Aware Turns**: Dynamic endpointing allows pauses and delayed final transcripts
- **Concise Responses**: Gives short, relevant answers without repeated calls to action

## Tech Stack

- **Voice Framework**: LiveKit Agents (Python)
- **Speech-to-Text**: Sarvam Saaras v3
- **LLM**: LiveKit Inference Gemma 4 31B
- **Text-to-Speech**: Sarvam Bulbul v3
- **Voice Activity Detection**: Silero VAD
- **Noise Cancellation**: LiveKit BVC
- **Language**: Python 3.10+

## Prerequisites

- Python 3.11+
- LiveKit Cloud account (or self-hosted LiveKit server)
- Sarvam API key
- PostgreSQL connection URL for transcript persistence

## Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd resume_agent
   ```

2. **Install dependencies using uv (recommended)**
   ```bash
   pip install uv
   uv sync
   ```

   Or using pip:
   ```bash
   pip install -e .
   ```

3. **Set up environment variables**
   
   Create a `.env` file in the project root:
   ```env
   LIVEKIT_URL=<your-livekit-url>
   LIVEKIT_API_KEY=<your-api-key>
   LIVEKIT_API_SECRET=<your-api-secret>
   SARVAM_API_KEY=<your-sarvam-key>
   NEON_DATABASE_URL=<your-postgresql-url>
   ```

4. **Add your resume**
   
   Resume content and skill evidence are maintained in `src/resume_data.py`.

## Usage

### Local Development

Run the agent locally:

```bash
uv run src/agent.py dev
```

The agent will:
1. Connect to your LiveKit room
2. Ask the participant what name to use
3. Store the captured name with the session transcript and answer resume or role-fit questions
4. Use conversation context for follow-ups

Share a job description in the conversation; no special data-channel message format is required.

### Production Deployment

The project includes a Dockerfile for containerized deployment:

```bash
docker build -t resume-agent .
docker run -e LIVEKIT_URL=<url> -e LIVEKIT_API_KEY=<key> resume-agent
```

Or deploy directly to LiveKit Cloud using the provided `livekit.toml` configuration.

## Project Structure

```
resume_agent/
├── src/
│   ├── agent.py          # LiveKit worker and conversation flow
│   ├── persona.py        # Agent tools and instructions
│   └── resume_data.py    # Structured resume facts
├── pyproject.toml        # Python dependencies
├── uv.lock              # Locked dependencies
├── livekit.toml         # LiveKit configuration
├── Dockerfile           # Container configuration
├── .env                 # Environment variables (create this)
└── README.md            # This file
```

## How It Works

1. **Initialization**: Loads structured resume facts and warms voice activity detection
2. **Connection**: Connects to the LiveKit room and starts Sarvam speech services
3. **Conversation**: Answers resume questions or assesses a role from the conversation
4. **Follow-Ups**: Keeps the shared JD in context instead of requesting it again

## Agent Instructions

The AI follows strict rules:
- Uses structured resume evidence for factual claims
- Checks role skills in one batched tool call
- Requires and records the visitor's name before answering resume questions
- Keeps spoken responses concise, natural, and easy to understand
- Does not require a complete JD before helping
- Reuses role details from earlier turns

## Configuration

### Voice Models

Default configuration (in `src/agent.py`):
- **STT**: `saaras:v3` (Sarvam)
- **LLM**: `google/gemma-4-31b-it` (LiveKit Inference)
- **TTS**: `bulbul:v3` (Sarvam)
- **VAD**: Silero

## Development

### Running Tests

```bash
pytest
```

### Code Formatting

The project uses Ruff for linting and formatting:

```bash
ruff check .
ruff format .
```

## Troubleshooting

**Resume information is inaccurate**
- Review the structured content in `src/resume_data.py`

**Connection issues**
- Verify `.env` contains the required LiveKit and Sarvam credentials
- Check network connectivity to LiveKit server

**Audio quality issues**
- Ensure stable internet connection
- Check microphone permissions
- Verify noise cancellation settings

## License

This project is available for personal and commercial use.

## Author

**Aditya**  
Full Stack Developer & AI Engineer  
- Portfolio: https://madityarao.github.io/Resume_web/
- GitHub: [@MAdityaRao](https://github.com/MAdityaRao)
- Email: madityara5@gmail.com

## Acknowledgments

- Built with [LiveKit Agents](https://docs.livekit.io/agents)
- Powered by LiveKit Inference and Sarvam

---

**Live Demo**: Try the agent at https://madityarao.github.io/Resume/