import asyncio
import json
import logging
import os
import re
import uuid
from typing import Any, Callable

import asyncpg
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator
from livekit.agents import (
    JobContext,
    JobProcess,
    AgentServer,
    Agent,
    AgentSession,
    RunContext,
    StopResponse,
    TurnHandlingOptions,
    function_tool,
    inference,
    cli,
)
from livekit.plugins import silero, sarvam
from persona import check_skills_match, get_experience, get_projects, get_about, prompt, get_summary

load_dotenv()
logger = logging.getLogger("resume-agent")
logger.setLevel(logging.INFO)
LLM_MODEL = "openai/gpt-5.4-mini"
LLM_OPTIONS = {"reasoning_effort": "none", "max_completion_tokens": 256}

# postgresql://user:password@host/dbname?sslmode=require
NEON_DATABASE_URL = os.getenv("NEON_DATABASE_URL")
if not NEON_DATABASE_URL:
    logger.warning(
        "NEON_DATABASE_URL not found in environment — transcripts will fail to save. "
        "Check your .env file."
    )

_db_pool: asyncpg.Pool | None = None
_db_pool_lock = asyncio.Lock()


async def get_db_pool() -> asyncpg.Pool:
    """Lazily create a single shared connection pool for the worker process."""
    global _db_pool
    async with _db_pool_lock:
        if _db_pool is None:
            if not NEON_DATABASE_URL:
                raise RuntimeError(
                    "NEON_DATABASE_URL is not set. Check that your .env file (in the same "
                    "directory you run `uv run` from, or a parent of it) contains a line like:\n"
                    "NEON_DATABASE_URL=postgresql://user:password@host/dbname?sslmode=require\n"
                    "Transcript persistence cannot start without this setting."
                )
            _db_pool = await asyncpg.create_pool(
                NEON_DATABASE_URL,
                min_size=1,
                max_size=5,
                # Neon closes idle connections; keep pool resilient to that
                max_inactive_connection_lifetime=60,
            )
            logger.info("Neon DB pool created")
        return _db_pool


class TranscriptLog(BaseModel):
    """Validated shape of a row in resume_agent_logs before it's sent to Neon."""

    session_id: uuid.UUID
    visitor_name: str | None = None
    conversation: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("visitor_name")
    @classmethod
    def clean_name(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        return v or None

    @field_validator("conversation")
    @classmethod
    def non_empty_items_only(cls, v: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Guard against garbage/mock objects ever reaching the DB layer
        for item in v:
            if not isinstance(item, dict):
                raise ValueError(f"conversation item must be a dict, got {type(item)}")
        return v


async def save_transcript(log: TranscriptLog) -> None:
    try:
        pool = await get_db_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO resume_agent_logs (session_id, visitor_name, conversation)
                VALUES ($1, $2, $3::jsonb)
                """,
                log.session_id,
                log.visitor_name,
                json.dumps(log.conversation),
            )
        logger.info(f"Saved transcript for session {log.session_id} ({len(log.conversation)} items)")
    except Exception:
        logger.exception(f"Failed to save transcript for session {log.session_id}")


def extract_conversation_turns(raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only non-empty text turns from visitors and the assistant."""
    turns = []
    for item in raw_items:
        if item.get("type") != "message":
            continue
        role = item.get("role")
        if role not in {"user", "assistant"}:
            continue
        content = item.get("content")
        if isinstance(content, list):
            text = " ".join(part for part in content if isinstance(part, str))
        elif isinstance(content, str):
            text = content
        else:
            continue
        if not text.strip():
            continue
        turns.append(
            {
                "role": role,
                "content": text,
                "interrupted": item.get("interrupted", False),
            }
        )
    return turns


# Words that can be a whole reply but are not a name.
NOT_NAMES = {
    "no", "none", "nothing", "why", "what", "who", "how", "hi", "hello", "hey", "yes",
    "yeah", "okay", "ok", "sure", "thanks", "sorry", "skip", "continue", "stop",
    "projects", "experience", "skills", "about", "aditya",
}


def bare_name(text: str) -> str | None:
    """Return the name if the message is only a name, such as "Likhit." or
    "My name is Likhit". Anything longer is left to the LLM."""
    match = re.fullmatch(
        r"\s*(?:(?:my name is|call me)\s+([a-z]+(?:\s+[a-z]+)?)|([a-z]+))[\s.!]*",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    name = match.group(1) or match.group(2)
    if any(word.lower() in NOT_NAMES for word in name.split()):
        return None
    return name.title()


class ResumeAgent(Agent):
    """Single agent for the whole conversation: records a visitor's
    name, judges JDs, and answers identity questions. No handoff — a
    two-agent handoff was triggering the framework's automatic post-tool
    LLM reply on the new agent (e.g. "Thank you, Swati!") on top of the
    greeting we already spoke manually, producing a contradictory double
    response."""

    def __init__(self, on_name_captured: Callable[[str], None]) -> None:
        self._on_name_captured = on_name_captured
        self._name_captured = False
        super().__init__(
            instructions=prompt(),
            tools=[
                check_skills_match,
                get_experience,
                get_projects,
                get_summary,
                get_about,
            ],
            llm=inference.LLM(model=LLM_MODEL, extra_kwargs=LLM_OPTIONS),
        )

    async def on_enter(self) -> None:
        # The entrypoint already speaks the opening "what's your name?"
        # line manually — don't let the framework's default on_enter
        # trigger a second, unprompted LLM reply before the visitor has
        # said anything.
        pass

    async def on_user_turn_completed(self, turn_ctx, new_message) -> None:
        # A reply that is only a name needs no LLM: record it and answer at once.
        if self._name_captured:
            return
        name = bare_name(new_message.text_content or "")
        if name is None:
            return
        self._on_name_captured(name)
        self._name_captured = True
        # StopResponse drops the message from history, so add it for the transcript.
        self.session.history.insert(new_message)
        chat_ctx = self.chat_ctx.copy()
        chat_ctx.insert(new_message)
        await self.update_chat_ctx(chat_ctx)
        self.session.say(f"Thanks, {name}. What would you like to know about Aditya or a role?")
        raise StopResponse()

    @function_tool
    async def record_name(
        self, context: RunContext, name: str, has_request: bool
    ) -> str | None:
        """Record the visitor's name before handling their resume request.

        Args:
            name: The visitor's full name, as they gave it (e.g. "Rahul Rao").
            has_request: True only if the same message also asks a question or
                shares a role, not if it just gives the name.
        """
        if self._name_captured:
            return None

        candidate = " ".join(name.split())
        name_parts = candidate.replace("-", " ").replace("'", " ").split()
        # Reject empty input or anything that's clearly not a name.
        NON_NAME_WORDS = {"no", "none", "nothing", "why", "what", "who", "hi", "hello", "yes"}
        if (
            not candidate
            or len(candidate) > 80
            or not name_parts
            or any(not part.isalpha() for part in name_parts)
            or candidate.lower() in NON_NAME_WORDS
        ):
            return (
                "That didn't sound like a name. Politely ask the visitor what name "
                "you should use, and do not answer their request yet."
            )

        clean_name = candidate
        self._on_name_captured(clean_name)
        self._name_captured = True
        if not has_request:
            # Speak a fixed line and skip the second LLM call.
            context.session.say(
                f"Thanks, {clean_name}. What would you like to know about Aditya or a role?"
            )
            raise StopResponse()

        return (
            f"The visitor's name is {clean_name}. Thank them once, then answer "
            "their question or role."
        )


server = AgentServer()


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()
    logger.info("Prewarm complete: VAD ready")


server.setup_fnc = prewarm


# agent_name MUST match what route.js dispatches — this enables explicit dispatch on LiveKit Cloud
@server.rtc_session(agent_name="Aditya_Agent")
async def entrypoint(ctx: JobContext) -> None:
    ctx.log_context_fields = {"room": ctx.room.name}

    await ctx.connect()

    session_id = uuid.uuid4()

    session = AgentSession(
        stt=sarvam.STT(model="saaras:v4", language="en-IN"),
        llm=inference.LLM(model=LLM_MODEL, extra_kwargs=LLM_OPTIONS),
        tts=sarvam.TTS(
            api_key=os.getenv("SARVAM_API_KEY"),
            model="bulbul:v3",
            speaker="ishita",
        ),
        vad=ctx.proc.userdata["vad"],
        turn_handling=TurnHandlingOptions(
            endpointing={
                # max_delay applies when the turn detector is unsure (short replies).
                "mode": "dynamic",
                "min_delay": 0.5,
                "max_delay": 2.0,
                "alpha": 0.7,
            },
            # start speech synthesis before the turn is confirmed
            preemptive_generation={"preemptive_tts": True},
        ),
    )

    captured_name: dict[str, str | None] = {"value": None}
    def on_name_captured(name: str) -> None:
        captured_name["value"] = name

    async def write_transcript():
        try:
            raw_items = session.history.to_dict()["items"]
            conversation = extract_conversation_turns(raw_items)
            log = TranscriptLog(
                session_id=session_id,
                visitor_name=captured_name["value"],
                conversation=conversation,
            )
        except Exception:
            logger.exception(f"Transcript preparation failed for session {session_id}")
            return
        await save_transcript(log)

    # Fires on graceful shutdown (participant disconnects, room closes, etc.)
    ctx.add_shutdown_callback(write_transcript)
    await session.start(agent=ResumeAgent(on_name_captured), room=ctx.room)
    await session.say(
        "Hi, I'm Priya, Aditya's resume assistant. Before we begin, what name should I use for you?",
        allow_interruptions=False,
    )


if __name__ == "__main__":
    cli.run_app(server)