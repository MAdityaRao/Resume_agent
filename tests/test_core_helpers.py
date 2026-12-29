import asyncio
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

os.environ.setdefault("NEON_DATABASE_URL", "postgresql://test:test@localhost/test")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from src import agent
from src.persona import _find_skill


class SkillMatchingTests(unittest.TestCase):
    def test_only_exact_skill_names_and_explicit_aliases_match(self) -> None:
        self.assertFalse(_find_skill("Java")[0])
        self.assertEqual(_find_skill("JavaScript")[1], "JavaScript")
        self.assertEqual(_find_skill("js")[1], "JavaScript")


class NameCaptureTests(unittest.IsolatedAsyncioTestCase):
    async def test_name_tool_validates_and_records_once(self) -> None:
        captured_names = []
        resume_agent = agent.ResumeAgent(captured_names.append)
        tool_names = [tool.info.name for tool in resume_agent.tools]

        self.assertEqual(tool_names.count("record_name"), 1)
        self.assertIsNotNone(await resume_agent.record_name(None, "hello"))
        self.assertEqual(captured_names, [])

        name = "Mary-Jane O'Connor"
        await resume_agent.record_name(None, name)
        self.assertEqual(captured_names, [name])
        self.assertIsNone(await resume_agent.record_name(None, "Another Name"))
        self.assertEqual(captured_names, [name])


class TranscriptExtractionTests(unittest.TestCase):
    def test_keeps_only_nonempty_text_from_user_and_assistant_messages(self) -> None:
        turns = agent.extract_conversation_turns(
            [
                {"type": "agent_config_update", "role": "system", "content": ["secret"]},
                {"type": "message", "role": "system", "content": ["secret"]},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": ["Hello", {"image": "ignored"}, "there"],
                    "interrupted": True,
                },
                {"type": "message", "role": "user", "content": [None, "Hi"]},
                {"type": "message", "role": "tool", "content": ["internal"]},
                {"type": "message", "role": "assistant", "content": None},
            ]
        )

        self.assertEqual(
            turns,
            [
                {"role": "assistant", "content": "Hello there", "interrupted": True},
                {"role": "user", "content": "Hi", "interrupted": False},
            ],
        )


class DatabasePoolTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_first_use_creates_one_pool(self) -> None:
        previous_pool = agent._db_pool
        agent._db_pool = None
        expected_pool = object()

        async def create_pool(
            dsn: str,
            *,
            min_size: int,
            max_size: int,
            max_inactive_connection_lifetime: float,
        ) -> object:
            self.assertEqual(dsn, "postgresql://test/test")
            self.assertEqual((min_size, max_size), (1, 5))
            self.assertEqual(max_inactive_connection_lifetime, 60)
            await asyncio.sleep(0)
            return expected_pool

        try:
            with (
                patch.object(agent, "NEON_DATABASE_URL", "postgresql://test/test"),
                patch.object(
                    agent.asyncpg,
                    "create_pool",
                    new=AsyncMock(side_effect=create_pool),
                ) as create_pool_mock,
            ):
                first, second = await asyncio.gather(agent.get_db_pool(), agent.get_db_pool())

            self.assertIs(first, expected_pool)
            self.assertIs(second, expected_pool)
            create_pool_mock.assert_awaited_once()
        finally:
            agent._db_pool = previous_pool


if __name__ == "__main__":
    unittest.main()
