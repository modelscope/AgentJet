import unittest
from types import SimpleNamespace

from ajet.context_tracker.timeline_merging.timeline_merging import merge_tracker_timelines


def message(role, text="", calls=None, call_id=""):
    return SimpleNamespace(
        role=role,
        author="env",
        text_content_for_compare=text,
        tool_calls=calls or [],
        tool_call_id=call_id,
    )


class TimelineMergingTest(unittest.TestCase):
    def test_different_tool_actions_are_not_a_shared_prefix(self):
        def call(query):
            return message("assistant", calls=[{"function": {"name": "search", "arguments": query}}])

        first = [call("history")]
        second = [call("weather"), message("tool", "ok")]
        self.assertEqual(len(merge_tracker_timelines([first, second], {})), 2)

    def test_equal_text_from_different_roles_or_tool_calls_stays_separate(self):
        for left, right in (
            (message("user", "ok"), message("assistant", "ok")),
            (message("tool", "ok", call_id="a"), message("tool", "ok", call_id="b")),
        ):
            self.assertEqual(len(merge_tracker_timelines([[left], [right]], {})), 2)

    def test_matching_prefix_still_merges(self):
        first = [message("user", "request")]
        second = [message("user", "request"), message("assistant", "answer")]
        self.assertEqual(merge_tracker_timelines([first, second], {}), [second])
