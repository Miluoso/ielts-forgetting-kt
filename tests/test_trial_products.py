from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

from pydantic import ValidationError

from server.contracts import Event

ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "assets" / "app.js"
DAY = 86_400_000


def _trial_block() -> str:
    source = APP_JS.read_text(encoding="utf-8")
    start = source.index("var TRIAL_KEY")
    end = source.index("function trialRestore")
    return source[start:end]


class TrialContractTests(unittest.TestCase):
    def test_trial_event_is_valid_and_does_not_feed_fsrs(self):
        event = Event(item_id=0, event_type="trial", source_agent="frontend",
                      payload={"state": "on"})
        self.assertFalse(event.feeds_fsrs)
        self.assertEqual(event.grade, 0)

    def test_trial_state_must_be_on_or_off(self):
        for bad in ({}, {"state": "yes"}, {"state": 1}, {"state": True}):
            with self.assertRaises(ValidationError):
                Event(item_id=0, event_type="trial", source_agent="frontend", payload=bad)

    def test_trial_payload_rejects_extra_fields(self):
        with self.assertRaises(ValidationError):
            Event(item_id=0, event_type="trial", source_agent="frontend",
                  payload={"state": "on", "ts": 1})


@unittest.skipUnless(shutil.which("node"), "Node.js is required for frontend trial checks")
class TrialFrontendTests(unittest.TestCase):
    def _run(self, body: str) -> list:
        runner = (
            "var DAY=86400000,UID='default',rec=[],apiOnline=false;\n"
            "function jGetObj(){return TRIAL_STATE}\n"
            "function storageSet(){return true}\n"
            "function buildQueue(){}\n"
            "function renderProbe(){}\n"
            "var TRIAL_STATE={on:false,start:0};\n"
            + _trial_block() + "\n" + body
        )
        done = subprocess.run(["node", "-e", runner], check=True,
                              capture_output=True, text=True)
        return json.loads(done.stdout.strip().splitlines()[-1])

    def test_arm_matches_python_vectors(self):
        out = self._run(
            "console.log(JSON.stringify(["
            "trialHash('default|0|policy-trial-v1-2026')%2,"
            "trialHash('default|1|policy-trial-v1-2026')%2,"
            "trialArm('default',0),trialArm('default',1)]));"
        )
        self.assertEqual(out, [0, 1, "fixed", "fsrs"])

    def test_blocked_only_for_fixed_arm_after_start(self):
        body = """
var start=1000*DAY, now=1100*DAY;
TRIAL_STATE={on:true,start:start};
rec=[{i:0,t:start+1*DAY},{i:1,t:start+1*DAY},{i:2,t:start-5*DAY}];
console.log(JSON.stringify([
  trialBlocked(0,now),
  trialBlocked(1,now),
  trialBlocked(2,now)
]));
"""
        out = self._run(body)
        self.assertEqual(out, [False, False, False])

    def test_fixed_arm_hidden_before_ladder_interval(self):
        body = """
var start=1000*DAY, now=1100*DAY;
TRIAL_STATE={on:true,start:start};
rec=[{i:0,t:now-0.5*DAY}];
console.log(JSON.stringify([trialBlocked(0,now)]));
"""
        out = self._run(body)
        self.assertEqual(out, [True])


if __name__ == "__main__":
    unittest.main()
