from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "assets" / "app.js"
SOURCE_HTML = ROOT / "assets" / "app_v10_source.html"


@unittest.skipUnless(shutil.which("node"), "Node.js is required for frontend listening checks")
class ListeningTests(unittest.TestCase):
    def _run(self, body: str):
        source = APP_JS.read_text(encoding="utf-8")
        start = source.index("/* == listen-pure:start == */")
        end = source.index("/* == listen-pure:end == */")
        block = source[start:end]
        stub = "function esc(s){return String(s).replace(/[&<>]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;'}[c]});}\n"
        runner = stub + block + "\n" + body
        done = subprocess.run(["node", "-e", runner], check=True,
                              capture_output=True, text=True)
        return json.loads(done.stdout.strip().splitlines()[-1])

    def test_link_hints_mark_linking_and_weak_forms(self):
        out = self._run(
            "console.log(JSON.stringify(["
            "linkHints('turn it on').filter(function(h){return h.k==='link'}).map(function(h){return h.text}),"
            "linkHints('a cup of tea').filter(function(h){return h.k==='weak'}).map(function(h){return h.text})"
            "]));"
        )
        self.assertEqual(out[0], ["turn‿it", "it‿on"])
        self.assertIn("of", out[1])

    def test_link_hints_mark_elision_assimilation_and_contraction(self):
        out = self._run(
            "console.log(JSON.stringify(["
            "linkHints('good morning').some(function(h){return h.k==='elide'}),"
            "linkHints('next day').some(function(h){return h.k==='elide'}),"
            "linkHints('would you like some tea').some(function(h){return h.k==='assim'}),"
            "linkHints('going to be late').some(function(h){return h.k==='contract'})"
            "]));"
        )
        self.assertEqual(out, [True, True, True, True])

    def test_pick_blanks_is_bounded_and_deterministic(self):
        good = "Volunteers contribute to the community."
        body = (
            "var g=" + json.dumps(good) + ";"
            "var a=pickBlanks(g),b=pickBlanks(g);"
            "console.log(JSON.stringify({a:a,b:b,n:g.split(/\\s+/).length,"
            "words:blankWords(g,a),html:blankedHTML(g,a),"
            "hits:checkBlanks('to community',g,a),miss:checkBlanks('to x',g,a)}));"
        )
        out = self._run(body)
        self.assertEqual(out["a"], out["b"])
        self.assertTrue(2 <= len(out["a"]) <= 3)
        self.assertTrue(all(0 <= i < out["n"] for i in out["a"]))
        self.assertEqual(out["a"], sorted(out["a"]))
        self.assertEqual(out["html"].count("lz-blank"), len(out["a"]))
        self.assertTrue(all(w for w in out["words"]))
        self.assertEqual(out["miss"][-1], False)

    def test_blank_check_matches_by_order(self):
        out = self._run(
            "console.log(JSON.stringify(["
            "checkBlanks('it on','turn it on',[1,2]),"
            "checkBlanks('in on','turn it on',[1,2]),"
            "checkBlanks('on it','turn it on',[1,2])"
            "]));"
        )
        self.assertEqual(out, [[True, True], [False, True], [False, False]])

    def test_diag_sequence_covers_five_tags_twice(self):
        out = self._run(
            "var seq=diagSeq();var tags={};seq.forEach(function(i){var t=LISTEN_DRILLS[i].tag;tags[t]=(tags[t]||0)+1});"
            "console.log(JSON.stringify({n:seq.length,tags:tags,tagsDefined:LISTEN_TAGS}));"
        )
        self.assertEqual(out["n"], 10)
        for tag in out["tagsDefined"]:
            self.assertEqual(out["tags"].get(tag), 2, tag)

    def test_diag_aggregation_and_weakest_tag(self):
        out = self._run(
            "var att=[{mode:'diag',tag:'连读',ok:true},{mode:'diag',tag:'连读',ok:true},"
            "{mode:'diag',tag:'弱读',ok:false},{mode:'diag',tag:'弱读',ok:false},"
            "{mode:'partial',hit:2,total:3}];"
            "var st=diagTags(att);"
            "console.log(JSON.stringify({st:st,wk:weakestTag(st),stats:listenStats(att)}));"
        )
        self.assertEqual(out["st"]["连读"], {"n": 2, "ok": 2})
        self.assertEqual(out["st"]["弱读"], {"n": 2, "ok": 0})
        self.assertNotIn("partial", out["st"])
        self.assertEqual(out["wk"], "弱读")
        self.assertEqual(out["stats"], {"n": 1, "hit": 2, "total": 3, "rate": 2 / 3})

    def test_app_wires_listening_view_without_touching_review_schedule(self):
        source = APP_JS.read_text(encoding="utf-8")
        html = SOURCE_HTML.read_text(encoding="utf-8")
        for marker in ("goListen", "renderListenHome", "startDiag", "startPartial",
                       "speakText", "kt_listen_v1", "listenRoot", "listenAccent",
                       "listenDueList", "pickListenSentences", "firstListenHit",
                       "feedbackTip", "sentenceTag"):
            self.assertIn(marker, source, marker)
        self.assertLess(source.index("goListen"), source.index("backFromListen"))
        self.assertIn('id="v5"', html)
        self.assertIn('id="listenRoot"', html)
        self.assertIn("goListen()", html)
        self.assertIn("听力 10 分钟", source)
        self.assertRegex(source, r"DATA_KEYS=\[[^\]]*'kt_listen_v1'")
        start = source.index("/* == listen-impl:start == */")
        end = source.index("/* == listen-impl:end == */")
        impl = source[start:end]
        for forbidden in ("writeGrade", "apiSync", "emit", "result_t", "fsrs"):
            self.assertNotIn(forbidden, impl, forbidden)

    def test_accent_rotates_weekly(self):
        out = self._run(
            "var d=604800000;"
            "console.log(JSON.stringify([listenAccent(0),listenAccent(d),listenAccent(2*d),"
            "listenAccent(3*d),listenAccent(4*d)]));"
        )
        self.assertEqual(out, ["en-GB", "en-AU", "en-CA", "en-IE", "en-GB"])

    def test_sentence_tag_classifies_phenomena(self):
        out = self._run(
            "console.log(JSON.stringify(["
            "sentenceTag('turn it on'),"
            "sentenceTag('a cup of tea'),"
            "sentenceTag('good morning'),"
            "sentenceTag('going to be late'),"
            "sentenceTag('quick brown fox')]));"
        )
        self.assertEqual(out, ["连读", "弱读", "吞音", "同化缩读", "生词"])

    def test_pick_listen_sentences_is_interleaved_and_bounded(self):
        out = self._run(
            "var tags=['连读','弱读','吞音','同化缩读','生词'];var cands=[];"
            "for(var t=0;t<tags.length;t++)for(var k=0;k<6;k++)cands.push({i:t*10+k,tag:tags[t]});"
            "var a=pickListenSentences(cands,'弱读',3,[]),b=pickListenSentences(cands,'弱读',3,[]);"
            "var cnt={};a.forEach(function(i){var tg=tags[Math.floor(i/10)];cnt[tg]=(cnt[tg]||0)+1});"
            "var prefer=pickListenSentences(cands,'连读',3,[40,41]);"
            "console.log(JSON.stringify({a:a,b:b,n:a.length,cnt:cnt,prefer:prefer}));"
        )
        self.assertEqual(out["a"], out["b"])
        self.assertEqual(out["n"], 5)
        self.assertEqual(len(out["a"]), len(set(out["a"])))
        self.assertGreaterEqual(len([v for v in out["cnt"].values() if v]), 3)
        self.assertGreaterEqual(out["cnt"].get("弱读", 0), 1)
        self.assertIn(40, out["prefer"])
        self.assertIn(41, out["prefer"])

    def test_listen_due_ladder_and_first_hit(self):
        out = self._run(
            "var day=86400000,now=100*day;"
            "var att=[{mode:'partial',i:1,t:now-7*day,hit:2,total:2},{mode:'partial',i:2,t:now-day,hit:1,total:2},"
            "{mode:'partial',i:3,t:now-2*day,hit:2,total:2,first:true},{mode:'diag',tag:'连读',ok:true,first:true}];"
            "console.log(JSON.stringify({due:listenDueList(att,now),fh:firstListenHit(att)}));"
        )
        self.assertEqual(out["due"], [1, 2])
        self.assertEqual(out["fh"], {"n": 2, "hit": 2, "rate": 1.0})

    def test_feedback_and_top_tag(self):
        out = self._run(
            "console.log(JSON.stringify({tip:feedbackTip('turn it on'),"
            "tip2:feedbackTip('quick brown fox'),tag:topTag(['连读','弱读','连读'])}));"
        )
        self.assertIn("连读", out["tip"])
        self.assertEqual(out["tip2"], "")
        self.assertEqual(out["tag"], "连读")

    def test_listen_backup_shape_is_validated(self):
        source = APP_JS.read_text(encoding="utf-8")
        self.assertIn("invalid listen data", source)
        self.assertIn("invalid listen attempt", source)


if __name__ == "__main__":
    unittest.main()
