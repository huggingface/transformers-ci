# Copyright 2026 The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from transformersci import redact as r
from transformersci.agentic import serge_verify_verdict as v

# Shaped like real tokens, valid for nothing.
HF = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYzAbCdEfGh"
GH = "ghp_" + "0123456789abcdefghijABCDEFGHIJ012345"
OPAQUE = "s3cr3t-value-without-a-known-shape"


class RedactTextTest(unittest.TestCase):
    def test_showlocals_hub_headers(self):
        # The exact shape that leaked: a --showlocals frame in huggingface_hub.
        line = f"hf_headers = {{'authorization': 'Bearer {HF}', 'user-agent': 'x'}}"
        out = r.redact(line, environ={})
        self.assertNotIn(HF, out)
        self.assertIn("'user-agent': 'x'", out)

    def test_known_token_shapes(self):
        for secret in (HF, GH, "github_pat_" + "a1" * 30, "api_org_" + "x" * 30):
            with self.subTest(secret=secret[:12]):
                self.assertNotIn(secret, r.redact(f"token = '{secret}'", environ={}))

    def test_auth_header_with_any_value(self):
        for line in (
            "Authorization: Bearer abc.def.ghi-jkl",
            "{'Authorization': 'token 0123456789abcdef'}",
            "authorization=Basic dX_FAKE_TOKEN_ALL_IS_WELL==",
        ):
            with self.subTest(line=line):
                out = r.redact(line, environ={})
                self.assertIn(r.MASK, out)
                self.assertNotIn("0123456789abcdef", out)
                self.assertNotIn("dX_FAKE_TOKEN_ALL_IS_WELL==", out)
                self.assertNotIn("abc.def.ghi-jkl", out)

    def test_url_credentials(self):
        out = r.redact("https://user:hunter2hunter2@github.com/x.git", environ={})
        self.assertEqual(out, f"https://user:{r.MASK}@github.com/x.git")

    def test_env_secret_of_any_shape(self):
        env = {"MY_SERVICE_TOKEN": OPAQUE}
        self.assertEqual(r.redact(f"value={OPAQUE}!", environ=env), f"value={r.MASK}!")

    def test_leaves_ordinary_output_alone(self):
        env = {
            "TOKENIZERS_PARALLELISM": "false-but-long-enough",
            "GIT_AUTHOR_NAME": "Some Maintainer",
            "RUN_SLOW": "yes",
            "HF_TOKEN": "short",  # below MIN_SECRET_LEN: never masked
        }
        text = (
            "token embeddings basic tokenization pad_token = '<pad_token_long>'\n"
            "false-but-long-enough Some Maintainer yes short\n"
            "tensor([[0.123456, -1.000000]])  bearer of bad news\n"
        )
        self.assertEqual(r.redact(text, environ=env), text)


class RedactCliTest(unittest.TestCase):
    def _cli(self, *args, env_extra=None, stdin=b""):
        env = {**os.environ, "PYTHONPATH": str(Path(r.__file__).parents[1])}
        env.update(env_extra or {})
        return subprocess.run(
            [sys.executable, "-m", "transformersci.redact", *args],
            input=stdin,
            capture_output=True,
            env=env,
            check=False,
        )

    def test_run_masks_stdout_and_stderr_and_keeps_exit_code(self):
        script = f"echo out {HF}; echo err $MY_TOKEN >&2; exit 3"
        res = self._cli("run", "--", "sh", "-c", script, env_extra={"MY_TOKEN": OPAQUE})
        self.assertEqual(res.returncode, 3)
        out = res.stdout.decode()
        self.assertIn("out hf_***", out)
        self.assertIn(f"err {r.MASK}", out)
        self.assertNotIn(HF, out)
        self.assertNotIn(OPAQUE, out)

    def test_run_as_github_shell(self):
        # How the workflow calls it: `shell: python3 -m transformersci.redact run -- sh -e {0}`.
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp, "step.sh")
            script.write_text(f"echo {HF}\nfalse\necho unreachable\n")
            res = self._cli("run", "--", "sh", "-e", str(script))
        self.assertEqual(res.returncode, 1)
        self.assertEqual(res.stdout.decode(), "hf_***\n")

    def test_stdin_filter(self):
        res = self._cli(stdin=f"a {HF} b\n".encode())
        self.assertEqual(res.stdout.decode(), "a hf_*** b\n")

    def test_files_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            leaky = Path(tmp, "verify-result.json")
            clean = Path(tmp, "clean.jsonl")
            leaky.write_text(json.dumps({"tb": f"'authorization': 'Bearer {HF}'"}))
            clean.write_text('{"cuda_delta_bytes": 0}\n')
            res = self._cli("files", str(leaky), str(clean), str(Path(tmp, "missing")))
            self.assertEqual(res.returncode, 0)
            self.assertNotIn(HF, leaky.read_text())
            json.loads(leaky.read_text())  # still valid JSON
            self.assertEqual(clean.read_text(), '{"cuda_delta_bytes": 0}\n')

    def test_non_utf8_output_passes_through(self):
        res = self._cli(stdin=b"\xff\xfe raw " + HF.encode() + b"\n")
        self.assertEqual(res.stdout, b"\xff\xfe raw hf_***\n")


class VerdictOutputIsMaskedTest(unittest.TestCase):
    def test_showlocals_token_never_reaches_verify_result(self):
        node = "tests/models/pocket_tts/test_modeling_pocket_tts.py::T::test_x"
        failure = (
            "OSError: 401\n"
            f"hf_headers = {{'authorization': 'Bearer {HF}'}}\n"
            f"token      = '{HF}'"
        )
        xml = (
            '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite>'
            '<testcase classname="tests.models.pocket_tts.test_modeling_pocket_tts.T"'
            ' name="test_x" file="tests/models/pocket_tts/test_modeling_pocket_tts.py">'
            f'<failure message="401">{failure}</failure></testcase>'
            "</testsuite></testsuites>"
        )
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp, "baseline_1.xml")
            base.write_text(xml)
            out = Path(tmp, "verify-result.json")
            v.main(
                [
                    "--mode",
                    "reproduce",
                    "--nodeids",
                    node,
                    "--baseline",
                    str(base),
                    "--out",
                    str(out),
                ]
            )
            text = out.read_text()
        self.assertNotIn(HF, text)
        result = json.loads(text)
        self.assertEqual(result["verdict"], "reproduced")
        self.assertIn("hf_***", json.dumps(result["tracebacks"]))


if __name__ == "__main__":
    unittest.main()
