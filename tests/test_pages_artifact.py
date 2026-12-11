"""Exercise the Pages artifact pairing and the actual workflow's wait step."""

import json
import os
import re
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/pages.yml"
ARTIFACT = "github-pages-2"


class TestPagesArtifact(unittest.TestCase):
    def test_upload_and_deploy_use_the_same_attempt_specific_name(self):
        workflow = WORKFLOW.read_text()
        expr = r"\$\{\{ env\.PAGES_ARTIFACT \}\}"
        self.assertIn("PAGES_ARTIFACT: github-pages-${{ github.run_attempt }}", workflow)
        self.assertRegex(
            workflow,
            r"(?m)^      - uses: actions/upload-pages-artifact@[^\n]+\n"
            r"        with:\n(?:          [^\n]*\n)*?          name: " + expr + r"$",
        )
        self.assertRegex(
            workflow,
            r"(?m)^        uses: actions/deploy-pages@[^\n]+\n"
            r"        with:\n          artifact_name: " + expr + r"$",
        )

    def test_wait_step_ignores_previous_attempt_and_rejects_duplicates(self):
        workflow = WORKFLOW.read_text()
        step = workflow.partition("      - name: Wait for this attempt's Pages artifact\n")[2]
        script = step.partition("        run: |\n")[2].partition("      - name: Deploy\n")[0]
        self.assertTrue(script.strip(), "Pages artifact wait step is missing")
        prior = {"name": "github-pages-1", "expired": False}
        current = {"name": ARTIFACT, "expired": False}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tools = {
                "gh": '#!/bin/sh\nprintf "%s\\n" "$FIXTURE_JSON"\n',
                "sleep": "#!/bin/sh\nexit 0\n",
            }
            for name, source in tools.items():
                executable = root / name
                executable.write_text(source)
                executable.chmod(0o755)
            for items, code in (([prior, current], 0), ([prior], 1), ([current, current], 1)):
                with self.subTest(items=items):
                    result = subprocess.run(
                        ["bash", "-eo", "pipefail", "-c", script],
                        env={
                            **os.environ,
                            "PATH": directory + os.pathsep + os.environ["PATH"],
                            "GITHUB_REPOSITORY": "fixture/touchline",
                            "GITHUB_RUN_ID": "123",
                            "PAGES_ARTIFACT": ARTIFACT,
                            "FIXTURE_JSON": json.dumps({"artifacts": items}),
                        },
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode, code, result.stderr)
