"""Verification tests for Stage 4 CLI (main.py) and Streamlit frontend (app.py)."""
import io
import sys
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from streamlit.testing.v1 import AppTest
from main import run_cli


class TestCLI(unittest.TestCase):
    def test_one_shot_cli_valid(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = run_cli("I feel heartbroken and exhausted today.")
        output = buf.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("MOOD MATCHING", output)
        self.assertIn("MOOD UPLIFTING", output)
        self.assertIn("Negative", output)

    def test_one_shot_cli_empty_rejected(self):
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            code = run_cli("   ")
        self.assertEqual(code, 1)
        self.assertIn("cannot be empty", err_buf.getvalue())


class TestStreamlitFrontend(unittest.TestCase):
    def test_initial_render_and_recommendation_flow(self):
        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path, default_timeout=20)
        at.run()

        self.assertFalse(at.exception)
        self.assertEqual(len(at.text_area), 1)
        sidebar_text = "\n".join(m.value for m in at.sidebar.markdown)
        self.assertIn("125 songs", sidebar_text)

        # Empty submission should display a warning cleanly
        analyze_btn = [b for b in at.button if b.label == "Analyze mood & recommend"][0]
        analyze_btn.click().run()
        self.assertFalse(at.exception)
        self.assertTrue(len(at.warning) >= 1)

        # Enter natural language prompt and analyze
        at.text_area[0].set_value("I feel so exhausted and sad today, everything is falling apart.").run()
        analyze_btn = [b for b in at.button if b.label == "Analyze mood & recommend"][0]
        analyze_btn.click().run()

        self.assertFalse(at.exception)
        rendered_markdown = "\n".join(m.value for m in at.markdown)
        self.assertIn("Mood Matching", rendered_markdown)
        self.assertIn("Mood Uplifting", rendered_markdown)
        self.assertIn("by ", rendered_markdown)

    def test_sample_button_populates_input(self):
        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path, default_timeout=20)
        at.run()

        gym_btn = [b for b in at.button if b.label == "Gym & motivated"][0]
        gym_btn.click().run()
        self.assertFalse(at.exception)
        self.assertIn("gym", (at.text_area[0].value or "").lower())


if __name__ == "__main__":
    unittest.main()
