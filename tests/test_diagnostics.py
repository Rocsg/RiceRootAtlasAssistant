import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rice_root_atlas_assistant.diagnostics import LIMIT, RecentLog


class DiagnosticTests(unittest.TestCase):
    def test_draw_warning_identifies_transition_and_layer(self):
        from time import monotonic
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"diagnostic.log"
            handler = RecentLog(path)
            for number in (1,2):
                record = logging.makeLogRecord(dict(msg="début"))
                record.draw_transition = (f"GL#{number} abandon",monotonic(),{"0xabc":"Napari/Cliquer ici"})
                handler.handle(record)
                warning = logging.LogRecord("vispy",logging.WARNING,"",0,"Error drawing visual <Markers at 0xabc>",(),None)
                handler.handle(warning)
                line = path.read_text().splitlines()[-1]
                self.assertIn(f"GL#{number} abandon",line)
                self.assertIn("couche=Napari/Cliquer ici",line)
                self.assertNotIn("Répétition",line)

    def test_repeated_draw_errors_preserve_validation_context(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"diagnostic.log"
            handler = RecentLog(path)
            def emit(message):
                handler.handle(logging.LogRecord("vispy",logging.WARNING,"",0,message,(),None))
            emit("Validation GL : début racine 3")
            for _ in range(1000):
                emit("Error drawing visual <Markers at 0x123>")
                emit("Napari error: OpenGL got errors (Check before draw): GL_INVALID_VALUE")
            text = path.read_text()
            self.assertIn("Validation GL : début racine 3",text)
            self.assertIn("Répétition GL ×512",text)
            self.assertLess(len(text.splitlines()),24)
            emit("Validation GL : début racine 4")
            emit("Error drawing visual <Markers at 0x123>")
            self.assertNotIn("Répétition",path.read_text().splitlines()[-1])

    def test_log_retains_recent_utf8_within_byte_limit(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"diagnostic.log"
            handler = RecentLog(path)
            for i in range(30):
                message = f"{i} " + "é" * (120_000 if i == 28 else 4000) + f" fin {i}"
                handler.handle(logging.LogRecord("vispy", logging.WARNING, "", 0, message, (), None))
                self.assertLessEqual(path.stat().st_size, LIMIT)
                self.assertTrue(path.read_text().endswith(f" fin {i}\n"))

    def test_texture_upload_loop_preserves_first_trace_and_prior_action(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"diagnostic.log"
            handler = RecentLog(path)
            handler.handle(logging.makeLogRecord(dict(msg="Ouverture de la vue")))
            for _ in range(128):
                handler.handle(logging.makeLogRecord(dict(
                    msg="Napari error: GLError(baseOperation = glTexSubImage2D)\n"+"x"*5000,
                    levelno=logging.ERROR)))
            text = path.read_text()
            self.assertIn("Ouverture de la vue", text)
            self.assertEqual(text.count("x"*5000), 1)
            self.assertIn("Répétition GL ×128", text)
