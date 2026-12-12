"""Bounded on-disk diagnostics for the Linux workstation."""
import fcntl
import logging
import os
from pathlib import Path
import sys
from collections import OrderedDict
from copy import copy
from itertools import count
from time import monotonic
import re

from napari.utils.notifications import notification_manager
from qtpy.QtCore import QtMsgType, qInstallMessageHandler


LIMIT = 100_000
log = logging.getLogger("rice_root_atlas_assistant")
wizard_log = logging.getLogger("rice_root_atlas_assistant.wizard_trace")
_installed = False
_operations = count(1)


def draw_transition(action, views):
    tag = f"GL#{next(_operations)} {action}"
    visuals = {}
    for label,qt_viewer in views:
        if qt_viewer is None:
            continue
        for layer,visual in qt_viewer.canvas.layer_to_visual.items():
            node = visual.node
            for item in (node,*getattr(node,"_subvisuals",())):
                visuals[hex(id(item))] = f"{label}/{layer.name}"
    log.info("%s : début",tag,extra={"draw_transition":(tag,monotonic(),visuals)})
    return tag


class RecentLog(logging.Handler):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.gl_repeats = OrderedDict()
        self.transition = None
        self.setFormatter(logging.Formatter("%(asctime)s [%(process)d] %(levelname)s %(name)s: %(message)s"))

    def emit(self, record):
        message = record.getMessage()
        if hasattr(record,"draw_transition"):
            self.transition = record.draw_transition
            self.gl_repeats.clear()
        elif message.startswith("Validation GL : début"):
            self.gl_repeats.clear()
        elif (message.startswith("Error drawing visual <") or
              ("GL_INVALID_VALUE" in message or "glVertexAttribPointer" in message or
               "glTexSubImage2D" in message)
              and record.levelno >= logging.WARNING):
            key = (record.name,message)
            n = self.gl_repeats.get(key,0)+1
            self.gl_repeats[key] = n
            self.gl_repeats.move_to_end(key)
            if len(self.gl_repeats)>32:
                self.gl_repeats.popitem(last=False)
            if n>1:
                if n & (n-1):
                    return
                record = copy(record)
                record.msg = f"Répétition GL ×{n} : {message[:180]}"
                record.args,record.exc_info,record.exc_text = (),None,None
            elif self.transition:
                tag,start,visuals = self.transition
                addr = re.search(r" at (0x[0-9a-fA-F]+)>",message)
                layer = visuals.get(addr[1],"non identifiée") if addr else None
                record = copy(record)
                record.msg = (f"{message} [dernière transition : {tag}, +{(monotonic()-start)*1000:.0f} ms"
                              + (f", couche={layer}" if layer else "") + "]")
                record.args = ()
        data = (self.format(record) + "\n").encode("utf-8", errors="backslashreplace")
        if len(data) > LIMIT // 2:
            data = (data[:1000].decode("utf-8", "ignore") + "\n[...]\n" +
                    data[-48_000:].decode("utf-8", "ignore")).encode()
        try:
            with self.path.open("a+b") as out:
                fcntl.flock(out, fcntl.LOCK_EX)
                if out.seek(0, os.SEEK_END) + len(data) > LIMIT:
                    out.seek(-LIMIT // 2, os.SEEK_END)
                    out.readline()
                    tail = out.read()
                    out.truncate(0)
                    out.write(tail)
                out.write(data)
        except OSError:
            self.handleError(record)


def _texture_context(exc):
    tb = exc.__traceback__
    while tb:
        frame = tb.tb_frame
        if (frame.f_globals.get("__name__") == "vispy.scene.canvas" and
                frame.f_code.co_name == "draw_visual"):
            node = frame.f_locals.get("node")
            canvas = frame.f_locals["self"]
            return f"canvas={id(canvas):#x}, visuel au flush={type(node).__name__} {id(node):#x}"
        tb = tb.tb_next
    return "canvas non identifié"


def _notification(event):
    exc = getattr(event, "exception", None)
    if exc and "glTexSubImage2D" in event.message:
        log.error("Napari %s: %s (%s)", event.severity, event.message, _texture_context(exc),
                  exc_info=(type(exc), exc, exc.__traceback__))
        return
    log.log(logging.ERROR if exc else logging.INFO, "Napari %s: %s", event.severity,
            event.message, exc_info=(type(exc), exc, exc.__traceback__) if exc else None)


def install():
    global _installed
    if _installed:
        return
    folder = Path(os.environ.get("XDG_STATE_HOME") or Path.home()/".local/state") / "RiceRootAtlasAssistant"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    handler = RecentLog(folder/"diagnostic.log")
    log.setLevel(logging.INFO)
    wizard_log.setLevel(logging.INFO)
    wizard_log.propagate = False
    wizard_log.addHandler(RecentLog(folder/"wizard.log"))
    for name in (log.name, "vispy", "napari", "OpenGL"):
        logging.getLogger(name).addHandler(handler)
    notification_manager.notification_ready.connect(_notification)

    def qt_message(kind, context, message):
        if kind != QtMsgType.QtDebugMsg:
            log.warning("Qt %s [%s]: %s", kind, context.category, message)
        if previous:
            previous(kind, context, message)
        else:
            print(message, file=sys.stderr)

    previous = qInstallMessageHandler(qt_message)
    _installed = True
    log.info("Début de session")
