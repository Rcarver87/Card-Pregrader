"""Card Pregrader - drag-and-drop Mac app (PySide6)."""
import os
import sys
import traceback

from PySide6.QtCore import Qt, QThread, Signal, QUrl, QEvent
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QFileDialog,
                               QCheckBox, QProgressBar, QTableWidget, QTableWidgetItem, QHeaderView, QLineEdit,
                               QPlainTextEdit, QDialog, QRadioButton, QDialogButtonBox, QMessageBox, QFrame, QComboBox)

from pregrader import runner, settings as S, prices, __version__

APP = "Card Pregrader"


class Worker(QThread):
    progress = Signal(int, int, str)
    row = Signal(dict)
    done = Signal(list, list)
    log = Signal(str)

    def __init__(self, paths, cfg, sort):
        super().__init__()
        self.paths, self.cfg, self.sort = paths, cfg, sort
        self._stop = False

    def run(self):
        try:
            res, outs = runner.run(self.paths, self.cfg, sort=self.sort,
                                   progress=lambda i, n, f: self.progress.emit(i, n, f),
                                   log=lambda s: self.log.emit(s), stop=lambda: self._stop)
            for r in res:
                self.row.emit(r)
            self.done.emit(res, [list(o) for o in outs])
        except Exception as e:
            self.log.emit("ERROR: %s\n%s" % (e, traceback.format_exc()))
            self.done.emit([], [])


class PriceWorker(QThread):
    done = Signal(object)

    def __init__(self, q):
        super().__init__(); self.q = q

    def run(self):
        try:
            self.done.emit(prices.lookup(self.q))
        except Exception:
            self.done.emit(None)


class SettingsDialog(QDialog):
    def __init__(self, cfg, parent=None, first=False):
        super().__init__(parent)
        self.setWindowTitle("Where should results go?" if first else "Settings")
        self.cfg = dict(cfg)
        v = QVBoxLayout(self)
        v.addWidget(QLabel("Each card gets its own sub-folder of views and a report.\nChoose where those go:"))
        self.r_folder = QRadioButton("Save results in this folder:")
        self.r_next = QRadioButton("Next to the scan (a \"Pregrade\" folder beside each scan)")
        self.path = QLabel(self.cfg.get("output_dir") or "(none chosen)")
        self.path.setStyleSheet("color:#444; margin-left:22px")
        b = QPushButton("Choose folder…"); b.clicked.connect(self.choose)
        v.addWidget(self.r_folder); v.addWidget(self.path)
        h = QHBoxLayout(); h.addSpacing(22); h.addWidget(b); h.addStretch(); v.addLayout(h)
        v.addWidget(self.r_next)
        (self.r_next if self.cfg.get("next_to_scan") else self.r_folder).setChecked(True)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | (QDialogButtonBox.Cancel if not first else QDialogButtonBox.NoButton))
        bb.accepted.connect(self.ok); bb.rejected.connect(self.reject); v.addWidget(bb)

    def choose(self):
        d = QFileDialog.getExistingDirectory(self, "Results folder", self.cfg.get("output_dir") or os.path.expanduser("~/Desktop"))
        if d:
            self.cfg["output_dir"] = d; self.path.setText(d); self.r_folder.setChecked(True)

    def ok(self):
        if self.r_folder.isChecked() and not self.cfg.get("output_dir"):
            self.choose()
            if not self.cfg.get("output_dir"):
                return
        self.cfg["next_to_scan"] = self.r_next.isChecked()
        self.accept()


class DropArea(QLabel):
    dropped = Signal(list)

    def __init__(self):
        super().__init__("Drop card scans here\n(jpeg, png, tiff — one, many, or a whole folder)")
        self.setAlignment(Qt.AlignCenter)
        self.setAcceptDrops(True)
        self.setMinimumHeight(150)
        f = QFont(); f.setPointSize(17); self.setFont(f)
        self._style(False)

    def _style(self, hot):
        self.setStyleSheet("QLabel{border:3px dashed %s;border-radius:14px;background:%s;color:#333}" %
                           (("#2a7", "#e9fbef") if hot else ("#999", "#f7f7f7")))

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction(); self._style(True)

    def dragLeaveEvent(self, e):
        self._style(False)

    def dropEvent(self, e):
        self._style(False)
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.dropped.emit(paths)


class Main(QWidget):
    COLS = ["Card", "Side", "Centering", "Sort band", "Estimate", "Conf.", "Flags"]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("%s %s" % (APP, __version__))
        self.resize(1000, 720)
        self.cfg = S.load()
        self.worker = None; self.queue = []
        v = QVBoxLayout(self)
        self.drop = DropArea(); self.drop.dropped.connect(self.start)
        v.addWidget(self.drop)
        h = QHBoxLayout()
        b_add = QPushButton("Add scans…"); b_add.clicked.connect(self.pick_files)
        b_dir = QPushButton("Add folder…"); b_dir.clicked.connect(self.pick_folder)
        self.sort = QCheckBox("Rename && move originals into Possible 10 / Possible 9 / Skip / Check folders")
        self.sort.setChecked(bool(self.cfg.get("sort", False)))
        self.sort.toggled.connect(self._save_sort)
        h.addWidget(b_add); h.addWidget(b_dir); h.addSpacing(10); h.addWidget(self.sort); h.addStretch()
        h.addWidget(QLabel("Card layout:"))
        self.layout_box = QComboBox(); self.layout_box.addItems(["Auto", "Standard", "e-Reader"])
        self.layout_box.setToolTip("Auto: detects e-Reader cards (Expedition, Aquapolis, Skyridge, e-series) by their wide left/bottom borders\n"
                                   "and dash / dot-code strip, and measures them as L/B and T/R pairs.\n"
                                   "Standard: always top/bottom + side/side.  e-Reader: always L/B + T/R (fronts; backs use normal rules).")
        self.layout_box.setCurrentIndex({"auto": 0, "standard": 1, "ereader": 2}.get(self.cfg.get("layout", "auto"), 0))
        self.layout_box.currentIndexChanged.connect(self._save_layout)
        h.addWidget(self.layout_box)
        v.addLayout(h)
        h2 = QHBoxLayout()
        self.out_lbl = QLabel(); self._out_text()
        b_set = QPushButton("Settings…"); b_set.clicked.connect(self.open_settings)
        b_open = QPushButton("Open results folder"); b_open.clicked.connect(self.open_out)
        h2.addWidget(self.out_lbl, 1); h2.addWidget(b_set); h2.addWidget(b_open)
        v.addLayout(h2)
        self.prog = QProgressBar(); self.prog.setVisible(False); v.addWidget(self.prog)
        self.status = QLabel(""); v.addWidget(self.status)
        self.table = QTableWidget(0, len(self.COLS)); self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.cellDoubleClicked.connect(self.open_report)
        v.addWidget(self.table, 1)
        v.addWidget(QLabel("Double-click a row to open its report."))
        line = QFrame(); line.setFrameShape(QFrame.HLine); v.addWidget(line)
        h3 = QHBoxLayout()
        self.q = QLineEdit(); self.q.setPlaceholderText("Card name for value lookup, e.g.  Charizard base set 4")
        self.q.returnPressed.connect(self.lookup)
        self.b_price = QPushButton("Look up value"); self.b_price.clicked.connect(self.lookup)
        h3.addWidget(self.q, 1); h3.addWidget(self.b_price); v.addLayout(h3)
        self.price_out = QPlainTextEdit(); self.price_out.setReadOnly(True); self.price_out.setMaximumHeight(120)
        self.price_out.setPlaceholderText("PSA prices from PriceCharting appear here (needs internet; everything else works offline).")
        v.addWidget(self.price_out)
        self.results = []

    # ---- settings ----
    def _out_text(self):
        if self.cfg.get("next_to_scan"):
            t = "Results: next to each scan (Pregrade folder)"
        else:
            t = "Results: %s" % (self.cfg.get("output_dir") or "not set yet")
        self.out_lbl.setText(t)

    def _save_layout(self, i):
        self.cfg["layout"] = ("auto", "standard", "ereader")[i]; S.save(self.cfg)

    def _save_sort(self, on):
        self.cfg["sort"] = bool(on); S.save(self.cfg)

    def ensure_configured(self, first=True):
        if S.configured(self.cfg) and (self.cfg.get("next_to_scan") or os.path.isdir(self.cfg.get("output_dir", ""))):
            return True
        d = SettingsDialog(self.cfg, self, first=True)
        if d.exec() and S.configured(d.cfg):
            self.cfg.update(d.cfg); S.save(self.cfg); self._out_text(); return True
        return False

    def open_settings(self):
        d = SettingsDialog(self.cfg, self)
        if d.exec():
            self.cfg.update(d.cfg); S.save(self.cfg); self._out_text()

    def open_out(self):
        p = self.cfg.get("output_dir")
        if self.cfg.get("next_to_scan") and self.results:
            p = os.path.dirname(self.results[-1].get("outdir", ""))
        if p and os.path.isdir(p):
            QDesktopServices.openUrl(QUrl.fromLocalFile(p))

    # ---- running ----
    def pick_files(self):
        fs, _ = QFileDialog.getOpenFileNames(self, "Choose scans", os.path.expanduser("~/Desktop"),
                                             "Images (*.jpg *.jpeg *.png *.tif *.tiff *.JPG *.JPEG *.PNG *.TIF *.TIFF)")
        if fs: self.start(fs)

    def pick_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder of scans", os.path.expanduser("~/Desktop"))
        if d: self.start([d])

    def start(self, paths):
        if self.worker and self.worker.isRunning():
            self.queue.append(paths); self.status.setText("Queued %d more item(s)…" % len(paths)); return
        if not self.ensure_configured():
            return
        files = runner.expand(paths)
        if not files:
            self.status.setText("No jpeg / png / tiff scans found in what was dropped."); return
        if self.sort.isChecked():
            if QMessageBox.question(self, APP, "Move and rename %d original scan(s) into the band folders?\n(Nothing is ever overwritten.)" % len(files)) != QMessageBox.Yes:
                return
        self.prog.setVisible(True); self.prog.setRange(0, len(files)); self.prog.setValue(0)
        self.worker = Worker(files, dict(self.cfg), self.sort.isChecked())
        self.worker.progress.connect(self.on_prog); self.worker.row.connect(self.add_row)
        self.worker.done.connect(self.on_done); self.worker.log.connect(lambda s: print(s))
        self.worker.start()

    def on_prog(self, i, n, f):
        self.prog.setValue(i); self.status.setText("Analyzing %d of %d: %s" % (min(i + 1, n), n, f) if i < n else "Done")

    def add_row(self, r):
        self.results.append(r)
        i = self.table.rowCount(); self.table.insertRow(i)
        if r.get("error"):
            vals = [r["name"], "", "", "Check", "error", "", r["error"]]
        else:
            vals = [r["name"], r["side"], (r.get("centering") or "?") + ("  (e-Reader)" if r.get("layout") == "e-Reader" else ""), r["band"], r["grade_text"], str(r["confidence"]), "; ".join(r["flags"])]
        colors = {"Possible 10": "#c8f0c8", "Possible 9": "#fff1b8", "Skip": "#f6c6c6", "Check": "#ffd8a8"}
        for c, val in enumerate(vals):
            it = QTableWidgetItem(val or "")
            if c == 3 and val in colors:
                from PySide6.QtGui import QColor
                it.setBackground(QColor(colors[val]))
            it.setData(Qt.UserRole, i)
            self.table.setItem(i, c, it)

    def on_done(self, res, outs):
        self.prog.setVisible(False)
        n10 = sum(1 for r in res if r.get("band") == "Possible 10"); n9 = sum(1 for r in res if r.get("band") == "Possible 9")
        nck = sum(1 for r in res if r.get("band") == "Check")
        msg = "Done: %d card(s) — %d Possible 10, %d Possible 9, %d to check." % (len(res), n10, n9, nck)
        if outs:
            msg += "  Summary: " + os.path.basename(outs[0][0])
        self.status.setText(msg)
        if self.queue:
            self.start(self.queue.pop(0))

    def open_report(self, row, col):
        r = self.results[row]
        p = os.path.join(r.get("outdir", ""), "report.html")
        if os.path.exists(p):
            QDesktopServices.openUrl(QUrl.fromLocalFile(p))

    # ---- prices ----
    def lookup(self):
        q = self.q.text().strip()
        if not q: return
        self.b_price.setEnabled(False); self.price_out.setPlainText("Looking up “%s”…" % q)
        self.pw = PriceWorker(q); self.pw.done.connect(self.on_price); self.pw.start()

    def on_price(self, res):
        self.b_price.setEnabled(True)
        if res is None:
            self.price_out.setPlainText("Offline (or PriceCharting not reachable) — price lookup skipped."); return
        if not res:
            self.price_out.setPlainText("No matches on PriceCharting. Try the set name and number, e.g. “Charizard base set 4”."); return
        lines = ["%s\n    Grade 9: %s    PSA 10: %s    (ungraded %s)" % (r["title"], r.get("grade9", "-"), r.get("psa10", "-"), r.get("ungraded", "-")) for r in res]
        self.price_out.setPlainText("\n".join(lines) + "\n\nSource: PriceCharting (Grade 9 = their graded-9 market price).")


class App(QApplication):
    def __init__(self, argv):
        super().__init__(argv)
        self.win = None; self.pending = []

    def event(self, e):
        if e.type() == QEvent.FileOpen:  # files dropped on the Dock icon / app icon
            p = e.file()
            if self.win: self.win.start([p])
            else: self.pending.append(p)
            return True
        return super().event(e)


def main():
    app = App(sys.argv)
    app.setApplicationName(APP)
    w = Main(); app.win = w
    w.show(); w.raise_(); w.activateWindow()
    if os.environ.get("PREGRADER_PRICETEST"):
        print("PRICETEST", prices.lookup(os.environ["PREGRADER_PRICETEST"], max_results=1)); return
    if os.environ.get("PREGRADER_SELFTEST"):
        # headless smoke test: analyze given files and quit
        files = os.environ["PREGRADER_SELFTEST"].split(os.pathsep)
        w.cfg = {"output_dir": os.environ.get("PREGRADER_OUT"), "next_to_scan": False, "layout": os.environ.get("PREGRADER_LAYOUT", "auto")}
        w.worker = Worker(files, w.cfg, False)
        w.worker.row.connect(w.add_row)
        w.worker.done.connect(lambda res, outs: (print("SELFTEST", [(r["name"], r.get("layout"), r.get("centering"), r.get("band"), r.get("grade_text")) for r in res], outs), app.quit()))
        w.worker.start()
    else:
        if not w.ensure_configured():
            pass
        if app.pending:
            w.start(app.pending); app.pending = []
        extra = [a for a in sys.argv[1:] if os.path.exists(a)]
        if extra: w.start(extra)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
