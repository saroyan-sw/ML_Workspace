"""
sigscope.app
============

Desktop GUI for exploring Hilbert-stage complex radar data and every
statistic in sigscope.core / sigscope.normalize.

Internal convention: after loading, the complex matrix is stored as
    z[range, time]        (axis 0 = range bins, axis 1 = time / impulses)

    "Row analysis"    -> statistics ALONG time  (axis=1), one line per range bin
                         (Doppler / pulse-pair world)
    "Column analysis" -> statistics ALONG range (axis=0), one line per impulse
                         (chirp / reference world)

Run:  python -m sigscope.app     (or  python run.py)
"""

from __future__ import annotations
import sys
import numpy as np

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
from pyqtgraph.dockarea import DockArea, Dock

from sigscope import core, normalize

pg.setConfigOptions(imageAxisOrder="row-major", antialias=False,
                    background="#101418", foreground="#c8d0d8")

_LINE_COLORS = ["#ff4d4d", "#4dd2ff", "#7CFC00", "#ffd24d",
                "#c77dff", "#ff9e4d", "#4dffb8", "#ff7de0"]


# ==========================================================================
# Background compute worker (keeps the UI responsive on big matrices)
# ==========================================================================

class ComputeWorker(QtCore.QThread):
    done = QtCore.pyqtSignal(object, object)   # result(dict), centers or None
    failed = QtCore.pyqtSignal(str)

    def __init__(self, fn, args=(), kwargs=None, windowed=False):
        super().__init__()
        self.fn, self.args = fn, args
        self.kwargs = kwargs or {}
        self.windowed = windowed

    def run(self):
        try:
            res = self.fn(*self.args, **self.kwargs)
            if self.windowed:
                data, centers = res
                self.done.emit(data, centers)
            else:
                self.done.emit(res, None)
        except Exception as e:                       # surface errors in the UI
            import traceback
            self.failed.emit(traceback.format_exc())


# ==========================================================================
# Main window
# ==========================================================================

class SigScope(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SigScope — Hilbert-stage target statistics")
        self.resize(1600, 950)

        self.z = None                 # complex [range, time]
        self.amp = None               # magnitude, cached
        self.disp_img = None          # currently displayed base image (2D)
        self.selected = []            # list of selected line indices
        self.sel_lines = []           # InfiniteLine handles
        self.last_windowed = None     # (dict, centers) for comparison
        self.worker = None

        self._build_ui()

    # ---------------------------------------------------------------- UI ----
    def _build_ui(self):
        area = DockArea()
        self.setCentralWidget(area)

        # ---- controls dock ------------------------------------------------
        self.dock_ctrl = Dock("Controls", size=(320, 950))
        area.addDock(self.dock_ctrl, "left")
        self._build_controls()

        # ---- base image dock ---------------------------------------------
        self.dock_img = Dock("Data image / base view", size=(700, 500))
        area.addDock(self.dock_img, "right")
        self.image_view = pg.ImageView(view=pg.PlotItem())
        vb = self.image_view.getView()
        vb.invertY(True)
        vb.setAspectLocked(False)
        vb.setLabel("bottom", "time / impulses")
        vb.setLabel("left", "range bins")
        self.image_view.scene.sigMouseClicked.connect(self._on_image_click)
        self.dock_img.addWidget(self.image_view)

        # ---- feature-map dock --------------------------------------------
        self.dock_fmap = Dock("Feature map (windowed stat, all lines)",
                              size=(700, 450))
        area.addDock(self.dock_fmap, "bottom", self.dock_img)
        self.fmap_view = pg.ImageView(view=pg.PlotItem())
        self.fmap_view.getView().invertY(True)
        self.fmap_view.getView().setAspectLocked(False)
        self.dock_fmap.addWidget(self.fmap_view)

        # ---- "stat across range/time" dock -------------------------------
        self.dock_prof = Dock("Stat across range / time (global)",
                              size=(560, 470))
        area.addDock(self.dock_prof, "right")
        self.prof_plot = pg.PlotWidget()
        self.prof_plot.showGrid(x=True, y=True, alpha=0.2)
        self.prof_plot.addLegend()
        self.dock_prof.addWidget(self.prof_plot)

        # ---- comparison dock ---------------------------------------------
        self.dock_cmp = Dock("Line comparison (windowed profiles)",
                             size=(560, 480))
        area.addDock(self.dock_cmp, "bottom", self.dock_prof)
        cmp_widget = QtWidgets.QWidget()
        cmp_layout = QtWidgets.QVBoxLayout(cmp_widget)
        cmp_layout.setContentsMargins(2, 2, 2, 2)
        self.cmp_plot = pg.PlotWidget()
        self.cmp_plot.showGrid(x=True, y=True, alpha=0.2)
        self.cmp_plot.addLegend()
        cmp_layout.addWidget(self.cmp_plot, 3)
        self.cmp_table = QtWidgets.QTableWidget()
        self.cmp_table.setMaximumHeight(150)
        cmp_layout.addWidget(self.cmp_table, 1)
        self.dock_cmp.addWidget(cmp_widget)

        self.statusBar().showMessage("Load amplitude + phase to begin.")

    def _build_controls(self):
        w = QtWidgets.QWidget()
        L = QtWidgets.QVBoxLayout(w)
        L.setSpacing(6)

        def header(txt):
            lab = QtWidgets.QLabel(txt)
            lab.setStyleSheet("font-weight:bold;color:#6fd3ff;margin-top:8px;")
            L.addWidget(lab)

        # --- data loading --------------------------------------------------
        header("1 · Data")
        b_amp = QtWidgets.QPushButton("Load amplitude (.npy)")
        b_amp.clicked.connect(lambda: self._load("amp"))
        b_ph = QtWidgets.QPushButton("Load phase (.npy)")
        b_ph.clicked.connect(lambda: self._load("phase"))
        b_cx = QtWidgets.QPushButton("…or load complex (.npy)")
        b_cx.clicked.connect(lambda: self._load("complex"))
        self.chk_axis0_range = QtWidgets.QCheckBox("axis 0 is range (else time)")
        self.chk_axis0_range.setChecked(True)
        for x in (b_amp, b_ph, b_cx, self.chk_axis0_range):
            L.addWidget(x)
        self.lbl_info = QtWidgets.QLabel("no data")
        self.lbl_info.setWordWrap(True)
        L.addWidget(self.lbl_info)

        # --- base display --------------------------------------------------
        header("2 · Base image")
        self.cmb_base = QtWidgets.QComboBox()
        self.cmb_base.addItems(["amplitude (dB)", "amplitude (linear)",
                                "phase"])
        self.cmb_base.currentIndexChanged.connect(self._refresh_base)
        L.addWidget(self.cmb_base)

        # --- normalization -------------------------------------------------
        header("3 · Normalisation (applied to amplitude view / amp features)")
        self.cmb_norm = QtWidgets.QComboBox()
        for k, v in normalize.NORMALIZERS.items():
            self.cmb_norm.addItem(v, k)
        self.cmb_norm.currentIndexChanged.connect(self._refresh_base)
        L.addWidget(self.cmb_norm)
        form = QtWidgets.QFormLayout()
        self.sp_pct = self._spin(50, 0, 100, 1)          # range-profile pct
        self.sp_guard = self._spin(2, 0, 64, 1)          # CFAR guard
        self.sp_train = self._spin(8, 1, 256, 1)         # CFAR train
        self.sp_scale = self._dspin(1.0, 0.1, 20, 0.1)   # CFAR scale
        self.sp_rankwin = self._spin(64, 4, 1024, 4)     # local-rank window
        form.addRow("range pct", self.sp_pct)
        form.addRow("CFAR guard", self.sp_guard)
        form.addRow("CFAR train", self.sp_train)
        form.addRow("CFAR scale", self.sp_scale)
        form.addRow("rank window", self.sp_rankwin)
        for sp in (self.sp_pct, self.sp_guard, self.sp_train,
                   self.sp_scale, self.sp_rankwin):
            sp.valueChanged.connect(self._refresh_base)
        L.addLayout(form)

        # --- statistic -----------------------------------------------------
        header("4 · Statistic")
        self.rb_row = QtWidgets.QRadioButton("Row analysis (along TIME)")
        self.rb_col = QtWidgets.QRadioButton("Column analysis (along RANGE)")
        self.rb_row.setChecked(True)
        self.rb_row.toggled.connect(self._reset_selection)
        L.addWidget(self.rb_row)
        L.addWidget(self.rb_col)

        self.cmb_stat = QtWidgets.QComboBox()
        for key, meta in core.STATS.items():
            self.cmb_stat.addItem(meta["label"], key)
        self.cmb_stat.currentIndexChanged.connect(self._on_stat_changed)
        L.addWidget(self.cmb_stat)

        self.cmb_out = QtWidgets.QComboBox()
        L.addWidget(self.cmb_out)
        self.lbl_note = QtWidgets.QLabel("")
        self.lbl_note.setWordWrap(True)
        self.lbl_note.setStyleSheet("color:#9fb0c0;font-size:11px;")
        L.addWidget(self.lbl_note)

        form2 = QtWidgets.QFormLayout()
        self.sp_win = self._spin(128, 4, 8192, 8)
        self.sp_step = self._spin(32, 1, 4096, 1)
        self.sp_lag = self._spin(1, 1, 64, 1)
        form2.addRow("window (samples)", self.sp_win)
        form2.addRow("step", self.sp_step)
        form2.addRow("lag (pulse-pair)", self.sp_lag)
        L.addLayout(form2)

        # --- structure tensor params --------------------------------------
        header("5 · Structure tensor (2D, amplitude)")
        form3 = QtWidgets.QFormLayout()
        self.sp_sgrad = self._dspin(1.0, 0.3, 8, 0.1)
        self.sp_sint = self._dspin(3.0, 0.5, 20, 0.5)
        form3.addRow("grad sigma", self.sp_sgrad)
        form3.addRow("integ sigma", self.sp_sint)
        L.addLayout(form3)
        b_st = QtWidgets.QPushButton("Compute structure tensor → feature map")
        b_st.clicked.connect(self._compute_structure_tensor)
        L.addWidget(b_st)

        # --- actions -------------------------------------------------------
        header("6 · Actions")
        self.chk_roi = QtWidgets.QCheckBox("restrict compute to ROI box")
        L.addWidget(self.chk_roi)
        b_g = QtWidgets.QPushButton("Compute GLOBAL → 'across range/time'")
        b_g.clicked.connect(self._compute_global)
        b_w = QtWidgets.QPushButton("Compute WINDOWED → feature map")
        b_w.clicked.connect(self._compute_windowed)
        b_ov = QtWidgets.QPushButton("Show global stat as image overlay")
        b_ov.clicked.connect(self._overlay_global)
        b_clr = QtWidgets.QPushButton("Clear selected lines")
        b_clr.clicked.connect(self._reset_selection)
        for x in (b_g, b_w, b_ov, b_clr):
            L.addWidget(x)

        L.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(w)
        self.dock_ctrl.addWidget(scroll)
        self._on_stat_changed()

    # ---- tiny widget factories ----
    def _spin(self, val, lo, hi, step):
        s = QtWidgets.QSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setValue(val)
        return s

    def _dspin(self, val, lo, hi, step):
        s = QtWidgets.QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setValue(val)
        return s

    # -------------------------------------------------------------- data ----
    def _load(self, kind):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, f"Load {kind}", "", "NumPy (*.npy)")
        if not path:
            return
        try:
            arr = np.load(path, mmap_mode=None)
        except Exception as e:
            self._err(f"Load failed: {e}")
            return
        if kind == "complex":
            self._amp_raw = np.abs(arr)
            self._ph_raw = np.angle(arr)
            self._finalize_load()
        elif kind == "amp":
            self._amp_raw = np.asarray(arr, dtype=np.float64)
            if hasattr(self, "_ph_raw"):
                self._finalize_load()
            else:
                self.statusBar().showMessage("amplitude loaded — now load phase")
        else:
            self._ph_raw = np.asarray(arr, dtype=np.float64)
            if hasattr(self, "_amp_raw"):
                self._finalize_load()
            else:
                self.statusBar().showMessage("phase loaded — now load amplitude")

    def _finalize_load(self):
        amp, ph = self._amp_raw, self._ph_raw
        if amp.shape != ph.shape:
            self._err(f"shape mismatch {amp.shape} vs {ph.shape}")
            return
        z = amp * np.exp(1j * ph)
        if not self.chk_axis0_range.isChecked():
            z = z.T                       # make axis0 = range internally
        self.z = np.ascontiguousarray(z)
        self.amp = np.abs(self.z)
        self.lbl_info.setText(
            f"z[range,time] = {self.z.shape}\n"
            f"range={self.z.shape[0]}  time={self.z.shape[1]}")
        self._reset_selection()
        self._refresh_base()
        self._add_roi()
        self.statusBar().showMessage("data ready")

    def _add_roi(self):
        if hasattr(self, "roi") and self.roi is not None:
            return
        r, t = self.z.shape
        self.roi = pg.RectROI([t * 0.05, r * 0.05], [t * 0.4, r * 0.4],
                              pen=pg.mkPen("#ffd24d", width=2))
        self.image_view.getView().addItem(self.roi)

    # ------------------------------------------------------ base image ------
    def _current_norm_amp(self):
        """Amplitude after the chosen normalisation (for display & features)."""
        amp = self.amp
        key = self.cmb_norm.currentData()
        if key == "none":
            return amp
        if key == "range_profile":
            out, _ = normalize.range_profile_normalize(
                amp, range_axis=0, method="percentile",
                percentile=self.sp_pct.value(), mode="divide")
            return out
        if key == "range_profile_db":
            out, _ = normalize.range_profile_normalize(
                amp, range_axis=0, method="percentile",
                percentile=self.sp_pct.value(), mode="db")
            return out
        if key == "ca_cfar":
            return normalize.ca_cfar_1d(
                amp**2, axis=1, guard=self.sp_guard.value(),
                train=self.sp_train.value(), scale=self.sp_scale.value())
        if key == "local_rank":
            return normalize.local_rank_1d(amp, axis=1,
                                           win=self.sp_rankwin.value())
        return amp

    def _refresh_base(self):
        if self.z is None:
            return
        mode = self.cmb_base.currentText()
        if mode == "phase":
            img = np.angle(self.z)
            lo, hi = -np.pi, np.pi
        else:
            amp = self._current_norm_amp()
            if mode == "amplitude (dB)" and self.cmb_norm.currentData() not in (
                    "range_profile_db",):
                img = normalize.to_db(amp)
            else:
                img = amp
            lo, hi = normalize.clip_levels(img)
        self.disp_img = img
        self.image_view.setImage(img, levels=(lo, hi),
                                 autoRange=False, autoHistogramRange=False)
        self.image_view.getView().setLabel("bottom", "time / impulses")
        self.image_view.getView().setLabel("left", "range bins")

    # ------------------------------------------------------- selection ------
    def _reset_selection(self, *_):
        for ln in self.sel_lines:
            try:
                self.image_view.getView().removeItem(ln)
            except Exception:
                pass
        self.sel_lines = []
        self.selected = []
        self.cmp_plot.clear()
        if hasattr(self, "cmp_table"):
            self.cmp_table.clear()
            self.cmp_table.setRowCount(0)

    def _on_image_click(self, ev):
        if self.z is None:
            return
        vb = self.image_view.getView().vb
        pt = vb.mapSceneToView(ev.scenePos())
        row_mode = self.rb_row.isChecked()
        if row_mode:
            idx = int(round(pt.y()))
            idx = max(0, min(self.z.shape[0] - 1, idx))
            if idx in self.selected:
                return
            ln = pg.InfiniteLine(pos=idx, angle=0,
                                 pen=pg.mkPen(
                                     _LINE_COLORS[len(self.selected) %
                                                  len(_LINE_COLORS)], width=1))
        else:
            idx = int(round(pt.x()))
            idx = max(0, min(self.z.shape[1] - 1, idx))
            if idx in self.selected:
                return
            ln = pg.InfiniteLine(pos=idx, angle=90,
                                 pen=pg.mkPen(
                                     _LINE_COLORS[len(self.selected) %
                                                  len(_LINE_COLORS)], width=1))
        self.image_view.getView().addItem(ln)
        self.sel_lines.append(ln)
        self.selected.append(idx)
        self._update_comparison()

    # --------------------------------------------------------- helpers ------
    def _stat_meta(self):
        return core.STATS[self.cmb_stat.currentData()]

    def _on_stat_changed(self, *_):
        meta = self._stat_meta()
        self.cmb_out.clear()
        self.cmb_out.addItems(meta["outputs"])
        self.lbl_note.setText(meta["note"])
        has_w = meta["wfn"] is not None
        self.sp_win.setEnabled(has_w)
        self.sp_step.setEnabled(has_w)

    def _axis(self):
        return 1 if self.rb_row.isChecked() else 0

    def _roi_slices(self):
        """Return (rsl, tsl) slices for the ROI, or full slices."""
        if not self.chk_roi.isChecked() or not hasattr(self, "roi"):
            return slice(None), slice(None)
        pos = self.roi.pos()
        size = self.roi.size()
        x0, y0 = int(pos.x()), int(pos.y())
        x1, y1 = int(pos.x() + size.x()), int(pos.y() + size.y())
        r, t = self.z.shape
        y0, y1 = max(0, y0), min(r, y1)
        x0, x1 = max(0, x0), min(t, x1)
        if y1 <= y0 or x1 <= x0:
            return slice(None), slice(None)
        return slice(y0, y1), slice(x0, x1)

    def _zc(self):
        rsl, tsl = self._roi_slices()
        return self.z[rsl, tsl], rsl, tsl

    # --------------------------------------------------------- compute -------
    def _busy(self, on, msg=""):
        self.setEnabled(not on)
        if on:
            self.statusBar().showMessage("computing… " + msg)
        QtWidgets.QApplication.processEvents()

    def _compute_global(self):
        if self.z is None:
            return
        meta = self._stat_meta()
        z, rsl, tsl = self._zc()
        axis = self._axis()
        self._busy(True, meta["label"])
        self.worker = ComputeWorker(meta["gfn"], args=(z, axis), windowed=False)
        self.worker.done.connect(lambda res, _c: self._done_global(res))
        self.worker.failed.connect(self._err)
        self.worker.start()

    def _done_global(self, res):
        self._busy(False)
        out = self.cmb_out.currentText()
        y = np.asarray(res[out], dtype=float)
        self._last_global = res
        self.prof_plot.clear()
        self.prof_plot.addLegend()
        xlabel = "range bin" if self.rb_row.isChecked() else "impulse (time)"
        self.prof_plot.setLabel("bottom", xlabel)
        self.prof_plot.setLabel("left", out)
        self.prof_plot.plot(y, pen=pg.mkPen("#4dd2ff", width=1), name=out)
        self.statusBar().showMessage(
            f"{out}: min {np.nanmin(y):.3g}  max {np.nanmax(y):.3g}  "
            f"median {np.nanmedian(y):.3g}")

    def _compute_windowed(self):
        if self.z is None:
            return
        meta = self._stat_meta()
        if meta["wfn"] is None:
            self._err("This statistic has no windowed version.")
            return
        z, rsl, tsl = self._zc()
        axis = self._axis()
        win, step = self.sp_win.value(), self.sp_step.value()
        self._busy(True, meta["label"] + " (windowed)")
        self.worker = ComputeWorker(meta["wfn"], args=(z, axis, win, step),
                                    windowed=True)
        self.worker.done.connect(self._done_windowed)
        self.worker.failed.connect(self._err)
        self.worker.start()

    def _done_windowed(self, res, centers):
        self._busy(False)
        self.last_windowed = (res, centers)
        out = self.cmb_out.currentText()
        fmap = np.asarray(res[out], dtype=float)
        # orient so range-like axis is vertical
        if self.rb_row.isChecked():
            disp = fmap                       # (range, win-time)
            xlabel, ylabel = "window centre (time)", "range bin"
        else:
            disp = fmap.T                     # (win-range, time)
            xlabel, ylabel = "impulse (time)", "window centre (range)"
        lo, hi = normalize.clip_levels(disp)
        self.fmap_view.setImage(disp, levels=(lo, hi), autoRange=True,
                                autoHistogramRange=False)
        self.fmap_view.getView().setLabel("bottom", xlabel)
        self.fmap_view.getView().setLabel("left", ylabel)
        self.fmap_view.getView().setTitle(f"{out}  (windowed)")
        self._update_comparison()
        self.statusBar().showMessage(
            f"feature map {out}: shape {fmap.shape}")

    def _overlay_global(self):
        """Broadcast a per-line global stat back onto the image as colour."""
        if self.z is None or not hasattr(self, "_last_global"):
            self._err("Run 'Compute GLOBAL' first.")
            return
        out = self.cmb_out.currentText()
        v = np.asarray(self._last_global[out], dtype=float)
        if self.rb_row.isChecked():
            img = np.repeat(v[:, None], min(self.z.shape[1], 400), axis=1)
            ylabel = "range bin"
        else:
            img = np.repeat(v[None, :], min(self.z.shape[0], 400), axis=0)
            ylabel = "range (broadcast)"
        lo, hi = normalize.clip_levels(img)
        self.fmap_view.setImage(img, levels=(lo, hi), autoRange=True)
        self.fmap_view.getView().setTitle(f"{out} (global, broadcast)")

    def _compute_structure_tensor(self):
        if self.z is None:
            return
        amp = self._current_norm_amp()
        rsl, tsl = self._roi_slices()
        amp = amp[rsl, tsl]
        self._busy(True, "structure tensor")
        self.worker = ComputeWorker(
            core.structure_tensor, args=(amp,),
            kwargs=dict(sigma_grad=self.sp_sgrad.value(),
                        sigma_int=self.sp_sint.value()), windowed=False)
        self.worker.done.connect(lambda res, _c: self._done_st(res))
        self.worker.failed.connect(self._err)
        self.worker.start()

    def _done_st(self, res):
        self._busy(False)
        img = res["st_coherence"]
        lo, hi = normalize.clip_levels(img)
        self.fmap_view.setImage(img, levels=(lo, hi), autoRange=True)
        self.fmap_view.getView().setLabel("bottom", "time / impulses")
        self.fmap_view.getView().setLabel("left", "range bins")
        self.fmap_view.getView().setTitle("structure-tensor coherence")
        self.statusBar().showMessage(
            "structure tensor: high = oriented streak, ~0 = isotropic noise")

    # ------------------------------------------------------ comparison ------
    def _update_comparison(self):
        """Overlay windowed profiles of the selected lines + a stat table."""
        if not self.selected or self.last_windowed is None:
            return
        res, centers = self.last_windowed
        out = self.cmb_out.currentText()
        fmap = np.asarray(res[out], dtype=float)
        self.cmp_plot.clear()
        self.cmp_plot.addLegend()
        xlabel = "window centre (time)" if self.rb_row.isChecked() \
            else "window centre (range)"
        self.cmp_plot.setLabel("bottom", xlabel)
        self.cmp_plot.setLabel("left", out)
        x = centers if centers is not None else np.arange(fmap.shape[-1])

        # feature map indexing: row-analysis -> line = range = axis0 of fmap
        # col-analysis         -> line = impulse = axis0 of fmap as well
        for i, idx in enumerate(self.selected):
            if idx >= fmap.shape[0]:
                continue
            prof = fmap[idx]
            col = _LINE_COLORS[i % len(_LINE_COLORS)]
            self.cmp_plot.plot(x, prof, pen=pg.mkPen(col, width=2),
                               name=f"line {idx}")

        # table of GLOBAL stats for each selected line (if available)
        self._fill_table()

    def _fill_table(self):
        if not hasattr(self, "_last_global") or not self.selected:
            return
        res = self._last_global
        keys = list(res.keys())
        self.cmp_table.clear()
        self.cmp_table.setColumnCount(len(keys) + 1)
        self.cmp_table.setRowCount(len(self.selected))
        self.cmp_table.setHorizontalHeaderLabels(["line"] + keys)
        for r, idx in enumerate(self.selected):
            self.cmp_table.setItem(r, 0, QtWidgets.QTableWidgetItem(str(idx)))
            for c, k in enumerate(keys):
                arr = np.asarray(res[k], dtype=float)
                val = arr[idx] if idx < arr.shape[0] else np.nan
                self.cmp_table.setItem(
                    r, c + 1, QtWidgets.QTableWidgetItem(f"{val:.4g}"))
        self.cmp_table.resizeColumnsToContents()

    # ------------------------------------------------------------- misc -----
    def _err(self, msg):
        self._busy(False)
        self.statusBar().showMessage("ERROR (see dialog)")
        QtWidgets.QMessageBox.critical(self, "Error", str(msg)[:4000])


def main():
    app = QtWidgets.QApplication(sys.argv)
    win = SigScope()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
