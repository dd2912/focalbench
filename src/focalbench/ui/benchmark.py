"""Synthetic camera stress test configuration and results."""

from PySide6.QtWidgets import QCheckBox, QDialog, QFileDialog, QFormLayout, QMessageBox, QTabWidget

from ..benchmark import Scenario
from ..files import write_json_report
from .dialogs import note, spin
from .review import decimal, fill, table
from .style import box, button, label


class BenchmarkDialog(QDialog):
    def __init__(self, parent, seed):
        super().__init__(parent)
        self.setWindowTitle("Synthetic benchmark")
        root = box(self, gap=8, margin=16)
        root.addWidget(label("Test a known camera", "heading"))
        root.addWidget(
            note(
                "Check ray and 3D errors against known geometry. A bent board gets a flat control with matching poses and noise."
            )
        )
        self.trials = spin(3, 1, 1000)
        self.seed = spin(seed, 0, 2147483647)
        self.noise = spin(0.12, 0, 5, 3)
        self.bow = spin(0.5, -10, 10, 3)
        self.variation = spin(0.15, 0, 10, 3)
        self.ripple = spin(0.45, 0, 10, 3)
        self.difference = spin(0.0, -10, 10, 3)
        self.twist = spin(0.0, -10, 10, 3)
        self.compare = QCheckBox("Include Automatic and Precision (slower)")
        form = QFormLayout()
        form.setSpacing(8)
        for desc, control in (
            ("Trials", self.trials),
            ("Random seed", self.seed),
            ("Base noise (px per axis)", self.noise),
            ("Mean target bow (mm)", self.bow),
            ("Bow variation (mm, 1σ)", self.variation),
            ("Horizontal − vertical bow (mm)", self.difference),
            ("Twist at opposite vertices (mm)", self.twist),
            ("Lens ripple amplitude (px)", self.ripple),
        ):
            form.addRow(desc, control)
        root.addLayout(form)
        root.addWidget(self.compare)
        root.addWidget(
            note(
                "Set all bend, twist and ripple values to zero for a flat target and conventional lens. Weighted fits use known noise levels."
            )
        )
        row = box(row=True, gap=8)
        row.addStretch()
        row.addWidget(button("Cancel", self.reject))
        row.addWidget(button("Run benchmark", self.accept, role="primary"))
        root.addLayout(row)

    def value(self):
        return Scenario(
            self.trials.value(),
            self.seed.value(),
            self.noise.value(),
            self.bow.value(),
            self.variation.value(),
            self.ripple.value(),
            self.difference.value(),
            self.twist.value(),
            self.compare.isChecked(),
        )


class BenchmarkResults(QDialog):
    def __init__(self, parent, result):
        super().__init__(parent)
        self.result = result
        self.setWindowTitle("Benchmark results")
        self.resize(965, 585)
        root = box(self, gap=14, margin=18)
        root.addWidget(label("Synthetic camera   ·   Medians over successful trials", "heading"))
        cfg = result["scenario"]
        root.addWidget(
            label(
                f"Seed {cfg['seed']}    ·    Noise {cfg['noise_px']:g} px    ·    "
                f"Ripple {cfg['ripple_px']:g} px    ·    Bow {cfg['bow_mm']:g} ± {cfg['variation_mm']:g} mm    ·    "
                f"Axis difference {cfg.get('axis_difference_mm', 0):g} mm    ·    Twist {cfg.get('twist_mm', 0):g} mm",
                "muted",
            )
        )
        tabs = QTabWidget()
        for group in (result, result["flat_control"]):
            if group is None:
                continue
            title = "Flat" if group["target_shape"] == "flat" else "Bent"
            scores = table(
                [
                    "Method",
                    "Train · px",
                    "Rays · px",
                    "Corners · px",
                    "Mean · °",
                    "P95 · °",
                    "Corner mean · °",
                    "Corner P95 · °",
                    "Fits",
                ]
            )
            fill(
                scores,
                [
                    [
                        m["label"],
                        decimal(m["training_rms_px"]),
                        decimal(m["ray_rms_px"]),
                        decimal(m["corner_ray_rms_px"]),
                        decimal(m["angular_mean_deg"]),
                        decimal(m["angular_p95_deg"]),
                        decimal(m["corner_angular_mean_deg"]),
                        decimal(m["corner_angular_p95_deg"]),
                        f"{m['successful']} / {cfg['trials']}",
                    ]
                    for m in group["methods"]
                ],
            )
            header = scores.horizontalHeader()
            header.setSectionResizeMode(header.ResizeMode.ResizeToContents)
            header.setStretchLastSection(True)
            tabs.addTab(scores, title + " · rays")
            if "baseline_mm" in result:
                depths = [str(r["depth_mm"]) + " mm" for r in group["methods"][0]["reconstruction"]]
                scene = table(
                    [
                        "Method",
                        *[f"RMS at {z}" for z in depths],
                        f"P95 at {depths[-1]}",
                        f"Gap at {depths[-1]}",
                        "Fits",
                    ]
                )
                fill(
                    scene,
                    [
                        [
                            m["label"],
                            *[decimal(r["rms_mm"]) for r in m["reconstruction"]],
                            decimal(m["reconstruction"][-1]["p95_mm"]),
                            decimal(m["reconstruction"][-1]["ray_gap_rms_mm"]),
                            f"{m['successful']} / {cfg['trials']}",
                        ]
                        for m in group["methods"]
                    ],
                )
                scene.horizontalHeader().setSectionResizeMode(header.ResizeMode.ResizeToContents)
                scene.horizontalHeader().setStretchLastSection(True)
                tabs.addTab(scene, title + " · 3D")
        root.addWidget(tabs, 1)
        explanation = note("", 930)
        root.addWidget(explanation)

        def explain(index):
            if tabs.tabText(index).endswith("3D"):
                text = (
                    f"Simulated 3D errors in millimetres after moving the camera {result['baseline_mm']} mm. "
                    "RMS measures distance to the known point. P95 covers about 95% of misses. Gap measures how far the two rays pass from each other. A small gap alone cannot prove accuracy."
                )
            else:
                text = "Pixel columns show RMS on fitted photos and on independent rays. Angles measure direction error after one common rotation. Corner scores use the four outer 10% boxes. Weighted methods use simulated noise levels."
            explanation.setText(text)

        tabs.currentChanged.connect(explain)
        explain(0)
        row = box(row=True, gap=10)
        row.addStretch()
        row.addWidget(button("Save JSON", self.save, symbol="export"))
        row.addWidget(button("Done", self.accept, role="primary"))
        root.addLayout(row)

    def save(self):
        name, _ = QFileDialog.getSaveFileName(
            self, "Save benchmark", "benchmark.json", "JSON (*.json)"
        )
        if name:
            try:
                write_json_report(name, self.result, [getattr(self.parent(), "project", None)])
            except (ValueError, OSError) as error:
                QMessageBox.warning(self, "Cannot save benchmark", str(error))
