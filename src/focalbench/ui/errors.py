"""Explain measured errors and missing evidence using the active calibration."""

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QWidget,
)

from ..quality import CORNERS, checklist_mask, error_details, highest_p95
from .style import AQUA, GOLD, INK, box, button, frame, label


def _copy(text, style="muted"):
    item = label(text, style)
    item.setWordWrap(True)
    item.setTextInteractionFlags(Qt.TextSelectableByMouse)
    item.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    return item


def _number(px):
    return "No points" if px is None else f"{px:.3f} px"


def _limit_counts(root, training, validation):
    """Show the denominator and tail explicitly, using only the selected working area."""
    rows = [("Fitted photos", training)]
    if validation:
        rows += [
            ("New photos", validation["support"]),
            ("Separate corners", validation.get("crossfit_support")),
        ]
    grid = QGridLayout()
    grid.setContentsMargins(0, 0, 0, 0)
    grid.setHorizontalSpacing(14)
    grid.setVerticalSpacing(6)
    grid.setColumnStretch(1, 1)
    for i, (name, area) in enumerate(rows):
        if not area or "points_over_limit" not in area:
            continue
        grid.addWidget(label(name, "value"), i, 0)
        n, over = area["points"], area["points_over_limit"]
        if not n:
            grid.addWidget(label("No detected points in the working area", "muted"), i, 1, 1, 4)
            continue
        within = f"{n - over:,} of {n:,} within {area['tolerance_px']:g} px"
        bar = QProgressBar()
        bar.setObjectName("withinLimit")
        bar.setTextVisible(False)
        bar.setFixedHeight(9)
        bar.setRange(0, n)
        bar.setValue(n - over)
        bar.setAccessibleName(f"{name} in working area · {within} · {over:,} above")
        bar.setToolTip(bar.accessibleName())
        grid.addWidget(bar, i, 1)
        grid.addWidget(label(within, "muted"), i, 2, Qt.AlignRight)
        grid.addWidget(label(f"{over:,} above", "value"), i, 3, Qt.AlignRight)
        grid.addWidget(label(f"P95  {_number(area['p95_px'])}", "value"), i, 4, Qt.AlignRight)
    root.addLayout(grid)


def _metric(layout, name, value, meaning, *, action=None):
    body = box(gap=4)
    line = box(row=True, gap=8)
    line.addWidget(label(name, "value"))
    line.addStretch()
    line.addWidget(label(value, "value"))
    body.addLayout(line)
    body.addWidget(_copy(meaning))
    if action:
        text, callback = action
        body.addWidget(button(text, callback, role="link"), alignment=Qt.AlignLeft)
    layout.addLayout(body)


def _section(row, title):
    card = frame("soft")
    layout = box(card, margin=15, gap=12)
    layout.addWidget(label(title, "caps"))
    row.addWidget(card, 1)
    return layout


class GapDiagram(QWidget):
    """Show the direction of a real measured-minus-predicted residual in image axes."""

    def __init__(self, largest_px):
        super().__init__()
        self.delta = np.zeros(2)
        self.gain = 68 / max(largest_px, 0.001)
        self.setFixedSize(122, 92)
        self.setAccessibleName("Magnified corner error")

    def show_gap(self, delta):
        self.delta = np.asarray(delta)
        x, y = self.delta
        self.setAccessibleDescription(
            f"Detected minus predicted in pixels. Right {x:+.4f}, down {y:+.4f}."
        )
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(INK))
        p.drawRoundedRect(self.rect(), 6, 6)
        middle = QPointF(self.width() / 2, self.height() / 2)
        # The scale is identical across examples, including when the dots overlap.
        offset = QPointF(*(self.delta * (self.gain / 2)))
        close = np.linalg.norm(self.delta) * self.gain < 14
        start, end = middle - offset, middle + offset
        elbow = QPointF(end.x(), start.y())
        p.setPen(QPen(QColor("#abc0d0"), 1.2, Qt.DashLine))
        p.drawLine(start, elbow)
        p.drawLine(elbow, end)
        p.setPen(QPen(QColor("#ffb457"), 2))
        p.drawLine(start, end)
        p.setPen(QPen(QColor(GOLD), 2.5))
        p.setBrush(Qt.NoBrush)
        radius = 4 if close else 7
        p.drawEllipse(start, radius, radius)
        p.setPen(QPen(QColor(INK), 1))
        p.setBrush(QColor(AQUA))
        radius = 3 if close else 5
        p.drawEllipse(end, radius, radius)
        p.end()


def _example(layout, fit, errors, window):
    """Jump from a summary statistic to the closest actual observation."""
    group = box(gap=6)
    heading = box(row=True, gap=10)
    choice = QComboBox()
    choice.setAccessibleName("Choose an example corner error")
    choice.addItems(["Largest miss", "Near P95", "Near median"])
    heading.addWidget(choice)
    heading.addStretch()
    value = label("", "value")
    heading.addWidget(value)
    group.addLayout(heading)
    row = box(row=True, gap=12)
    diagram = GapDiagram(np.max(errors))
    row.addWidget(diagram)
    info = box(gap=4)
    source = _copy("", "value")
    direction = _copy("")
    info.addWidget(source)
    info.addWidget(direction)
    boundaries = np.cumsum([len(v.ids) for v in fit.views])
    examples = []
    for target in np.percentile(errors, [100, 95, 50]):
        flat = int(np.argmin(abs(errors - target)))
        index = int(np.searchsorted(boundaries, flat, side="right"))
        point = flat - (int(boundaries[index - 1]) if index else 0)
        examples.append((index, point))

    def inspect():
        window.inspect_residuals(*examples[choice.currentIndex()])

    action = button("Inspect largest miss", inspect, role="link")
    info.addWidget(action, alignment=Qt.AlignLeft)
    row.addLayout(info, 1)
    group.addLayout(row)

    def update(which):
        index, point = examples[which]
        view = fit.views[index]
        dx, dy = fit.residuals[index][point]
        diagram.show_gap((dx, dy))
        value.setText(_number(np.hypot(dx, dy)))
        source.setText(f"Corner {view.ids[point]} in {view.path.name}")
        shifts = []
        if abs(dx) >= 0.0005:
            shifts.append(f"{abs(dx):.3f} px {'right' if dx > 0 else 'left'}")
        if abs(dy) >= 0.0005:
            shifts.append(f"{abs(dy):.3f} px {'down' if dy > 0 else 'up'}")
        direction.setText(
            "From the prediction, move " + " and ".join(shifts) + " to the detected corner."
            if shifts
            else "Both positions agree to within 0.001 px."
        )
        action.setText("Inspect largest miss" if which == 0 else "Inspect this corner")

    choice.currentIndexChanged.connect(update)
    update(0)
    group.addWidget(
        _copy(
            "The orange ring is the prediction. The teal dot is the detected corner. "
            "Switch examples to compare gaps at the same magnification. Check for blur or a misplaced dot before excluding a photo."
        )
    )
    layout.addLayout(group)


def sample_description(area, limit):
    """Use the same regional statistics and threshold as the quality checks."""
    count = area["points"]
    if not count:
        return "There are no check points in the working area. Include it in your next photos."
    high = [
        f"{name.lower()} ({_number(value)})"
        for name, value in zip(CORNERS, area["corner_p95_px"])
        if value is not None and value > limit
    ]
    summary = f"Across {count:,} corners, the working-area P95 is {_number(area['p95_px'])}."
    if area["p95_px"] > limit:
        summary += " This exceeds your limit."
    if high:
        summary += " Above the limit in the " + ", ".join(high) + "."
    if not all(area["corner_counts"]):
        summary += " Some corner regions are still untested."
    elif not high:
        summary += " All four corner regions meet the pixel limit."
    return summary


def _next_check(fit, train):
    """Prioritize a measured failure, then missing evidence. Avoid inferring a cause."""
    tol = fit.settings.tolerance_px
    data = fit.diagnostics
    validation = data.get("validation")
    if validation:
        length = validation.get("geometry")
        if length and length["within_tolerance"] is False:
            return (
                "The measured length missed your limit. Check the print scale and the reference distance.",
                "report",
            )
        for key in ("crossfit_support", "support"):
            area = validation.get(key)
            if not area:
                continue
            where, value = highest_p95(area)
            if value is not None and value > tol:
                n = (
                    area["corner_counts"][CORNERS.index(where)]
                    if where in CORNERS
                    else area["points"]
                )
                check = "separate corners" if key == "crossfit_support" else "new photos"
                return (
                    (
                        f"For {check}, the {where.lower()} P95 is {value:.4f} px "
                        f"({n:,} {'point' if n == 1 else 'points'}), above your {tol:g} px limit. "
                        "Inspect the largest miss there and repeat those views."
                    ),
                    key,
                )
        if validation["skipped"]:
            return (
                "Some new photos were skipped. Check why before relying on the reported errors.",
                "report",
            )
    if data.get("errors", {}).get("possible_flex"):
        return None  # The flex check gives photo-specific advice below.
    where, value = highest_p95(train)
    if value is not None and value > tol:
        n = train["corner_counts"][CORNERS.index(where)] if where in CORNERS else train["points"]
        return (
            (
                f"On fitted photos, the {where.lower()} P95 is {value:.4f} px "
                f"({n:,} {'point' if n == 1 else 'points'}), above your {tol:g} px limit. "
                "Look for blur or a corner in the wrong place."
            ),
            "inspect",
        )
    if not all(train["corner_counts"]) or train["occupied"] < 48:
        return (
            "The fit leaves part of the working area untested. Add tilted views near the missing edges.",
            "capture",
        )
    stable = data.get("stability")
    if stable and (stable["peak_px"] > tol or stable.get("missing_cells")):
        return (
            "Some predictions move too far or disappear when the photos change. Check those areas before exporting.",
            "stability",
        )
    if not validation or validation["independent_pose_groups"] < 3:
        return (
            "Use at least three fresh board positions to test predictions. Keep focus, zoom and resolution fixed.",
            "validate",
        )
    if not stable:
        return (
            "Check how much the lens changes when refitted to different samples of your photos.",
            "resample",
        )
    return None


class ErrorGuide(QScrollArea):
    """A readable, keyboard-accessible review with direct links to supporting evidence."""

    def __init__(self, review):
        super().__init__()
        self.review = review
        self.setFrameShape(QFrame.NoFrame)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setAccessibleName("Error explanations and next checks")

    def _flex_check(self, root, flagged):
        window = self.review.window
        cases = sorted(flagged, key=lambda row: -row["rigid_rms_px"])
        card = frame("soft")
        body = box(card, gap=7, margin=12)
        row = box(row=True, gap=10)
        row.addWidget(label(f"Possible print flex or motion ({len(cases)})", "warning"))
        choice = QComboBox()
        choice.setAccessibleName("Photos with possible print flex")
        for item in cases:
            number = window.photo_row(item["view_index"]) + 1
            choice.addItem(f"Photo {number}  ·  {item['image']}")
        choice.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        row.addWidget(choice, 1)
        value = label("", "value")
        row.addWidget(value)

        def update(index):
            item = cases[index]
            choice.setToolTip(choice.itemText(index))
            value.setText(f"RMS   {item['rigid_rms_px']:.3f} → {item['flexible_rms_px']:.3f} px")
            value.setToolTip(
                "Separate-corner error in this photo with a rigid print → allowing flex. The lens stays fixed."
            )

        def inspect():
            window.inspect_residuals(cases[choice.currentIndex()]["view_index"])

        choice.currentIndexChanged.connect(update)
        update(0)
        row.addWidget(button("Inspect photo", inspect))
        body.addLayout(row)
        body.addWidget(
            _copy(
                "With the lens fixed, allowing the print to bend helped one half of the corners predict the other half in both directions. "
                "This checks a pattern within one photo. Lens errors can look similar. Mount the entire sheet on a rigid backing and repeat these views."
            )
        )
        root.addWidget(card)

    def _inspect_area(self):
        fit = self.review.fit
        pixels = np.vstack([v.pixels for v in fit.views])
        where, _ = highest_p95(self.review.canvas.train)
        inside = checklist_mask(pixels, fit.size, fit.settings.region, where)
        if inside.any():
            index = int(np.argmax(np.where(inside, fit.errors, -1)))
            for i, view in enumerate(fit.views):
                if index < len(view.ids):
                    self.review.window.inspect_residuals(i, index)
                    return
                index -= len(view.ids)

    def display(self, fit, assessment=None):
        page = frame()
        if fit is None:
            self.setWidget(page)
            return
        window = self.review.window
        root = box(page, gap=13, margin=16)
        errors = fit.errors
        diagnostics = fit.diagnostics
        details = diagnostics.get("errors") or error_details(fit)
        issues = assessment["issues"]
        limit = fit.settings.tolerance_px
        row = box(row=True, gap=12)
        row.addWidget(label("How to read this calibration", "heading"))
        row.addStretch()
        row.addWidget(label(f"Working-area limit   {limit:g} px", "value"))
        row.addWidget(
            label(
                "Review needed" if issues else "Pixel checks passed",
                "warning" if issues else "badge",
            )
        )
        root.addLayout(row)
        root.addWidget(
            _copy(
                "Error is the gap between a predicted and a detected corner. 0.2 px is one fifth of a pixel. "
                "In your working area, teal counts points within the limit and orange counts those above it. "
                "P95 is the distance that covers about 95% of points.",
                "",
            )
        )
        counts = self.review.canvas.train
        _limit_counts(root, counts, diagnostics.get("validation"))
        next_check = _next_check(fit, counts)
        if next_check:
            advice, key = next_check
            title, callback = {
                "capture": ("Plan next views", lambda: self.review.tabs.setCurrentIndex(0)),
                "inspect": ("Inspect worst in area", self._inspect_area),
                "validate": (self.review.validate.text(), window.validate_photos),
                "report": ("Open validation report", window.show_validation),
                "support": ("Inspect flagged area", lambda: self.review.inspect_region(False)),
                "crossfit_support": (
                    "Inspect flagged area",
                    lambda: self.review.inspect_region(True),
                ),
                "stability": ("See stability map", lambda: self.review.tabs.setCurrentIndex(1)),
                "resample": ("Run stability check", lambda: window.analyze("stability")),
            }[key]
            row = box(row=True, gap=12)
            row.addWidget(label("Next step", "value"))
            row.addWidget(_copy(advice), 1)
            row.addWidget(button(title, callback))
            root.addLayout(row)

        if flagged := details.get("possible_flex"):
            self._flex_check(root, flagged)
        columns = box(row=True, gap=14)
        root.addLayout(columns)
        left = _section(columns, f"FIT  ·  {len(fit.views):,} PHOTOS  ·  {len(errors):,} CORNERS")
        _metric(
            left,
            "RMS",
            _number(fit.rms),
            "Root mean square gives large misses more weight. A few bad corners can pull this well above the median.",
        )
        _metric(
            left,
            "Median",
            _number(np.median(errors)),
            "Half the corners missed by this distance or less. This shows a typical miss.",
        )
        p95 = np.percentile(errors, 95)
        _metric(
            left,
            "95% within (P95)",
            _number(p95),
            f"About 95% of corners fall within this distance. {int(np.count_nonzero(errors > p95)):,} were farther away.",
        )
        _example(left, fit, errors, window)
        occupied = counts["occupied"]
        missing = [
            name.lower() for name, count in zip(CORNERS, counts["corner_counts"]) if not count
        ]
        note = "A cell counts with just one corner. "
        note += (
            (
                "All four corners need views."
                if len(missing) == 4
                else "Add views near the " + ", ".join(missing) + "."
            )
            if missing
            else "Spread tilted views across the image, including the edges."
        )
        _metric(
            left,
            "Working-area coverage",
            f"{occupied} / 96 cells",
            note,
            action=("See coverage", lambda: self.review.tabs.setCurrentIndex(2)),
        )
        if fit.settings.sensor_prior:
            _metric(
                left,
                "Sensor prior",
                "In use",
                "This fit favors nearly square pixels and an optical center close to the middle of the image. "
                "Crops, unequal resizing or a shifted lens can break those assumptions. Verify the edges on fresh views.",
            )
        if fit.settings.shared_terms:
            center = float(np.atleast_1d(fit.shared_bow_mm)[0])
            _metric(
                left,
                "Estimated center bend",
                f"{center:+.3f} mm",
                "A positive center is farther into the print than the mean of its four vertices. "
                "Test a second flat print of the same layout to separate board and lens effects.",
                action=("Validate a flat print…", window.check_flat_print),
            )
        left.addStretch()

        right = _section(columns, "ACCURACY CHECKS")
        selection = diagnostics.get("selection") or diagnostics.get("comparison")
        if selection:
            chosen = next(
                (r for r in selection["candidates"] if r["label"] == selection.get("selected")),
                None,
            )
            if chosen:
                description = f"{chosen['label']} was tested on photos left out of each fit. "
                description += (
                    "These photos helped choose the lens, so keep a separate set for a final check."
                )
                value = _number(chosen["rms_px"])
            else:
                value = "Unavailable"
                description = (
                    selection.get("fallback")
                    or selection.get("review_reason")
                    or "Capture more independent poses."
                )
            _metric(
                right,
                "Lens comparison RMS",
                value,
                description,
                action=("Compare results", lambda: self.review.tabs.setCurrentIndex(3)),
            )
        val = diagnostics.get("validation")
        if val:
            _metric(
                right,
                "New sample photos · RMS" if val.get("synthetic_sample") else "New photos · RMS",
                _number(val["rms_px"]),
                "The lens settings stayed fixed. " + sample_description(val["support"], limit),
                action=("See error map", lambda: self.review.show_error_map(separate=False)),
            )
            if val.get("crossfit"):
                _metric(
                    right,
                    "Separate corners · RMS",
                    _number(val["crossfit"]["rms_px"]),
                    "Half the corners locate the board. The other half test the prediction, then the halves swap. "
                    + sample_description(val["crossfit_support"], limit),
                    action=("See separate corners", self.review.show_error_map),
                )
            else:
                _metric(
                    right,
                    "Separate corners",
                    "Unavailable",
                    "Include more visible corners in each photo.",
                    action=("Open validation report", window.show_validation),
                )
        else:
            _metric(
                right,
                "New photos",
                "Unchecked",
                (
                    "Test eight more synthetic photos. The camera stays fixed while the board moves into new positions, including the corners."
                    if window.sample_validation
                    else "Use at least three new poses at the same resolution, focus and zoom. Check the working-area P95 and each corner region against your limit."
                ),
                action=(self.review.validate.text(), window.validate_photos),
            )
        stable = diagnostics.get("stability")
        if stable:
            sample = f"{stable['usable']} of {stable['requested']} refits worked."
            if stable.get("groups", len(fit.views)) < len(fit.views):
                sample += (
                    f" Related frames stay together in {stable['groups']} groups. "
                    "A burst adds fewer independent views than its photo count suggests."
                )
            missing = stable.get("missing_cells", 0)
            if missing:
                sample += f" {missing:,} of 1,200 locations lack a reliable shift."
            _metric(
                right,
                "Peak shift · above limit" if stable["peak_px"] > limit else "Peak shift",
                _number(stable["peak_px"]),
                f"{sample} This is the largest available P95 shift when resampling photos. A repeatable fit can still share a print or focus error.",
                action=("View stability map", lambda: self.review.tabs.setCurrentIndex(1)),
            )
        else:
            _metric(
                right,
                "Repeatability",
                "Unchecked",
                diagnostics.get("stability_error")
                or "Refit different samples of your photos to see how much the predicted pixels move.",
                action=("Run stability check", lambda: window.analyze("stability")),
            )
        geometry = val and val.get("geometry")
        if geometry:
            _metric(
                right,
                "Largest length error",
                f"{geometry['max_abs_mm']:.3f} mm",
                "A positive error means the reconstructed span is too long. The check includes reference uncertainty when you set a millimetre limit. Verify camera position separately.",
            )
        else:
            _metric(
                right,
                "Physical accuracy",
                "Unchecked",
                "A small pixel error can hide a depth error. Test a known span on a second flat target at the depths you use. Check absolute camera position against an independent reference.",
                action=("Check a distance…", window.check_distance),
            )
        right.addStretch()
        if issues:
            root.addWidget(label(f"Open checks ({len(issues)})", "heading"))
            root.addWidget(_copy("\n".join("•  " + issue for issue in issues)))
        root.addStretch()
        self.setWidget(page)
        self.verticalScrollBar().setValue(0)
