"""Fitting everything on any screen: titled cards, a grid that rearranges itself, and widths that follow the text."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets


def titled(widget: QtWidgets.QWidget, title: str, tip: str, min_h: int = 0) -> QtWidgets.QWidget:
    """A card: rounded panel with a title row (hover the title or the "?" for help) above ``widget``."""
    box = Card(min_h)
    box.setObjectName("card")
    v = QtWidgets.QVBoxLayout(box)
    v.setContentsMargins(12, 10, 12, 10)
    v.setSpacing(6)
    row = QtWidgets.QHBoxLayout()
    row.setSpacing(6)
    lab = QtWidgets.QLabel(title)
    lab.setObjectName("cardTitle")
    lab.setToolTip(tip)
    hlp = QtWidgets.QLabel("?")
    hlp.setObjectName("cardHelp")
    hlp.setToolTip(tip)
    hlp.setCursor(QtCore.Qt.WhatsThisCursor)
    row.addWidget(lab)
    row.addWidget(hlp)
    row.addStretch(1)
    widget.setToolTip(tip)
    v.addLayout(row)
    v.addWidget(widget, 1)
    if min_h:
        box.setMinimumHeight(min_h)
    return box


class Card(QtWidgets.QFrame):
    """A card that asks for a comfortable height (a bit above its minimum) instead of the whole screen."""

    def __init__(self, min_h: int = 0, parent=None):
        super().__init__(parent)
        self._pref_h = int(min_h * 1.1) if min_h else 0

    def sizeHint(self):
        hint = super().sizeHint()
        if self._pref_h:
            hint.setHeight(self._pref_h)
        return hint


class ResponsiveGrid(QtWidgets.QWidget):
    """Plot cards laid out for the space available, in three steps.

    * **wide** (a big monitor): two columns, cards side by side in pairs;
    * **medium** (a laptop, e.g. a Dell XPS 13 at 150 % scaling): two columns for the plots,
      but tables and wide charts (``full`` cards) get a whole row, so no column is cut off;
    * **narrow** (a half-screen window): one column, every card full width.

    The area scrolls instead of squeezing plots into slivers.
    """

    def __init__(self, cards, weights, full=(), breakpoint: int = 640, wide: int = 1100, parent=None):
        super().__init__(parent)
        self._cards, self._weights, self._bp, self._wide_bp = list(cards), list(weights), breakpoint, wide
        self._full = set(full)  # indexes of cards that get a full row on medium screens
        self._grid = QtWidgets.QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(10)
        self._mode = None
        self._rows_used = 0
        self._place("wide")

    def _rows(self, mode: str) -> list[list[int]]:
        idx = list(range(len(self._cards)))
        if mode == "narrow":
            return [[i] for i in idx]
        rows, pending = [], []
        for i in idx:
            if mode == "medium" and i in self._full:
                if pending:
                    rows.append(pending)
                    pending = []
                rows.append([i])
                continue
            pending.append(i)
            if len(pending) == 2:
                rows.append(pending)
                pending = []
        if pending:
            rows.append(pending)
        return rows

    def sizeHint(self):
        # ask the scroll area for the cards' comfortable heights, not their preferred plot sizes
        rows = self._rows(self._mode or "wide")
        h = sum(max(self._cards[i].sizeHint().height() for i in row) for row in rows) + self._grid.spacing() * (
            len(rows) - 1
        )
        return QtCore.QSize(super().sizeHint().width(), h)

    @property
    def columns(self) -> int:
        return 1 if self._mode == "narrow" else 2

    @property
    def mode(self) -> str:
        return self._mode or "wide"

    def _place(self, mode: str):
        if mode == self._mode:
            return
        for r in range(self._rows_used):
            self._grid.setRowStretch(r, 0)
        while self._grid.count():
            self._grid.takeAt(0)
        rows = self._rows(mode)
        for r, row in enumerate(rows):
            if len(row) == 1:
                self._grid.addWidget(self._cards[row[0]], r, 0, 1, 2)
            else:
                for c, i in enumerate(row):
                    self._grid.addWidget(self._cards[i], r, c)
            self._grid.setRowStretch(r, max(self._weights[i] for i in row))
        for c in range(2):
            self._grid.setColumnStretch(c, 1)
        self._rows_used, self._mode = len(rows), mode

    def resizeEvent(self, ev):
        w = ev.size().width()
        # a little hysteresis so the layout does not flip back and forth at a breakpoint
        cur = self._mode
        if w < self._bp - (20 if cur != "narrow" else -20):
            new = "narrow"
        elif w < self._wide_bp - (20 if cur == "wide" else -20):
            new = "medium"
        else:
            new = "wide"
        self._place(new)
        super().resizeEvent(ev)


def pin_combo_widths(inner: QtWidgets.QWidget) -> None:
    """Make each drop-down's minimum width explicit.

    The settings form wraps a row (label above its box) only when the box's explicit minimum does not
    fit beside the label; with just a size hint, Qt squeezed the boxes a few pixels below it instead.
    Re-run after a theme change, because the font (and so the hint) changes."""
    for cb in inner.findChildren(QtWidgets.QComboBox):
        cb.setMinimumWidth(0)
        cb.setMinimumWidth(cb.minimumSizeHint().width())


def sidebar_need(inner: QtWidgets.QWidget) -> int:
    """Width the settings column needs: its contents' minimum plus the vertical scroll bar beside them.

    The scroll bar's width depends on the style (wider on some Linux styles), so it is measured rather
    than assumed; with a fixed allowance the drop-downs were squeezed a few pixels on Linux CI."""
    bar = inner.style().pixelMetric(QtWidgets.QStyle.PM_ScrollBarExtent)
    return inner.minimumSizeHint().width() + bar + 8


def scrolling(widget: QtWidgets.QWidget, name: str, sideways: bool = False) -> QtWidgets.QScrollArea:
    sa = QtWidgets.QScrollArea()
    sa.setObjectName(name)
    sa.setWidget(widget)
    sa.setWidgetResizable(True)
    sa.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded if sideways else QtCore.Qt.ScrollBarAlwaysOff)
    sa.setFrameShape(QtWidgets.QFrame.NoFrame)
    return sa


def table_rows(table: QtWidgets.QTableWidget, stretch: bool = True):
    """Row heights from the font (crisp at any DPI), row names never cut off, honest minimum height."""
    for c, tip in enumerate(
        (
            "Chain A, the baseline (left settings card with the blue stripe).",
            "Chain B, the candidate (settings card with the orange stripe).",
            "Which chain did better on this row, if the difference is bigger than noise.",
        )
    ):
        it = table.horizontalHeaderItem(c)
        if it is not None:
            it.setToolTip(tip)
    fm = table.fontMetrics()
    row_h = fm.height() + 8
    table.verticalHeader().setDefaultSectionSize(row_h)
    table.verticalHeader().setSectionResizeMode(
        QtWidgets.QHeaderView.Stretch if stretch else QtWidgets.QHeaderView.Fixed
    )
    table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
    table.horizontalHeader().setMinimumSectionSize(fm.horizontalAdvance("0.00000") + 12)
    table.setShowGrid(False)
    table.setFrameShape(QtWidgets.QFrame.NoFrame)
    table.setMinimumHeight(table.rowCount() * row_h + fm.height() + 16)


def fit_to_screen(win: QtWidgets.QWidget, pref=(1680, 1050), frac: float = 0.92):
    """Open at a comfortable size that never exceeds the screen it is on, centred."""
    scr = win.screen() or QtGui.QGuiApplication.primaryScreen()
    if scr is None:
        win.resize(*pref)
        return
    av = scr.availableGeometry()
    w = max(min(pref[0], int(av.width() * frac)), min(win.minimumWidth(), av.width()))
    h = max(min(pref[1], int(av.height() * frac)), min(win.minimumHeight(), av.height()))
    win.resize(w, h)
    win.move(av.x() + (av.width() - w) // 2, av.y() + (av.height() - h) // 2)
    if hasattr(win, "set_proportions"):
        win.set_proportions(w)


def comparison_table(names, tips) -> QtWidgets.QTableWidget:
    """An empty table with the columns A, B and Better, a row per name, and an explanation on each row's name."""
    table = QtWidgets.QTableWidget(len(names), 3)
    table.setHorizontalHeaderLabels(["A", "B", "Better"])
    table.setVerticalHeaderLabels(names)
    table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    table_rows(table)
    for i, tip in enumerate(tips):
        table.verticalHeaderItem(i).setToolTip(tip)
    return table
