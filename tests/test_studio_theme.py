"""RadarBench Studio's two looks (Modern and Apple II terminal) and the layout on different screens."""
import os

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    from radarbench.studio import app as studio_app
    app = studio_app._qapp()
    if not app.styleSheet():  # styling an app that already has windows re-polishes all of them (slow)
        studio_app.apply_dark_palette(app)
    yield app


@pytest.fixture
def win(qapp, tmp_path):
    from radarbench.studio import app as studio_app
    from radarbench.studio import theme
    w = studio_app.build_window(plugin_dir=tmp_path)
    yield w
    w.apply_theme("modern", remember=False)  # theme tokens are module-wide: leave them as found
    w.close()
    assert theme.CURRENT == "modern"


def test_every_theme_defines_every_token():
    from radarbench.studio import theme
    keys = set(theme.THEMES["modern"])
    for name, tok in theme.THEMES.items():
        assert set(tok) == keys, f"{name} is missing {keys - set(tok)}"
        theme.use(name)
        css = theme.stylesheet()
        assert tok["TEXT"] in css and tok["BG"] in css
        assert theme.colormap("rd") is not None and theme.colormap("sar") is not None
    theme.use("modern")


def test_apple2_is_square_and_green_modern_is_rounded():
    from radarbench.studio import theme
    theme.use("apple2")
    css = theme.stylesheet()
    assert "#33ff33" in css and "border-radius: 6px" not in css and "monospace" in css
    theme.use("modern")
    css = theme.stylesheet()
    assert "border-radius: 6px" in css and "#33ff33" not in css


def test_switching_live_restyles_the_window(win, qapp):
    from PySide6 import QtCore, QtGui

    from radarbench.studio import theme
    assert win.title_lab.text() == "RadarBench Studio"
    assert not win.scanlines.isVisible()
    win.scanlines_action.setChecked(True)
    win.apply_theme("apple2", remember=False)
    win.show()
    qapp.processEvents()
    assert theme.CURRENT == "apple2"
    assert win.title_lab.text().startswith("]RADARBENCH STUDIO")
    assert "#33ff33" in (win.styleSheet() or qapp.styleSheet())
    assert win.theme_actions["apple2"].isChecked()
    assert win.scanlines.isVisible()                      # CRT look on
    if QtGui.QGuiApplication.platformName() == "offscreen":
        assert not win.cursor_timer.isActive()            # no blinking in offscreen runs (tests, CI)
    # plots follow: background and colour map are the phosphor ones
    assert win.rd_a.backgroundBrush().color() == QtGui.QColor(theme.SURFACE)
    lut = win.rd_a.img.getColorMap().map([1.0], mode="qcolor")[0]
    assert lut.green() > lut.red() and lut.green() > lut.blue()
    # scanlines never block the mouse
    assert win.scanlines.testAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
    win.scanlines_action.setChecked(False)
    assert not win.scanlines.isVisible()
    win.apply_theme("modern", remember=False)
    assert win.title_lab.text() == "RadarBench Studio"
    assert not win.scanlines.isVisible()


def test_settings_column_never_clips_its_contents_in_either_theme(win, qapp):
    for name in ("modern", "apple2"):
        win.apply_theme(name, remember=False)
        win.resize(1024, 640)
        win.set_proportions(1024)
        win.show()
        for _ in range(3):
            qapp.processEvents()
        from PySide6 import QtWidgets
        area = win.sidebar.findChild(QtWidgets.QScrollArea, "sidebarScroll")
        fits = area.viewport().width() >= win.sidebar_inner.minimumSizeHint().width()
        # wider settings are never cut off: they fit, or the column scrolls sideways to reach them
        assert fits or area.horizontalScrollBar().maximum() > 0, name


def _width_report(w) -> str:
    """Which parts set the window's minimum width (printed when a size test fails, e.g. on CI)."""
    from PySide6 import QtWidgets
    right = w.main_split.widget(1)
    parts = [f"window {w.minimumSizeHint().width()}", f"sidebar min {w.sidebar.minimumWidth()}",
             f"views {right.minimumSizeHint().width()}", f"blip {w.blip.minimumSizeHint().width()}",
             f"platform {QtWidgets.QApplication.platformName()}", f"dpi {w.logicalDpiX()}",
             f"font {w.font().family()} {w.font().pointSizeF()}pt"]
    kids = []
    for c in right.findChildren(QtWidgets.QWidget):
        mw = c.minimumSizeHint().width()
        if mw > 120:
            kids.append((mw, type(c).__name__, (getattr(c, "text", lambda: "")() or c.objectName())[:24]))
    kids += [(c.minimumSizeHint().width(), "blip:" + type(c).__name__, (getattr(c, "text", lambda: "")() or "")[:16])
             for c in w.blip.findChildren(QtWidgets.QWidget) if c.minimumSizeHint().width() > 100]
    return "; ".join(parts) + " | widest: " + ", ".join(f"{n} {t} '{x}'" for n, t, x in sorted(kids, reverse=True)[:10])


def test_long_paths_and_names_never_widen_the_window(qapp, tmp_path):
    """A plugin folder path with no spaces (typical on Windows) or long drop-down entries must not push
    the window's minimum width past a small laptop screen."""
    from radarbench.studio import app as studio_app
    deep = tmp_path / ("C_Users_runneradmin_AppData_Local_Temp_pytest-of-runneradmin_" * 3)
    deep.mkdir()
    w = studio_app.build_window(plugin_dir=deep)
    w.chain_b.combos["cfar"].addItem("a_plugin_with_a_really_really_long_descriptive_name_v2")
    w.show()
    qapp.processEvents()
    assert w.minimumSizeHint().width() <= 1024, _width_report(w)
    assert w.sidebar.minimumWidth() <= 320
    assert str(deep) in w.plugin_dir_label.toolTip()  # the full path is one hover away
    w.close()


# 1280x752 and 1382x816: what Windows leaves for a window on a Dell XPS 13 at 150 % scaling and on a
# 3.5K XPS at 250 % (screen size divided by the scale factor, minus the taskbar)
@pytest.mark.parametrize("size", [(1024, 640), (1280, 752), (1366, 768), (1382, 816), (1920, 1080), (2560, 1440)])
def test_window_fits_common_screens(win, qapp, size):
    w, h = size
    win.resize(w, h)
    win.set_proportions(w)
    win.show()
    qapp.processEvents()
    assert win.minimumSizeHint().width() <= 1024, _width_report(win)
    # on a real (not offscreen) display a window cannot grow past the screen, e.g. on a CI runner
    scr = win.screen().availableGeometry() if win.screen() is not None else None
    if scr is not None and (scr.width() < w or scr.height() < h) and qapp.platformName() != "offscreen":
        pytest.skip(f"this display is only {scr.width()}x{scr.height()}")
    assert win.width() == w
    # two columns of plots whenever the views area is wide enough; one scrolling column otherwise
    views_w = win.radar_grid.width()
    assert win.radar_grid.columns == (2 if views_w > 660 else 1) or 620 <= views_w <= 660


def test_better_cells_use_the_current_theme(win, qapp):
    from PySide6 import QtGui, QtWidgets

    from radarbench.studio import theme
    it = QtWidgets.QTableWidgetItem("1.0")
    it.setBackground(QtGui.QColor(theme.GOOD_BG))
    win.table.setItem(0, 1, it)
    win.apply_theme("apple2", remember=False)
    assert win.table.item(0, 1).background().color() == QtGui.QColor("#33ff33")   # inverse video
    assert win.table.item(0, 1).foreground().color() == QtGui.QColor("#000000")


def test_cli_accepts_the_theme_option():
    from radarbench.studio.__main__ import build_parser
    assert build_parser().parse_args(["--theme", "apple2"]).theme == "apple2"
    assert build_parser().parse_args([]).theme is None  # default: the remembered look (Modern at first)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--theme", "c64"])


def test_reduce_motion_keeps_the_cursor_still(win, qapp):
    win.apply_theme("apple2", remember=False)
    win.blip.reduce_motion_action.setChecked(True)
    assert not win.cursor_timer.isActive()
    assert win.title_lab.text().endswith("█")  # cursor shown, steady
    win.blip.reduce_motion_action.setChecked(False)


def test_blip_follows_the_theme_and_stays_compact(win, qapp):
    from PySide6 import QtGui
    blip = win.blip
    assert blip.minimumWidth() <= 240 and blip.minimumSizeHint().width() <= 240, _width_report(win)
    pm = blip.sprite.pixmap()
    assert not pm.isNull() and pm.height() <= 80          # half-size sprite (crisp 2x2 art pixels)
    assert "#36d6f2" in blip.bubble.styleSheet()          # Modern: cyan outline
    win.apply_theme("apple2", remember=False)
    assert "#33ff33" in blip.bubble.styleSheet() and "border-radius: 0px" in blip.bubble.styleSheet()
    img = blip.sprite.pixmap().toImage()
    lit = [img.pixelColor(x, y) for x in range(img.width()) for y in range(img.height())
           if img.pixelColor(x, y).alpha() > 0]
    assert lit and all(c.green() >= c.red() and c.green() >= c.blue() for c in lit)  # phosphor green sprite
    seen = []
    blip.tip_shown.connect(lambda e, t: seen.append(e))
    win.apply_theme("modern", remember=False)
    assert seen == []                                      # a restyle is not announced as a new tip
    assert "#36d6f2" in blip.bubble.styleSheet()
    assert isinstance(blip.sprite.pixmap(), QtGui.QPixmap)


def test_laptop_layout_gives_tables_a_full_row(win, qapp):
    """On a laptop-sized window the plots stay in two columns, but the metrics table gets a whole row,
    so none of its columns (A, B, Better) is cut off."""
    win.resize(1280, 752)
    win.set_proportions(1280)
    win.show()
    for _ in range(3):
        qapp.processEvents()
    grid = win.radar_grid
    assert grid.mode == "medium", grid.width()
    metrics_card = grid._cards[4]
    assert metrics_card.width() > grid._cards[0].width() * 1.5   # spans both columns
    hdr = win.table.horizontalHeader()
    assert sum(hdr.sectionSize(i) for i in range(3)) <= win.table.viewport().width() + 1  # all 3 columns visible
    win.resize(2560, 1440)
    win.set_proportions(2560)
    for _ in range(3):
        qapp.processEvents()
    if win.width() == 2560:  # a real display may be smaller than this
        assert grid.mode == "wide"
