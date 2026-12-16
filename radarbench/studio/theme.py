"""RadarBench Studio's look: one set of colour and spacing tokens, used by the Qt widgets and the plots.

Everything visual comes from the tokens below, so the window, the plots and the overlays stay
consistent. Sizes are in points (pt) or device-independent pixels, so they scale correctly on
high-DPI screens (Windows at 125 % / 150 %, Retina Macs, 4K monitors).
"""
from __future__ import annotations

# ---------------------------------------------------------------- tokens
# Two looks share every rule; only these values differ. ``use(name)`` switches the module-level
# tokens, and :func:`apply` re-themes a running app. Chain A stays blue and chain B orange in both,
# so plots read the same whichever look you pick (both colours exist on an Apple II, too).

THEMES: dict[str, dict] = {
    "modern": dict(
        LABEL="Modern",
        BG="#0d1016",          # window background, behind the cards
        SURFACE="#141821",     # cards, panels, plots
        SURFACE_2="#1b2029",   # inputs, table headers, hover
        SURFACE_3="#232937",   # pressed / selected
        BORDER="#252b37",
        BORDER_STRONG="#353d4d",
        TEXT="#e6e9ef",
        MUTED="#9aa3b4",
        FAINT="#6a7284",
        ACCENT="#36d6f2",      # RadarBench cyan (the brand colour)
        ACCENT_HOVER="#5fe2f7",
        ACCENT_DIM="#177a8c",  # progress fill: white text stays readable on it
        ACCENT_TEXT="#04212a",  # text on an accent-filled button
        GOOD_BG="#173a26",     # "better" cells in the A/B tables
        GOOD_TEXT="#7ee2a1",
        WARN_BG="#3a2f12",
        WARN_TEXT="#ffd27a",
        ERROR_BG="#3b1b1d",
        ERROR_TEXT="#ffb4a8",
        OVERLAY=(20, 24, 33, 225),  # translucent card for messages drawn on top of plots
        RADIUS=8,
        FONT_STACK=('"Inter", "Segoe UI Variable Text", "Segoe UI", "SF Pro Text", ".AppleSystemUIFont", '
                    '"Helvetica Neue", "Ubuntu", "Noto Sans", "DejaVu Sans", sans-serif'),
        FONT_SIZE="10pt",
        TABLE_FONT_SIZE="10pt",
        TITLE="RadarBench Studio",
        SUBTITLE="A/B test your radar processing chain · alpha",
        CURSOR="",
        RD_CMAP="viridis",
        SAR_CMAP="inferno",
        SCANLINES=False,
        BLIP_HEADING="#ff7a2a",  # Blip's tip titles: its orange belly light
    ),
    # An Apple II on a green monochrome monitor: black glass, P1 phosphor green, a block cursor after
    # the "]" BASIC prompt, square corners, inverse video for anything that must stand out.
    "apple2": dict(
        LABEL="Apple II terminal",
        BG="#000000",
        SURFACE="#000000",
        SURFACE_2="#031203",
        SURFACE_3="#0a2c0a",
        BORDER="#0f4a0f",
        BORDER_STRONG="#1f8a1f",
        TEXT="#33ff33",
        MUTED="#25c425",
        FAINT="#178517",
        ACCENT="#33ff33",
        ACCENT_HOVER="#8dff8d",
        ACCENT_DIM="#145c14",
        ACCENT_TEXT="#000000",
        GOOD_BG="#33ff33",     # inverse video, the Apple II's own way of highlighting
        GOOD_TEXT="#000000",
        WARN_BG="#0a2c0a",
        WARN_TEXT="#c8ff5a",
        ERROR_BG="#33ff33",
        ERROR_TEXT="#000000",
        OVERLAY=(0, 0, 0, 235),
        RADIUS=0,
        FONT_STACK=('"Print Char 21", "PR Number 3", "Apple II", "VT323", "Menlo", "Monaco", "Consolas", '
                    '"Lucida Console", "DejaVu Sans Mono", monospace'),
        FONT_SIZE="10pt",
        TABLE_FONT_SIZE="9pt",  # a terminal font is wide; keeps "0.818 (72/88)" whole in narrow columns
        TITLE="]RADARBENCH STUDIO",
        SUBTITLE="A/B TEST YOUR RADAR PROCESSING CHAIN - ALPHA",
        CURSOR="\u2588",       # full block, blinks like the Apple II prompt
        RD_CMAP="phosphor",
        SAR_CMAP="phosphor",
        SCANLINES=True,
        BLIP_HEADING="#b8ff7a",
    ),
}

CURRENT = "modern"
# the current look's tokens (``use()`` overwrites them); declared here so they are visible to readers
LABEL = THEMES["modern"]["LABEL"]
BG = THEMES["modern"]["BG"]
SURFACE = THEMES["modern"]["SURFACE"]
SURFACE_2 = THEMES["modern"]["SURFACE_2"]
SURFACE_3 = THEMES["modern"]["SURFACE_3"]
BORDER = THEMES["modern"]["BORDER"]
BORDER_STRONG = THEMES["modern"]["BORDER_STRONG"]
TEXT = THEMES["modern"]["TEXT"]
MUTED = THEMES["modern"]["MUTED"]
FAINT = THEMES["modern"]["FAINT"]
ACCENT = THEMES["modern"]["ACCENT"]
ACCENT_HOVER = THEMES["modern"]["ACCENT_HOVER"]
ACCENT_DIM = THEMES["modern"]["ACCENT_DIM"]
ACCENT_TEXT = THEMES["modern"]["ACCENT_TEXT"]
GOOD_BG = THEMES["modern"]["GOOD_BG"]
GOOD_TEXT = THEMES["modern"]["GOOD_TEXT"]
WARN_BG = THEMES["modern"]["WARN_BG"]
WARN_TEXT = THEMES["modern"]["WARN_TEXT"]
ERROR_BG = THEMES["modern"]["ERROR_BG"]
ERROR_TEXT = THEMES["modern"]["ERROR_TEXT"]
OVERLAY = THEMES["modern"]["OVERLAY"]
RADIUS = THEMES["modern"]["RADIUS"]
FONT_STACK = THEMES["modern"]["FONT_STACK"]
FONT_SIZE = THEMES["modern"]["FONT_SIZE"]
TABLE_FONT_SIZE = THEMES["modern"]["TABLE_FONT_SIZE"]
TITLE = THEMES["modern"]["TITLE"]
SUBTITLE = THEMES["modern"]["SUBTITLE"]
CURSOR = THEMES["modern"]["CURSOR"]
RD_CMAP = THEMES["modern"]["RD_CMAP"]
SAR_CMAP = THEMES["modern"]["SAR_CMAP"]
SCANLINES = THEMES["modern"]["SCANLINES"]
BLIP_HEADING = THEMES["modern"]["BLIP_HEADING"]
PLOT_BG = SURFACE
PLOT_FG = MUTED


def use(name: str) -> None:
    """Make ``name`` the current look (updates the module-level tokens below)."""
    global CURRENT, PLOT_BG, PLOT_FG
    if name not in THEMES:
        raise KeyError(f"unknown theme {name!r}; choose from {', '.join(THEMES)}")
    CURRENT = name
    globals().update(THEMES[name])
    PLOT_BG, PLOT_FG = THEMES[name]["SURFACE"], THEMES[name]["MUTED"]



def colormap(kind: str = "rd"):
    """The colour map for range-Doppler ("rd") or SAR ("sar") images in the current look."""
    import pyqtgraph as pg
    name = RD_CMAP if kind == "rd" else SAR_CMAP
    if name == "phosphor":  # black -> dim green -> phosphor green -> the white-hot centre of a bright dot
        return pg.ColorMap([0.0, 0.45, 0.8, 1.0], ["#000000", "#0b4d0b", "#33ff33", "#e6ffe6"])
    return pg.colormap.get(name)


def overlay_css(padding: int = 8) -> str:
    """Style for a message label drawn on top of a plot."""
    r, g, b, a = OVERLAY
    return (f"color: {TEXT}; background: rgba({r},{g},{b},{a}); padding: {padding}px; "
            f"border: 1px solid {BORDER_STRONG}; border-radius: {RADIUS}px;")


def chain_css(color: str) -> str:
    """A chain's settings card: its colour shows as a stripe and in the title."""
    return (f"QGroupBox {{ border-left: 3px solid {color}; }}"
            f"QGroupBox::title {{ color: {color}; }}")


def stylesheet() -> str:
    """The application-wide Qt stylesheet."""
    r = RADIUS
    rs = min(r, 6)          # small controls
    rc = r + 2 if r else 0  # cards
    return f"""
* {{ font-family: {FONT_STACK}; }}
QWidget {{ color: {TEXT}; font-size: 10pt; }}
QMainWindow, QDialog {{ background: {BG}; }}
QMainWindow::separator {{ background: {BG}; width: 6px; height: 6px; }}
QMainWindow::separator:hover {{ background: {BORDER_STRONG}; }}
QToolTip {{ color: {TEXT}; background: {SURFACE_2}; border: 1px solid {BORDER_STRONG}; padding: 6px 8px;
           border-radius: {rs}px; }}

/* ---- menus ---- */
QMenuBar {{ background: {BG}; padding: 2px 6px; }}
QMenuBar::item {{ padding: 5px 10px; border-radius: {rs}px; background: transparent; }}
QMenuBar::item:selected {{ background: {SURFACE_2}; }}
QMenu {{ background: {SURFACE}; border: 1px solid {BORDER_STRONG}; padding: 6px; border-radius: {r}px; }}
QMenu::item {{ padding: 6px 18px; border-radius: {rs}px; }}
QMenu::item:selected {{ background: {SURFACE_3}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 6px 4px; }}

/* ---- cards ---- */
QFrame#card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: {rc}px; }}
QLabel#cardTitle {{ font-weight: 600; font-size: 10pt; color: {TEXT}; }}
QLabel#cardHelp {{ color: {FAINT}; font-size: 9pt; }}
QLabel#sectionHint {{ color: {MUTED}; }}
QWidget#sidebar, QScrollArea#sidebarScroll, QScrollArea#sidebarScroll > QWidget > QWidget {{ background: {BG}; }}
QScrollArea#viewsScroll, QScrollArea#viewsScroll > QWidget > QWidget {{ background: {BG}; }}
QLabel#appTitle {{ font-size: 13pt; font-weight: 700; }}
QLabel#appSubtitle {{ color: {MUTED}; font-size: 9pt; }}

QGroupBox {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: {rc}px;
            margin-top: 0px; padding: 34px 10px 10px 10px; }}
QGroupBox::title {{ subcontrol-origin: padding; subcontrol-position: top left; left: 12px; top: 10px;
                   font-weight: 600; color: {TEXT}; }}

/* ---- inputs ---- */
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{ background: {SURFACE_2}; border: 1px solid {BORDER};
    border-radius: {rs}px; padding: 4px 8px; min-height: 1.5em; selection-background-color: {ACCENT};
    selection-color: {ACCENT_TEXT}; }}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {{ border-color: {BORDER_STRONG}; }}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{ border-color: {ACCENT}; }}
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {{ color: {FAINT};
    background: {SURFACE}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {SURFACE}; border: 1px solid {BORDER_STRONG}; padding: 4px;
    selection-background-color: {SURFACE_3}; selection-color: {TEXT}; outline: 0; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    width: 16px; border: none; background: transparent; }}

/* ---- buttons ---- */
QPushButton {{ background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: {rs}px; padding: 6px 12px; }}
QPushButton:hover {{ border-color: {BORDER_STRONG}; background: {SURFACE_3}; }}
QPushButton:pressed, QPushButton:checked {{ background: {SURFACE_3}; border-color: {ACCENT}; }}
QPushButton:disabled {{ color: {FAINT}; background: {SURFACE}; border-color: {BORDER}; }}
QPushButton#primary {{ background: {ACCENT}; color: {ACCENT_TEXT}; border: none; font-weight: 700;
    padding: 9px 14px; }}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#primary:disabled {{ background: {SURFACE_3}; color: {FAINT}; }}

/* source picker: three radio buttons drawn as one segmented control */
QWidget#segmented {{ background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: {r}px; }}
QWidget#segmented QRadioButton {{ padding: 6px 8px; border-radius: {rs}px; color: {MUTED}; }}
QWidget#segmented QRadioButton:hover {{ color: {TEXT}; }}
QWidget#segmented QRadioButton:checked {{ background: {SURFACE_3}; color: {TEXT}; font-weight: 600; }}
QWidget#segmented QRadioButton::indicator {{ width: 0px; height: 0px; }}

QCheckBox {{ spacing: 8px; }}

/* ---- progress, sliders ---- */
QProgressBar {{ background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: {rs}px; text-align: center;
    color: {TEXT}; min-height: 1.4em; }}
QProgressBar::chunk {{ background: {ACCENT_DIM}; border-radius: {rs}px; }}
QSlider::groove:horizontal {{ height: 4px; background: {SURFACE_3}; border-radius: {rs}px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: {rs}px; }}
QSlider::handle:horizontal {{ background: {TEXT}; width: 14px; height: 14px; margin: -5px 0; border-radius: {rs}px; }}

/* ---- tables and tabs ---- */
QTableWidget {{ font-size: {TABLE_FONT_SIZE}; background: {SURFACE}; border: none; gridline-color: {BORDER}; alternate-background-color: {SURFACE};
    selection-background-color: {SURFACE_3}; selection-color: {TEXT}; }}
QHeaderView::section {{ font-size: {TABLE_FONT_SIZE}; background: {SURFACE_2}; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER};
    padding: 5px 8px; font-weight: 600; }}
QHeaderView::section:vertical {{ background: {SURFACE}; color: {TEXT}; font-weight: 400;
    border-bottom: 1px solid {BORDER}; }}
QTableCornerButton::section {{ background: {SURFACE_2}; border: none; }}
QTabWidget::pane {{ border: none; top: -1px; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 6px 14px; margin-right: 4px;
    border-bottom: 2px solid transparent; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; font-weight: 600; }}

/* ---- log, scroll bars, splitters, docks ---- */
QPlainTextEdit {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: {r}px; padding: 6px;
    font-family: "JetBrains Mono", "Cascadia Mono", "SF Mono", "Menlo", "Consolas", "DejaVu Sans Mono", monospace;
    font-size: 9pt; color: {MUTED}; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {BORDER_STRONG}; border-radius: {rs}px; min-height: 28px; min-width: 28px; }}
QScrollBar::handle:hover {{ background: {FAINT}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QSplitter::handle {{ background: {BG}; }}
QSplitter::handle:hover {{ background: {BORDER_STRONG}; }}
QDockWidget {{ titlebar-close-icon: none; color: {MUTED}; font-weight: 600; }}
QDockWidget::title {{ background: {BG}; padding: 8px 10px; text-align: left; }}

/* ---- status labels ---- */
QLabel#warn {{ color: {WARN_TEXT}; background: {WARN_BG}; padding: 6px 10px; border-radius: {rs}px; }}
QLabel#error {{ color: {ERROR_TEXT}; background: {ERROR_BG}; padding: 6px 10px; border-radius: {rs}px; }}
QLabel#verdict {{ color: {TEXT}; padding: 6px 2px 0 2px; }}
"""


def apply(app) -> None:
    """Theme a QApplication: Fusion style, a matching palette (for anything the stylesheet misses)
    and the stylesheet."""
    app.setStyle("Fusion")
    app.setPalette(palette())
    app.setStyleSheet(stylesheet())


def palette():
    """A QPalette in the current look's colours (Qt draws some details from the palette)."""
    from PySide6 import QtGui
    pal = QtGui.QPalette()
    for role, col in ((QtGui.QPalette.Window, BG), (QtGui.QPalette.WindowText, TEXT),
                      (QtGui.QPalette.Base, SURFACE_2), (QtGui.QPalette.AlternateBase, SURFACE),
                      (QtGui.QPalette.Text, TEXT), (QtGui.QPalette.Button, SURFACE_2),
                      (QtGui.QPalette.ButtonText, TEXT), (QtGui.QPalette.Highlight, ACCENT),
                      (QtGui.QPalette.HighlightedText, ACCENT_TEXT), (QtGui.QPalette.ToolTipBase, SURFACE_2),
                      (QtGui.QPalette.ToolTipText, TEXT), (QtGui.QPalette.PlaceholderText, FAINT),
                      (QtGui.QPalette.Link, ACCENT)):
        pal.setColor(role, QtGui.QColor(col))
    for role in (QtGui.QPalette.ButtonText, QtGui.QPalette.Text, QtGui.QPalette.WindowText):
        pal.setColor(QtGui.QPalette.Disabled, role, QtGui.QColor(FAINT))
    return pal


def configure_high_dpi() -> None:
    """Call before the QApplication exists: keep fractional scale factors (125 %, 150 %) exact
    instead of rounding them, so text and plots are not blurry or oversized on laptops."""
    from PySide6 import QtCore, QtGui, QtWidgets
    if QtWidgets.QApplication.instance() is not None:
        return
    try:
        QtGui.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    except (AttributeError, RuntimeError):  # older Qt: rounding is the only option
        pass


def style_plot(pw, grid: bool = True) -> None:
    """Give a pyqtgraph PlotWidget the Studio look: card-coloured background, quiet axes, faint grid."""
    import pyqtgraph as pg
    pw.setBackground(PLOT_BG)
    pi = pw.getPlotItem()
    font = plot_font()
    for name in ("left", "bottom"):
        ax = pi.getAxis(name)
        ax.setPen(pg.mkPen(BORDER_STRONG))
        ax.setTextPen(pg.mkPen(MUTED))
        ax.setStyle(tickLength=-4)
        ax.setTickFont(font)
        ax.label.setFont(font)
    if grid:
        pi.showGrid(x=True, y=True, alpha=0.08)
    if pi.legend is not None:  # small legend text, so the key covers as little of the data as possible
        pi.legend.setLabelTextSize("8pt")
        for _sample, label in pi.legend.items:  # entries added before the size change keep their old size
            label.setText(label.text, size="8pt")


def plot_font():
    """The current look's font for plot axes (the first family in FONT_STACK that is installed)."""
    from PySide6 import QtGui
    fams = [f.strip().strip('"') for f in FONT_STACK.split(",")]
    font = QtGui.QFont()
    font.setFamilies([f for f in fams if f not in ("sans-serif", "monospace")])
    if "monospace" in fams:
        font.setStyleHint(QtGui.QFont.Monospace)
    font.setPointSizeF(9.0)
    return font


def legend_brush():
    import pyqtgraph as pg
    r, g, b, a = OVERLAY
    return pg.mkBrush(r, g, b, a)


def blip_css() -> dict[str, str]:
    """Stylesheets for Blip's panel, so the guide matches the current look."""
    r = min(RADIUS, 8)
    return {
        "body": f"QWidget#blip_body {{ background: {BG}; }}",
        "bubble": (f"QLabel {{ background: {SURFACE}; color: {TEXT}; border: 1px solid {ACCENT}; "
                   f"border-radius: {r}px; padding: 8px 10px; font-size: 9.5pt; }}"),
        "scroll": f"QScrollArea {{ background: {BG}; border: none; }}",
        "button": (f"QPushButton {{ padding: 3px 10px; font-size: 9pt; color: {ACCENT}; background: {SURFACE}; "
                   f"border: 1px solid {BORDER_STRONG}; border-radius: {min(r, 6)}px; }}"
                   f"QPushButton:hover {{ border-color: {ACCENT}; }}"),
        "dialog": (f"QDialog {{ background: {BG}; }} QLabel {{ color: {TEXT}; }} "
                   f"QCheckBox {{ color: {TEXT}; }}"),
    }
