"""RadarBench Studio's look: one set of colour and spacing tokens, used by the Qt widgets and the plots.

Everything visual comes from the tokens below, so the window, the plots and the overlays stay
consistent. Sizes are in points (pt) or device-independent pixels, so they scale correctly on
high-DPI screens (Windows at 125 % / 150 %, Retina Macs, 4K monitors).
"""
from __future__ import annotations

# ---------------------------------------------------------------- tokens
BG = "#0d1016"          # window background, behind the cards
SURFACE = "#141821"     # cards, panels, plots
SURFACE_2 = "#1b2029"   # inputs, table headers, hover
SURFACE_3 = "#232937"   # pressed / selected
BORDER = "#252b37"
BORDER_STRONG = "#353d4d"
TEXT = "#e6e9ef"
MUTED = "#9aa3b4"
FAINT = "#6a7284"
ACCENT = "#36d6f2"      # RadarBench cyan (the brand colour)
ACCENT_HOVER = "#5fe2f7"
ACCENT_DIM = "#177a8c"   # progress fill: white text stays readable on it
ACCENT_TEXT = "#04212a"  # text on an accent-filled button
GOOD_BG = "#173a26"     # "better" cells in the A/B tables
GOOD_TEXT = "#7ee2a1"
WARN_BG = "#3a2f12"
WARN_TEXT = "#ffd27a"
ERROR_BG = "#3b1b1d"
ERROR_TEXT = "#ffb4a8"
OVERLAY = (20, 24, 33, 225)  # translucent card used for messages on top of plots

RADIUS = 8  # px, cards and inputs
FONT_STACK = ('"Inter", "Segoe UI Variable Text", "Segoe UI", "SF Pro Text", ".AppleSystemUIFont", '
              '"Helvetica Neue", "Ubuntu", "Noto Sans", "DejaVu Sans", sans-serif')

PLOT_BG = SURFACE
PLOT_FG = MUTED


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
    return f"""
* {{ font-family: {FONT_STACK}; }}
QWidget {{ color: {TEXT}; font-size: 10pt; }}
QMainWindow, QDialog {{ background: {BG}; }}
QMainWindow::separator {{ background: {BG}; width: 6px; height: 6px; }}
QMainWindow::separator:hover {{ background: {BORDER_STRONG}; }}
QToolTip {{ color: {TEXT}; background: {SURFACE_2}; border: 1px solid {BORDER_STRONG}; padding: 6px 8px;
           border-radius: 6px; }}

/* ---- menus ---- */
QMenuBar {{ background: {BG}; padding: 2px 6px; }}
QMenuBar::item {{ padding: 5px 10px; border-radius: 6px; background: transparent; }}
QMenuBar::item:selected {{ background: {SURFACE_2}; }}
QMenu {{ background: {SURFACE}; border: 1px solid {BORDER_STRONG}; padding: 6px; border-radius: {r}px; }}
QMenu::item {{ padding: 6px 18px; border-radius: 6px; }}
QMenu::item:selected {{ background: {SURFACE_3}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 6px 4px; }}

/* ---- cards ---- */
QFrame#card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: {r + 2}px; }}
QLabel#cardTitle {{ font-weight: 600; font-size: 10pt; color: {TEXT}; }}
QLabel#cardHelp {{ color: {FAINT}; font-size: 9pt; }}
QLabel#sectionHint {{ color: {MUTED}; }}
QWidget#sidebar, QScrollArea#sidebarScroll, QScrollArea#sidebarScroll > QWidget > QWidget {{ background: {BG}; }}
QScrollArea#viewsScroll, QScrollArea#viewsScroll > QWidget > QWidget {{ background: {BG}; }}
QLabel#appTitle {{ font-size: 13pt; font-weight: 700; }}
QLabel#appSubtitle {{ color: {MUTED}; font-size: 9pt; }}

QGroupBox {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: {r + 2}px;
            margin-top: 0px; padding: 34px 10px 10px 10px; }}
QGroupBox::title {{ subcontrol-origin: padding; subcontrol-position: top left; left: 12px; top: 10px;
                   font-weight: 600; color: {TEXT}; }}

/* ---- inputs ---- */
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{ background: {SURFACE_2}; border: 1px solid {BORDER};
    border-radius: 6px; padding: 4px 8px; min-height: 1.5em; selection-background-color: {ACCENT};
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
QPushButton {{ background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover {{ border-color: {BORDER_STRONG}; background: {SURFACE_3}; }}
QPushButton:pressed, QPushButton:checked {{ background: {SURFACE_3}; border-color: {ACCENT}; }}
QPushButton:disabled {{ color: {FAINT}; background: {SURFACE}; border-color: {BORDER}; }}
QPushButton#primary {{ background: {ACCENT}; color: {ACCENT_TEXT}; border: none; font-weight: 700;
    padding: 9px 14px; }}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#primary:disabled {{ background: {SURFACE_3}; color: {FAINT}; }}

/* source picker: three radio buttons drawn as one segmented control */
QWidget#segmented {{ background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: {r}px; }}
QWidget#segmented QRadioButton {{ padding: 6px 8px; border-radius: 6px; color: {MUTED}; }}
QWidget#segmented QRadioButton:hover {{ color: {TEXT}; }}
QWidget#segmented QRadioButton:checked {{ background: {SURFACE_3}; color: {TEXT}; font-weight: 600; }}
QWidget#segmented QRadioButton::indicator {{ width: 0px; height: 0px; }}

QCheckBox {{ spacing: 8px; }}

/* ---- progress, sliders ---- */
QProgressBar {{ background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 6px; text-align: center;
    color: {TEXT}; min-height: 1.4em; }}
QProgressBar::chunk {{ background: {ACCENT_DIM}; border-radius: 5px; }}
QSlider::groove:horizontal {{ height: 4px; background: {SURFACE_3}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {TEXT}; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }}

/* ---- tables and tabs ---- */
QTableWidget {{ background: {SURFACE}; border: none; gridline-color: {BORDER}; alternate-background-color: {SURFACE};
    selection-background-color: {SURFACE_3}; selection-color: {TEXT}; }}
QHeaderView::section {{ background: {SURFACE_2}; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER};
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
QScrollBar::handle {{ background: {BORDER_STRONG}; border-radius: 3px; min-height: 28px; min-width: 28px; }}
QScrollBar::handle:hover {{ background: {FAINT}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QSplitter::handle {{ background: {BG}; }}
QSplitter::handle:hover {{ background: {BORDER_STRONG}; }}
QDockWidget {{ titlebar-close-icon: none; color: {MUTED}; font-weight: 600; }}
QDockWidget::title {{ background: {BG}; padding: 8px 10px; text-align: left; }}

/* ---- status labels ---- */
QLabel#warn {{ color: {WARN_TEXT}; background: {WARN_BG}; padding: 6px 10px; border-radius: 6px; }}
QLabel#error {{ color: {ERROR_TEXT}; background: {ERROR_BG}; padding: 6px 10px; border-radius: 6px; }}
QLabel#verdict {{ color: {TEXT}; padding: 6px 2px 0 2px; }}
"""


def apply(app) -> None:
    """Theme a QApplication: Fusion style, a matching palette (for anything the stylesheet misses)
    and the stylesheet."""
    from PySide6 import QtGui
    app.setStyle("Fusion")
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
    app.setPalette(pal)
    app.setStyleSheet(stylesheet())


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
    for name in ("left", "bottom"):
        ax = pi.getAxis(name)
        ax.setPen(pg.mkPen(BORDER_STRONG))
        ax.setTextPen(pg.mkPen(MUTED))
        ax.setStyle(tickLength=-4)
    if grid:
        pi.showGrid(x=True, y=True, alpha=0.08)


def legend_brush():
    import pyqtgraph as pg
    r, g, b, a = OVERLAY
    return pg.mkBrush(r, g, b, a)
