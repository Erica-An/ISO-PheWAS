"""Select the manuscript figure font."""

from matplotlib import font_manager

PLOT_FONT = "Arial" if any(face.name == "Arial" for face in font_manager.fontManager.ttflist) else "DejaVu Sans"
