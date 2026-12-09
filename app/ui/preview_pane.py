"""Shows a thumbnail preview of the currently selected result row.

Displays config.LOGO_PATH as a placeholder before the user has started a run
(see reset(), called from main_window's _start_processing) - purely
cosmetic branding, replaced the moment a real row is selected via show()."""

from __future__ import annotations

from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageTk

from .. import config

_PLACEHOLDER_TEXT = "Select a row to preview"

PREVIEW_SIZE = (640, 640)
# ttk.PanedWindow's `weight` (see main_window.py) only controls how *extra*
# space is redistributed on resize - it does nothing for the initial layout,
# which is based on each pane's own requested size. Without an explicit
# width here, that request was tiny (just whatever the placeholder text
# needed), so the pane always started out far narrower than PREVIEW_SIZE
# regardless of window size, forcing a manual drag every time to see a full
# image. pack_propagate(False) is what makes this width request "stick"
# instead of being overridden by the child label's own natural size.
PANE_WIDTH = 700


class PreviewPane(ttk.Frame):
    def __init__(self, master):
        super().__init__(master, width=PANE_WIDTH)
        self.pack_propagate(False)
        self.label = ttk.Label(self, text=_PLACEHOLDER_TEXT, anchor="center")
        self.label.pack(fill="both", expand=True, padx=8, pady=8)
        self._image = None  # keep a reference so Tk doesn't garbage-collect it
        self._mode = "logo"  # "logo" | "placeholder" | "image"
        self._current_path: str | None = None
        # The pane's real size isn't known until the geometry manager has
        # actually laid it out (winfo_width/height() report placeholder "1"
        # values before then), which is what previously let a fixed
        # PREVIEW_SIZE guess overflow the real available space (e.g. a
        # square logo taller than the window actually had room for).
        # Re-rendering on every <Configure> - fired once real layout
        # happens, and again on any later window resize - keeps whatever
        # is currently shown scaled to fit the pane's actual current size.
        self.label.bind("<Configure>", lambda _event: self._render())
        self._render()

    def _target_size(self) -> tuple[int, int]:
        """The actual pixel box available right now, so an image is scaled
        to fit whatever room the pane genuinely has instead of a fixed guess
        that may be taller/wider than the real window allows. Falls back to
        the static default before the widget has ever been laid out."""
        width = self.label.winfo_width()
        height = self.label.winfo_height()
        if width < 50 or height < 50:
            return PREVIEW_SIZE
        return (max(50, width - 4), max(50, height - 4))

    def _render(self) -> None:
        if self._mode == "logo":
            self._render_image(config.LOGO_PATH, _PLACEHOLDER_TEXT)
        elif self._mode == "image":
            assert self._current_path is not None
            self._render_image(
                self._current_path, f"Could not preview:\n{Path(self._current_path).name}"
            )
        else:
            self._image = None
            self.label.configure(image="", text=_PLACEHOLDER_TEXT)

    def _render_image(self, path, fallback_text: str) -> None:
        try:
            image = Image.open(path)
            image.thumbnail(self._target_size())
            self._image = ImageTk.PhotoImage(image)
            self.label.configure(image=self._image, text="")
        except Exception:
            # Missing/unreadable file is not worth surfacing as an error
            # dialog - fall back to a plain placeholder message instead.
            self._image = None
            self.label.configure(image="", text=fallback_text)

    def reset(self) -> None:
        """Clears back to the plain placeholder (no logo) - call once the
        user actually starts a run, so the branding image doesn't linger
        once they're using the app for real."""
        self._mode = "placeholder"
        self._render()

    def show(self, path: str) -> None:
        self._mode = "image"
        self._current_path = path
        self._render()
