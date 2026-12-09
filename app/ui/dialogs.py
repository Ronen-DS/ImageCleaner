"""Modal dialogs: confirm the sort/move plan, and a model-download progress popup."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from ..classifier import ClassificationResult
from ..sorter import PlannedMove


class ConfirmMovesDialog(tk.Toplevel):
    def __init__(self, master, plan: list[PlannedMove]):
        super().__init__(master)
        self.title("Confirm sorting")
        self.result = False

        counts: dict[str, int] = {}
        for move in plan:
            counts[move.decision] = counts.get(move.decision, 0) + 1

        ttk.Label(
            self,
            text=f"This will move {len(plan)} file(s) into subfolders under '_Sorted':",
            wraplength=380,
        ).pack(padx=12, pady=(12, 6), anchor="w")

        body = ttk.Frame(self)
        body.pack(padx=12, pady=6, fill="both", expand=True)
        for category, count in sorted(counts.items()):
            ttk.Label(body, text=f"{category}: {count}").pack(anchor="w")

        ttk.Label(
            self,
            text="Files can be moved back afterward with 'Undo Last Move'.",
            wraplength=380,
        ).pack(padx=12, pady=(6, 12), anchor="w")

        buttons = ttk.Frame(self)
        buttons.pack(padx=12, pady=(0, 12), fill="x")
        ttk.Button(buttons, text="Cancel", command=self._cancel).pack(side="right", padx=4)
        ttk.Button(buttons, text="Move Files", command=self._confirm).pack(side="right", padx=4)

        self.transient(master)
        self.grab_set()

    def _confirm(self) -> None:
        self.result = True
        self.destroy()

    def _cancel(self) -> None:
        self.result = False
        self.destroy()


class ConfirmDeleteDialog(tk.Toplevel):
    """Confirms sending the selected images to the Recycle Bin. Unlike
    ConfirmMovesDialog's moves, there's no ImageCleaner-specific undo for
    this - it relies on Windows' own Recycle Bin as the safety net, which
    this dialog says explicitly so it's not assumed permanent or assumed
    silently undoable within the app."""

    def __init__(self, master, rows: list[ClassificationResult]):
        super().__init__(master)
        self.title("Confirm delete")
        self.result = False

        counts: dict[str, int] = {}
        for row in rows:
            counts[row.decision] = counts.get(row.decision, 0) + 1

        ttk.Label(
            self,
            text=f"This will send {len(rows)} file(s) to the Recycle Bin:",
            wraplength=380,
        ).pack(padx=12, pady=(12, 6), anchor="w")

        body = ttk.Frame(self)
        body.pack(padx=12, pady=6, fill="both", expand=True)
        for category, count in sorted(counts.items()):
            ttk.Label(body, text=f"{category}: {count}").pack(anchor="w")

        ttk.Label(
            self,
            text="Files go to the Windows Recycle Bin, not permanent deletion - "
            "restore them from there if needed.",
            wraplength=380,
        ).pack(padx=12, pady=(6, 12), anchor="w")

        buttons = ttk.Frame(self)
        buttons.pack(padx=12, pady=(0, 12), fill="x")
        ttk.Button(buttons, text="Cancel", command=self._cancel).pack(side="right", padx=4)
        ttk.Button(buttons, text="Delete Files", command=self._confirm).pack(side="right", padx=4)

        self.transient(master)
        self.grab_set()

    def _confirm(self) -> None:
        self.result = True
        self.destroy()

    def _cancel(self) -> None:
        self.result = False
        self.destroy()


class CategorySelectionDialog(tk.Toplevel):
    """Shown once, right before a run starts: lets the user choose which
    decision categories should actually appear in the results table
    afterward (see results_view.ResultsView.set_visible_categories).

    Classification is unaffected by this choice - every image is still
    scored against every category regardless of what's selected here; this
    only controls what gets displayed, and therefore what Apply Moves/
    Export Report act on, since those work from what's shown.

    Only the deletion-candidate categories are offered (see the note under
    DEFAULT_CATEGORIES); images in any other category are simply not shown.
    """

    # (category constant, checkbox label), in display order. Checked by
    # default - the categories most people actually want to review/delete.
    DEFAULT_CATEGORIES = [
        ("DUPLICATE", "Duplicates"),
        ("CLOSED_EYES", "Closed Eyes"),
        ("LOW_IMAGE_QUALITY", "Low Image Quality"),
        ("SCREENSHOTS_AND_UI", "Screenshots & UI"),
        ("DOWNLOADED_MEDIA_AND_MEMES", "Downloaded Media"),
        ("DOCUMENTS_AND_PAPERWORK", "Documents & Papers"),
        ("NSFW", "NSFW"),
        ("GENERIC", "Generic"),
    ]
    # The content categories (PEOPLE, ANIMALS, SCENERY_AND_TRAVEL, COOKING,
    # SPORTS, ARTWORK, PLANTS_AND_FLOWERS, SCIENTIFIC_AND_MICROSCOPY,
    # RELIGIOUS, CARS, MUSIC, ARCHITECTURE, CELEBRATIONS_AND_HOLIDAYS) are
    # deliberately NOT offered
    # here, so they never appear in the results. They used to be an opt-in
    # "Add more categories" column. CLIP still scores every image against
    # them - their job is to "absorb" normal images so those don't land in a
    # deletion candidate category above - but which one of them a kept image
    # ends up in doesn't matter to the user, so mix-ups between them (e.g.
    # SPORTS rather than PEOPLE) stay invisible.

    # Single source of truth for results_view's filter dropdown ordering too.
    ALL_CATEGORIES_ORDERED = [c for c, _ in DEFAULT_CATEGORIES]

    def __init__(self, master):
        super().__init__(master)
        self.title("Select categories to review")
        self.result: set[str] | None = None
        self._vars: dict[str, tk.BooleanVar] = {}

        ttk.Label(
            self,
            text="Select the categories you want to review and manage",
            wraplength=460,
            justify="left",
        ).pack(padx=12, pady=(12, 8), anchor="w")

        columns = ttk.Frame(self)
        columns.pack(padx=12, pady=4, fill="both", expand=True)

        default_frame = ttk.LabelFrame(columns, text="Default recommended categories")
        default_frame.pack(side="left", fill="both", expand=True)
        for category, label in self.DEFAULT_CATEGORIES:
            var = tk.BooleanVar(value=True)
            self._vars[category] = var
            ttk.Checkbutton(default_frame, text=label, variable=var).pack(anchor="w", padx=8, pady=3)

        buttons = ttk.Frame(self)
        buttons.pack(padx=12, pady=(8, 12), fill="x")
        ttk.Button(buttons, text="Cancel", command=self._cancel).pack(side="right", padx=4)
        ttk.Button(buttons, text="Start Analysis", command=self._confirm).pack(side="right", padx=4)

        self.transient(master)
        self.grab_set()

    def _confirm(self) -> None:
        self.result = {category for category, var in self._vars.items() if var.get()}
        self.destroy()

    def _cancel(self) -> None:
        self.result = None
        self.destroy()


class ModelDownloadDialog(tk.Toplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title("Preparing model")
        self.protocol("WM_DELETE_WINDOW", lambda: None)  # can't cancel mid-download

        ttk.Label(
            self,
            text="Downloading the CLIP model (one-time, ~600MB)...",
            wraplength=340,
        ).pack(padx=16, pady=(16, 8))

        self.status_var = tk.StringVar(value="Starting...")
        ttk.Label(self, textvariable=self.status_var, wraplength=340).pack(padx=16, pady=(0, 8))

        self.progress = ttk.Progressbar(self, mode="indeterminate", length=300)
        self.progress.pack(padx=16, pady=(0, 16))
        self.progress.start(12)

        self.transient(master)
        self.grab_set()

    def set_status(self, message: str) -> None:
        self.status_var.set(message)
