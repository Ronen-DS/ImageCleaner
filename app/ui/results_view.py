"""Results table: filename / decision / reason, filterable, with
three independent concepts that can all apply to the same row at once:
- a dedicated "Delete" checkbox column (click a row's checkbox, or the
  Select All/None buttons, both scoped to whatever the category filter
  currently shows): which rows 'Delete Selected' in main_window.py acts on.
- "excluded" (Space bar toggles it, shown grayed out): opts a row OUT of
  'Apply Moves' without changing its classification.
- native Treeview row selection (click/ctrl-click/shift-click): just drives
  which row's image shows in the preview pane; unrelated to the two above.

Which categories can appear here at all is controlled by
set_visible_categories - see dialogs.CategorySelectionDialog, shown once per
run before it starts. Classification itself is unaffected (every image is
still scored against every category); a row whose decision isn't in the
visible set is simply never added, which also means Apply Moves/Export only
ever act on categories the user chose to review."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable, Optional

from .. import head
from ..classifier import ClassificationResult
from .dialogs import CategorySelectionDialog

# UNCLASSIFIED covers two different things (ClassificationResult.error tells
# them apart):
#  - a processing failure (crash, timeout, unreadable file; error is set):
#    an error state, ALWAYS shown regardless of category selection, so it
#    never silently disappears.
#  - low confidence ("the model has no idea"; error is None): NOT a verdict,
#    so the image is KEPT, not shown. Measured on 467 hand-labelled images it
#    was 47% precision and 9 of the app's 26 false positives. See add_row.
ALWAYS_VISIBLE_CATEGORIES = {"UNCLASSIFIED"}

_CHECKED = "☑"  # checkbox glyph - marked for deletion
_UNCHECKED = "☐"  # unmarked


class ResultsView(ttk.Frame):
    def __init__(
        self,
        master,
        on_select: Optional[Callable[[ClassificationResult], None]] = None,
    ):
        super().__init__(master)
        self.on_select = on_select
        self.rows: dict[str, ClassificationResult] = {}
        self.excluded: set[str] = set()
        self.marked_for_delete: set[str] = set()
        self.visible_categories: Optional[set[str]] = None
        # The dropdown shows live "CATEGORY (count)" labels (see
        # _refresh_filter_display), which change constantly as results
        # stream in - _filter_categories is the stable underlying list
        # ("ALL" + one per visible category) that labels are generated from,
        # and _current_filter_category is the actual category being
        # filtered on, tracked separately from the ever-changing label text
        # so a count ticking up doesn't lose the user's current selection.
        self._filter_categories: list[str] = ["ALL"]
        self._category_counts: dict[str, int] = {}
        self._current_filter_category: str = "ALL"

        toolbar = ttk.Frame(self)
        toolbar.pack(side="top", fill="x")

        ttk.Label(toolbar, text="Filter:").pack(side="left", padx=(4, 2))
        self.filter_var = tk.StringVar(value="ALL")
        self.filter_box = ttk.Combobox(
            toolbar,
            textvariable=self.filter_var,
            values=["ALL"],
            state="readonly",
            width=32,
        )
        self.filter_box.pack(side="left")
        self.filter_box.bind("<<ComboboxSelected>>", lambda e: self._on_filter_selected())

        # Check/uncheck the Delete column for whatever rows the current
        # filter shows, so "mark all in a category for deletion" is: filter
        # to it, then Select All.
        ttk.Button(toolbar, text="Select All", command=self._select_all).pack(
            side="left", padx=(10, 2)
        )
        ttk.Button(toolbar, text="Select None", command=self._select_none).pack(side="left")

        ttk.Label(
            toolbar,
            text="(check Delete to mark for deletion; Space toggles exclude from moves)",
        ).pack(side="left", padx=10)

        columns = ("delete", "filename", "decision", "reason")
        headings = ("Delete", "Filename", "Decision", "Reason")
        widths = (55, 220, 170, 460)
        self.tree = ttk.Treeview(self, columns=columns, show="headings", selectmode="extended")
        for col, heading, width in zip(columns, headings, widths):
            self.tree.heading(col, text=heading)
            self.tree.column(col, width=width, anchor="center" if col == "delete" else "w")
        self.tree.pack(side="top", fill="both", expand=True)

        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        self.tree.bind("<space>", self._toggle_exclude)
        self.tree.bind("<Button-1>", self._on_click)
        self.tree.tag_configure("excluded", foreground="#999999")

    def set_visible_categories(self, categories: set[str]) -> None:
        """Restricts which decision categories can appear at all for the run
        about to start (plus ALWAYS_VISIBLE_CATEGORIES, unconditionally).
        Call after clear() when starting a new run."""
        self.visible_categories = categories | ALWAYS_VISIBLE_CATEGORIES
        ordered = [
            c for c in CategorySelectionDialog.ALL_CATEGORIES_ORDERED if c in self.visible_categories
        ]
        # Anything visible but not in our known display order (shouldn't
        # normally happen) still gets a filter option, just appended after.
        ordered += sorted(self.visible_categories - set(ordered))
        self._filter_categories = ["ALL", *ordered]
        self._category_counts = {c: 0 for c in ordered}
        self._current_filter_category = "ALL"
        self._refresh_filter_display()

    def _label_for(self, category: str) -> str:
        if category == "ALL":
            return f"ALL ({sum(self._category_counts.values())})"
        return f"{category} ({self._category_counts.get(category, 0)})"

    def _refresh_filter_display(self) -> None:
        """Rebuilds the dropdown's "CATEGORY (count)" labels to reflect the
        latest counts, without disturbing which category is actually
        selected (see _current_filter_category)."""
        self.filter_box.configure(values=[self._label_for(c) for c in self._filter_categories])
        self.filter_var.set(self._label_for(self._current_filter_category))

    def _on_filter_selected(self) -> None:
        # filter_var now holds a "CATEGORY (count)" label, not a bare
        # category - map it back via its position in _filter_categories
        # (values and _filter_categories are always built in the same order).
        selected_label = self.filter_var.get()
        labels = [self._label_for(c) for c in self._filter_categories]
        if selected_label in labels:
            self._current_filter_category = self._filter_categories[labels.index(selected_label)]
        self._apply_filter()

    def add_row(self, row: ClassificationResult) -> None:
        if self.visible_categories is not None and row.decision not in self.visible_categories:
            return
        # Low-confidence UNCLASSIFIED is kept, not shown; only processing
        # failures are shown under UNCLASSIFIED (see ALWAYS_VISIBLE_CATEGORIES).
        if row.decision == "UNCLASSIFIED" and row.error is None:
            return
        # Classifier head veto (head.py, config.USE_HEAD): the image is
        # kept - not shown, not relabelled. Its result (with head_score) is
        # still in the results file and the diagnostics CSV.
        if head.rejects(row.decision, row.head_score):
            return
        self.rows[row.path] = row
        self._category_counts[row.decision] = self._category_counts.get(row.decision, 0) + 1
        self._refresh_filter_display()
        self._insert_if_visible(row)

    def _insert_if_visible(self, row: ClassificationResult) -> None:
        filt = self._current_filter_category
        if filt != "ALL" and row.decision != filt:
            return
        tags = ("excluded",) if row.path in self.excluded else ()
        checkbox = _CHECKED if row.path in self.marked_for_delete else _UNCHECKED
        self.tree.insert(
            "",
            "end",
            iid=row.path,
            values=(checkbox, row.filename, row.decision, row.reason),
            tags=tags,
        )

    def _apply_filter(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for row in self.rows.values():
            self._insert_if_visible(row)

    def _on_select(self, _event) -> None:
        selection = self.tree.selection()
        if not selection or not self.on_select:
            return
        row = self.rows.get(selection[0])
        if row:
            self.on_select(row)

    def _on_click(self, event) -> None:
        if self.tree.identify_region(event.x, event.y) != "cell":
            return
        if self.tree.identify_column(event.x) != "#1":  # "delete" is column #1
            return
        iid = self.tree.identify_row(event.y)
        if iid:
            self._set_marked(iid, iid not in self.marked_for_delete)

    def _set_marked(self, iid: str, marked: bool) -> None:
        if marked:
            self.marked_for_delete.add(iid)
        else:
            self.marked_for_delete.discard(iid)
        if self.tree.exists(iid):
            self.tree.set(iid, "delete", _CHECKED if marked else _UNCHECKED)

    def _select_all(self) -> None:
        for iid in self.tree.get_children():
            self._set_marked(iid, True)

    def _select_none(self) -> None:
        for iid in self.tree.get_children():
            self._set_marked(iid, False)

    def _toggle_exclude(self, _event) -> None:
        for iid in self.tree.selection():
            if iid in self.excluded:
                self.excluded.discard(iid)
                self.tree.item(iid, tags=())
            else:
                self.excluded.add(iid)
                self.tree.item(iid, tags=("excluded",))

    def rows_marked_for_delete(self) -> list[ClassificationResult]:
        """Rows whose Delete checkbox is checked (individually, or via
        Select All/None) - persists across filter changes, same as
        excluded_paths does."""
        return [self.rows[iid] for iid in self.marked_for_delete if iid in self.rows]

    def remove_rows(self, paths: set[str]) -> None:
        """Drops rows entirely (table, exclusion state, delete marks) - for
        after their underlying files no longer exist, e.g. deleted."""
        for path in paths:
            row = self.rows.pop(path, None)
            if row is not None:
                self._category_counts[row.decision] = max(
                    0, self._category_counts.get(row.decision, 0) - 1
                )
            self.excluded.discard(path)
            self.marked_for_delete.discard(path)
            if self.tree.exists(path):
                self.tree.delete(path)
        self._refresh_filter_display()

    def visible_rows(self) -> list[ClassificationResult]:
        return list(self.rows.values())

    def excluded_paths(self) -> set[str]:
        return set(self.excluded)

    def clear(self) -> None:
        self.rows.clear()
        self.excluded.clear()
        self.marked_for_delete.clear()
        self._category_counts = {c: 0 for c in self._category_counts}
        self._refresh_filter_display()
        self.tree.delete(*self.tree.get_children())
