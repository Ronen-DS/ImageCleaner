"""Main application window."""

from __future__ import annotations

import queue
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .. import config, report, sorter, trash
from ..classifier import ClassificationResult
from ..worker import ClassificationWorker, WorkerEvent
from .dialogs import CategorySelectionDialog, ConfirmDeleteDialog, ConfirmMovesDialog, ModelDownloadDialog
from .preview_pane import PreviewPane
from .results_view import ResultsView


class MainWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ImageCleaner")
        # Capped at 90% of the real screen size rather than a fixed pixel
        # value, so this doesn't request a window bigger than the screen
        # itself on smaller displays. The old fixed height of 650 left the
        # preview pane too short to show a square image without cropping
        # the bottom off it (see preview_pane.py's dynamic _target_size()).
        width = min(2200, int(self.winfo_screenwidth() * 0.9))
        height = min(950, int(self.winfo_screenheight() * 0.9))
        self.geometry(f"{width}x{height}")

        self.source_folder: Path | None = None
        self.worker: ClassificationWorker | None = None
        self.progress_queue: "queue.Queue[WorkerEvent]" = queue.Queue()
        self.download_dialog: ModelDownloadDialog | None = None

        self._build_widgets()

    # -- layout ---------------------------------------------------------

    def _build_widgets(self) -> None:
        top = ttk.Frame(self)
        top.pack(side="top", fill="x", padx=8, pady=8)

        self.folder_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.folder_var, width=70).pack(side="left", padx=(0, 6))
        ttk.Button(top, text="Browse...", command=self._browse_folder).pack(side="left")

        self.recursive_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Include subfolders", variable=self.recursive_var).pack(
            side="left", padx=12
        )

        self.start_button = ttk.Button(top, text="Start", command=self._start_processing)
        self.start_button.pack(side="left", padx=6)
        self.cancel_button = ttk.Button(
            top, text="Cancel", command=self._cancel_processing, state="disabled"
        )
        self.cancel_button.pack(side="left")

        status_frame = ttk.Frame(self)
        status_frame.pack(side="top", fill="x", padx=8)
        self.status_var = tk.StringVar(value="Choose a folder to begin.")
        ttk.Label(status_frame, textvariable=self.status_var).pack(side="left")

        self.progress = ttk.Progressbar(self, mode="determinate")
        self.progress.pack(side="top", fill="x", padx=8, pady=(0, 8))

        middle = ttk.PanedWindow(self, orient="horizontal")
        middle.pack(side="top", fill="both", expand=True, padx=8, pady=(0, 8))

        self.results_view = ResultsView(middle, on_select=self._on_row_selected)
        middle.add(self.results_view, weight=3)

        self.preview_pane = PreviewPane(middle)
        middle.add(self.preview_pane, weight=1)

        bottom = ttk.Frame(self)
        bottom.pack(side="top", fill="x", padx=8, pady=(0, 8))

        ttk.Button(bottom, text="Export Report...", command=self._export_report).pack(
            side="right", padx=4
        )
        ttk.Button(bottom, text="Undo Last Move", command=self._undo_last_move).pack(
            side="right", padx=4
        )
        ttk.Button(bottom, text="Apply Moves...", command=self._apply_moves).pack(
            side="right", padx=4
        )
        ttk.Button(bottom, text="Delete Selected...", command=self._delete_selected).pack(
            side="right", padx=4
        )

    # -- actions ----------------------------------------------------------

    def _browse_folder(self) -> None:
        folder = filedialog.askdirectory()
        if folder:
            self.folder_var.set(folder)

    def _start_processing(self) -> None:
        folder_str = self.folder_var.get().strip()
        if not folder_str:
            messagebox.showwarning("ImageCleaner", "Choose a folder first.")
            return

        folder = Path(folder_str)
        if not folder.is_dir():
            messagebox.showerror("ImageCleaner", "That folder doesn't exist.")
            return

        category_dialog = CategorySelectionDialog(self)
        self.wait_window(category_dialog)
        if category_dialog.result is None:
            return
        selected_categories = category_dialog.result

        self.source_folder = folder
        results_path = config.results_path_for(folder)
        # Always start completely fresh: no per-folder resume, no
        # content-hash cache reuse. Every run re-classifies every image from
        # scratch under whatever the current CATEGORY_PROMPTS/thresholds are.
        results_path.unlink(missing_ok=True)
        resume = False
        use_cache = False

        self.results_view.clear()
        self.results_view.set_visible_categories(selected_categories)
        self.preview_pane.reset()
        self.progress.configure(value=0, maximum=100)
        self.start_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")

        self.progress_queue = queue.Queue()
        self.worker = ClassificationWorker(
            source_folder=folder,
            recursive=self.recursive_var.get(),
            progress_queue=self.progress_queue,
            results_path=results_path,
            resume=resume,
            use_cache=use_cache,
        )
        self.worker.start()
        self.after(150, self._poll_queue)

    def _cancel_processing(self) -> None:
        if self.worker:
            self.worker.cancel()

    def _poll_queue(self) -> None:
        try:
            while True:
                event = self.progress_queue.get_nowait()
                self._handle_event(event)
        except queue.Empty:
            pass

        if self.worker and self.worker.is_alive():
            self.after(150, self._poll_queue)

    def _handle_event(self, event: WorkerEvent) -> None:
        if event.kind == "model_progress":
            if self.download_dialog is None:
                self.download_dialog = ModelDownloadDialog(self)
            self.download_dialog.set_status(event.data["message"])

        elif event.kind == "status":
            if self.download_dialog is not None:
                self.download_dialog.destroy()
                self.download_dialog = None

            message = event.data.get("message", "")
            total = event.data.get("total")
            index = event.data.get("index")
            if total:
                self.progress.configure(maximum=total, value=index or 0)
            eta = event.data.get("eta_seconds")
            if eta:
                message = f"{message}  (est. {int(eta // 60)}m {int(eta % 60)}s left)"
            self.status_var.set(message)

        elif event.kind == "result":
            row: ClassificationResult = event.data["row"]
            self.results_view.add_row(row)

        elif event.kind == "error":
            messagebox.showerror("ImageCleaner", event.data.get("message", "Unknown error"))
            self._reset_buttons()

        elif event.kind == "done":
            self.status_var.set("Done.")
            self._reset_buttons()

        elif event.kind == "cancelled":
            self.status_var.set("Cancelled.")
            self._reset_buttons()

    def _reset_buttons(self) -> None:
        self.start_button.configure(state="normal")
        self.cancel_button.configure(state="disabled")
        if self.download_dialog is not None:
            self.download_dialog.destroy()
            self.download_dialog = None

    def _on_row_selected(self, row: ClassificationResult) -> None:
        self.preview_pane.show(row.path)

    def _apply_moves(self) -> None:
        if not self.source_folder:
            return

        rows = self.results_view.visible_rows()
        if not rows:
            messagebox.showinfo("ImageCleaner", "Nothing to move yet.")
            return

        plan = sorter.build_move_plan(
            rows, self.source_folder, excluded_paths=self.results_view.excluded_paths()
        )
        if not plan:
            messagebox.showinfo("ImageCleaner", "No files selected to move.")
            return

        dialog = ConfirmMovesDialog(self, plan)
        self.wait_window(dialog)
        if not dialog.result:
            return

        journal_path = config.move_journal_path_for(self.source_folder)
        sorter.apply_moves(plan, journal_path)
        messagebox.showinfo("ImageCleaner", f"Moved {len(plan)} file(s).")

    def _delete_selected(self) -> None:
        rows = self.results_view.rows_marked_for_delete()
        if not rows:
            messagebox.showinfo(
                "ImageCleaner",
                "No images marked for deletion. Check the Delete column (or use Select All) "
                "to choose which to delete.",
            )
            return

        dialog = ConfirmDeleteDialog(self, rows)
        self.wait_window(dialog)
        if not dialog.result:
            return

        paths = [row.path for row in rows]
        trash.send_to_recycle_bin(paths)
        # Verify against the filesystem rather than trusting the API's
        # coarse success flag alone - a locked/in-use file can be silently
        # skipped by Windows without aborting the rest of the batch.
        deleted_paths = {p for p in paths if not Path(p).exists()}
        still_there = len(paths) - len(deleted_paths)
        self.results_view.remove_rows(deleted_paths)

        if still_there:
            messagebox.showwarning(
                "ImageCleaner",
                f"Sent {len(deleted_paths)} file(s) to the Recycle Bin. {still_there} "
                "could not be deleted (in use, missing, or the operation was cancelled).",
            )
        else:
            messagebox.showinfo("ImageCleaner", f"Sent {len(deleted_paths)} file(s) to the Recycle Bin.")

    def _undo_last_move(self) -> None:
        if not self.source_folder:
            messagebox.showinfo("ImageCleaner", "Nothing to undo.")
            return
        journal_path = config.move_journal_path_for(self.source_folder)
        restored = sorter.undo_moves(journal_path)
        if restored:
            messagebox.showinfo("ImageCleaner", f"Restored {restored} file(s).")
        else:
            messagebox.showinfo("ImageCleaner", "Nothing to undo.")

    def _export_report(self) -> None:
        rows = self.results_view.visible_rows()
        if not rows:
            messagebox.showinfo("ImageCleaner", "Nothing to export yet.")
            return

        path_str = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv"), ("JSON", "*.json")],
        )
        if not path_str:
            return

        path = Path(path_str)
        if path.suffix.lower() == ".json":
            report.export_json(rows, path)
        else:
            report.export_csv(rows, path)
        messagebox.showinfo("ImageCleaner", f"Report saved to {path}")
