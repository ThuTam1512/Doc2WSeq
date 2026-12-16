from __future__ import annotations

import csv
import io
import json
import os
import platform
import subprocess
import time
import unicodedata
import webbrowser
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from typing import Dict, List

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from ..core.application import (
    DEFAULT_INPUT_DIR,
    DEFAULT_OUTPUT_DIR,
    PipelineConfig,
    run_pipeline_from_paths,
)
from ..io.sequence_writer import SequenceWriter
from ..pipeline.pipeline import PipelineResult
from ..vectorization.idf_formula import IDFFormula
from ..vectorization.tf_formula import TFFormula
from ..utils.selection import top_k_from_mapping


class SequencerTkApp:

    TF_FORMULAS = [
        TFFormula.TERM_FREQUENCY,
    ]

    IDF_FORMULAS = [
        IDFFormula.IDF_SMOOTH,
    ]

    def __init__(self, root: tk.Tk | None = None) -> None:
        """Initializes the Tkinter application with UI components."""
        self.root = root or tk.Tk()
        self.root.title("Doc2WSeq - Documents to Weighted Sequences")
        self.root.geometry("1200x750")
        self.root.minsize(900, 600)
        
        self.colors = {
            "primary": "#0066CC",
            "primary_dark": "#004C99",
            "primary_light": "#E6F2FF",
            "accent": "#00A3E0",
            "success": "#28A745",
            "warning": "#FFC107",
            "danger": "#DC3545",
            "bg": "#FFFFFF",
            "bg_secondary": "#F8F9FA",
            "bg_tertiary": "#E9ECEF",
            "text": "#212529",
            "text_secondary": "#6C757D",
            "border": "#DEE2E6",
            "hover": "#0052A3",
        }

        self.style = ttk.Style()
        self.style.theme_use("clam")

        # Runtime helpers
        self._log_buffer: str = ""
        self._run_started_at: float | None = None
        self._timing_started: bool = False
        self._timing_start_at: float | None = None
        self._timing_end_at: float | None = None
        self._last_run_stats: Dict[str, float | None] = {}
        self._status_timer_job: str | None = None
        self._status_start_time: float | None = None
        
        self.style.configure(
            "Primary.TButton",
            font=("Segoe UI", 11, "bold"),
            background=self.colors["primary"],
            foreground="white",
            borderwidth=0,
            focuscolor="none",
            padding=(20, 12),
        )
        self.style.map(
            "Primary.TButton",
            background=[("active", self.colors["hover"]), ("disabled", self.colors["text_secondary"])],
        )
        
        self.style.configure(
            "Secondary.TButton",
            font=("Segoe UI", 10),
            background=self.colors["bg_tertiary"],
            foreground=self.colors["text"],
            borderwidth=1,
            relief="solid",
            padding=(15, 8),
        )
        
        self.style.configure(
            "Card.TFrame",
            background=self.colors["bg"],
            borderwidth=1,
            relief="solid",
        )
        
        self.style.configure(
            "Title.TLabel",
            font=("Segoe UI", 16, "bold"),
            foreground=self.colors["primary"],
            background=self.colors["bg"],
        )
        self.style.configure(
            "Subtitle.TLabel",
            font=("Segoe UI", 11),
            foreground=self.colors["text_secondary"],
            background=self.colors["bg"],
        )
        self.style.configure(
            "SectionTitle.TLabel",
            font=("Segoe UI", 12, "bold"),
            foreground=self.colors["text"],
            background=self.colors["bg"],
        )
        self.style.configure(
            "Info.TLabel",
            font=("Segoe UI", 9, "italic"),
            foreground=self.colors["text_secondary"],
            background=self.colors["bg_secondary"],
        )
        
        self.style.configure(
            "TNotebook",
            background=self.colors["bg_secondary"],
            borderwidth=0,
        )
        self.style.configure(
            "TNotebook.Tab",
            padding=[20, 12],
            font=("Segoe UI", 10, "bold"),
            background=self.colors["bg_tertiary"],
            foreground=self.colors["text"],
        )
        self.style.map(
            "TNotebook.Tab",
            background=[("selected", self.colors["bg"]), ("active", self.colors["primary_light"])],
            foreground=[("selected", self.colors["primary"])],
            expand=[("selected", [1, 1, 1, 0])],
        )
        
        # Treeview style
        self.style.configure(
            "Treeview",
            background=self.colors["bg"],
            foreground=self.colors["text"],
            fieldbackground=self.colors["bg"],
            borderwidth=1,
            relief="solid",
        )
        self.style.configure(
            "Treeview.Heading",
            font=("Segoe UI", 10, "bold"),
            background=self.colors["primary_light"],
            foreground=self.colors["primary_dark"],
            borderwidth=1,
            relief="flat",
        )
        self.style.map(
            "Treeview",
            background=[("selected", self.colors["primary_light"])],
            foreground=[("selected", self.colors["primary_dark"])],
        )

        self.executor = ThreadPoolExecutor(max_workers=1)
        self._last_outputs: Dict[str, str] | None = None
        self._last_result: PipelineResult | None = None
        self._min_tfidf_threshold: float = 0.0
        self.vocab_tree: ttk.Treeview | None = None
        self.docs_tree: ttk.Treeview | None = None
        self.formulas_tree: ttk.Treeview | None = None
        self.doc_detail_text: ScrolledText | None = None
        self.doc_detail_view_var: tk.StringVar | None = None
        self._selected_doc_idx: int | None = None
        self._documents_json_cache: list[dict[str, object]] = []
        self.results_notebook: ttk.Notebook | None = None
        self.tf_formula_display: ttk.Label | None = None
        self.idf_formula_display: ttk.Label | None = None
        self.log_text: ScrolledText | None = None
        self.summary_text: ScrolledText | None = None
        self.save_tfidf_button: tk.Button | None = None

        self._formulas_full_data = []
        self._formulas_page = 0
        self._formulas_page_size = 10
        self.formulas_search_var = None
        self.formulas_page_var = None
        self.formulas_prev_button = None
        self.formulas_next_button = None

        self._vocab_full_data = []
        self._vocab_page = 0
        self._vocab_page_size = 10
        self.vocab_search_var = None
        self.vocab_page_var = None
        self.vocab_prev_button = None
        self.vocab_next_button = None

        self._docs_full_data = []
        self._docs_page = 0
        self._docs_page_size = 10
        self.docs_search_var = None
        self.docs_page_var = None
        self.docs_prev_button = None
        self.docs_next_button = None

        self._build_variables()
        self._build_layout()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # UI construction
    def _build_variables(self) -> None:
        """Initializes Tkinter variables for UI state."""
        self.remove_stop_words_var = tk.BooleanVar(value=True)
        self.use_lemmatization_var = tk.BooleanVar(value=True)
        self.lemma_method_var = tk.StringVar(value="lemminflect")
        
        self.stopword_source_var = tk.StringVar(value="custom")

        self.status_var = tk.StringVar(value="Ready.")
        self.spacy_model_var = tk.StringVar(value="en_core_web_sm")
        
        # Export options
        self.export_format_var = tk.StringVar(value=".csv")
        self.export_token_type_var = tk.StringVar(value="Token Name")
        self.export_tfidf_mode_var = tk.StringVar(value="Raw TF-IDF")
        self.export_scope_var = tk.StringVar(value="Selected documents")
        self.export_keep_repetitions_var = tk.BooleanVar(value=True)

        # Performance displays
        self.calculation_time_var = tk.StringVar(value="0.00s")
        self.output_path_var = tk.StringVar(value=str(DEFAULT_OUTPUT_DIR))
        self.system_status_var = tk.StringVar(value="Idle (0s)")

        # Input/Output paths
        self.input_path_var = tk.StringVar(value=str(DEFAULT_INPUT_DIR))
        self.output_dir_var = tk.StringVar(value=str(DEFAULT_OUTPUT_DIR))

    def _build_layout(self) -> None:
        """Constructs the main UI layout with input/output panels and tabs."""
        self.root.configure(bg=self.colors["bg_secondary"])
        self.root.geometry("1000x620")
        self.root.minsize(820, 520)

        # Title bar
        title_bar = tk.Frame(self.root, bg=self.colors["bg"], pady=14)
        title_bar.pack(fill="x", side="top")
        tk.Label(
            title_bar,
            text="Doc2WSeq - Documents to Weighted Sequences",
            font=("Segoe UI", 18, "bold"),
            fg=self.colors["text"],
            bg=self.colors["bg"]
        ).pack()

        # Main content
        main = tk.Frame(self.root, bg=self.colors["bg_secondary"], padx=12, pady=12)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=0, minsize=420)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        # LEFT PANEL
        left = tk.Frame(main, bg=self.colors["bg"], bd=1, relief="solid", padx=16, pady=14)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        # Input path
        tk.Label(left, text="SELECT INPUT FOLDER", font=("Segoe UI", 11, "bold"), fg=self.colors["text"], bg=self.colors["bg"], anchor="w").pack(fill="x", pady=(0,6))
        in_row = tk.Frame(left, bg=self.colors["bg"])
        in_row.pack(fill="x", pady=(0,10))
        tk.Entry(in_row, textvariable=self.input_path_var, font=("Segoe UI", 10), relief="solid", bd=1).pack(side="left", fill="x", expand=True, ipady=6)
        tk.Button(in_row, text="BROWSE", font=("Segoe UI", 10, "bold"), bg=self.colors["bg_tertiary"], fg=self.colors["text"], relief="flat", padx=16, pady=6, command=self._choose_input_folder).pack(side="left", padx=(8,0))

        # Output path
        tk.Label(left, text="SELECT OUTPUT FOLDER", font=("Segoe UI", 11, "bold"), fg=self.colors["text"], bg=self.colors["bg"], anchor="w").pack(fill="x", pady=(4,6))
        out_row = tk.Frame(left, bg=self.colors["bg"])
        out_row.pack(fill="x", pady=(0,10))
        tk.Entry(out_row, textvariable=self.output_dir_var, font=("Segoe UI", 10), relief="solid", bd=1).pack(side="left", fill="x", expand=True, ipady=6)
        tk.Button(out_row, text="BROWSE", font=("Segoe UI", 10, "bold"), bg=self.colors["bg_tertiary"], fg=self.colors["text"], relief="flat", padx=16, pady=6, command=self._choose_output_dir).pack(side="left", padx=(8,0))

        # Run button
        self.run_button = tk.Button(left, text="RUN PIPELINE", font=("Segoe UI", 14, "bold"), bg=self.colors["primary"], fg="white", relief="flat", pady=12, command=self._on_run_clicked)
        self.run_button.pack(fill="x", pady=(6, 16))

        # Performance rows
        perf_frame = tk.Frame(left, bg=self.colors["bg"])
        perf_frame.pack(fill="x", pady=(4,6))

        tk.Label(perf_frame, text="CALCULATION TIME", font=("Segoe UI", 10, "bold"), fg=self.colors["text"], bg=self.colors["bg"], anchor="w").pack(fill="x")
        tk.Label(perf_frame, textvariable=self.calculation_time_var, font=("Segoe UI", 20, "bold"), fg=self.colors["text"], bg=self.colors["bg_secondary"], bd=1, relief="flat").pack(fill="x", pady=(4,8))

        tk.Label(perf_frame, text="SYSTEM STATUS", font=("Segoe UI", 10, "bold"), fg=self.colors["text"], bg=self.colors["bg"], anchor="w").pack(fill="x")
        tk.Label(perf_frame, textvariable=self.system_status_var, font=("Segoe UI", 12), fg=self.colors["text"], bg=self.colors["bg_secondary"], bd=1, relief="flat").pack(fill="x", pady=(4,10))

        # RIGHT PANEL
        right = tk.Frame(main, bg=self.colors["bg"], bd=1, relief="solid", padx=12, pady=12)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)

        # Results notebook (tabs)
        self.results_notebook = ttk.Notebook(right)
        self.results_notebook.grid(row=0, column=0, sticky="nsew")

        # Build only the tabs requested (remove Summary/Calculator/Vocabulary)
        self._build_log_tab()
        self._build_documents_tab()

        # Right-side actions (moved here to avoid left panel overflow on small windows)
        actions = tk.Frame(right, bg=self.colors["bg"], pady=10)
        actions.grid(row=1, column=0, sticky="ew")
        actions.columnconfigure(0, weight=0)
        actions.columnconfigure(1, weight=0)
        actions.columnconfigure(2, weight=0)
        actions.columnconfigure(3, weight=1)

        tk.Label(actions, text="SAVE OPTIONS", font=("Segoe UI", 11, "bold"), fg=self.colors["text"], bg=self.colors["bg"], anchor="w").grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 6))

        # Horizontal Save Options layout
        options_row = tk.Frame(actions, bg=self.colors["bg"])
        options_row.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(0, 4))
        options_row.columnconfigure(0, weight=0)
        options_row.columnconfigure(1, weight=1)
        options_row.columnconfigure(2, weight=0)
        options_row.columnconfigure(3, weight=1)
        options_row.columnconfigure(4, weight=0)
        options_row.columnconfigure(5, weight=1)

        tk.Label(options_row, text="File:", font=("Segoe UI", 9, "bold"), fg=self.colors["text"], bg=self.colors["bg"], anchor="w").grid(row=0, column=0, sticky="w")
        ttk.Combobox(
            options_row,
            textvariable=self.export_format_var,
            values=[".csv", ".txt", ".json"],
            state="readonly",
            width=10,
        ).grid(row=0, column=1, sticky="w", padx=(6, 16))

        tk.Label(options_row, text="Token:", font=("Segoe UI", 9, "bold"), fg=self.colors["text"], bg=self.colors["bg"], anchor="w").grid(row=0, column=2, sticky="w")
        ttk.Combobox(
            options_row,
            textvariable=self.export_token_type_var,
            values=["Token Name", "Token ID", "Token ID + Name"],
            state="readonly",
            width=16,
        ).grid(row=0, column=3, sticky="w", padx=(6, 16))

        tk.Label(options_row, text="Weights:", font=("Segoe UI", 9, "bold"), fg=self.colors["text"], bg=self.colors["bg"], anchor="w").grid(row=0, column=4, sticky="w")
        ttk.Combobox(
            options_row,
            textvariable=self.export_tfidf_mode_var,
            values=["Raw TF-IDF", "L2-normalized TF-IDF"],
            state="readonly",
            width=22,
        ).grid(row=0, column=5, sticky="w", padx=(6, 16))

        tk.Label(options_row, text="Export:", font=("Segoe UI", 9, "bold"), fg=self.colors["text"], bg=self.colors["bg"], anchor="w").grid(row=0, column=6, sticky="w")
        ttk.Combobox(
            options_row,
            textvariable=self.export_scope_var,
            values=["Selected documents", "All documents"],
            state="readonly",
            width=18,
        ).grid(row=0, column=7, sticky="w", padx=(6, 0))

        extra_row = tk.Frame(actions, bg=self.colors["bg"])
        extra_row.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(2, 0))
        tk.Checkbutton(
            extra_row,
            text="Keep repetitions (preserve all token occurrences, 6 decimals)",
            variable=self.export_keep_repetitions_var,
            font=("Segoe UI", 9),
            fg=self.colors["text"],
            bg=self.colors["bg"],
            activebackground=self.colors["bg"],
        ).grid(row=0, column=0, sticky="w")

        buttons = tk.Frame(actions, bg=self.colors["bg"])
        buttons.grid(row=3, column=0, columnspan=4, sticky="ew", pady=(8, 0))
        buttons.columnconfigure(0, weight=1)
        buttons.columnconfigure(1, weight=1)

        self.save_tfidf_btn = tk.Button(buttons, text="SAVE TF-IDF SEQUENCES", font=("Segoe UI", 10, "bold"), bg=self.colors["bg"], fg=self.colors["text"], relief="solid", bd=1, pady=8, command=self._on_save_tfidf_sequences, state="disabled")
        self.save_tfidf_btn.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.open_output_button = tk.Button(buttons, text="OPEN OUTPUT FOLDER", font=("Segoe UI", 10, "bold"), bg=self.colors["bg"], fg=self.colors["text"], relief="solid", bd=1, pady=8, command=self._open_output_folder, state="disabled")
        self.open_output_button.grid(row=0, column=1, sticky="ew", padx=(6, 0))


    def _export_token_tfidf(self) -> None:
        """Exports TF-IDF token data to file in selected format."""
        if self._last_result is None:
            messagebox.showwarning("Nothing to export", "Run the pipeline first to generate TF-IDF tokens.")
            return

        format_choice = (self.export_format_var.get() or "txt").lower()
        token_choice = self.export_token_type_var.get() or "name"
        default_extension = f".{format_choice}"

        # Order the filetypes so the chosen format is first in the Save As dialog
        type_map = {
            "txt": ("Text files", "*.txt"),
            "csv": ("CSV files", "*.csv"),
            "json": ("JSON files", "*.json"),
        }
        preferred = type_map.get(format_choice, type_map["txt"])
        filetypes = [preferred] + [v for k, v in type_map.items() if v != preferred]

        initial_dir = self.output_dir_var.get() or str(DEFAULT_OUTPUT_DIR)
        save_path = filedialog.asksaveasfilename(
            defaultextension=default_extension,
            filetypes=filetypes,
            initialdir=initial_dir,
        )
        if not save_path:
            return

        entries = self._gather_tfidf_entries(token_choice)
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        try:
            if format_choice == "csv":
                with target.open("w", encoding="utf-8-sig", newline="") as handle:
                    writer = csv.writer(handle, delimiter=";")
                    writer.writerow(["document", "tokens"])
                    for entry in entries:
                        token_line = " ".join(f"<{token}:{value:.4f}>" for token, value in entry["tokens"])
                        writer.writerow([entry["label"], token_line])
            elif format_choice == "json":
                payload = []
                for entry in entries:
                    payload.append(
                        {
                            "document": entry["label"],
                            "tokens": [
                                {"token": token, "tfidf": round(value, 6)}
                                for token, value in entry["tokens"]
                            ],
                        }
                    )
                with target.open("w", encoding="utf-8") as handle:
                    json.dump(payload, handle, indent=2)
            else:
                with target.open("w", encoding="utf-8") as handle:
                    for entry in entries:
                        token_line = " ".join(f"<{token}:{value:.4f}>" for token, value in entry["tokens"])
                        if not token_line:
                            token_line = "(No tokens with TF-IDF)"
                        handle.write(f"{entry['label']}\t{token_line}\n")
        except Exception as exc:  # pragma: no cover - user file interactions
            messagebox.showerror("Export failed", str(exc))
            return

        self.status_var.set(f"Saved TF-IDF tokens to {target.name}")

    def _gather_tfidf_entries(self, token_format: str) -> list[dict[str, object]]:
        """Collects TF-IDF entries for export based on token format."""
        assert self._last_result is not None
        calculator = self._last_result.tfidf_calculator
        vocabulary = self._last_result.vocabulary
        entries: list[dict[str, object]] = []
        token_id_mode = self._is_token_id_mode(token_format)

        for doc_index, sequence in enumerate(self._last_result.sequences):
            metadata = sequence.metadata if isinstance(sequence.metadata, dict) else {}
            label = metadata.get("filename") or sequence.document_id
            tokens: list[tuple[str, float]] = []
            seen_tokens: set[str] = set()
            for token in sequence.tokens:
                if token in {"<PAD>", "<UNK>"}:
                    continue
                if token in seen_tokens:
                    continue
                seen_tokens.add(token)
                tf_val = calculator.get_tf_by_token(doc_index, token, TFFormula.TERM_FREQUENCY)
                idf_val = calculator.get_idf_by_token(token, IDFFormula.IDF_SMOOTH)
                tfidf_value = tf_val * idf_val
                token_repr = str(vocabulary.get_index(token)) if token_id_mode else token
                tokens.append((token_repr, tfidf_value))
            entries.append({"label": label, "tokens": tokens})
        return entries

    @staticmethod
    def _is_token_id_mode(token_type: str) -> bool:
        """Normalizes token type values from different UI paths."""
        normalized = str(token_type).strip().lower()
        return normalized in {"id", "token id", "token_id"}

    @staticmethod
    def _normalize_token_export_mode(token_type: str) -> str:
        """Normalizes token export mode to 'id', 'both', or 'name'."""
        normalized = str(token_type).strip().lower()
        if normalized in {"id", "token id", "token_id"}:
            return "id"
        if normalized in {"both", "id+name", "token id + name", "token_id_name", "id_name"}:
            return "both"
        return "name"

    @staticmethod
    def _build_tfidf_feature_index(result: "PipelineResult") -> dict[str, int]:
        """Builds an O(1) lookup table from token name to TF-IDF vector column index."""
        return {token: index for index, token in enumerate(result.tfidf_feature_names)}

    @staticmethod
    def _format_token_repr(token: str, token_index: int, token_mode: str) -> str:
        """Formats a token representation for TXT/JSON/CSV exports."""
        if token_mode == "id":
            return str(token_index)
        if token_mode == "both":
            return f"{token_index}|{token}"
        return token

    def _build_log_tab(self) -> None:
        """Builds the execution log tab with styled text display."""
        log_tab = tk.Frame(self.results_notebook, bg=self.colors["bg"])
        self.results_notebook.add(log_tab, text="📋 Execution Log")

        # Info header
        info_frame = tk.Frame(log_tab, bg=self.colors["primary_light"], height=45)
        info_frame.pack(fill="x")
        info_frame.pack_propagate(False)
        
        tk.Label(
            info_frame,
            text="Detailed execution log from the pipeline run",
            font=("Segoe UI", 10, "italic"),
            fg=self.colors["primary_dark"],
            bg=self.colors["primary_light"],
        ).pack(anchor="w", padx=20, pady=12)

        log_container = tk.Frame(log_tab, bg=self.colors["bg"], padx=15, pady=15)
        log_container.pack(fill="both", expand=True)

        self.log_text = ScrolledText(
            log_container,
            state="disabled",
            wrap="word",
            font=("Consolas", 10),
            bg="#FAFAFA",
            fg=self.colors["text"],
            relief="flat",
            borderwidth=1,
            padx=10,
            pady=10,
        )
        self.log_text.pack(fill="both", expand=True)

        self.log_text.tag_configure("banner", font=("Segoe UI", 11, "bold"), foreground=self.colors["primary"], spacing1=10, spacing3=10)
        self.log_text.tag_configure("step", font=("Segoe UI", 10, "bold"), foreground=self.colors["text"], spacing1=5, spacing3=2)
        self.log_text.tag_configure("success", font=("Segoe UI", 10), foreground=self.colors["text"])
        self.log_text.tag_configure("error", font=("Segoe UI", 10, "bold"), foreground=self.colors["danger"])
        self.log_text.tag_configure("meta", font=("Consolas", 9), foreground=self.colors["text_secondary"])
        self.log_text.tag_configure("log", font=("Consolas", 10), foreground=self.colors["text"])
        self.log_text.tag_configure("progress_update", font=("Consolas", 10), foreground=self.colors["text"])

    def _build_summary_tab(self) -> None:
        """Builds the summary tab displaying pipeline statistics."""
        summary_tab = tk.Frame(self.results_notebook, bg=self.colors["bg"])
        self.results_notebook.add(summary_tab, text="Summary")

        # Info header
        info_frame = tk.Frame(summary_tab, bg=self.colors["primary_light"], height=45)
        info_frame.pack(fill="x")
        info_frame.pack_propagate(False)
        
        tk.Label(
            info_frame,
            text="Pipeline execution summary and statistics",
            font=("Segoe UI", 10, "italic"),
            fg=self.colors["primary_dark"],
            bg=self.colors["primary_light"],
        ).pack(anchor="w", padx=20, pady=12)

        # Summary text area with padding
        summary_container = tk.Frame(summary_tab, bg=self.colors["bg"], padx=15, pady=15)
        summary_container.pack(fill="both", expand=True)
        
        self.summary_text = ScrolledText(
            summary_container,
            state="disabled",
            wrap="word",
            font=("Consolas", 9),
            bg=self.colors["bg"],
            fg=self.colors["text"],
            relief="flat",
            borderwidth=1,
        )
        self.summary_text.pack(fill="both", expand=True)

    def _build_formulas_tab(self) -> None:
        """Builds the TF-IDF calculator tab with formula selectors and results table."""
        formulas_tab = tk.Frame(self.results_notebook, bg=self.colors["bg"])
        self.results_notebook.add(formulas_tab, text="📐 TF-IDF Calculator")

        # Info header
        info_frame = tk.Frame(formulas_tab, bg=self.colors["primary_light"], height=60)
        info_frame.pack(fill="x")
        info_frame.pack_propagate(False)
        
        info_container = tk.Frame(info_frame, bg=self.colors["primary_light"])
        info_container.pack(expand=True, fill="both", padx=20, pady=8)
        
        tk.Label(
            info_container,
            text="TF-IDF Formula Calculator - Select formulas and view results",
            font=("Segoe UI", 11, "bold"),
            fg=self.colors["primary_dark"],
            bg=self.colors["primary_light"],
        ).pack(anchor="w")
        
        tk.Label(
            info_container,
            text="Choose TF and IDF formulas to calculate TF-IDF values for each document-term pair",
            font=("Segoe UI", 9, "italic"),
            fg=self.colors["text_secondary"],
            bg=self.colors["primary_light"],
        ).pack(anchor="w", pady=(2, 0))

        # Content container
        content_frame = tk.Frame(formulas_tab, bg=self.colors["bg"], padx=15, pady=15)
        content_frame.pack(fill="both", expand=True)

        # Formula selectors in card
        selector_card = tk.Frame(content_frame, bg=self.colors["bg_tertiary"], padx=20, pady=15)
        selector_card.pack(fill="x", pady=(0, 15))

        # TF Formula selector
        tf_frame = tk.Frame(selector_card, bg=self.colors["bg_tertiary"])
        tf_frame.pack(fill="x", pady=(0, 10))
        
        tk.Label(
            tf_frame,
            text="TF Formula:",
            font=("Segoe UI", 10, "bold"),
            fg=self.colors["text"],
            bg=self.colors["bg_tertiary"],
            width=15,
            anchor="w",
        ).pack(side="left", padx=(0, 10))
        
        self.tf_formula_var = tk.StringVar()
        self.tf_formula_combo = ttk.Combobox(
            tf_frame,
            textvariable=self.tf_formula_var,
            state="readonly",
            width=28,
            font=("Segoe UI", 9),
        )
        
        tf_options = [
            "Term Frequency",
        ]
        self.tf_formula_combo["values"] = tf_options
        self.tf_formula_combo.current(0)
        self.tf_formula_combo.pack(side="left", padx=(0, 10))
        self.tf_formula_combo.bind("<<ComboboxSelected>>", self._on_formula_changed)
        
        self.tf_formula_display = tk.Label(
            tf_frame,
            text="f(t,d) / Σf(t',d)",
            font=("Consolas", 9, "italic"),
            fg=self.colors["accent"],
            bg=self.colors["bg_tertiary"],
        )
        self.tf_formula_display.pack(side="left", fill="x", expand=True)

        # IDF Formula selector
        idf_frame = tk.Frame(selector_card, bg=self.colors["bg_tertiary"])
        idf_frame.pack(fill="x", pady=(0, 10))
        
        tk.Label(
            idf_frame,
            text="IDF Formula:",
            font=("Segoe UI", 10, "bold"),
            fg=self.colors["text"],
            bg=self.colors["bg_tertiary"],
            width=15,
            anchor="w",
        ).pack(side="left", padx=(0, 10))
        
        self.idf_formula_var = tk.StringVar()
        self.idf_formula_combo = ttk.Combobox(
            idf_frame,
            textvariable=self.idf_formula_var,
            state="readonly",
            width=28,
            font=("Segoe UI", 9),
        )
        
        idf_options = [
            "IDF Smooth",
        ]
        self.idf_formula_combo["values"] = idf_options
        self.idf_formula_combo.current(0)
        self.idf_formula_combo.pack(side="left", padx=(0, 10))
        self.idf_formula_combo.bind("<<ComboboxSelected>>", self._on_formula_changed)
        
        self.idf_formula_display = tk.Label(
            idf_frame,
            text="log(N / (df + 1)) + 1",
            font=("Consolas", 9, "italic"),
            fg=self.colors["accent"],
            bg=self.colors["bg_tertiary"],
        )
        self.idf_formula_display.pack(side="left", fill="x", expand=True)

        # Document selector
        doc_frame = tk.Frame(selector_card, bg=self.colors["bg_tertiary"])
        doc_frame.pack(fill="x")
        
        tk.Label(
            doc_frame,
            text="Document:",
            font=("Segoe UI", 10, "bold"),
            fg=self.colors["text"],
            bg=self.colors["bg_tertiary"],
            width=15,
            anchor="w",
        ).pack(side="left", padx=(0, 10))
        
        self.formula_doc_var = tk.StringVar()
        self.formula_doc_combo = ttk.Combobox(
            doc_frame,
            textvariable=self.formula_doc_var,
            state="readonly",
            width=50,
            font=("Segoe UI", 9),
        )
        self.formula_doc_combo.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.formula_doc_combo.bind("<<ComboboxSelected>>", self._on_formula_changed)
        
        search_btn = tk.Button(
            doc_frame,
            text="🔍 Search by Term",
            command=self._search_by_term,
            font=("Segoe UI", 9, "bold"),
            bg=self.colors["accent"],
            fg="white",
            activebackground=self.colors["primary"],
            activeforeground="white",
            relief="flat",
            padx=15,
            pady=6,
            cursor="hand2",
        )
        search_btn.pack(side="left")

        # Results table
        results_container = tk.Frame(content_frame, bg=self.colors["bg"])
        results_container.pack(fill="both", expand=True)

        # Search & pagination controls
        controls_frame = tk.Frame(results_container, bg=self.colors["bg"])
        controls_frame.pack(fill="x", pady=(0, 10))
        controls_frame.columnconfigure(1, weight=1)

        tk.Label(
            controls_frame,
            text="Search token:",
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["text"],
            bg=self.colors["bg"],
        ).grid(row=0, column=0, sticky="w")

        self.formulas_search_var = tk.StringVar()
        formulas_search_entry = ttk.Entry(
            controls_frame,
            textvariable=self.formulas_search_var,
            width=30,
            font=("Segoe UI", 9),
        )
        formulas_search_entry.grid(row=0, column=1, sticky="ew", padx=(10, 10))
        formulas_search_entry.bind("<Return>", lambda _event: self._on_formulas_search())

        ttk.Button(
            controls_frame,
            text="Search",
            command=self._on_formulas_search,
            style="Secondary.TButton",
        ).grid(row=0, column=2, sticky="w")

        pagination_frame = tk.Frame(controls_frame, bg=self.colors["bg"])
        pagination_frame.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        pagination_frame.columnconfigure(1, weight=1)

        self.formulas_prev_button = ttk.Button(
            pagination_frame,
            text="◀ Previous",
            command=self._on_formulas_prev_page,
            style="Secondary.TButton",
            width=12,
        )
        self.formulas_prev_button.grid(row=0, column=0, sticky="w")

        self.formulas_page_var = tk.StringVar(value="Page 0/0")
        tk.Label(
            pagination_frame,
            textvariable=self.formulas_page_var,
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["text"],
            bg=self.colors["bg"],
        ).grid(row=0, column=1, sticky="n")

        self.formulas_next_button = ttk.Button(
            pagination_frame,
            text="Next ▶",
            command=self._on_formulas_next_page,
            style="Secondary.TButton",
            width=12,
        )
        self.formulas_next_button.grid(row=0, column=2, sticky="e")

        table_container = tk.Frame(results_container, bg=self.colors["bg"])
        table_container.pack(fill="both", expand=True)
        table_container.columnconfigure(0, weight=1)
        table_container.rowconfigure(0, weight=1)

        self.formulas_tree = ttk.Treeview(
            table_container,
            columns=("term", "term_count", "tf_value", "idf_value", "tfidf_value"),
            show="headings",
            height=20,
        )
        self.formulas_tree.heading("term", text="Term")
        self.formulas_tree.heading("term_count", text="Term Count")
        self.formulas_tree.heading("tf_value", text="TF Value")
        self.formulas_tree.heading("idf_value", text="IDF Value")
        self.formulas_tree.heading("tfidf_value", text="TF-IDF Value")

        self.formulas_tree.column("term", width=200, anchor="w")
        self.formulas_tree.column("term_count", width=100, anchor="center")
        self.formulas_tree.column("tf_value", width=120, anchor="center")
        self.formulas_tree.column("idf_value", width=120, anchor="center")
        self.formulas_tree.column("tfidf_value", width=140, anchor="center")

        formulas_scroll = ttk.Scrollbar(table_container, orient="vertical", command=self.formulas_tree.yview)
        self.formulas_tree.configure(yscrollcommand=formulas_scroll.set)
        self.formulas_tree.grid(row=0, column=0, sticky="nsew")
        formulas_scroll.grid(row=0, column=1, sticky="ns")
        
        # Double-click event for detail view
        self.formulas_tree.bind("<Double-1>", self._on_formula_row_double_click)

    def _build_vocabulary_tab(self) -> None:
        """Builds the vocabulary browser tab with token statistics table."""
        vocabulary_tab = tk.Frame(self.results_notebook, bg=self.colors["bg"])
        self.results_notebook.add(vocabulary_tab, text="Vocabulary")

        # Info header
        info_frame = tk.Frame(vocabulary_tab, bg=self.colors["primary_light"], height=45)
        info_frame.pack(fill="x")
        info_frame.pack_propagate(False)
        
        tk.Label(
            info_frame,
            text="Vocabulary browser - Token ID, frequency, and current TF-IDF scores",
            font=("Segoe UI", 10, "italic"),
            fg=self.colors["primary_dark"],
            bg=self.colors["primary_light"],
        ).pack(anchor="w", padx=20, pady=12)

        # Vocabulary table with padding
        tree_frame = tk.Frame(vocabulary_tab, bg=self.colors["bg"], padx=15, pady=15)
        tree_frame.pack(fill="both", expand=True)

        controls_frame = tk.Frame(tree_frame, bg=self.colors["bg"])
        controls_frame.pack(fill="x", pady=(0, 10))
        controls_frame.columnconfigure(1, weight=1)

        tk.Label(
            controls_frame,
            text="Search token:",
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["text"],
            bg=self.colors["bg"],
        ).grid(row=0, column=0, sticky="w")

        self.vocab_search_var = tk.StringVar()
        vocab_search_entry = ttk.Entry(
            controls_frame,
            textvariable=self.vocab_search_var,
            width=30,
            font=("Segoe UI", 9),
        )
        vocab_search_entry.grid(row=0, column=1, sticky="ew", padx=(10, 10))
        vocab_search_entry.bind("<Return>", lambda _event: self._on_vocab_search())

        ttk.Button(
            controls_frame,
            text="Search",
            command=self._on_vocab_search,
            style="Secondary.TButton",
        ).grid(row=0, column=2, sticky="w")

        pagination_frame = tk.Frame(controls_frame, bg=self.colors["bg"])
        pagination_frame.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        pagination_frame.columnconfigure(1, weight=1)

        self.vocab_prev_button = ttk.Button(
            pagination_frame,
            text="◀ Previous",
            command=self._on_vocab_prev_page,
            style="Secondary.TButton",
            width=12,
        )
        self.vocab_prev_button.grid(row=0, column=0, sticky="w")

        self.vocab_page_var = tk.StringVar(value="Page 0/0")
        tk.Label(
            pagination_frame,
            textvariable=self.vocab_page_var,
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["text"],
            bg=self.colors["bg"],
        ).grid(row=0, column=1, sticky="n")

        self.vocab_next_button = ttk.Button(
            pagination_frame,
            text="Next ▶",
            command=self._on_vocab_next_page,
            style="Secondary.TButton",
            width=12,
        )
        self.vocab_next_button.grid(row=0, column=2, sticky="e")

        table_container = tk.Frame(tree_frame, bg=self.colors["bg"])
        table_container.pack(fill="both", expand=True)
        table_container.columnconfigure(0, weight=1)
        table_container.rowconfigure(0, weight=1)

        self.vocab_tree = ttk.Treeview(
            table_container,
            columns=("rank", "token_id", "token", "doc_freq", "total_count", "avg_tfidf"),
            show="headings",
            height=15,
        )
        self.vocab_tree.heading("rank", text="#")
        self.vocab_tree.heading("token_id", text="Token ID")
        self.vocab_tree.heading("token", text="Token")
        self.vocab_tree.heading("doc_freq", text="Doc Frequency")
        self.vocab_tree.heading("total_count", text="Total Count")
        self.vocab_tree.heading("avg_tfidf", text="Current TF-IDF")

        self.vocab_tree.column("rank", width=50, anchor="center")
        self.vocab_tree.column("token_id", width=100, anchor="center")
        self.vocab_tree.column("token", width=250, anchor="w")
        self.vocab_tree.column("doc_freq", width=140, anchor="center")
        self.vocab_tree.column("total_count", width=140, anchor="center")
        self.vocab_tree.column("avg_tfidf", width=140, anchor="center")

        vocab_scroll = ttk.Scrollbar(table_container, orient="vertical", command=self.vocab_tree.yview)
        self.vocab_tree.configure(yscrollcommand=vocab_scroll.set)
        self.vocab_tree.grid(row=0, column=0, sticky="nsew")
        vocab_scroll.grid(row=0, column=1, sticky="ns")

    def _build_documents_tab(self) -> None:
        """Builds the documents tab with list view and detail panel."""
        documents_tab = tk.Frame(self.results_notebook, bg=self.colors["bg"])
        self.results_notebook.add(documents_tab, text="📄 Documents")

        # Info header
        info_frame = tk.Frame(documents_tab, bg=self.colors["primary_light"], height=45)
        info_frame.pack(fill="x")
        info_frame.pack_propagate(False)
        
        tk.Label(
            info_frame,
            text="Document list (10 items per page; select a row to preview details)",
            font=("Segoe UI", 10, "italic"),
            fg=self.colors["primary_dark"],
            bg=self.colors["primary_light"],
        ).pack(anchor="w", padx=20, pady=12)

        # Split view: list (left) + details (right)
        split_container = tk.Frame(documents_tab, bg=self.colors["bg"], padx=15, pady=15)
        split_container.pack(fill="both", expand=True)
        split_container.columnconfigure(0, weight=1)
        split_container.columnconfigure(1, weight=2)
        split_container.rowconfigure(1, weight=1)

        controls_frame = tk.Frame(split_container, bg=self.colors["bg"])
        controls_frame.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        controls_frame.columnconfigure(1, weight=1)

        tk.Label(
            controls_frame,
            text="Search document:",
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["text"],
            bg=self.colors["bg"],
        ).grid(row=0, column=0, sticky="w")

        self.docs_search_var = tk.StringVar()
        docs_search_entry = ttk.Entry(
            controls_frame,
            textvariable=self.docs_search_var,
            width=30,
            font=("Segoe UI", 9),
        )
        docs_search_entry.grid(row=0, column=1, sticky="ew", padx=(10, 10))
        docs_search_entry.bind("<Return>", lambda _event: self._on_docs_search())

        ttk.Button(
            controls_frame,
            text="Search",
            command=self._on_docs_search,
            style="Secondary.TButton",
        ).grid(row=0, column=2, sticky="w")

        # Quick legend to clarify the counts users see in the grid
        legend = tk.Label(
            controls_frame,
            text="Original = raw tokens · Filtered = tokens after cleaning, lemmatization, and stopword removal",
            font=("Segoe UI", 8, "italic"),
            fg=self.colors["text_secondary"],
            bg=self.colors["bg"],
        )
        legend.grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))

        pagination_frame = tk.Frame(controls_frame, bg=self.colors["bg"])
        pagination_frame.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        pagination_frame.columnconfigure(1, weight=1)

        self.docs_prev_button = ttk.Button(
            pagination_frame,
            text="◀ Previous",
            command=self._on_docs_prev_page,
            style="Secondary.TButton",
            width=12,
        )
        self.docs_prev_button.grid(row=0, column=0, sticky="w")

        self.docs_page_var = tk.StringVar(value="Page 0/0")
        tk.Label(
            pagination_frame,
            textvariable=self.docs_page_var,
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["text"],
            bg=self.colors["bg"],
        ).grid(row=0, column=1, sticky="n")

        self.docs_next_button = ttk.Button(
            pagination_frame,
            text="Next ▶",
            command=self._on_docs_next_page,
            style="Secondary.TButton",
            width=12,
        )
        self.docs_next_button.grid(row=0, column=2, sticky="e")

        # Left: document list
        table_container = tk.Frame(split_container, bg=self.colors["bg"])
        table_container.grid(row=1, column=0, sticky="nsew", padx=(0, 10))
        table_container.columnconfigure(0, weight=1)
        table_container.rowconfigure(0, weight=1)

        self.docs_tree = ttk.Treeview(
            table_container,
            columns=("document", "original_tokens", "filtered_tokens"),
            show="headings",
            height=20,
            selectmode="extended",
        )
        self.docs_tree.heading("document", text="Document")
        self.docs_tree.heading("original_tokens", text="Original Tokens")
        self.docs_tree.heading("filtered_tokens", text="Filtered Tokens")

        self.docs_tree.column("document", width=220, anchor="w")
        self.docs_tree.column("original_tokens", width=130, anchor="center")
        self.docs_tree.column("filtered_tokens", width=130, anchor="center")

        docs_scroll = ttk.Scrollbar(table_container, orient="vertical", command=self.docs_tree.yview)
        self.docs_tree.configure(yscrollcommand=docs_scroll.set)
        self.docs_tree.grid(row=0, column=0, sticky="nsew")
        docs_scroll.grid(row=0, column=1, sticky="ns")

        # Selection updates the detail panel; double-click disabled to prevent popups
        self.docs_tree.bind("<<TreeviewSelect>>", self._on_document_selected)

        # Right: detail view (clean, single pane)
        detail_container = tk.Frame(split_container, bg=self.colors["bg"])
        detail_container.grid(row=1, column=1, sticky="nsew")
        detail_container.columnconfigure(0, weight=1)
        detail_container.rowconfigure(1, weight=1)

        header = tk.Frame(detail_container, bg=self.colors["bg"], pady=4)
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(2, weight=1)

        tk.Label(
            header,
            text="View:",
            font=("Segoe UI", 9, "bold"),
            fg=self.colors["text"],
            bg=self.colors["bg"],
        ).grid(row=0, column=0, sticky="w")

        self.doc_detail_view_var = tk.StringVar(value="Original")
        view_combo = ttk.Combobox(
            header,
            textvariable=self.doc_detail_view_var,
            state="readonly",
            width=22,
            values=[
                "Original",
                "Preprocessed",
                "After lemma",
                "After stopword",
                "TokenID string",
                "TF-IDF (Raw)",
                "TF-IDF (L2-normalized)",
            ],
        )
        view_combo.grid(row=0, column=1, sticky="w", padx=(8, 10))
        view_combo.bind("<<ComboboxSelected>>", lambda _e: self._update_document_detail_text())

        self.doc_detail_title_var = tk.StringVar(value="Select a document")
        tk.Label(
            header,
            textvariable=self.doc_detail_title_var,
            font=("Segoe UI", 9),
            fg=self.colors["text_secondary"],
            bg=self.colors["bg"],
            anchor="w",
        ).grid(row=0, column=2, sticky="ew")

        self.doc_detail_text = ScrolledText(
            detail_container,
            state="disabled",
            wrap="word",
            font=("Consolas", 9),
            bg=self.colors["bg"],
            fg=self.colors["text"],
            relief="solid",
            borderwidth=1,
            padx=8,
            pady=8,
        )
        self.doc_detail_text.grid(row=1, column=0, sticky="nsew")

        footer_hint = tk.Label(
            split_container,
            text="Select a document to see its raw text, preprocessing, and tokenization snapshots.",
            font=("Segoe UI", 9),
            fg=self.colors["text_secondary"],
            bg=self.colors["bg"],
            anchor="w",
        )
        footer_hint.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(12, 0))

    def _on_document_selected(self, _event=None) -> None:  # type: ignore[no-untyped-def]
        """Handles document selection in the tree view."""
        if self.docs_tree is None:
            return
        selection = self.docs_tree.selection()
        if not selection:
            return
        item_id = selection[0]
        try:
            doc_idx = int(item_id)
        except ValueError:
            doc_idx = self.docs_tree.index(item_id)
        self._selected_doc_idx = doc_idx
        self._update_document_detail_text()

    def _update_document_detail_text(self) -> None:
        """Updates the document detail text area based on selected view."""
        if self.doc_detail_text is None:
            return
        if self._selected_doc_idx is None:
            self._set_text(self.doc_detail_text, "")
            if hasattr(self, "doc_detail_title_var"):
                self.doc_detail_title_var.set("Select a document")
            return

        doc_idx = self._selected_doc_idx
        details = self._get_document_detail_payload(doc_idx)
        if not details:
            self._set_text(self.doc_detail_text, "")
            if hasattr(self, "doc_detail_title_var"):
                self.doc_detail_title_var.set("Select a document")
            return

        if hasattr(self, "doc_detail_title_var"):
            self.doc_detail_title_var.set(str(details.get("document", f"Document #{doc_idx + 1}")))

        view = (self.doc_detail_view_var.get() if self.doc_detail_view_var is not None else "Original")

        if view == "Original":
            content = str(details.get("original_text", "") or "")
        elif view == "Preprocessed":
            content = str(details.get("preprocessed_text", "") or "")
        elif view == "After lemma":
            content = str(details.get("after_lemma", "") or "")
        elif view == "After stopword":
            content = str(details.get("after_stopword", "") or "")
        elif view == "TokenID string":
            content = str(details.get("token_id_string", "") or "")
        else:  # TF-IDF
            tfidf_items = details.get("tfidf", [])
            lines: list[str] = []
            seen_token_ids = set()
            value_key = "tfidf_l2" if view == "TF-IDF (L2-normalized)" else "tfidf"
            if isinstance(tfidf_items, list):
                for item in tfidf_items:
                    if not isinstance(item, dict):
                        continue
                    token = item.get("token")
                    token_id = item.get("token_id")
                    tfidf_val = item.get(value_key)
                    if tfidf_val is None and value_key == "tfidf_l2":
                        tfidf_val = self._get_l2_value(doc_idx, token)
                    if token is None or token_id is None or tfidf_val is None:
                        continue
                    if token_id in seen_token_ids:
                        continue
                    seen_token_ids.add(token_id)
                    lines.append(f"<{token} - {token_id} : {tfidf_val}>")
            content = "\n".join(lines) if lines else "(No TF-IDF entries)"

        self._set_text(self.doc_detail_text, content)

    def _get_l2_value(self, doc_idx: int, token: object) -> float | None:
        """Returns a normalized TF-IDF value from the in-memory pipeline result."""
        if self._last_result is None:
            return None
        if not isinstance(token, str):
            return None
        if not (0 <= doc_idx < len(self._last_result.tfidf_vectors)):
            return None
        try:
            index = self._last_result.tfidf_feature_names.index(token)
        except ValueError:
            return None
        vector = self._last_result.tfidf_vectors[doc_idx].sparse_vector or {}
        return vector.get(index)

    def _get_document_detail_payload(self, doc_idx: int) -> dict[str, object] | None:
        """Retrieves detailed payload for a document index."""
        # Preferred: documents.json cache
        if self._documents_json_cache and 0 <= doc_idx < len(self._documents_json_cache):
            payload = self._documents_json_cache[doc_idx]
            if isinstance(payload, dict):
                return payload

        # Fallback: in-memory PipelineResult
        if self._last_result is None or not (0 <= doc_idx < len(self._last_result.sequences)):
            return None

        seq = self._last_result.sequences[doc_idx]
        meta = seq.metadata if isinstance(seq.metadata, dict) else {}
        tokenized = meta.get("tokens_tokenized") or []
        lemmatized = meta.get("tokens_lemmatized") or []
        stopword = meta.get("tokens_stopword") or []
        tfidf_items: list[dict[str, object]] = []
        calculator = self._last_result.tfidf_calculator
        vector = self._last_result.tfidf_vectors[doc_idx].sparse_vector or {}
        seen_tokens: set[str] = set()
        for token in seq.tokens:
            if token in {"<PAD>", "<UNK>"} or token in seen_tokens:
                continue
            seen_tokens.add(token)
            token_id = self._last_result.vocabulary.get_index(token)
            tfidf_items.append(
                {
                    "token": token,
                    "token_id": token_id,
                    "tfidf": round(
                        calculator.get_tf_by_token(doc_idx, token, TFFormula.TERM_FREQUENCY)
                        * calculator.get_idf_by_token(token, IDFFormula.IDF_SMOOTH),
                        6,
                    ),
                    "tfidf_l2": round(vector.get(token_id, 0.0), 6),
                }
            )
        return {
            "document": self._get_document_label(self._last_result, doc_idx),
            "original_text": seq.original_text,
            "preprocessed_text": meta.get("preprocessed", ""),
            "after_tokenize": " ".join(str(t) for t in (list(tokenized) if isinstance(tokenized, (list, tuple)) else [])),
            "after_lemma": " ".join(str(t) for t in (list(lemmatized) if isinstance(lemmatized, (list, tuple)) else [])),
            "after_stopword": " ".join(str(t) for t in (list(stopword) if isinstance(stopword, (list, tuple)) else [])),
            "token_id_string": " ".join(str(x) for x in seq.integer_sequence),
            "tfidf": tfidf_items,
        }

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------
    def _on_close(self) -> None:
        """Handles application close event."""
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def _choose_input_file(self) -> None:
        """Opens file dialog for input file selection."""
        path = filedialog.askopenfilename(
            title="Select input file",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if path:
            self.input_path_var.set(path)

    def _choose_input_folder(self) -> None:
        """Opens folder dialog for input directory selection."""
        path = filedialog.askdirectory(title="Select input folder")
        if path:
            self.input_path_var.set(path)

    def _choose_output_dir(self) -> None:
        """Opens folder dialog for output directory selection."""
        path = filedialog.askdirectory(title="Select output directory")
        if path:
            self.output_dir_var.set(path)

    def _on_run_clicked(self) -> None:
        """Handles run button click to start pipeline execution."""
        input_path = Path(self.input_path_var.get().strip())
        output_dir = Path(self.output_dir_var.get().strip())

        if not input_path.exists():
            messagebox.showerror("Invalid input", f"Input path does not exist:\n{input_path}")
            return

        min_freq = 1
        min_token_length = 1

        min_tfidf = 0.0

        # Store min_tfidf for later filtering in display methods
        self._min_tfidf_threshold = min_tfidf

        config = PipelineConfig(
            stopword_source="custom",
            lemmatizer_type="lemminflect",
            spacy_model="en_core_web_sm",
            emit_tfidf_original=True,
            remove_stop_words=True,
            use_lemmatization=True,  # Enabled as required
            min_token_length=min_token_length,
            min_frequency=min_freq,
        )

        output_dir.mkdir(parents=True, exist_ok=True)

        self.status_var.set("Running pipeline...")
        self.system_status_var.set("Running (0s)")
        self.run_button.config(state="disabled")

        if self.open_output_button:
            self.open_output_button.config(state="disabled")
        if getattr(self, "export_snapshot_button", None):
            self.export_snapshot_button.config(state="disabled")

        # Start timing only when Step 1 appears in logs.
        self._timing_started = False
        self._timing_start_at = None
        self._timing_end_at = None

        self._run_started_at = time.perf_counter()

        self._last_run_stats = {}
        self._start_status_timer()

        # show chosen output dir immediately
        self.output_path_var.set(str(output_dir))
        if hasattr(self, "output_file_label"):
            self.output_file_label.config(text=Path(output_dir).name)
        if hasattr(self, "output_folder_label2"):
            self.output_folder_label2.config(text=Path(output_dir).name)

        future = self.executor.submit(self._run_pipeline_background, input_path, output_dir, config)
        future.add_done_callback(lambda f: self.root.after(0, self._on_pipeline_finished, f))

    # ------------------------------------------------------------------
    # Background execution and post-processing
    # ------------------------------------------------------------------
    def _run_pipeline_background(
        self,
        input_path: Path,
        output_dir: Path,
        config: PipelineConfig,
    ) -> Dict[str, object]:
        # Custom stdout to update UI in real-time
        class RealTimeLogger:
            def __init__(self, app):
                self.app = app
                self.buffer = io.StringIO()
            
            def write(self, message):
                self.buffer.write(message)
                # Schedule UI update on main thread
                self.app.root.after(0, self.app._append_log, message)
            
            def flush(self):
                self.buffer.flush()
                
            def getvalue(self):
                return self.buffer.getvalue()

        logger = RealTimeLogger(self)
        
        try:
            with redirect_stdout(logger):
                outputs, result = run_pipeline_from_paths(
                    input_path,
                    output_dir,
                    config,
                    return_result=True,
                )
        except Exception as exc:  # noqa: BLE001 - propagate to UI
            return {"error": exc, "log": logger.getvalue()}

        return {"outputs": outputs, "result": result, "log": logger.getvalue()}

    def _append_log(self, message: str) -> None:
        """Append text to the log widget with smart handling of carriage returns."""
        if self.log_text is None:
            return

        buffer = (self._log_buffer or "") + message
        
        # Process the buffer looking for \r or \n
        while True:
            idx_n = buffer.find("\n")
            idx_r = buffer.find("\r")
            
            if idx_n == -1 and idx_r == -1:
                break
                
            # Determine which delimiter comes first
            if idx_n != -1 and (idx_r == -1 or idx_n < idx_r):
                # Found newline first - this is a finalized line
                line = buffer[:idx_n]
                buffer = buffer[idx_n+1:]
                self._write_log_line(line, is_progress=False)
            else:
                # Found carriage return first - this is a transient update
                line = buffer[:idx_r]
                buffer = buffer[idx_r+1:]
                if line.strip(): # Ignore empty progress updates
                    self._write_log_line(line, is_progress=True)
        
        self._log_buffer = buffer

    def _write_log_line(self, line: str, is_progress: bool) -> None:
        """Write a line to the log, handling overwrites for progress updates."""
        if not line and not is_progress:
            return

        # Start the calculation timer when the first real processing step is shown.
        raw_line = line or ""
        stripped_line = raw_line.strip()

        if not self._timing_started:
            stripped = raw_line.lstrip()
            if stripped.startswith("[Step"):
                close = stripped.find("]")
                if close != -1:
                    header = stripped[1:close]  # e.g. "Step 1/6"
                    after_step = header[len("Step"):].strip() if header.startswith("Step") else ""
                    after_step = after_step.replace(" ", "")
                    if after_step.startswith("1/"):
                        self._timing_started = True
                        self._timing_start_at = time.perf_counter()

        if not self._timing_end_at and stripped_line.upper() == "PIPELINE EXECUTION COMPLETED SUCCESSFULLY":
            self._timing_end_at = time.perf_counter()
            
        self.log_text.config(state="normal")
        
        # Check if the previous line was a progress update that should be overwritten
        # We check the tags of the line before the final newline
        try:
            # "end-1c" is the final newline. "end-2c" is the char before it.
            # We want the range of the last actual line of text.
            # "end-2l" is the start of the last line of text.
            last_line_start = self.log_text.index("end-2l linestart")
            last_line_tags = self.log_text.tag_names(last_line_start)
            
            if "progress_update" in last_line_tags:
                # Delete the previous progress line
                self.log_text.delete(last_line_start, "end-1c")
        except tk.TclError:
            pass # Text widget might be empty
            
        tag = self._determine_log_tag(line)
        tags = (tag,)
        if is_progress:
            tags = (tag, "progress_update")
            
        self.log_text.insert("end", line + "\n", tags)
        self.log_text.see("end")
        self.log_text.config(state="disabled")

    def _determine_log_tag(self, text: str) -> str:
        value = (text or "").strip()
        if not value:
            return "log"

        upper = value.upper()
        if value.startswith("===") or "PIPELINE EXECUTION COMPLETED SUCCESSFULLY" in upper:
            return "banner"
        if value.startswith("[Step"):
            return "step"
        if value.startswith("✓") or "✓" in value:
            return "success"
        if "WARNING" in upper or value.startswith("⚠"):
            return "meta"
        if "ERROR" in upper or value.startswith("✗"):
            return "error"
        return "log"

    def _on_pipeline_finished(self, future: Future) -> None:
        self.run_button.config(state="normal")

        try:
            payload = future.result()
        except Exception as exc:  # noqa: BLE001 - background failure
            messagebox.showerror("Pipeline error", str(exc))
            self.status_var.set("Error while running pipeline.")
            self._stop_status_timer("Error")
            return

        log_output = payload.get("log", "")

        error = payload.get("error")
        if error:
            messagebox.showerror("Pipeline error", f"{error}")
            self.status_var.set("Error while running pipeline.")
            self._stop_status_timer("Error")
            return

        outputs: Dict[str, str] = payload["outputs"]  # type: ignore[assignment]
        result = payload["result"]  # type: ignore[assignment]

        self._last_outputs = outputs
        self._last_result = result

        end = time.perf_counter()
        start_for_duration = self._timing_start_at if self._timing_start_at is not None else self._run_started_at
        end_time = self._timing_end_at if self._timing_end_at is not None else end
        duration = end_time - start_for_duration if start_for_duration else None
        self._last_run_stats = {
            "duration": duration,
        }

        self._update_performance_display()

        # Prefer TF-IDF vectors path, otherwise fall back to first output path
        primary_output = outputs.get("tfidf_vectors") or next(iter(outputs.values()), "")
        if primary_output:
            # Update output folder display with folder name and full path
            output_folder = Path(primary_output).parent.name if primary_output else "Output"
            if hasattr(self, 'output_folder_label'):
                self.output_folder_label.config(text=output_folder)
            if hasattr(self, 'output_folder_label2'):
                self.output_folder_label2.config(text=output_folder)
            self.output_path_var.set(str(Path(primary_output).parent))
        if self.open_output_button:
            self.open_output_button.config(state="normal")
        if hasattr(self, 'save_tfidf_btn'):
            self.save_tfidf_btn.config(state="normal")
        if getattr(self, "export_snapshot_button", None):
            self.export_snapshot_button.config(state="normal")

        self.status_var.set("Pipeline completed successfully.")
        self._stop_status_timer("Completed")

        # ------------------------------
        # Populate results views
        # ------------------------------
        try:
            self._populate_documents_table(result)

            # Load documents.json for the Documents tab detail panel
            self._documents_json_cache = []
            doc_json_path = outputs.get("documents_json")
            if doc_json_path and Path(doc_json_path).exists():
                with open(doc_json_path, "r", encoding="utf-8") as handle:
                    payload = json.load(handle)
                docs = payload.get("documents", []) if isinstance(payload, dict) else []
                if isinstance(docs, list):
                    # Ensure stable ordering by doc_index
                    docs_sorted = sorted(
                        (d for d in docs if isinstance(d, dict)),
                        key=lambda d: int(d.get("doc_index", 0)),
                    )
                    self._documents_json_cache = docs_sorted

            # Prime detail view with first document
            if self.docs_tree is not None and self.docs_tree.get_children():
                first = self.docs_tree.get_children()[0]
                self.docs_tree.selection_set(first)
                try:
                    self.docs_tree.see(first)
                except Exception as exc:
                    print(f"[Startup warning] Dependency warm-up failed: {exc}")
                self._on_document_selected()
        except Exception as exc:  # pragma: no cover - UI best effort
            # Don't fail the whole run if rendering hits a corner case.
            self.status_var.set(f"Completed (render warning: {exc})")

    # ------------------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------------------
    def _set_text(self, widget: ScrolledText, content: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, content.strip() + "\n" if content else "")
        widget.configure(state="disabled")

    def _format_duration(self, seconds: float | None) -> str:
        if seconds is None:
            return "N/A"
        minutes, secs = divmod(seconds, 60)
        if minutes:
            return f"{int(minutes)}m {secs:04.1f}s"
        return f"{secs:0.2f}s"

    # ------------------------------------------------------------------
    # System status timer
    # ------------------------------------------------------------------
    def _start_status_timer(self) -> None:
        self._status_start_time = time.perf_counter()
        self._tick_status_timer()

    def _tick_status_timer(self) -> None:
        if self._status_start_time is None:
            return
        elapsed = int(time.perf_counter() - self._status_start_time)
        self.system_status_var.set(f"Running ({elapsed}s)")
        self._status_timer_job = self.root.after(1000, self._tick_status_timer)

    def _stop_status_timer(self, label: str = "Ready") -> None:
        if self._status_timer_job:
            try:
                self.root.after_cancel(self._status_timer_job)
            except Exception as exc:
                print(f"[Startup warning] Dependency warm-up failed: {exc}")
        self._status_timer_job = None
        if self._status_start_time is not None:
            elapsed = int(time.perf_counter() - self._status_start_time)
            self.system_status_var.set(f"{label} ({elapsed}s)")
        else:
            self.system_status_var.set(label)
        self._status_start_time = None

    def _update_performance_display(self) -> None:
        stats = self._last_run_stats or {}
        duration = stats.get("duration")
        self.calculation_time_var.set(self._format_duration(duration))

    def _copy_to_clipboard(self, text: str) -> None:
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.status_var.set("Copied to clipboard.")
        except Exception:
            self.status_var.set("Unable to access clipboard.")

    @staticmethod
    def _strip_accents(text: str) -> str:
        normalized = unicodedata.normalize("NFKD", text or "")
        return "".join(ch for ch in normalized if not unicodedata.combining(ch))

    def _is_image_placeholder_line(self, line: str) -> bool:
        if not line:
            return False
        simplified = self._strip_accents(line).strip()
        if not simplified:
            return False
        collapsed = "".join(ch for ch in simplified if not ch.isspace())
        lowered = collapsed.lower()
        direct_markers = {
            "<image>",
            "<image/>",
            "[image]",
            "(image)",
            "<img>",
            "<photo>",
        }
        if lowered in direct_markers:
            return True
        if (lowered.startswith("<image") and lowered.endswith(">")) or (
            lowered.startswith("[image") and lowered.endswith("]")
        ):
            return True
        return False

    def _insert_image_placeholder(self, widget: ScrolledText, raw_marker: str, section_label: str) -> None:
        marker = raw_marker.strip() or "<Image>"
        try:
            prev_char = widget.get("end-2c", "end-1c")
        except tk.TclError:
            prev_char = ""
        if prev_char not in {"", "\n"}:
            widget.insert("end", "\n", "content")

        start_index = widget.index("end")
        block_lines = [
            ("Image Placeholder", "image_header"),
            (f"{section_label} references an inline image marker.", "image_caption"),
            (
                "Binary assets are not included with the dataset, so this placeholder is shown for context.",
                "image_caption",
            ),
            (f"Source marker: {marker}", "image_note"),
        ]

        for text, tag in block_lines:
            widget.insert("end", text + "\n", tag)

        widget.insert("end", "\n")
        end_index = widget.index("end")
        widget.tag_add("image_box", start_index, end_index)

    def _build_summary_text(
        self,
        result: PipelineResult,
        outputs: Dict[str, str],
        stats: Dict[str, float | None] | None = None,
    ) -> str:
        total_tokens = sum(sequence.token_count for sequence in result.sequences)
        lines = [
            "==============================================================",
            "                 PIPELINE EXECUTION SUMMARY                    ",
            "==============================================================",
            "",
            f"Documents processed : {len(result.sequences)}",
            f"Total tokens        : {total_tokens}",
            f"Vocabulary size     : {result.vocabulary.get_size()}",
            "",
            "Configuration:",
            "-" * 60,
        ]
        for key, value in result.configuration.to_dict().items():
            lines.append(f"  - {key:20s}: {value}")



        lines.extend(["", "Documents:", "-" * 60])
        for idx, sequence in enumerate(result.sequences, 1):
            filename = sequence.metadata.get("filename") if isinstance(sequence.metadata, dict) else None
            display_name = f"Document #{idx} ({filename})" if filename else f"Document #{idx}"
            lines.append(
                f"  {display_name:40s} | Tokens: {sequence.token_count:4d} | Sequence: {sequence.sequence_length:4d}"
            )

        lines.extend(["", "Output Files:", "-" * 60])
        for name, path in outputs.items():
            lines.append(f"  - {name:18s}: {path}")

        time_detail_lines = self._build_time_detail_lines(result, stats)
        if time_detail_lines:
            lines.extend(["", *time_detail_lines])

        return "\n".join(lines)

    def _build_time_detail_lines(
        self,
        result: PipelineResult,
        stats: Dict[str, float | None] | None = None,
    ) -> List[str]:
        def fmt(seconds: float | None) -> str:
            if seconds is None:
                return "N/A"
            if seconds < 0.001:
                return f"{seconds * 1_000_000:.1f} µs"
            if seconds < 1:
                return f"{seconds * 1000:.1f} ms"
            return f"{seconds:.3f} s"

        timings = getattr(result, "timings", {}) or {}
        write_timings = getattr(result, "write_timings", {}) or {}
        summary_lines: List[str] = ["=== TIME DETAIL SUMMARY ===", "-" * 60]

        bow_time = timings.get("step_bow_vectorization")
        tfidf_time = timings.get("step_tfidf_vectorization")
        vectorization_time = None
        if bow_time is not None or tfidf_time is not None:
            vectorization_time = (bow_time or 0.0) + (tfidf_time or 0.0)

        step_labels = [
            ("step_preprocessing", "Step 1 · Text Preprocessing"),
            ("step_tokenization", "Step 2 · Tokenization"),
            ("step_lemmatization", "Step 3 · Lemmatization"),
            ("step_stop_word_filtering", "Step 4 · Stop Word Filtering"),
            ("step_vocabulary_encoding", "Step 5 · Vocabulary & Encoding"),
            ("step_vectorization", "Step 6 · Vectorization (BoW + TF-IDF)"),
            ("step_sequence_packaging", "Document Packaging"),
        ]

        summary_lines.append("Step durations:")
        for key, label in step_labels:
            if key == "step_vectorization":
                summary_lines.append(f"  • {label:<36}: {fmt(vectorization_time)}")
                continue
            summary_lines.append(f"  • {label:<36}: {fmt(timings.get(key))}")

        if write_timings:
            summary_lines.extend(["", "File emission times:"])
            for filename, duration in sorted(write_timings.items()):
                summary_lines.append(f"  • {filename:<24}: {fmt(duration)}")

        total_runtime = (stats or {}).get("duration") if stats else None
        summary_lines.extend(["", f"Total pipeline runtime (UI): {fmt(total_runtime)}"])

        return summary_lines

    def _populate_formula_combos(self, result: PipelineResult) -> None:
        if not hasattr(self, 'formula_doc_combo') or self.formula_doc_combo is None:
            return

        # Populate document selector with "All documents" first
        doc_names = ["All documents"]
        for idx, sequence in enumerate(result.sequences, 1):
            filename = sequence.metadata.get("filename") if isinstance(sequence.metadata, dict) else None
            display_name = f"Document #{idx} ({filename})" if filename else f"Document #{idx}"
            doc_names.append(display_name)

        self.formula_doc_combo["values"] = doc_names
        if doc_names:
            self.formula_doc_combo.current(0)  # Default to "All documents"
            self._on_formula_changed(None)  # Trigger initial calculation

    def _on_formula_doc_selected(self, event) -> None:  # type: ignore[no-untyped-def]
        """Callback when formula selection changes"""
        self._on_formula_changed(event)

    def _on_formula_changed(self, event) -> None:  # type: ignore[no-untyped-def]
        if self.formulas_tree is None or self._last_result is None:
            return

        tf_formula, idf_formula, tf_selection, idf_selection = self._get_selected_formulas()
        
        # Update formula displays
        tf_formula_texts = [
            "1 if t ∈ d else 0",
            "f(t,d)",
            "f(t,d) / Σf(t',d)",
            "log(1 + f(t,d))",
            "0.5 + 0.5 × f(t,d) / max{f(t',d)}",
            "K + (1-K) × f(t,d) / max{f(t',d)}"
        ]
        
        idf_formula_texts = [
            "1.0",
            "log(N / df)",
            "log(N / (df + 1)) + 1",
            "log(max_df / df)",
            "log((N - df) / df)"
        ]
        
        if self.tf_formula_display:
            self.tf_formula_display.config(text=tf_formula_texts[tf_selection])
        if self.idf_formula_display:
            self.idf_formula_display.config(text=idf_formula_texts[idf_selection])

        # Update vocabulary and documents views with new formulas
        self._populate_vocabulary_table(self._last_result)
        self._populate_documents_table(self._last_result)

        selected_doc = self.formula_doc_combo.current()
        if selected_doc < 0:
            return

        result = self._last_result
        calculator = result.tfidf_calculator

        rows = []
        if selected_doc == 0:
            self.formulas_tree.heading("term_count", text="Doc Count")
            self.formulas_tree.heading("tf_value", text="Avg TF")
            rows = self._show_all_documents_avg(tf_formula, idf_formula, calculator, result)
        else:
            self.formulas_tree.heading("term_count", text="Term Count")
            self.formulas_tree.heading("tf_value", text="TF Value")
            actual_doc_index = selected_doc - 1
            if actual_doc_index >= len(result.tfidf_vectors):
                self._formulas_full_data = []
                self._refresh_formulas_view()
                return
            rows = self._collect_single_document_terms(tf_formula, idf_formula, calculator, result, actual_doc_index)

        self._formulas_full_data = rows
        self._formulas_page = 0
        self._refresh_formulas_view()
    
    def _show_all_documents_avg(
        self,
        tf_formula: TFFormula,
        idf_formula: IDFFormula,
        calculator,
        result: PipelineResult,
    ) -> list[dict[str, object]]:
        """Build average TF/IDF rows across all documents for pagination."""

        term_tf_sums: Dict[int, float] = {}
        term_doc_counts: Dict[int, int] = {}
        total_docs = len(result.tfidf_vectors)

        for doc_idx in range(total_docs):
            vector = result.tfidf_vectors[doc_idx]
            if not vector.sparse_vector:
                continue

            for feature_index in vector.sparse_vector.keys():
                if 0 <= feature_index < len(result.bow_feature_names):
                    token = result.bow_feature_names[feature_index]
                else:
                    continue

                tf_val = calculator.get_tf_by_token(doc_idx, token, tf_formula)
                term_tf_sums[feature_index] = term_tf_sums.get(feature_index, 0.0) + tf_val
                term_doc_counts[feature_index] = term_doc_counts.get(feature_index, 0) + 1

        term_avg_tfidf = []
        for feature_index in term_tf_sums.keys():
            avg_tf = term_tf_sums[feature_index] / total_docs if total_docs > 0 else 0.0

            if 0 <= feature_index < len(result.bow_feature_names):
                token = result.bow_feature_names[feature_index]
                idf_val = calculator.get_idf_by_token(token, idf_formula)
            else:
                continue

            avg_tfidf = avg_tf * idf_val
            term_avg_tfidf.append((feature_index, token, avg_tf, idf_val, avg_tfidf, term_doc_counts[feature_index]))

        term_avg_tfidf.sort(key=lambda item: item[4], reverse=True)

        rows: list[dict[str, object]] = []
        for feature_index, token, avg_tf, idf_val, avg_tfidf, doc_count in term_avg_tfidf:
            if token in {"<PAD>", "<UNK>"}:
                continue

            # Apply Min TF-IDF filter
            if avg_tfidf < self._min_tfidf_threshold:
                continue

            rows.append(
                {
                    "term": token,
                    "term_count": f"{doc_count} docs",
                    "tf": avg_tf,
                    "idf": idf_val,
                    "tfidf": avg_tfidf,
                }
            )

        return rows

    def _collect_single_document_terms(
        self,
        tf_formula: TFFormula,
        idf_formula: IDFFormula,
        calculator,
        result: PipelineResult,
        actual_doc_index: int,
    ) -> list[dict[str, object]]:
        bow_vec = result.bow_vectors[actual_doc_index] if actual_doc_index < len(result.bow_vectors) else None
        if not bow_vec or not bow_vec.sparse_vector:
            return []

        term_tfidf_list = []
        for feature_index, term_count in bow_vec.sparse_vector.items():
            if not term_count:
                continue

            if 0 <= feature_index < len(result.bow_feature_names):
                token = result.bow_feature_names[feature_index]
            else:
                continue

            if token in {"<PAD>", "<UNK>"}:
                continue

            tf_val = calculator.get_tf_by_token(actual_doc_index, token, tf_formula)
            idf_val = calculator.get_idf_by_token(token, idf_formula)
            tfidf_val = tf_val * idf_val
            term_tfidf_list.append((feature_index, token, int(term_count), tf_val, idf_val, tfidf_val))

        term_tfidf_list.sort(key=lambda item: item[5], reverse=True)

        rows: list[dict[str, object]] = []
        for _feature_index, token, term_count, tf_val, idf_val, tfidf_val in term_tfidf_list:
            # Apply Min TF-IDF filter
            if tfidf_val < self._min_tfidf_threshold:
                continue

            rows.append(
                {
                    "term": token,
                    "term_count": str(term_count),
                    "tf": tf_val,
                    "idf": idf_val,
                    "tfidf": tfidf_val,
                }
            )

        return rows

    def _get_document_label(self, result: PipelineResult, doc_idx: int) -> str:
        if 0 <= doc_idx < len(result.sequences):
            sequence = result.sequences[doc_idx]
            if isinstance(sequence.metadata, dict):
                filename = sequence.metadata.get("filename")
            else:
                filename = None
            display_num = doc_idx + 1
            return f"Document #{display_num} ({filename})" if filename else f"Document #{display_num}"

        if 0 <= doc_idx < len(result.bow_vectors):
            return f"Document #{doc_idx + 1}"

        return f"Document #{doc_idx + 1}"

    def _get_selected_formulas(self) -> tuple[TFFormula, IDFFormula, int, int]:
        """Return the active TF and IDF formulas - using default values."""
        # Since we removed algorithm/formula selection from UI, use defaults
        tf_index = 0  # TERM_FREQUENCY
        idf_index = 0  # IDF_SMOOTH

        return (
            self.TF_FORMULAS[tf_index],
            self.IDF_FORMULAS[idf_index],
            tf_index,
            idf_index,
        )

    # ------------------------------------------------------------------
    # Pagination & search helpers
    # ------------------------------------------------------------------
    def _refresh_formulas_view(self) -> None:
        if self.formulas_tree is None:
            return

        self._clear_treeview(self.formulas_tree)

        total_items = len(self._formulas_full_data)
        page_size = max(1, self._formulas_page_size)

        if total_items == 0:
            total_pages = 0
            self._formulas_page = 0
            start = 0
            end = 0
        else:
            total_pages = (total_items + page_size - 1) // page_size
            self._formulas_page = max(0, min(self._formulas_page, total_pages - 1))
            start = self._formulas_page * page_size
            end = start + page_size

        for index, row in enumerate(self._formulas_full_data[start:end], start=start):
            term = row.get("term", "")
            term_count = row.get("term_count", "")
            tf_val = row.get("tf", 0.0)
            idf_val = row.get("idf", 0.0)
            tfidf_val = row.get("tfidf", 0.0)
            iid = f"{index}_{term}"
            self.formulas_tree.insert(
                "",
                "end",
                iid=iid,
                values=(term, term_count, f"{tf_val:.6f}", f"{idf_val:.6f}", f"{tfidf_val:.6f}"),
            )

        if self.formulas_page_var:
            if total_items == 0:
                self.formulas_page_var.set("Page 0/0")
            else:
                self.formulas_page_var.set(f"Page {self._formulas_page + 1}/{total_pages}")

        if self.formulas_prev_button:
            state = "disabled" if total_items == 0 or self._formulas_page <= 0 else "normal"
            self.formulas_prev_button.config(state=state)

        if self.formulas_next_button:
            state = "disabled" if total_items == 0 or self._formulas_page >= (total_pages - 1) else "normal"
            self.formulas_next_button.config(state=state)

    def _on_formulas_prev_page(self) -> None:
        if self._formulas_page > 0:
            self._formulas_page -= 1
            self._refresh_formulas_view()

    def _on_formulas_next_page(self) -> None:
        total_items = len(self._formulas_full_data)
        if total_items == 0:
            return
        page_size = max(1, self._formulas_page_size)
        total_pages = (total_items + page_size - 1) // page_size
        if self._formulas_page < total_pages - 1:
            self._formulas_page += 1
            self._refresh_formulas_view()

    def _on_formulas_search(self) -> None:
        if self.formulas_search_var is None:
            return

        query = self.formulas_search_var.get().strip()
        if not query:
            self._formulas_page = 0
            self._refresh_formulas_view()
            if self.formulas_tree is not None:
                self.formulas_tree.selection_remove(self.formulas_tree.selection())
            return

        lowered = query.lower()
        page_size = max(1, self._formulas_page_size)

        for index, row in enumerate(self._formulas_full_data):
            term = str(row.get("term", ""))
            if lowered in term.lower():
                self._formulas_page = index // page_size
                self._refresh_formulas_view()
                iid = f"{index}_{row.get('term', '')}"
                if self.formulas_tree is not None and self.formulas_tree.exists(iid):
                    self.formulas_tree.selection_set(iid)
                    self.formulas_tree.see(iid)
                return

        messagebox.showinfo("Not Found", f"Token '{query}' not found.")

    def _refresh_vocabulary_view(self) -> None:
        if self.vocab_tree is None:
            return

        self._clear_treeview(self.vocab_tree)

        total_items = len(self._vocab_full_data)
        page_size = max(1, self._vocab_page_size)

        if total_items == 0:
            total_pages = 0
            self._vocab_page = 0
            start = 0
            end = 0
        else:
            total_pages = (total_items + page_size - 1) // page_size
            self._vocab_page = max(0, min(self._vocab_page, total_pages - 1))
            start = self._vocab_page * page_size
            end = start + page_size

        for rank, token_id, token, doc_freq, total_count, avg_tfidf in self._vocab_full_data[start:end]:
            iid = str(rank)
            self.vocab_tree.insert(
                "",
                "end",
                iid=iid,
                values=(rank, token_id, token, doc_freq, total_count, f"{avg_tfidf:.4f}"),
            )

        if self.vocab_page_var:
            if total_items == 0:
                self.vocab_page_var.set("Page 0/0")
            else:
                self.vocab_page_var.set(f"Page {self._vocab_page + 1}/{total_pages}")

        if self.vocab_prev_button:
            state = "disabled" if total_items == 0 or self._vocab_page <= 0 else "normal"
            self.vocab_prev_button.config(state=state)

        if self.vocab_next_button:
            state = "disabled" if total_items == 0 or self._vocab_page >= (total_pages - 1) else "normal"
            self.vocab_next_button.config(state=state)

    def _on_vocab_prev_page(self) -> None:
        if self._vocab_page > 0:
            self._vocab_page -= 1
            self._refresh_vocabulary_view()

    def _on_vocab_next_page(self) -> None:
        total_items = len(self._vocab_full_data)
        if total_items == 0:
            return
        page_size = max(1, self._vocab_page_size)
        total_pages = (total_items + page_size - 1) // page_size
        if self._vocab_page < total_pages - 1:
            self._vocab_page += 1
            self._refresh_vocabulary_view()

    def _on_vocab_search(self) -> None:
        if self.vocab_search_var is None:
            return

        query = self.vocab_search_var.get().strip()
        if not query:
            self._vocab_page = 0
            self._refresh_vocabulary_view()
            if self.vocab_tree is not None:
                self.vocab_tree.selection_remove(self.vocab_tree.selection())
            return

        lowered = query.lower()
        page_size = max(1, self._vocab_page_size)

        # Search in token (index 2 in the tuple: rank, token_id, token, doc_freq, total_count)
        for index, entry in enumerate(self._vocab_full_data):
            token = str(entry[2])  # Token is at index 2 now
            if lowered in token.lower():
                self._vocab_page = index // page_size
                self._refresh_vocabulary_view()
                iid = str(entry[0])
                if self.vocab_tree is not None and self.vocab_tree.exists(iid):
                    self.vocab_tree.selection_set(iid)
                    self.vocab_tree.see(iid)
                return

        messagebox.showinfo("Not Found", f"Token '{query}' not found.")

    def _refresh_documents_view(self) -> None:
        if self.docs_tree is None:
            return

        self._clear_treeview(self.docs_tree)

        total_items = len(self._docs_full_data)
        page_size = max(1, self._docs_page_size)

        if total_items == 0:
            total_pages = 0
            self._docs_page = 0
            start = 0
            end = 0
        else:
            total_pages = (total_items + page_size - 1) // page_size
            self._docs_page = max(0, min(self._docs_page, total_pages - 1))
            start = self._docs_page * page_size
            end = start + page_size

        for entry in self._docs_full_data[start:end]:
            iid = str(entry.get("index", ""))
            self.docs_tree.insert(
                "",
                "end",
                iid=iid,
                values=(
                    entry.get("document", ""),
                    entry.get("original_tokens", ""),
                    entry.get("filtered_tokens", ""),
                ),
            )

        if self.docs_page_var:
            if total_items == 0:
                self.docs_page_var.set("Page 0/0")
            else:
                self.docs_page_var.set(f"Page {self._docs_page + 1}/{total_pages}")

        if self.docs_prev_button:
            state = "disabled" if total_items == 0 or self._docs_page <= 0 else "normal"
            self.docs_prev_button.config(state=state)

        if self.docs_next_button:
            state = "disabled" if total_items == 0 or self._docs_page >= (total_pages - 1) else "normal"
            self.docs_next_button.config(state=state)

    def _on_docs_prev_page(self) -> None:
        if self._docs_page > 0:
            self._docs_page -= 1
            self._refresh_documents_view()

    def _on_docs_next_page(self) -> None:
        total_items = len(self._docs_full_data)
        if total_items == 0:
            return
        page_size = max(1, self._docs_page_size)
        total_pages = (total_items + page_size - 1) // page_size
        if self._docs_page < total_pages - 1:
            self._docs_page += 1
            self._refresh_documents_view()

    def _on_docs_search(self) -> None:
        if self.docs_search_var is None:
            return

        query = self.docs_search_var.get().strip()
        if not query:
            self._docs_page = 0
            self._refresh_documents_view()
            if self.docs_tree is not None:
                self.docs_tree.selection_remove(self.docs_tree.selection())
            return

        lowered = query.lower()
        page_size = max(1, self._docs_page_size)

        for index, entry in enumerate(self._docs_full_data):
            document = str(entry.get("document", ""))
            if lowered in document.lower():
                self._docs_page = index // page_size
                self._refresh_documents_view()
                iid = str(entry.get("index", ""))
                if self.docs_tree is not None and self.docs_tree.exists(iid):
                    self.docs_tree.selection_set(iid)
                    self.docs_tree.see(iid)
                return

        messagebox.showinfo("Not Found", f"Document '{query}' not found.")

    def _populate_vocabulary_table(self, result: PipelineResult) -> None:
        if self.vocab_tree is None:
            return

        calculator = result.tfidf_calculator
        
        tf_formula, idf_formula, _, _ = self._get_selected_formulas()

        SPECIAL_TOKENS = {"<PAD>", "<UNK>"}
        total_counts: Counter[str] = Counter()
        docs_with_token: dict[str, int] = defaultdict(int)
        tfidf_sums: dict[str, float] = defaultdict(float)

        # Aggregate token statistics in a single pass through the documents
        for doc_idx, sequence in enumerate(result.sequences):
            token_counts = Counter(sequence.tokens)
            if not token_counts:
                continue

            for special in SPECIAL_TOKENS:
                token_counts.pop(special, None)

            if not token_counts:
                continue

            total_counts.update(token_counts)

            for token in token_counts:
                docs_with_token[token] += 1
                tf_val = calculator.get_tf_by_token(doc_idx, token, tf_formula)
                if tf_val == 0.0:
                    continue
                idf_val = calculator.get_idf_by_token(token, idf_formula)
                tfidf_sums[token] += tf_val * idf_val

        vocabulary = result.vocabulary

        token_stats = []
        for token, total_count in total_counts.items():
            doc_freq = calculator.get_document_frequency(token)
            occurrences = docs_with_token.get(token, 0)
            avg_tfidf = (tfidf_sums[token] / occurrences) if occurrences else 0.0

            if avg_tfidf < self._min_tfidf_threshold:
                continue

            token_id = vocabulary.get_index(token)
            token_stats.append((token, token_id, doc_freq, total_count, avg_tfidf))

        # Sort by total count (desc) then document frequency
        token_stats.sort(key=lambda x: (x[3], x[2]), reverse=True)

        # Store full data for pagination
        self._vocab_full_data = [
            (index + 1, token_id, token, doc_freq, total_count, avg_tfidf)
            for index, (token, token_id, doc_freq, total_count, avg_tfidf) in enumerate(token_stats)
        ]
        self._vocab_page = 0
        self._refresh_vocabulary_view()

    def _populate_documents_table(self, result: PipelineResult) -> None:
        if self.docs_tree is None:
            return

        docs_data = []
        for doc_idx, sequence in enumerate(result.sequences):
            metadata = sequence.metadata if isinstance(sequence.metadata, dict) else {}

            original_count = metadata.get("original_token_count")
            if not isinstance(original_count, int):
                tokens_tokenized = metadata.get("tokens_tokenized")
                if isinstance(tokens_tokenized, (list, tuple)):
                    original_count = len(tokens_tokenized)
            if not isinstance(original_count, int):
                original_count = sequence.token_count

            filtered_count = metadata.get("filtered_token_count")
            if not isinstance(filtered_count, int):
                filtered_count = sequence.token_count

            document_label = self._get_document_label(result, doc_idx)

            docs_data.append(
                {
                    "index": doc_idx,
                    "document": document_label,
                    "original_tokens": original_count,
                    "filtered_tokens": filtered_count,
                }
            )

        self._docs_full_data = docs_data
        self._docs_page = 0
        self._refresh_documents_view()

    def _on_document_double_click(self, event) -> None:  # type: ignore[no-untyped-def]
        """Open popup window showing document details."""
        if self.docs_tree is None or self._last_result is None:
            return

        selection = self.docs_tree.selection()
        if not selection:
            return

        item_id = selection[0]
        try:
            doc_idx = int(item_id)
        except ValueError:
            doc_idx = self.docs_tree.index(item_id)

        result = self._last_result
        if doc_idx >= len(result.sequences):
            return

        sequence = result.sequences[doc_idx]
        
        tf_formula, idf_formula, _, _ = self._get_selected_formulas()
        
        calculator = result.tfidf_calculator

        # Create modern popup window
        popup = tk.Toplevel(self.root)
        doc_label = self._get_document_label(result, doc_idx)
        popup.title(f"Document Details: {doc_label}")
        popup.geometry("1100x700")
        popup.minsize(900, 650)
        popup.configure(bg=self.colors["bg_secondary"])
        
        # Header
        header = tk.Frame(popup, bg=self.colors["primary"], height=60)
        header.pack(fill="x")
        header.pack_propagate(False)
        
        tk.Label(
            header,
            text=f"📄 {doc_label}",
            font=("Segoe UI", 14, "bold"),
            fg="white",
            bg=self.colors["primary"],
        ).pack(anchor="w", padx=25, pady=15)
        
        # Main content
        main_frame = tk.Frame(popup, bg=self.colors["bg_secondary"], padx=15, pady=15)
        main_frame.pack(fill="both", expand=True)

        stats_frame = tk.Frame(main_frame, bg=self.colors["bg_secondary"])
        stats_frame.pack(fill="x", pady=(0, 10))

        filename = sequence.metadata.get("filename") if isinstance(sequence.metadata, dict) else "Unknown"
        cards = [
            ("Tokens", f"{sequence.token_count}", "Post-filter token count"),
            ("Sequence Length", f"{sequence.sequence_length}", "Encoded vector length"),
            ("Source", filename, "Original filename"),
        ]

        for idx, (title, value, subtitle) in enumerate(cards):
            card = tk.Frame(stats_frame, bg=self.colors["bg"], bd=0, relief="solid", padx=14, pady=10)
            card.grid(row=0, column=idx, sticky="nsew", padx=5)
            stats_frame.columnconfigure(idx, weight=1)
            tk.Label(card, text=title, font=("Segoe UI", 9, "bold"), fg=self.colors["text_secondary"], bg=self.colors["bg"]).pack(anchor="w")
            tk.Label(card, text=value, font=("Segoe UI", 13, "bold"), fg=self.colors["primary"], bg=self.colors["bg"]).pack(anchor="w", pady=(4, 0))
            tk.Label(card, text=subtitle, font=("Segoe UI", 8), fg=self.colors["text_secondary"], bg=self.colors["bg"]).pack(anchor="w")

        toolbar = tk.Frame(main_frame, bg=self.colors["bg_secondary"])
        toolbar.pack(fill="x", pady=(0, 10))
        ttk.Button(
            toolbar,
            text="Copy Original Text",
            style="Secondary.TButton",
            command=lambda: self._copy_to_clipboard(sequence.original_text.strip()),
        ).pack(side="left")
        ttk.Button(
            toolbar,
            text="Copy Tokens",
            style="Secondary.TButton",
            command=lambda: self._copy_to_clipboard(" ".join(sequence.tokens)),
        ).pack(side="left", padx=10)
        
        # Document info with modern styling
        info_text = ScrolledText(
            main_frame,
            wrap="word",
            font=("Segoe UI", 9),
            bg=self.colors["bg"],
            fg=self.colors["text"],
            relief="flat",
            borderwidth=0,
            padx=15,
            pady=15,
        )
        info_text.pack(fill="both", expand=True)
        
        # Configure tags for different text styles
        info_text.tag_configure("heading", font=("Segoe UI", 11, "bold"), foreground=self.colors["primary"])
        info_text.tag_configure("subheading", font=("Segoe UI", 10, "bold"), foreground=self.colors["text"])
        info_text.tag_configure("label", font=("Segoe UI", 9, "bold"), foreground=self.colors["text_secondary"])
        info_text.tag_configure("content", font=("Segoe UI", 9), foreground=self.colors["text"])
        info_text.tag_configure("sequence", font=("Consolas", 8), foreground=self.colors["accent"])
        info_text.tag_configure("tfidf", font=("Consolas", 8), foreground=self.colors["success"])
        info_text.tag_configure(
            "image_box",
            background=self.colors["primary_light"],
            lmargin1=12,
            lmargin2=12,
            rmargin=12,
            spacing1=6,
            spacing3=6,
        )
        info_text.tag_configure("image_header", font=("Segoe UI", 10, "bold"), foreground=self.colors["primary_dark"])
        info_text.tag_configure("image_caption", font=("Segoe UI", 9), foreground=self.colors["text"])
        info_text.tag_configure("image_note", font=("Segoe UI", 8, "italic"), foreground=self.colors["text_secondary"])
        
        # Build content
        info_text.insert("end", "ORIGINAL TEXT\n", "heading")
        info_text.insert("end", "-" * 100 + "\n", "")
        
        original_text = (sequence.original_text or "").strip()
        if original_text:
            for raw_line in original_text.splitlines():
                sanitized = raw_line.rstrip("\r")
                if not sanitized:
                    info_text.insert("end", "\n", "content")
                    continue
                if self._is_image_placeholder_line(sanitized):
                    self._insert_image_placeholder(info_text, sanitized, "Original text")
                    continue
                info_text.insert("end", sanitized + "\n", "content")
        
        info_text.insert("end", "\n" + "-" * 100 + "\n\n", "")
        
        info_text.insert("end", "PREPROCESSING\n", "heading")
        info_text.insert("end", "-" * 100 + "\n", "")
        
        preprocessed = sequence.metadata.get("preprocessed", "") if isinstance(sequence.metadata, dict) else ""
        if preprocessed:
            for raw_line in preprocessed.splitlines():
                sanitized = raw_line.rstrip("\r")
                if not sanitized:
                    info_text.insert("end", "\n", "content")
                    continue
                if self._is_image_placeholder_line(sanitized):
                    self._insert_image_placeholder(info_text, sanitized, "Preprocessing")
                    continue
                info_text.insert("end", sanitized + "\n", "content")
        else:
            info_text.insert("end", "(No preprocessing metadata)\n", "content")
        
        info_text.insert("end", "\n" + "-" * 100 + "\n\n", "")
        
        info_text.insert("end", "TOKENS & SEQUENCES\n", "heading")
        info_text.insert("end", "-" * 100 + "\n", "")
        
        info_text.insert("end", "Total tokens: ", "label")
        info_text.insert("end", f"{sequence.token_count}  ", "content")
        
        info_text.insert("end", "| Sequence length: ", "label")
        info_text.insert("end", f"{sequence.sequence_length}\n\n", "content")
        
        info_text.insert("end", "Tokens:\n", "subheading")
        tokens_wrapped = ", ".join(sequence.tokens)
        info_text.insert("end", f"  {tokens_wrapped}\n\n", "sequence")
        
        info_text.insert("end", "Integer Sequence:\n", "subheading")
        int_seq_wrapped = ", ".join(str(x) for x in sequence.integer_sequence)
        info_text.insert("end", f"  {int_seq_wrapped}\n\n", "sequence")
        
        # Add TF-IDF sequence format using selected formulas
        info_text.insert("end", "TF-IDF Sequence (using selected formulas):\n", "subheading")
        info_text.insert("end", f"  Formula: {tf_formula.display_name} × {idf_formula.display_name}\n\n", "label")
        
        # Process line by line to preserve original document structure
        if sequence.original_text:
            # Import components for line-by-line tokenization
            from ..preprocessing.text_preprocessor import TextPreprocessor
            from ..preprocessing.tokenizer import Tokenizer
            from ..stopwords.stop_word_filter import StopWordFilter
            
            config = result.configuration
            preprocessor = TextPreprocessor(config.to_text_preprocessor_config())
            tokenizer = Tokenizer(config.min_token_length)
            stop_word_filter = StopWordFilter(
                language=config.stopword_language,
                source=config.stopword_source
            )
            
            lines = sequence.original_text.split('\n')
            for line in lines:
                # Apply same preprocessing steps as pipeline
                processed_line = preprocessor.preprocess(line)
                tokens = tokenizer.tokenize(processed_line)
                
                if config.remove_stop_words:
                    tokens = stop_word_filter.filter(tokens)
                
                if tokens:
                    # Build TF-IDF annotated line
                    tfidf_line_parts = []
                    for token in tokens:
                        tf_val = calculator.get_tf_by_token(doc_idx, token, tf_formula)
                        idf_val = calculator.get_idf_by_token(token, idf_formula)
                        tfidf_value = tf_val * idf_val
                        tfidf_line_parts.append(f"<{token}:{tfidf_value:.4f}>")
                    
                    tfidf_line = " ".join(tfidf_line_parts)
                    info_text.insert("end", tfidf_line + "\n", "tfidf")
                else:
                    # Preserve empty lines to match original file structure
                    info_text.insert("end", "\n", "tfidf")
        else:
            info_text.insert("end", "  (No original text available)\n", "content")
        
        info_text.insert("end", "\n" + "-" * 100 + "\n\n", "")
        
        info_text.insert("end", "TF-IDF Sequence (ID Format):\n", "subheading")
        info_text.insert("end", f"  Formula: {tf_formula.display_name} × {idf_formula.display_name}\n\n", "label")
        
        # Build single line for ID format with all tokens
        if sequence.tokens:
            tfidf_line_parts = []
            for token in sequence.tokens:
                if token in {"<PAD>", "<UNK>"}:
                    continue
                tf_val = calculator.get_tf_by_token(doc_idx, token, tf_formula)
                idf_val = calculator.get_idf_by_token(token, idf_formula)
                tfidf_value = tf_val * idf_val
                if tfidf_value < self._min_tfidf_threshold:
                    continue
                token_id = result.vocabulary.get_index(token)
                tfidf_line_parts.append(f"<{token_id}:{tfidf_value:.4f}>")
            
            if tfidf_line_parts:
                tfidf_line = " ".join(tfidf_line_parts)
                info_text.insert("end", tfidf_line + "\n", "tfidf")
            else:
                info_text.insert("end", "(No tokens exceed the TF-IDF threshold)\n", "content")
        else:
            info_text.insert("end", "  (No tokens available)\n", "content")
        
        info_text.insert("end", "\n" + "-" * 100 + "\n\n", "")
        
        if isinstance(sequence.metadata, dict):
            orig_count = sequence.metadata.get("original_token_count", 0)
            filt_count = sequence.metadata.get("filtered_token_count", 0)
            info_text.insert("end", "METADATA\n", "heading")
            info_text.insert("end", f"Original token count: {orig_count}  |  Filtered token count: {filt_count}\n", "content")
        
        info_text.config(state="disabled")
        
        # Close button with modern styling
        btn_frame = tk.Frame(main_frame, bg=self.colors["bg_secondary"])
        btn_frame.pack(fill="x", pady=(10, 0))
        
        close_btn = tk.Button(
            btn_frame,
            text="Close",
            command=popup.destroy,
            font=("Segoe UI", 10, "bold"),
            bg=self.colors["text_secondary"],
            fg="white",
            activebackground=self.colors["text"],
            activeforeground="white",
            relief="flat",
            padx=30,
            pady=10,
            cursor="hand2",
        )
        close_btn.pack(side="right")

    def _on_save_tfidf_sequences(self) -> None:
        """Export TF-IDF sequences for the selected (or all) documents."""
        if self._last_result is None:
            messagebox.showinfo("No data", "Run the pipeline before exporting TF-IDF sequences.")
            return

        if self.docs_tree is None:
            # No docs tree in simplified UI, export all
            doc_indices = list(range(len(self._last_result.sequences)))
        else:
            scope = self.export_scope_var.get() if self.export_scope_var is not None else "Selected documents"
            if scope == "All documents":
                doc_indices = list(range(len(self._last_result.sequences)))
            else:
                selection = list(self.docs_tree.selection())
                if not selection:
                    messagebox.showwarning("No selection", "Select one or more documents to export.")
                    return
                doc_indices = []
                for item in selection:
                    try:
                        doc_indices.append(int(item))
                    except ValueError:
                        continue

        if not doc_indices:
            messagebox.showwarning("No documents", "No valid documents were found for export.")
            return

        default_dir = Path(self.output_dir_var.get().strip() or DEFAULT_OUTPUT_DIR)
        default_dir.mkdir(parents=True, exist_ok=True)
        
        # Get format without dot
        format_ext = self.export_format_var.get().lstrip('.')
        suggested_name = f"tfidf_sequences.{format_ext}" if len(doc_indices) > 1 else f"tfidf_{doc_indices[0] + 1}.{format_ext}"
        type_map = {
            "txt": ("Text files", "*.txt"),
            "csv": ("CSV files", "*.csv"),
            "json": ("JSON files", "*.json"),
        }
        preferred = type_map.get(format_ext, type_map["txt"])
        filetypes = [preferred] + [v for k, v in type_map.items() if v != preferred] + [("All files", "*.*")]
        save_path = filedialog.asksaveasfilename(
            title="Save TF-IDF Sequences",
            defaultextension=f".{format_ext}",
            initialdir=str(default_dir),
            initialfile=suggested_name,
            filetypes=filetypes,
        )
        if not save_path:
            return

        tf_formula, idf_formula, _, _ = self._get_selected_formulas()
        format_type = format_ext
        token_type = self.export_token_type_var.get()
        tfidf_mode = self.export_tfidf_mode_var.get()
        keep_repetitions = bool(self.export_keep_repetitions_var.get())
        
        try:
            if format_type == "txt":
                self._write_tfidf_txt(save_path, self._last_result, doc_indices, tf_formula, idf_formula, token_type, tfidf_mode, keep_repetitions=keep_repetitions)
            elif format_type == "json":
                self._write_tfidf_json(save_path, self._last_result, doc_indices, tf_formula, idf_formula, token_type, tfidf_mode, keep_repetitions=keep_repetitions)
            elif format_type == "csv":
                self._write_tfidf_csv(save_path, self._last_result, doc_indices, tf_formula, idf_formula, token_type, tfidf_mode, keep_repetitions=keep_repetitions)
        except Exception as exc:  # noqa: BLE001 - show error message
            messagebox.showerror("Export failed", f"Unable to save TF-IDF sequences:\n{exc}")
            return

        self.status_var.set(f"TF-IDF sequences saved: {save_path}")
        messagebox.showinfo("Export complete", f"TF-IDF sequences were saved to:\n{save_path}")

    def _on_save_tfidf_preprocessing(self) -> None:
        """Export TF-IDF sequences in ID format for preprocessing."""
        if self._last_result is None:
            messagebox.showinfo("No data", "Run the pipeline before exporting TF-IDF sequences.")
            return

        if self.docs_tree is None:
            return

        scope = self.export_scope_var.get() if self.export_scope_var is not None else "Selected documents"
        if scope == "All documents":
            doc_indices = list(range(len(self._last_result.sequences)))
        else:
            selection = list(self.docs_tree.selection())
            if not selection:
                messagebox.showwarning("No selection", "Select one or more documents to export.")
                return
            doc_indices = []
            for item in selection:
                try:
                    doc_indices.append(int(item))
                except ValueError:
                    continue

        if not doc_indices:
            messagebox.showwarning("No documents", "No valid documents were found for export.")
            return

        default_dir = Path(self.output_dir_var.get().strip() or DEFAULT_OUTPUT_DIR)
        default_dir.mkdir(parents=True, exist_ok=True)
        format_ext = self.export_format_var.get().lstrip(".")
        suggested_name = f"tfidf_preprocessing.{format_ext}" if len(doc_indices) > 1 else f"tfidf_preprocessing_{doc_indices[0] + 1}.{format_ext}"
        type_map = {
            "txt": ("Text files", "*.txt"),
            "csv": ("CSV files", "*.csv"),
            "json": ("JSON files", "*.json"),
        }
        preferred = type_map.get(format_ext, type_map["txt"])
        filetypes = [preferred] + [v for k, v in type_map.items() if v != preferred] + [("All files", "*.*")]
        save_path = filedialog.asksaveasfilename(
            title="Save TF-IDF Preprocessing",
            defaultextension=f".{format_ext}",
            initialdir=str(default_dir),
            initialfile=suggested_name,
            filetypes=filetypes,
        )
        if not save_path:
            return

        tf_formula, idf_formula, _, _ = self._get_selected_formulas()
        format_type = self.export_format_var.get().lstrip(".")
        token_type = self.export_token_type_var.get()
        tfidf_mode = self.export_tfidf_mode_var.get()
        keep_repetitions = bool(self.export_keep_repetitions_var.get())

        try:
            if format_type == "txt":
                self._write_tfidf_txt(save_path, self._last_result, doc_indices, tf_formula, idf_formula, token_type, tfidf_mode, keep_repetitions=keep_repetitions)
            elif format_type == "json":
                self._write_tfidf_json(save_path, self._last_result, doc_indices, tf_formula, idf_formula, token_type, tfidf_mode, keep_repetitions=keep_repetitions)
            elif format_type == "csv":
                self._write_tfidf_csv(save_path, self._last_result, doc_indices, tf_formula, idf_formula, token_type, tfidf_mode, keep_repetitions=keep_repetitions)
        except Exception as exc:  # noqa: BLE001 - show error message
            messagebox.showerror("Export failed", f"Unable to save TF-IDF preprocessing:\n{exc}")
            return

        self.status_var.set(f"TF-IDF preprocessing saved: {save_path}")
        messagebox.showinfo("Export complete", f"TF-IDF preprocessing was saved to:\n{save_path}")

    def _write_tfidf_txt(self, path: str, result: "PipelineResult", doc_indices: list[int], tf_formula: TFFormula, idf_formula: IDFFormula, token_type: str, tfidf_mode: str = "Raw TF-IDF", keep_repetitions: bool = True) -> None:
        """Write TF-IDF sequences in text format: <Label>\t<(token_repr,value)>."""
        calculator = result.tfidf_calculator
        vocabulary = result.vocabulary
        special_tokens = {"<PAD>", "<UNK>"}
        token_mode = self._normalize_token_export_mode(token_type)
        idf_vector = calculator.get_idf_vector(idf_formula)
        tfidf_feature_index = (
            self._build_tfidf_feature_index(result)
            if tfidf_mode == "L2-normalized TF-IDF"
            else None
        )

        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            for doc_index in doc_indices:
                sequence = result.sequences[doc_index]
                label = str(sequence.document_id).split("#", 1)[0]
                tf_vector = calculator.get_tf_vector(doc_index, tf_formula)

                formatted_tokens: list[str] = []
                seen_tokens: set[str] = set()
                for token in sequence.tokens:
                    if token in special_tokens:
                        continue
                    if not keep_repetitions:
                        if token in seen_tokens:
                            continue
                        seen_tokens.add(token)
                    token_index = vocabulary.get_index(token)
                    tf_val = tf_vector.get(token_index, 0.0)
                    idf_val = idf_vector.get(token_index, 0.0)
                    tfidf_value = self._get_export_tfidf_value(
                        result,
                        doc_index,
                        token,
                        tf_val * idf_val,
                        tfidf_mode,
                        tfidf_feature_index=tfidf_feature_index,
                    )
                    if tfidf_value < self._min_tfidf_threshold:
                        continue

                    token_repr = self._format_token_repr(token, token_index, token_mode)
                    formatted_tokens.append(f"({token_repr},{tfidf_value:.6f})")

                if formatted_tokens:
                    handle.write(f"{label}\t<{' '.join(formatted_tokens)}>\n")
                else:
                    handle.write(f"{label}\t(No tokens exceed threshold)\n")

    def _write_tfidf_json(self, path: str, result: "PipelineResult", doc_indices: list[int], tf_formula: TFFormula, idf_formula: IDFFormula, token_type: str, tfidf_mode: str = "Raw TF-IDF", keep_repetitions: bool = True) -> None:
        """Write TF-IDF sequences in JSON format."""
        import json
        calculator = result.tfidf_calculator
        vocabulary = result.vocabulary
        special_tokens = {"<PAD>", "<UNK>"}
        token_mode = self._normalize_token_export_mode(token_type)
        idf_vector = calculator.get_idf_vector(idf_formula)
        tfidf_feature_index = (
            self._build_tfidf_feature_index(result)
            if tfidf_mode == "L2-normalized TF-IDF"
            else None
        )

        documents = []
        for doc_index in doc_indices:
            sequence = result.sequences[doc_index]
            label = str(sequence.document_id).split("#", 1)[0]
            tf_vector = calculator.get_tf_vector(doc_index, tf_formula)

            if keep_repetitions:
                ordered_items: list[dict[str, object]] = []
                for token in sequence.tokens:
                    if token in special_tokens:
                        continue
                    token_index = vocabulary.get_index(token)
                    tf_val = tf_vector.get(token_index, 0.0)
                    idf_val = idf_vector.get(token_index, 0.0)
                    tfidf_value = self._get_export_tfidf_value(
                        result,
                        doc_index,
                        token,
                        tf_val * idf_val,
                        tfidf_mode,
                        tfidf_feature_index=tfidf_feature_index,
                    )
                    if tfidf_value < self._min_tfidf_threshold:
                        continue
                    if token_mode == "id":
                        ordered_items.append({"token_id": token_index, "weight": round(tfidf_value, 6)})
                    elif token_mode == "both":
                        ordered_items.append({"token_id": token_index, "token": token, "weight": round(tfidf_value, 6)})
                    else:
                        ordered_items.append({"token": token, "weight": round(tfidf_value, 6)})
                documents.append({
                    "label": label,
                    "sequence": ordered_items,
                })
            else:
                tfidf_data = {}
                seen_tokens: set[str] = set()
                for token in sequence.tokens:
                    if token in special_tokens or token in seen_tokens:
                        continue
                    seen_tokens.add(token)
                    token_index = vocabulary.get_index(token)
                    tf_val = tf_vector.get(token_index, 0.0)
                    idf_val = idf_vector.get(token_index, 0.0)
                    tfidf_value = self._get_export_tfidf_value(
                        result,
                        doc_index,
                        token,
                        tf_val * idf_val,
                        tfidf_mode,
                        tfidf_feature_index=tfidf_feature_index,
                    )
                    if tfidf_value < self._min_tfidf_threshold:
                        continue
                    token_repr = self._format_token_repr(token, token_index, token_mode)
                    tfidf_data[token_repr] = round(tfidf_value, 6)
                documents.append({
                    "label": label,
                    "tfidf": tfidf_data,
                })

        data = {
            "documents": documents,
            "tf_formula": tf_formula.display_name,
            "idf_formula": idf_formula.display_name,
            "tfidf_mode": tfidf_mode,
            "keep_repetitions": keep_repetitions,
            "min_threshold": self._min_tfidf_threshold,
        }

        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)

    def _write_tfidf_csv(self, path: str, result: "PipelineResult", doc_indices: list[int], tf_formula: TFFormula, idf_formula: IDFFormula, token_type: str, tfidf_mode: str = "Raw TF-IDF", keep_repetitions: bool = True) -> None:
        """Write TF-IDF sequences in CSV format with detailed per-token information."""
        import csv
        from collections import Counter
        calculator = result.tfidf_calculator
        vocabulary = result.vocabulary
        special_tokens = {"<PAD>", "<UNK>"}
        total_documents = calculator.get_total_documents()
        token_mode = self._normalize_token_export_mode(token_type)
        idf_vector = calculator.get_idf_vector(idf_formula)
        tfidf_feature_index = (
            self._build_tfidf_feature_index(result)
            if tfidf_mode == "L2-normalized TF-IDF"
            else None
        )

        with open(path, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle, delimiter=";")
            header = ["document_id", "label"]
            if keep_repetitions:
                header.append("position")
            if token_mode == "both":
                header.extend(["token_id", "token"])
            else:
                header.append("token")
            header.extend(["f", "total_tokens_in_doc", "TF", "N", "nt", "IDF", tfidf_mode])
            writer.writerow(header)

            for doc_index in doc_indices:
                sequence = result.sequences[doc_index]
                metadata = sequence.metadata if isinstance(sequence.metadata, dict) else {}
                label = str(sequence.document_id).split("#", 1)[0]
                document_id = str(metadata.get("filename") or sequence.document_id)
                total_tokens = len(sequence.tokens)
                token_counter = Counter(t for t in sequence.tokens if t not in special_tokens)
                tf_vector = calculator.get_tf_vector(doc_index, tf_formula)

                if keep_repetitions:
                    emit_tokens: list[tuple[int, str]] = []
                    pos = 0
                    for token in sequence.tokens:
                        if token in special_tokens:
                            continue
                        pos += 1
                        emit_tokens.append((pos, token))
                else:
                    # Deterministic order: first appearance in the document.
                    seen: set[str] = set()
                    emit_tokens = []
                    for token in sequence.tokens:
                        if token in special_tokens or token in seen:
                            continue
                        seen.add(token)
                        emit_tokens.append((0, token))

                for pos, token in emit_tokens:
                    token_index = vocabulary.get_index(token)
                    tf_val = tf_vector.get(token_index, 0.0)
                    idf_val = idf_vector.get(token_index, 0.0)
                    tfidf_value = self._get_export_tfidf_value(
                        result,
                        doc_index,
                        token,
                        tf_val * idf_val,
                        tfidf_mode,
                        tfidf_feature_index=tfidf_feature_index,
                    )

                    if tfidf_value < self._min_tfidf_threshold:
                        continue

                    f = int(token_counter.get(token, 0))
                    N = total_documents
                    nt = calculator.get_document_frequency(token)

                    row: list[object] = [document_id, label]
                    if keep_repetitions:
                        row.append(pos)
                    if token_mode == "both":
                        row.extend([token_index, token])
                    else:
                        row.append(str(token_index) if token_mode == "id" else token)
                    row.extend([
                        f,
                        total_tokens,
                        f"{tf_val:.6f}",
                        N,
                        nt,
                        f"{idf_val:.6f}",
                        f"{tfidf_value:.6f}",
                    ])
                    writer.writerow(row)

    @staticmethod
    def _get_export_tfidf_value(
        result: "PipelineResult",
        doc_index: int,
        token: str,
        raw_value: float,
        tfidf_mode: str,
        tfidf_feature_index: dict[str, int] | None = None,
    ) -> float:
        """Selects raw or final L2-normalized TF-IDF for an export."""
        if tfidf_mode == "L2-normalized TF-IDF":
            if tfidf_feature_index is not None:
                token_index = tfidf_feature_index.get(token)
                if token_index is None:
                    return 0.0
            else:
                try:
                    token_index = result.tfidf_feature_names.index(token)
                except ValueError:
                    return 0.0
            vector = result.tfidf_vectors[doc_index].sparse_vector or {}
            return vector.get(token_index, 0.0)
        return raw_value

    @staticmethod
    def _clear_treeview(tree: ttk.Treeview) -> None:
        for item in tree.get_children():
            tree.delete(item)

    def _open_output_folder(self) -> None:
        if not self._last_outputs:
            return
        output_dir = Path(next(iter(self._last_outputs.values()))).parent
        self._open_path(output_dir)

    def _open_html_report(self) -> None:
        if not self._last_outputs:
            return
        html_path = self._last_outputs.get("html_report")
        if not html_path:
            messagebox.showinfo("No HTML report", "The last pipeline run did not generate an HTML report.")
            return
        self._open_path(Path(html_path))

    def _search_by_term(self) -> None:
        """Search and highlight a specific term in the formula results."""
        if self._last_result is None or self.formulas_tree is None:
            return
        
        # Create dialog for term search
        search_dialog = tk.Toplevel(self.root)
        search_dialog.title("Search by Term")
        search_dialog.geometry("400x150")
        search_dialog.transient(self.root)
        
        ttk.Label(search_dialog, text="Enter term to search:", font=("Segoe UI", 10)).pack(pady=10)
        
        term_var = tk.StringVar()
        term_entry = ttk.Entry(search_dialog, textvariable=term_var, width=40)
        term_entry.pack(pady=5)
        term_entry.focus()
        
        def do_search():
            term_text = term_var.get().strip()
            if not term_text:
                return

            if self.formulas_search_var is not None:
                self.formulas_search_var.set(term_text)

            self._on_formulas_search()

            if self.formulas_tree is not None and self.formulas_tree.selection():
                search_dialog.destroy()
        
        ttk.Button(search_dialog, text="Search", command=do_search).pack(pady=10)
        
        # Bind Enter key
        term_entry.bind("<Return>", lambda e: do_search())
    
    def _on_formula_row_double_click(self, event) -> None:  # type: ignore[no-untyped-def]
        """Show detailed calculation window for a specific term."""
        if self.formulas_tree is None or self._last_result is None or self.formula_doc_combo is None:
            return
        
        selection = self.formulas_tree.selection()
        if not selection:
            return
        
        item = selection[0]
        values = self.formulas_tree.item(item, "values")
        if not values or len(values) < 5:
            return
        
        term = values[0]
        term_count_str = values[1]
        tf_val = float(values[2])
        idf_val = float(values[3])
        tfidf_val = float(values[4])
        
        # Check if we're in "All documents" mode
        selected_doc = self.formula_doc_combo.current()
        is_all_documents = (selected_doc == 0)
        
        # Get current formula info
        tf_formula, idf_formula, tf_selection, idf_selection = self._get_selected_formulas()
        
        if is_all_documents:
            self._show_all_documents_detail(term, term_count_str, tf_val, idf_val, tfidf_val, 
                                            tf_formula, idf_formula, tf_selection, idf_selection)
        else:
            actual_doc_index = selected_doc - 1
            self._show_single_document_detail(term, term_count_str, tf_val, idf_val, tfidf_val,
                                              tf_formula, idf_formula, tf_selection, idf_selection, actual_doc_index)
    
    def _show_all_documents_detail(self, term: str, term_count_str: str, avg_tf: float, idf_val: float, 
                                   avg_tfidf: float, tf_formula: TFFormula, idf_formula: IDFFormula,
                                   tf_selection: int, idf_selection: int) -> None:
        """Show detailed calculation for All Documents view."""
        result = self._last_result
        if not result:
            return
        
        calculator = result.tfidf_calculator
        total_docs = len(result.tfidf_vectors)
        
        # Get TF values and details for each document
        doc_tf_details = []
        tf_sum = 0.0
        for doc_idx in range(total_docs):
            doc_tf = calculator.get_tf_by_token(doc_idx, term, tf_formula)
            tf_sum += doc_tf
            
            # Get substitution details for this document
            if doc_tf > 0:
                term_count = calculator.get_term_count(doc_idx, term)
                total_terms = calculator.get_total_terms_in_document(doc_idx)
                max_count = calculator.get_max_term_count_in_document(doc_idx)
                
                # Build substitution based on formula
                if tf_formula == TFFormula.BINARY:
                    subst = "1"
                elif tf_formula == TFFormula.RAW_COUNT:
                    subst = f"{term_count}"
                elif tf_formula == TFFormula.TERM_FREQUENCY:
                    subst = f"{term_count}/{total_terms}"
                elif tf_formula == TFFormula.LOG_NORMALIZATION:
                    subst = f"log(1 + {term_count})"
                elif tf_formula == TFFormula.DOUBLE_NORMALIZATION_05:
                    subst = f"0.5 + 0.5 × {term_count}/{max_count}"
                else:  # DOUBLE_NORMALIZATION_K
                    subst = f"0.5 + 0.5 × {term_count}/{max_count}"
                
                doc_tf_details.append((doc_idx, doc_tf, subst))
        
        # Calculate correct average (sum of all TF / total documents)
        correct_avg_tf = tf_sum / total_docs if total_docs > 0 else 0.0
        
        tf_names = [
            "Binary", "Raw Count", "Term Frequency",
            "Log Normalization", "Double Normalization 0.5", "Double Normalization K"
        ]
        
        idf_names = [
            "Unary", "IDF", "IDF Smooth", "IDF Max", "IDF Probabilistic"
        ]
        
        # Create modern detail window
        detail = tk.Toplevel(self.root)
        detail.title(f"TF-IDF Calculation: {term}")
        detail.geometry("900x650")
        detail.minsize(850, 600)
        detail.configure(bg=self.colors["bg_secondary"])
        
        # Header
        header = tk.Frame(detail, bg=self.colors["primary"], height=60)
        header.pack(fill="x")
        header.pack_propagate(False)
        
        tk.Label(
            header,
            text=f"Summary: {term} (All Documents)",
            font=("Segoe UI", 14, "bold"),
            fg="white",
            bg=self.colors["primary"],
        ).pack(anchor="w", padx=25, pady=15)
        
        metrics_frame = tk.Frame(detail, bg=self.colors["bg_secondary"], padx=15, pady=5)
        metrics_frame.pack(fill="x")
        metric_cards = [
            ("Occurrences", f"{len(doc_tf_details)}/{total_docs}", "Docs containing this term"),
            ("Avg TF", f"{correct_avg_tf:.5f}", "Mean term frequency"),
            ("IDF", f"{idf_val:.5f}", "Inverse document frequency"),
            ("Avg TF-IDF", f"{avg_tfidf:.5f}", "Reported value"),
        ]
        for idx, (title, value, subtitle) in enumerate(metric_cards):
            card = tk.Frame(metrics_frame, bg=self.colors["bg"], padx=14, pady=10)
            card.grid(row=0, column=idx, sticky="nsew", padx=5)
            metrics_frame.columnconfigure(idx, weight=1)
            tk.Label(card, text=title, font=("Segoe UI", 9, "bold"), fg=self.colors["text_secondary"], bg=self.colors["bg"]).pack(anchor="w")
            tk.Label(card, text=value, font=("Segoe UI", 13, "bold"), fg=self.colors["primary"], bg=self.colors["bg"]).pack(anchor="w", pady=(4, 0))
            tk.Label(card, text=subtitle, font=("Segoe UI", 8), fg=self.colors["text_secondary"], bg=self.colors["bg"]).pack(anchor="w")

        # Content frame
        content_frame = tk.Frame(detail, bg=self.colors["bg_secondary"], padx=15, pady=15)
        content_frame.pack(fill="both", expand=True)
        
        # Scrolled text with modern styling
        content = ScrolledText(
            content_frame,
            wrap="word",
            font=("Consolas", 9),
            bg=self.colors["bg"],
            fg=self.colors["text"],
            relief="flat",
            borderwidth=0,
            padx=12,
            pady=12,
        )
        content.pack(fill="both", expand=True)
        
        # Get formula details with substitution
        tf_formula_text, tf_substitution = self._get_tf_formula_with_substitution(
            tf_formula, term, -1, calculator, total_docs
        )
        
        idf_formula_text, idf_substitution = self._get_idf_formula_with_substitution(
            idf_formula, term, calculator, total_docs
        )
        
        # Configure tags for colored sections
        content.tag_configure("heading", font=("Segoe UI", 10, "bold"), foreground=self.colors["primary"])
        content.tag_configure("subheading", font=("Segoe UI", 9, "bold"), foreground=self.colors["text"])
        content.tag_configure("formula", font=("Consolas", 9), foreground=self.colors["accent"])
        content.tag_configure("value", font=("Consolas", 9, "bold"), foreground=self.colors["success"])
        
        # Build detailed explanation with better formatting
        content.insert("end", "TERM INFORMATION\n", "heading")
        content.insert("end", f"Term: {term}  |  Document occurrences: {term_count_str}\n\n", "subheading")
        
        content.insert("end", "-" * 90 + "\n\n", "")
        
        content.insert("end", "TF (TERM FREQUENCY) PER DOCUMENT\n", "heading")
        content.insert("end", f"Formula: {tf_names[tf_selection]}\n", "subheading")
        content.insert("end", f"{tf_formula_text}\n\n", "formula")
        
        content.insert("end", "Per-Document TF Values:\n", "subheading")
        # Show only documents where term appears (TF > 0)
        for doc_idx, doc_tf, subst in doc_tf_details:
            doc_label = f"Document #{doc_idx + 1}"
            content.insert("end", f"  • {doc_label}: TF = {subst} = ", "")
            content.insert("end", f"{doc_tf:.6f}\n", "value")
        
        content.insert("end", "\n" + "-" * 90 + "\n\n", "")
        
        content.insert("end", "AVERAGE TF CALCULATION\n", "heading")
        content.insert("end", "AVG TF = (Sum of all TF values) / (Total documents)\n", "formula")
        content.insert("end", f"AVG TF = {tf_sum:.6f} / {total_docs}\n", "formula")
        content.insert("end", "AVG TF = ", "formula")
        content.insert("end", f"{correct_avg_tf:.6f}\n\n", "value")
        
        content.insert("end", "-" * 90 + "\n\n", "")
        
        content.insert("end", "IDF (INVERSE DOCUMENT FREQUENCY)\n", "heading")
        content.insert("end", f"Formula: {idf_names[idf_selection]}\n", "subheading")
        content.insert("end", f"{idf_formula_text}\n\n", "formula")
        
        content.insert("end", "Substitution:\n", "subheading")
        content.insert("end", f"{idf_substitution}\n\n", "formula")
        
        content.insert("end", "Result: IDF = ", "subheading")
        content.insert("end", f"{idf_val:.6f}\n\n", "value")
        
        content.insert("end", "-" * 90 + "\n\n", "")
        
        content.insert("end", "AVERAGE TF-IDF CALCULATION\n", "heading")
        content.insert("end", "AVG TF-IDF = AVG TF × IDF\n", "formula")
        content.insert("end", f"AVG TF-IDF = {correct_avg_tf:.6f} × {idf_val:.6f}\n", "formula")
        content.insert("end", "AVG TF-IDF = ", "formula")
        content.insert("end", f"{correct_avg_tf * idf_val:.6f}\n", "value")
        
        content.config(state="disabled")
        
        # Close button with modern styling
        btn_frame = tk.Frame(content_frame, bg=self.colors["bg_secondary"])
        btn_frame.pack(fill="x", pady=(10, 0))
        
        close_btn = tk.Button(
            btn_frame,
            text="Close",
            command=detail.destroy,
            font=("Segoe UI", 10, "bold"),
            bg=self.colors["text_secondary"],
            fg="white",
            activebackground=self.colors["text"],
            activeforeground="white",
            relief="flat",
            padx=30,
            pady=10,
            cursor="hand2",
        )
        close_btn.pack(side="right")
    
    def _show_single_document_detail(self, term: str, term_count_str: str, tf_val: float, idf_val: float,
                                     tfidf_val: float, tf_formula: TFFormula, idf_formula: IDFFormula,
                                     tf_selection: int, idf_selection: int, doc_index: int) -> None:
        """Show detailed calculation for single document view."""
        result = self._last_result
        if not result:
            return
        
        calculator = result.tfidf_calculator
        total_docs = len(result.tfidf_vectors)
        
        tf_names = [
            "Binary", "Raw Count", "Term Frequency",
            "Log Normalization", "Double Normalization 0.5", "Double Normalization K"
        ]
        
        idf_names = [
            "Unary", "IDF", "IDF Smooth", "IDF Max", "IDF Probabilistic"
        ]
        
        # Create modern detail window
        detail = tk.Toplevel(self.root)
        doc_label = self._get_document_label(result, doc_index) if result else f"Document #{doc_index + 1}"
        detail.title(f"TF-IDF Calculation: {term}")
        detail.geometry("900x600")
        detail.minsize(850, 550)
        detail.configure(bg=self.colors["bg_secondary"])
        
        # Header
        header = tk.Frame(detail, bg=self.colors["primary"], height=60)
        header.pack(fill="x")
        header.pack_propagate(False)
        
        tk.Label(
            header,
            text=f"📐 {term} ({doc_label})",
            font=("Segoe UI", 14, "bold"),
            fg="white",
            bg=self.colors["primary"],
        ).pack(anchor="w", padx=25, pady=15)
        
        metrics_frame = tk.Frame(detail, bg=self.colors["bg_secondary"], padx=15, pady=5)
        metrics_frame.pack(fill="x")
        metric_cards = [
            ("Term Count", term_count_str, "Occurrences inside document"),
            ("TF", f"{tf_val:.5f}", "Selected TF formula"),
            ("IDF", f"{idf_val:.5f}", "Selected IDF formula"),
            ("TF-IDF", f"{tfidf_val:.5f}", "Resulting weight"),
        ]
        for idx, (title, value, subtitle) in enumerate(metric_cards):
            card = tk.Frame(metrics_frame, bg=self.colors["bg"], padx=14, pady=10)
            card.grid(row=0, column=idx, sticky="nsew", padx=5)
            metrics_frame.columnconfigure(idx, weight=1)
            tk.Label(card, text=title, font=("Segoe UI", 9, "bold"), fg=self.colors["text_secondary"], bg=self.colors["bg"]).pack(anchor="w")
            tk.Label(card, text=value, font=("Segoe UI", 13, "bold"), fg=self.colors["primary"], bg=self.colors["bg"]).pack(anchor="w", pady=(4, 0))
            tk.Label(card, text=subtitle, font=("Segoe UI", 8), fg=self.colors["text_secondary"], bg=self.colors["bg"]).pack(anchor="w")

        # Content frame
        content_frame = tk.Frame(detail, bg=self.colors["bg_secondary"], padx=15, pady=15)
        content_frame.pack(fill="both", expand=True)
        
        # Scrolled text with modern styling
        content = ScrolledText(
            content_frame,
            wrap="word",
            font=("Consolas", 9),
            bg=self.colors["bg"],
            fg=self.colors["text"],
            relief="flat",
            borderwidth=0,
            padx=12,
            pady=12,
        )
        content.pack(fill="both", expand=True)
        
        # Get formula details with substitution
        tf_formula_text, tf_substitution = self._get_tf_formula_with_substitution(
            tf_formula, term, doc_index, calculator, total_docs
        )
        
        idf_formula_text, idf_substitution = self._get_idf_formula_with_substitution(
            idf_formula, term, calculator, total_docs
        )
        
        # Configure tags for colored sections
        content.tag_configure("heading", font=("Segoe UI", 10, "bold"), foreground=self.colors["primary"])
        content.tag_configure("subheading", font=("Segoe UI", 9, "bold"), foreground=self.colors["text"])
        content.tag_configure("formula", font=("Consolas", 9), foreground=self.colors["accent"])
        content.tag_configure("value", font=("Consolas", 9, "bold"), foreground=self.colors["success"])
        
        # Build detailed explanation with modern formatting
        content.insert("end", "TERM INFORMATION\n", "heading")
        content.insert("end", f"Term: {term}  |  Term Count: {term_count_str}\n\n", "subheading")
        
        content.insert("end", "-" * 90 + "\n\n", "")
        
        content.insert("end", "TF (TERM FREQUENCY) CALCULATION\n", "heading")
        content.insert("end", f"Formula: {tf_names[tf_selection]}\n", "subheading")
        content.insert("end", f"{tf_formula_text}\n\n", "formula")
        
        content.insert("end", "Substitution:\n", "subheading")
        content.insert("end", f"{tf_substitution}\n\n", "formula")
        
        content.insert("end", "Result: TF = ", "subheading")
        content.insert("end", f"{tf_val:.6f}\n\n", "value")
        
        content.insert("end", "-" * 90 + "\n\n", "")
        
        content.insert("end", "IDF (INVERSE DOCUMENT FREQUENCY) CALCULATION\n", "heading")
        content.insert("end", f"Formula: {idf_names[idf_selection]}\n", "subheading")
        content.insert("end", f"{idf_formula_text}\n\n", "formula")
        
        content.insert("end", "Substitution:\n", "subheading")
        content.insert("end", f"{idf_substitution}\n\n", "formula")
        
        content.insert("end", "Result: IDF = ", "subheading")
        content.insert("end", f"{idf_val:.6f}\n\n", "value")
        
        content.insert("end", "-" * 90 + "\n\n", "")
        
        content.insert("end", "TF-IDF CALCULATION\n", "heading")
        content.insert("end", "TF-IDF = TF × IDF\n", "formula")
        content.insert("end", f"TF-IDF = {tf_val:.6f} × {idf_val:.6f}\n", "formula")
        content.insert("end", "TF-IDF = ", "formula")
        content.insert("end", f"{tfidf_val:.6f}\n", "value")
        
        content.config(state="disabled")
        
        # Close button with modern styling
        btn_frame = tk.Frame(content_frame, bg=self.colors["bg_secondary"])
        btn_frame.pack(fill="x", pady=(10, 0))
        
        close_btn = tk.Button(
            btn_frame,
            text="Close",
            command=detail.destroy,
            font=("Segoe UI", 10, "bold"),
            bg=self.colors["text_secondary"],
            fg="white",
            activebackground=self.colors["text"],
            activeforeground="white",
            relief="flat",
            padx=30,
            pady=10,
            cursor="hand2",
        )
        close_btn.pack(side="right")
    
    def _get_tf_formula_with_substitution(self, tf_formula: TFFormula, term: str, doc_index: int,
                                          calculator, total_docs: int) -> tuple[str, str]:
        """Get TF formula text and substitution details."""
        if doc_index < 0:
            # All documents mode - return generic formula
            formulas = {
                TFFormula.BINARY: ("TF = 1 if term appears in document, else 0", ""),
                TFFormula.RAW_COUNT: ("TF = f(t,d) [raw count of term in document]", ""),
                TFFormula.TERM_FREQUENCY: ("TF = f(t,d) / Σf(t',d)", ""),
                TFFormula.LOG_NORMALIZATION: ("TF = log(1 + f(t,d))", ""),
                TFFormula.DOUBLE_NORMALIZATION_05: ("TF = 0.5 + 0.5 × f(t,d) / max{f(t',d)}", ""),
                TFFormula.DOUBLE_NORMALIZATION_K: ("TF = K + (1-K) × f(t,d) / max{f(t',d)}", "")
            }
            return formulas.get(tf_formula, ("", ""))
        
        # Single document mode - get actual values
        term_count = calculator.get_term_count(doc_index, term)
        total_terms = calculator.get_total_terms_in_document(doc_index)
        max_count = calculator.get_max_term_count_in_document(doc_index)
        
        if tf_formula == TFFormula.BINARY:
            formula = "TF = 1 if term appears, else 0"
            subst = f"TF = 1 (term '{term}' appears in document)"
        elif tf_formula == TFFormula.RAW_COUNT:
            formula = "TF = f(t,d)"
            subst = f"TF = {term_count}"
        elif tf_formula == TFFormula.TERM_FREQUENCY:
            formula = "TF = f(t,d) / Σf(t',d)"
            subst = f"TF = {term_count} / {total_terms} = {term_count / total_terms if total_terms > 0 else 0:.6f}"
        elif tf_formula == TFFormula.LOG_NORMALIZATION:
            formula = "TF = log(1 + f(t,d))"
            subst = f"TF = log(1 + {term_count}) = log({1 + term_count}) = {calculator.get_tf_by_token(doc_index, term, tf_formula):.6f}"
        elif tf_formula == TFFormula.DOUBLE_NORMALIZATION_05:
            formula = "TF = 0.5 + 0.5 × f(t,d) / max{{f(t',d)}}"
            subst = f"TF = 0.5 + 0.5 × {term_count} / {max_count} = 0.5 + {0.5 * term_count / max_count if max_count > 0 else 0:.6f} = {calculator.get_tf_by_token(doc_index, term, tf_formula):.6f}"
        else:  # DOUBLE_NORMALIZATION_K
            K = 0.5
            formula = f"TF = {K} + {1-K} × f(t,d) / max{{f(t',d)}}"
            subst = f"TF = {K} + {1-K} × {term_count} / {max_count} = {K} + {(1-K) * term_count / max_count if max_count > 0 else 0:.6f} = {calculator.get_tf_by_token(doc_index, term, tf_formula):.6f}"
        
        return formula, subst
    
    def _get_idf_formula_with_substitution(self, idf_formula: IDFFormula, term: str,
                                           calculator, total_docs: int) -> tuple[str, str]:
        """Get IDF formula text and substitution details."""
        doc_freq = calculator.get_document_frequency(term)
        max_doc_freq = total_docs  # Assuming max is total docs for now
        
        if idf_formula == IDFFormula.UNARY:
            formula = "IDF = 1.0 [no weighting]"
            subst = "IDF = 1.0"
        elif idf_formula == IDFFormula.IDF:
            formula = "IDF = log(N / df)"
            subst = f"IDF = log({total_docs} / {doc_freq}) = log({total_docs / doc_freq if doc_freq > 0 else 0:.6f}) = {calculator.get_idf_by_token(term, idf_formula):.6f}"
        elif idf_formula == IDFFormula.IDF_SMOOTH:
            formula = "IDF = log((N + 1) / (df + 1)) + 1"
            subst = f"IDF = log(({total_docs} + 1) / ({doc_freq} + 1)) + 1\n    = log({total_docs + 1} / {doc_freq + 1}) + 1\n    = log({(total_docs + 1) / (doc_freq + 1):.6f}) + 1\n    = {calculator.get_idf_by_token(term, idf_formula):.6f}"
        elif idf_formula == IDFFormula.IDF_MAX:
            formula = "IDF = log(max_df / df)"
            subst = f"IDF = log({max_doc_freq} / {doc_freq}) = log({max_doc_freq / doc_freq if doc_freq > 0 else 0:.6f}) = {calculator.get_idf_by_token(term, idf_formula):.6f}"
        else:  # IDF_PROBABILISTIC
            formula = "IDF = log((N - df) / df)"
            subst = f"IDF = log(({total_docs} - {doc_freq}) / {doc_freq}) = log({total_docs - doc_freq} / {doc_freq}) = log({(total_docs - doc_freq) / doc_freq if doc_freq > 0 else 0:.6f}) = {calculator.get_idf_by_token(term, idf_formula):.6f}"
        
        return formula, subst

    @staticmethod
    def _open_path(path: Path) -> None:
        try:
            if path.is_dir():
                SequencerTkApp._open_directory(path)
            else:
                webbrowser.open_new_tab(path.as_uri())
        except Exception as exc:  # noqa: BLE001 - best effort
            messagebox.showerror("Open path", f"Unable to open {path}: {exc}")

    @staticmethod
    def _open_directory(path: Path) -> None:
        if platform.system() == "Windows":
            os.startfile(path)  # type: ignore[attr-defined]
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(self) -> None:
        self.root.mainloop()


def launch_app() -> None:
    """Instantiate and run the modern Tkinter app."""
    try:
        from ..utils.warmup import verify_dependencies, warm_up_full

        verify_dependencies()
        warm_up_full()
    except Exception:
        pass
    app = SequencerTkApp()
    app.run()


def main() -> None:
    """Entry point for the modern UI."""
    launch_app()


if __name__ == "__main__":  # pragma: no cover - module execution
    launch_app()
