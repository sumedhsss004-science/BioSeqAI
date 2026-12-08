from cProfile import label
import gc
from pyexpat import features, model

import customtkinter as ctk
from tkinter import filedialog, messagebox
import random
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
    )
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from utils import (
    identify_sequence_type, 
    calculate_gc_content, 
    calculate_at_content, 
    reverse_complement,
    transcribe_dna,
    translate_dna,
    find_orfs,
    protein_length,
    amino_acid_composition,
    protein_molecular_weight,
    protein_isoelectric_point,
    protein_gravy
    )

# Appearance
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class BioSeqAI:

    def __init__(self):

        # -----------------------------
        # Main Window
        # -----------------------------
        self.app = ctk.CTk()

        self.app.title("BioSeqAI - Bioinformatics Sequence Analyzer")
        self.app.geometry("1100x750")

        # -----------------------------
        # Title
        # -----------------------------
        title = ctk.CTkLabel(
            self.app,
            text="🧬 BioSeqAI",
            font=("Arial", 32, "bold")
        )
        title.pack(pady=(20, 5))

        subtitle = ctk.CTkLabel(
            self.app,
            text="Intelligent Bioinformatics Sequence Analyzer",
            font=("Arial", 16)
        )
        subtitle.pack(pady=(0, 15))

        # -----------------------------
        # Main Tab View
        # -----------------------------
        self.tabview = ctk.CTkTabview(self.app)

        self.tabview.pack(
            fill="both",
            expand=True,
            padx=25,
            pady=15
        )

        # Create tabs
        self.sequence_tab = self.tabview.add("Sequence Analysis")
        self.orf_tab = self.tabview.add("ORF Analysis")
        self.protein_tab = self.tabview.add("Protein Analysis")
        self.graph_tab = self.tabview.add("Graphs")
        self.ml_tab = self.tabview.add("Sequence Classification")
        self.report_tab = self.tabview.add("Reports")

        # Build tabs
        self.create_sequence_tab()
        self.create_orf_tab()
        self.create_protein_tab()
        self.create_graph_tab()
        self.create_ml_tab()
        self.create_report_tab()

    # =========================================================
    # SEQUENCE ANALYSIS TAB
    # =========================================================

    def create_sequence_tab(self):

        input_label = ctk.CTkLabel(
            self.sequence_tab,
            text="Enter DNA / RNA / Protein Sequence",
            font=("Arial", 18, "bold")
        )

        input_label.pack(pady=(20, 10))

        # Sequence input
        self.sequence_box = ctk.CTkTextbox(
            self.sequence_tab,
            height=150
        )

        self.sequence_box.pack(
            fill="x",
            padx=30,
            pady=10
        )

        # Button frame
        button_frame = ctk.CTkFrame(
            self.sequence_tab,
            fg_color="transparent"
        )

        button_frame.pack(pady=15)

        analyze_button = ctk.CTkButton(
            button_frame,
            text="🔍 Analyze Sequence",
            width=200,
            height=40,
            command=self.analyze_sequence
        )

        analyze_button.grid(row=0, column=0, padx=10)

        clear_button = ctk.CTkButton(
            button_frame,
            text="🗑 Clear",
            width=120,
            height=40,
            command=self.clear_sequence
        )

        clear_button.grid(row=0, column=1, padx=10)

        fasta_button = ctk.CTkButton(
            button_frame,
            text="📂 Load FASTA",
            width=150,
            height=40,
            command=self.load_fasta
        )

        fasta_button.grid(row=0, column=2, padx=10)

        # Results label
        result_label = ctk.CTkLabel(
            self.sequence_tab,
            text="Analysis Results",
            font=("Arial", 20, "bold")
        )

        result_label.pack(pady=(15, 5))

        # Results box
        self.result_box = ctk.CTkTextbox(
            self.sequence_tab,
            height=280
        )

        self.result_box.pack(
            fill="both",
            expand=True,
            padx=30,
            pady=10
        )

    # =========================================================
    # ORF TAB
    # =========================================================

    def create_orf_tab(self):

        label = ctk.CTkLabel(
            self.orf_tab,
            text="Open Reading Frame (ORF) Analysis",
            font=("Arial", 22, "bold")
        )

        label.pack(pady=20)

        info = ctk.CTkLabel(
            self.orf_tab,
            text=(
                "ORF analysis identifies start codons (ATG), "
                "in-frame stop codons (TAA, TAG, TGA), "
                "and predicted protein sequences."
            ),
            font=("Arial", 14),
            wraplength=850
        )

        info.pack(pady=10)

        self.orf_result_box = ctk.CTkTextbox(
            self.orf_tab,
            height=450
        )

        self.orf_result_box.pack(
            fill="both",
            expand=True,
            padx=30,
            pady=20
        )

    # =========================================================
    # PROTEIN TAB
    # =========================================================

    def create_protein_tab(self):

        label = ctk.CTkLabel(
            self.protein_tab,
            text="Protein Analysis",
            font=("Arial", 22, "bold")
        )

        label.pack(pady=25)

        self.protein_result_box = ctk.CTkTextbox(
            self.protein_tab,
            height=450
        )

        self.protein_result_box.pack(
            fill="both",
            expand=True,
            padx=30,
            pady=20
        )

        self.protein_result_box.insert(
            "end",
            "Protein analysis module\n\n"
            "Coming next:\n"
            "• Protein length\n"
            "• Amino acid composition\n"
            "• Molecular weight\n"
            "• Isoelectric point\n"
            "• Amino acid frequency\n"
        )

    # =========================================================
    # GRAPH TAB
    # =========================================================

    def create_graph_tab(self):

        title = ctk.CTkLabel(
            self.graph_tab,
            text="Data Visualization",
            font=("Arial", 22, "bold")
        )

        title.pack(pady=15)

        # Graph selection label
        select_label = ctk.CTkLabel(
            self.graph_tab,
            text="Select Graph:",
            font=("Arial", 16, "bold")
        )

        select_label.pack(pady=(5, 5))

        # Graph selection dropdown
        self.graph_option = ctk.CTkComboBox(
            self.graph_tab,
            values=["Amino Acid Composition", "GC vs AT Content", "Protein Hydrophobicity"],
            width=300,
            height=35,
            command=self.change_graph
        )

        self.graph_option.pack(pady=10)

        # Set default option
        self.graph_option.set("Amino Acid Composition")

        # Frame where graph will appear
        self.graph_frame = ctk.CTkFrame(self.graph_tab)

        self.graph_frame.pack(fill="both", expand=True, padx=30, pady=15)

        self.graph_message = ctk.CTkLabel(
            self.graph_frame,
            text="Analyze a sequence to generate a graph.",
            font=("Arial", 15)
        )

        self.graph_message.pack(
            pady=100
        )

    def change_graph(self, selected_graph):

        # Remove current graph
        for widget in self.graph_frame.winfo_children():
            widget.destroy()

        # Check which graph was selected
        if selected_graph == "Amino Acid Composition":
            if hasattr(self, "current_protein_sequence"):
                self.show_amino_acid_graph(self.current_protein_sequence)

            else:
                self.graph_message = ctk.CTkLabel(
                    self.graph_frame,
                    text="Analyze a protein sequence first.",
                    font=("Arial", 15)
                )

                self.graph_message.pack(pady=100)

        elif selected_graph == "GC vs AT Content":
            if hasattr(self, "current_dna_sequence"):
                self.show_gc_at_graph(self.current_dna_sequence)

            else:
                self.graph_message = ctk.CTkLabel(
                    self.graph_frame,
                    text="Analyze a DNA sequence first.",
                    font=("Arial", 15)
                )

                self.graph_message.pack(pady=100)

        elif selected_graph == "Protein Hydrophobicity":
            if hasattr(self, "current_protein_sequence"):
                self.show_hydrophobicity_graph(self.current_protein_sequence)

            else:
                self.graph_message = ctk.CTkLabel(
                    self.graph_frame,
                    text="Analyze a protein sequence first.",
                    font=("Arial", 15)
                )

                self.graph_message.pack(pady=100)
    
    def show_amino_acid_graph(self, sequence):

        # Remove previous graph
        for widget in self.graph_frame.winfo_children():
            widget.destroy()

        # Calculate amino acid composition
        composition = amino_acid_composition(sequence)
        amino_acids = sorted(composition.keys())

        counts = [
            composition[aa]
            for aa in amino_acids
        ]

        # Create graph
        figure = plt.Figure(
            figsize=(8, 5),
            dpi=100
        )

        axis = figure.add_subplot(111)

        axis.bar(
            amino_acids,
            counts
        )

        axis.set_title(
            "Amino Acid Composition"
        )

        axis.set_xlabel(
            "Amino Acid"
        )

        axis.set_ylabel(
            "Frequency"
        )

        axis.grid(
            axis="y",
            alpha=0.3
        )

        figure.tight_layout()

        # Display graph
        canvas = FigureCanvasTkAgg(
            figure,
            master=self.graph_frame
        )

        canvas.draw()

        canvas.get_tk_widget().pack(
        fill="both",
        expand=True
    )

    def show_gc_at_graph(self, sequence):

        # Remove previous graph
        for widget in self.graph_frame.winfo_children():
            widget.destroy()

        # Calculate GC and AT content
        gc_content = calculate_gc_content(sequence)
        at_content = calculate_at_content(sequence)

        # Create graph
        
        figure = plt.Figure(
            figsize=(8, 5),
            dpi=100
        )

        axis = figure.add_subplot(111)

        # Data
        contents = ["GC Content", "AT Content"]
        values = [gc_content, at_content]

        # Create bar chart
        axis.bar(
            contents,
            values
        )

        axis.set_title("GC Content vs AT Content")

        axis.set_ylabel("Percentage (%)")

        axis.set_ylim(
            0,
            100
        )

        # Display values above bars
        for i,value in enumerate(values):
            axis.text(
                i,
                value+2,
                f"{value:.2f}%",
                ha="center"
            )

        figure.tight_layout()

        #Display graph in GUI
        canvas=FigureCanvasTkAgg(
            figure,
            master=self.graph_frame
        )

        canvas.draw()

        canvas.get_tk_widget().pack(
            fill="both",
            expand=True
        )

    def show_hydrophobicity_graph(self,sequence):

        # Remove previous graph
        for widget in self.graph_frame.winfo_children():
            widget.destroy()

        # Kyte-Doolittle hydropathy scale
        hydropathy = {
            "A": 1.8,
            "R": -4.5,
            "N": -3.5,
            "D": -3.5,
            "C": 2.5,
            "Q": -3.5,
            "E": -3.5,
            "G": -0.4,
            "H": -3.2,
            "I": 4.5,
            "L": 3.8,
            "K": -3.9,
            "M": 1.9,
            "F": 2.8,
            "P": -1.6,
            "S": -0.8,
            "T": -0.7,
            "W": -0.9,
            "Y": -1.3,
            "V": 4.2
        }

        # Calculate hydrophobicity for every amino acid
        values = []

        for amino_acid in sequence:
             if amino_acid in hydropathy:
                 values.append(hydropathy[amino_acid])

        positions = range(1, len(values) + 1)

        # Create graph
        figure = plt.Figure(figsize=(8, 5), dpi=100)

        axis = figure.add_subplot(111)

        axis.plot(
            positions,
            values,
            marker="o"
        )

        axis.axhline(
            y=0,
            linestyle="--"
        )

        axis.set_title("Protein Hydrophobicity Plot")

        axis.set_xlabel("Amino Acid Position")

        axis.set_ylabel("Hydropathy Value")

        axis.grid(True, alpha=0.3)

        figure.tight_layout()

        # Display graph
        canvas = FigureCanvasTkAgg(figure, master=self.graph_frame)

        canvas.draw()

        canvas.get_tk_widget().pack(fill="both", expand=True)

    # =========================================================
    # Sequence Classification TAB
    # =========================================================

    def create_ml_tab(self):

        # ==================================================
        # TITLE
        # ==================================================

        label = ctk.CTkLabel(
            self.ml_tab, text="Sequence Classification", font=("Arial", 22, "bold")
        )
        label.pack(pady=(10, 8))

        # ==================================================
        # SEQUENCE TYPE
            # ==================================================

        type_label = ctk.CTkLabel(
            self.ml_tab, text="Select Sequence Type", font=("Arial", 18, "bold")
        )
        type_label.pack(pady=(5, 5))

        self.ml_type_combo = ctk.CTkComboBox(
            self.ml_tab, values=["DNA", "RNA", "Protein"], width=300, height=40,
            command=self.update_ml_sequence_label
        )

        self.ml_type_combo.set("DNA")
        self.ml_type_combo.pack(pady=(0, 8))

        # ==================================================
        # ACTUAL CLASS FOR CURRENT SEQUENCE
        # ==================================================

        actual_class_label = ctk.CTkLabel(
            self.ml_tab, text="Select Actual Class (for Current Sequence)", font=("Arial", 16, "bold")
        )
        actual_class_label.pack(pady=(2, 3))

        self.actual_class_combo = ctk.CTkComboBox(
            self.ml_tab, values=["Coding", "Non-Coding"], width=300, height=35
        )
        self.actual_class_combo.set("Coding")
        self.actual_class_combo.pack(pady=(0, 8))

        # ==================================================
        # SEQUENCE INPUT LABEL
        # ==================================================

        self.ml_sequence_label = ctk.CTkLabel(
            self.ml_tab, text="Enter DNA Sequence", font=("Arial", 18, "bold")
        )
        self.ml_sequence_label.pack(pady=(5, 5))

        # ==================================================
        # SEQUENCE INPUT
        # ==================================================

        self.ml_sequence_box = ctk.CTkTextbox(
            self.ml_tab, width=1100, height=100, font=("Consolas", 14)
        )

        self.ml_sequence_box.pack(padx=50, pady=(5, 8))

        # ==================================================
        # BUTTONS
        # ==================================================

        ml_button_frame = ctk.CTkFrame(self.ml_tab, fg_color="transparent")
        ml_button_frame.pack(pady=(3, 8))

        ml_extract_button = ctk.CTkButton(
            ml_button_frame, text="🔬 Extract Features", width=180, height=40,
            command=self.extract_ml_features
        )
        ml_extract_button.grid(
            row=0,
            column=0,
            padx=10
        )

        ml_predict_button = ctk.CTkButton(
            ml_button_frame, text="🤖 Predict", width=150, height=40, command=self.ml_predict
        )
        ml_predict_button.grid(row=0, column=1, padx=10)

        ml_evaluate_button = ctk.CTkButton(
            ml_button_frame, text="📊 Evaluate Model", width=180, height=40,
            command=self.evaluate_selected_model
        )
        ml_evaluate_button.grid(row=0, column=2, padx=10)

        ml_current_button = ctk.CTkButton(
            ml_button_frame, text="🔎 Evaluate Current", width=180, height=40,
            command=self.evaluate_current_sequence
        )   
        ml_current_button.grid(row=0, column=3, padx=10)
        # ==================================================
        # RESULTS LABEL
        # ==================================================

        ml_result_label = ctk.CTkLabel(
            self.ml_tab, text="Sequence Classification Results", font=("Arial", 18, "bold")
        )

        ml_result_label.pack(pady=(5, 5))

        # ==================================================
        # RESULTS BOX
        # ==================================================

        self.ml_result_box = ctk.CTkTextbox(
            self.ml_tab, width=1100, height=270, font=("Consolas", 14)
        )
        self.ml_result_box.pack(padx=50, pady=(5, 10), fill="x", expand=False)

    def update_ml_sequence_label(self, sequence_type):
        if sequence_type == "DNA":
            self.ml_sequence_label.configure(text="Enter DNA Sequence")
            self.actual_class_combo.configure(values=["Coding", "Non-Coding"])
            self.actual_class_combo.set("Coding")

        elif sequence_type == "RNA":
            self.ml_sequence_label.configure(text="Enter RNA Sequence")
            self.actual_class_combo.configure(values=["AU-rich", "GC-rich"])
            self.actual_class_combo.set("AU-rich")

        elif sequence_type == "Protein":
            self.ml_sequence_label.configure(text="Enter Protein Sequence")
            self.actual_class_combo.configure(values=["Hydrophobic", "Non-Hydrophobic"])
            self.actual_class_combo.set("Hydrophobic")

    def extract_ml_features(self):

        # --------------------------------------------------
        # Get selected sequence type
        # --------------------------------------------------

        sequence_type = self.ml_type_combo.get()

        # --------------------------------------------------
        # Get sequence
        # --------------------------------------------------

        sequence = self.ml_sequence_box.get("1.0", "end").strip().upper()

        # Remove spaces and line breaks
        sequence = "".join(sequence.split())

        # --------------------------------------------------
        # Check empty sequence
        # --------------------------------------------------

        if not sequence:
            self.ml_result_box.delete("1.0", "end")
            self.ml_result_box.insert(
                "1.0",
                f"Please enter a {sequence_type} sequence."
            )
            return

        # ==================================================
        # DNA
        # ==================================================

        if sequence_type == "DNA":

            # Validate DNA
            if not set(sequence).issubset(set("ATGC")):
                self.ml_result_box.delete("1.0", "end")
                self.ml_result_box.insert(
                    "1.0",
                    "Error: DNA sequence can contain only A, T, G and C."
                )
                return

            if len(sequence) < 2:
                self.ml_result_box.delete("1.0", "end")
                self.ml_result_box.insert(
                    "1.0",
                    "Error: Sequence must contain at least 2 nucleotides."
                )
                return

            # Basic features
            sequence_length = len(sequence)

            a_count = sequence.count("A")
            t_count = sequence.count("T")
            g_count = sequence.count("G")
            c_count = sequence.count("C")

            gc_count = g_count + c_count
            at_count = a_count + t_count

            gc_percentage = (gc_count / sequence_length) * 100
            at_percentage = (at_count / sequence_length) * 100

            # 2-mers
            kmers = [
                "AA", "AT", "AG", "AC",
                "TA", "TT", "TG", "TC",
                "GA", "GT", "GG", "GC",
                "CA", "CT", "CG", "CC"
            ]

            total_kmers = sequence_length - 1
            kmer_data = {}

            for kmer in kmers:
                count = 0
                for i in range(total_kmers):
                    if sequence[i:i + 2] == kmer:
                        count += 1

                frequency = count / total_kmers
                kmer_data[kmer] = (count, frequency)

            # Display
            result = ""

            result += "MACHINE LEARNING FEATURE EXTRACTION\n"
            result += "====================================\n\n"

            result += "SEQUENCE TYPE\n"
            result += "-------------\n"
            result += "DNA\n\n"

            result += "INPUT SEQUENCE\n"
            result += "--------------\n"
            result += f"{sequence}\n\n"

            result += "BASIC SEQUENCE FEATURES\n"
            result += "-----------------------\n"
            result += f"Sequence Length : {sequence_length}\n"
            result += f"GC Content      : {gc_percentage:.2f}%\n"
            result += f"AT Content      : {at_percentage:.2f}%\n\n"

            result += "NUCLEOTIDE COMPOSITION\n"
            result += "----------------------\n"
            result += f"A Count         : {a_count}\n"
            result += f"T Count         : {t_count}\n"
            result += f"G Count         : {g_count}\n"
            result += f"C Count         : {c_count}\n\n"

            result += "2-MER FREQUENCY\n"
            result += "---------------\n"
            result += "K-mer    Count    Frequency\n"
            result += "---------------------------\n"

            for kmer in kmers:
                count, frequency = kmer_data[kmer]

                result += (
                    f"{kmer:<8}"
                    f"{count:<9}"
                    f"{frequency:.3f}\n"
                )

            result += "\n"

            result += "FEATURE VECTOR\n"
            result += "--------------\n"
            result += "Total features : 23\n\n"

            result += "Features:\n"
            result += "• Sequence length\n"
            result += "• GC percentage\n"
            result += "• AT percentage\n"
            result += "• A count\n"
            result += "• T count\n"
            result += "• G count\n"
            result += "• C count\n"
            result += "• 16 × 2-mer frequencies\n"

        # ==================================================
        # RNA
        # ==================================================

        elif sequence_type == "RNA":
            # Validate RNA
            if not set(sequence).issubset(set("AUGC")):
                self.ml_result_box.delete("1.0", "end")
                self.ml_result_box.insert(
                    "1.0",
                    "Error: RNA sequence can contain only A, U, G and C."
                )
                return

            if len(sequence) < 2:
                self.ml_result_box.delete("1.0", "end")
                self.ml_result_box.insert(
                    "1.0",
                    "Error: Sequence must contain at least 2 nucleotides."
                )
                return

            # Basic features
            sequence_length = len(sequence)

            a_count = sequence.count("A")
            u_count = sequence.count("U")
            g_count = sequence.count("G")
            c_count = sequence.count("C")

            gc_count = g_count + c_count
            au_count = a_count + u_count

            gc_percentage = (gc_count / sequence_length) * 100
            au_percentage = (au_count / sequence_length) * 100

            # 2-mers
            kmers = [
                "AA", "AU", "AG", "AC",
                "UA", "UU", "UG", "UC",
                "GA", "GU", "GG", "GC",
                "CA", "CU", "CG", "CC"
            ]

            total_kmers = sequence_length - 1
            kmer_data = {}

            for kmer in kmers:
                count = 0
                for i in range(total_kmers):
                    if sequence[i:i + 2] == kmer:
                        count += 1

                frequency = count / total_kmers
                kmer_data[kmer] = (count, frequency)

            # Display
            result = ""

            result += "MACHINE LEARNING FEATURE EXTRACTION\n"
            result += "====================================\n\n"

            result += "SEQUENCE TYPE\n"
            result += "-------------\n"
            result += "RNA\n\n"

            result += "INPUT SEQUENCE\n"
            result += "--------------\n"
            result += f"{sequence}\n\n"

            result += "BASIC SEQUENCE FEATURES\n"
            result += "-----------------------\n"
            result += f"Sequence Length : {sequence_length}\n"
            result += f"GC Content      : {gc_percentage:.2f}%\n"
            result += f"AU Content      : {au_percentage:.2f}%\n\n"

            result += "NUCLEOTIDE COMPOSITION\n"
            result += "----------------------\n"
            result += f"A Count         : {a_count}\n"
            result += f"U Count         : {u_count}\n"
            result += f"G Count         : {g_count}\n"
            result += f"C Count         : {c_count}\n\n"

            result += "2-MER FREQUENCY\n"
            result += "---------------\n"
            result += "K-mer    Count    Frequency\n"
            result += "---------------------------\n"

            for kmer in kmers:
                count, frequency = kmer_data[kmer]

                result += (
                    f"{kmer:<8}"
                    f"{count:<9}"
                    f"{frequency:.3f}\n"
                )

            result += "\n"

            result += "FEATURE VECTOR\n"
            result += "--------------\n"
            result += "Total features : 23\n\n"

            result += "Features:\n"
            result += "• Sequence length\n"
            result += "• GC percentage\n"
            result += "• AU percentage\n"
            result += "• A count\n"
            result += "• U count\n"
            result += "• G count\n"
            result += "• C count\n"
            result += "• 16 × 2-mer frequencies\n"

        # ==================================================
        # PROTEIN
        # ==================================================

        elif sequence_type == "Protein":

            amino_acids = "ACDEFGHIKLMNPQRSTVWY"

            # Validate protein
            if not set(sequence).issubset(set(amino_acids)):
                self.ml_result_box.delete("1.0", "end")
                self.ml_result_box.insert(
                    "1.0",
                    "Error: Protein sequence contains an invalid amino acid."
                )
                return

            if len(sequence) < 1:
                self.ml_result_box.delete("1.0", "end")
                self.ml_result_box.insert(
                    "1.0",
                    "Error: Please enter a protein sequence."
                )
                return

            # Sequence length
            sequence_length = len(sequence)

            # Amino acid composition
            aa_counts = {}

            for aa in amino_acids:
                aa_counts[aa] = sequence.count(aa)

            # Hydrophobic amino acids
            hydrophobic = "AVILMFWY"

            hydrophobic_count = 0

            for aa in sequence:
                if aa in hydrophobic:
                    hydrophobic_count += 1

            hydrophobic_percentage = (hydrophobic_count / sequence_length) * 100

            # Display
            result = ""

            result += "MACHINE LEARNING FEATURE EXTRACTION\n"
            result += "====================================\n\n"

            result += "SEQUENCE TYPE\n"
            result += "-------------\n"
            result += "Protein\n\n"

            result += "INPUT SEQUENCE\n"
            result += "--------------\n"
            result += f"{sequence}\n\n"

            result += "BASIC PROTEIN FEATURES\n"
            result += "----------------------\n"
            result += f"Sequence Length       : {sequence_length}\n"
            result += f"Hydrophobic Residues  : {hydrophobic_count}\n"
            result += f"Hydrophobicity        : {hydrophobic_percentage:.2f}%\n\n"

            result += "AMINO ACID COMPOSITION\n"
            result += "----------------------\n"
            result += "Amino Acid    Count    Frequency\n"
            result += "-------------------------------\n"

            for aa in amino_acids:
                count = aa_counts[aa]
                frequency = count / sequence_length

                result += (
                    f"{aa:<13}"
                    f"{count:<9}"
                    f"{frequency:.3f}\n"
                )

            result += "\n"

            result += "FEATURE VECTOR\n"
            result += "--------------\n"
            result += "Total features : 23\n\n"

            result += "Features:\n"
            result += "• Sequence length\n"
            result += "• 20 amino-acid frequencies\n"
            result += "• Hydrophobic residue count\n"
            result += "• Hydrophobicity percentage\n"

        # --------------------------------------------------
        # Display result
        # --------------------------------------------------

        self.ml_result_box.delete("1.0", "end")
        self.ml_result_box.insert("1.0", result)

    def get_ml_features(self, sequence, sequence_type):

        sequence = sequence.upper()
        length = len(sequence)

        features = []

        # ==================================================
        # DNA FEATURES
        # ==================================================

        if sequence_type == "DNA":

            # Basic features
            a = sequence.count("A")
            t = sequence.count("T")
            g = sequence.count("G")
            c = sequence.count("C")

            gc = ((g + c) / length) * 100
            at = ((a + t) / length) * 100

            features.extend([
                length,
                gc,
                at,
                a,
                t,
                g,
                c
            ])

            # 16 possible DNA 2-mers
            kmers = [
                "AA", "AT", "AG", "AC",
                "TA", "TT", "TG", "TC",
                "GA", "GT", "GG", "GC",
                "CA", "CT", "CG", "CC"
            ]

            total = length - 1

            for kmer in kmers:
                count = 0

                for i in range(total):
                    if sequence[i:i + 2] == kmer:
                        count += 1
                features.append(count / total if total > 0 else 0)

        # ==================================================
        # RNA FEATURES
        # ==================================================

        elif sequence_type == "RNA":

            a = sequence.count("A")
            u = sequence.count("U")
            g = sequence.count("G")
            c = sequence.count("C")

            gc = ((g + c) / length) * 100
            au = ((a + u) / length) * 100

            # 7 basic features
            features.extend([
                length,
                gc,
                au,
                a,
                u,
                g,
                c
            ])

            kmers = [
                "AA", "AU", "AG", "AC",
                "UA", "UU", "UG", "UC",
                "GA", "GU", "GG", "GC",
                "CA", "CU", "CG", "CC"
            ]

            total = length - 1

            for kmer in kmers:
                count = 0

                for i in range(total):
                    if sequence[i:i + 2] == kmer:
                        count += 1

                features.append(count / total if total > 0 else 0)

        # ==================================================
        # PROTEIN FEATURES
        # ==================================================

        elif sequence_type == "Protein":

            amino_acids = [
                "A", "R", "N", "D", "C",
                "Q", "E", "G", "H", "I",
                "L", "K", "M", "F", "P",
                "S", "T", "W", "Y", "V"
            ]

            # Sequence length
            features.append(length)

            # 20 amino-acid frequencies
            for aa in amino_acids:
                frequency = sequence.count(aa) / length
                features.append(frequency)

            # Hydrophobic amino acids
            hydrophobic = set("AVILMFWY")

            hydrophobic_count = sum(1 for aa in sequence if aa in hydrophobic)

            hydrophobic_percentage = (hydrophobic_count / length) * 100

            # Hydrophobic count + percentage
            features.append(hydrophobic_count)
            features.append(hydrophobic_percentage)

        return features

    # =========================================================
    # RANDOM FOREST TRAINING
    # =========================================================

    def train_ml_model(self, sequence_type):
        X = []
        y = []

        # =====================================================
        # DNA TRAINING DATA
        # =====================================================

        if sequence_type == "DNA":

            training_data = [
                ("ATATATATATATATATATAT", "Non-Coding"),
                ("AATTATATTAATATATATTA", "Non-Coding"),
                ("ATATTAATATATTAATATAT", "Non-Coding"),
                ("AATTTAATTAATATATTTAA", "Non-Coding"),
                ("TATATATATTAATTAATATA", "Non-Coding"),

                ("GCGCGCGCGCGCGCGCGCGC", "Coding"),
                ("GGCCGGCCGGCCGGCCGGCC", "Coding"),
                ("GCGGCCGCGGCCGCGGCCGC", "Coding"),
                ("CCGGCGGCCGCGGCCGCGGC", "Coding"),
                ("GGGCGCGCGGCCGGCGCGCC", "Coding"),
            ]

        # =====================================================
        # RNA TRAINING DATA
        # =====================================================

        elif sequence_type == "RNA":

            training_data = [
                ("AAAAAAAAAAUUUUUUUUUU", "AU-rich"),
                ("AUAUAUAUAUAUAUAUAUAU", "AU-rich"),
                ("AAUUAAUUAAUUAAUUAAUU", "AU-rich"),
                ("UUUAAAUUUAAAUUUAAAUA", "AU-rich"),
                ("AUAUUAAUAUUAAUAUUAAU", "AU-rich"),

                ("GGGGGGGGGGCCCCCCCCCC", "GC-rich"),
                ("GCGCGCGCGCGCGCGCGCGC", "GC-rich"),
                ("GGCCGGCCGGCCGGCCGGCC", "GC-rich"),
                ("GCGGCCGCGGCCGCGGCCGC", "GC-rich"),
                ("CCGGCGGCCGCGGCCGCGGC", "GC-rich"),
            ]

        # =====================================================
        # PROTEIN TRAINING DATA
        # =====================================================

        elif sequence_type == "Protein":

            training_data = [
                ("AVILMFWYAVILMFWYAVIL", "Hydrophobic"),
                ("ILVFWYAILVFWYAILVFWY", "Hydrophobic"),
                ("AVILMFWYAVILMFWYAVIL", "Hydrophobic"),
                ("LIVMFWYALIVMFWYALIVM", "Hydrophobic"),
                ("VILMFWYAVILMFWYAVILM", "Hydrophobic"),

                ("DEKRHSTNQPGDEKRHSTNQ", "Non-Hydrophobic"),
                ("RKDEHSTNQPRKDEHSTNQP", "Non-Hydrophobic"),
                ("DEKRSTNQPGHDEKRSTNQ", "Non-Hydrophobic"),
                ("NQSTHDEKRPNQSTHDEKR", "Non-Hydrophobic"),
                ("HDEKRSTNQPGHDEKRSTN", "Non-Hydrophobic"),
            ]

        else:
            return None

        # =====================================================
        # EXTRACT FEATURES
        # =====================================================

        for seq, label in training_data:
            features = self.get_ml_features(seq, sequence_type)

            X.append(features)
            y.append(label)

        # =====================================================
        # SPLIT DATA
        # =====================================================

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, random_state=42, stratify=y
        )

        # =====================================================
        # TRAIN RANDOM FOREST
        # =====================================================

        model = RandomForestClassifier(n_estimators=100, random_state=42)

        model.fit(X_train, y_train)

        # =====================================================
        # TEST MODEL
        # =====================================================

        y_pred = model.predict(X_test)

        # =====================================================
        # MODEL EVALUATION
        # =====================================================

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        # =====================================================
        # STORE EVALUATION RESULTS
        # =====================================================

        self.ml_evaluation = {
            "sequence_type": sequence_type, "accuracy": accuracy * 100,
            "precision": precision * 100, "recall": recall * 100,
            "f1_score": f1 * 100, "confusion_matrix": cm,
            "y_test": y_test, "y_pred": y_pred
        }

        return model

    def evaluate_ml_model(self, sequence_type):

        # =====================================================
        # PREPARE DATA
        # =====================================================

        X = []
        y = []

        # =====================================================
        # TRAINING DATA
        # =====================================================

        if sequence_type == "DNA":
            training_data = [
                ("ATATATATATATATATATAT", "Non-Coding"),
                ("AATTATATTAATATATATTA", "Non-Coding"),
                ("ATATTAATATATTAATATAT", "Non-Coding"),
                ("AATTTAATTAATATATTTAA", "Non-Coding"),
                ("TATATATATTAATTAATATA", "Non-Coding"),

                ("GCGCGCGCGCGCGCGCGCGC", "Coding"),
                ("GGCCGGCCGGCCGGCCGGCC", "Coding"),
                ("GCGGCCGCGGCCGCGGCCGC", "Coding"),
                ("CCGGCGGCCGCGGCCGCGGC", "Coding"),
                ("GGGCGCGCGGCCGGCGCGCC", "Coding")
            ]

        elif sequence_type == "RNA":
            training_data = [
                ("AAAAAAAAAAUUUUUUUUUU", "AU-rich"),
                ("AUAUAUAUAUAUAUAUAUAU", "AU-rich"),
                ("AAUUAAUUAAUUAAUUAAUU", "AU-rich"),
                ("UUUAAAUUUAAAUUUAAAUA", "AU-rich"),
                ("AUAUUAAUAUUAAUAUUAAU", "AU-rich"),

                ("GGGGGGGGGGCCCCCCCCCC", "GC-rich"),
                ("GCGCGCGCGCGCGCGCGCGC", "GC-rich"),
                ("GGCCGGCCGGCCGGCCGGCC", "GC-rich"),
                ("GCGGCCGCGGCCGCGGCCGC", "GC-rich"),
                ("CCGGCGGCCGCGGCCGCGGC", "GC-rich")
            ]

        elif sequence_type == "Protein":
            training_data = [
                ("AVILMFWYAVILMFWYAVIL", "Hydrophobic"),
                ("ILVFWYAILVFWYAILVFWY", "Hydrophobic"),
                ("LIVMFWYALIVMFWYALIVM", "Hydrophobic"),
                ("VILMFWYAVILMFWYAVILM", "Hydrophobic"),
                ("AVILMFWYILVFWYAVILMF", "Hydrophobic"),

                ("DEKRHSTNQPGDEKRHSTNQ", "Non-Hydrophobic"),
                ("RKDEHSTNQPRKDEHSTNQP", "Non-Hydrophobic"),
                ("DEKRSTNQPGHDEKRSTNQ", "Non-Hydrophobic"),
                ("NQSTHDEKRPNQSTHDEKR", "Non-Hydrophobic"),
                ("HDEKRSTNQPGHDEKRSTN", "Non-Hydrophobic")
            ]

        else:
            return None

        # =====================================================
        # EXTRACT FEATURES
        # =====================================================

        for seq, label in training_data:
            features = self.get_ml_features(seq, sequence_type)

            X.append(features)
            y.append(label)

        # =====================================================
        # TRAIN / TEST SPLIT
        # =====================================================

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, random_state=42, stratify=y
        )

        # =====================================================
        # TRAIN RANDOM FOREST
        # =====================================================

        model = RandomForestClassifier(n_estimators=100, random_state=42)

        model.fit(X_train, y_train)

        # =====================================================
        # PREDICT TEST DATA
        # =====================================================

        y_pred = model.predict(X_test)

        # =====================================================
        # CALCULATE METRICS
        # =====================================================

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        confusion = confusion_matrix(y_test, y_pred)

        # =====================================================
        # RETURN RESULTS
        # =====================================================

        return {
            "accuracy": accuracy * 100, "precision": precision * 100,
            "recall": recall * 100, "f1_score": f1 * 100,
            "confusion_matrix": confusion, "classes": model.classes_
        }

    def evaluate_selected_model(self):

        # =====================================================
        # GET SEQUENCE TYPE
        # =====================================================

        sequence_type = self.ml_type_combo.get()

        # =====================================================
        # RUN MODEL EVALUATION
        # =====================================================

        results = self.evaluate_ml_model(sequence_type)

        if results is None:
            self.ml_result_box.delete("1.0", "end")
            self.ml_result_box.insert("1.0", "Error: Unable to evaluate model.")
            return

        # =====================================================
        # GET RESULTS
        # =====================================================

        accuracy = results["accuracy"]
        precision = results["precision"]
        recall = results["recall"]
        f1 = results["f1_score"]
        confusion = results["confusion_matrix"]
        classes = results["classes"]

        # =====================================================
        # DISPLAY RESULTS
        # =====================================================

        result = ""

        result += (
            f"{sequence_type.upper()} "
            "RANDOM FOREST MODEL EVALUATION\n"
        )

        result += (
            "====================================\n\n"
        )

        result += "MODEL INFORMATION\n"
        result += "-----------------\n"

        result += "Algorithm       : Random Forest\n"

        result += "Features Used   : 23\n"

        result += "Test Size       : 30%\n\n"

        result += "PERFORMANCE METRICS\n"
        result += "-------------------\n"

        result += (
            f"Accuracy        : "
            f"{accuracy:.2f}%\n"
        )

        result += (
            f"Precision       : "
            f"{precision:.2f}%\n"
        )

        result += (
            f"Recall          : "
            f"{recall:.2f}%\n"
        )

        result += (
            f"F1-Score        : "
            f"{f1:.2f}%\n\n"
        )

        result += "CONFUSION MATRIX\n"
        result += "----------------\n"

        # Display column headings

        result += "Actual / Predicted\n\n"
        result += "          "

        for class_name in classes:
            result += f"{class_name[:12]:>14}"
        result += "\n"

        for i, actual_class in enumerate(classes):
            result += f"{actual_class[:12]:>12}"

            for j in range(len(classes)):
                result += (f"{confusion[i][j]:>14}")
            result += "\n"

        # =====================================================
        # DISPLAY IN RESULT BOX
        # =====================================================

        self.ml_result_box.delete("1.0", "end")
        self.ml_result_box.insert("1.0", result)

    def evaluate_current_sequence(self):

        # =====================================================
        # GET SEQUENCE TYPE
        # =====================================================

        sequence_type = self.ml_type_combo.get()

        # =====================================================
        # GET CURRENT SEQUENCE
        # =====================================================

        sequence = self.ml_sequence_box.get("1.0", "end").strip().upper()
        sequence = "".join(sequence.split())

        # =====================================================
        # CHECK EMPTY SEQUENCE
        # =====================================================

        if not sequence:
            self.ml_result_box.delete("1.0", "end")
            self.ml_result_box.insert("1.0", f"Please enter a {sequence_type} sequence.")
            return

        # =====================================================
        # GET ACTUAL CLASS
        # =====================================================

        actual_class = self.actual_class_combo.get()

        # =====================================================
        # VALIDATE SEQUENCE
        # =====================================================

        if sequence_type == "DNA":
            if not set(sequence).issubset(set("ATGC")):
                self.ml_result_box.delete("1.0", "end")
                self.ml_result_box.insert(
                    "1.0", "Error: DNA sequence can contain only A, T, G and C."
                )
                return

        elif sequence_type == "RNA":

            if not set(sequence).issubset(set("AUGC")):
                self.ml_result_box.delete("1.0", "end")
                self.ml_result_box.insert(
                    "1.0", "Error: RNA sequence can contain only A, U, G and C."
                )
                return

        elif sequence_type == "Protein":
            amino_acids = set("ACDEFGHIKLMNPQRSTVWY")
            if not set(sequence).issubset(amino_acids):
                self.ml_result_box.delete("1.0", "end")
                self.ml_result_box.insert(
                    "1.0", "Error: Invalid protein sequence."
                )
                return

        # =====================================================
        # EXTRACT FEATURES
        # =====================================================

        features = self.get_ml_features(sequence, sequence_type)

        if len(features) != 23:
            self.ml_result_box.delete("1.0", "end")
            self.ml_result_box.insert(
                "1.0", "Error: Feature vector must contain 23 features."
            )
            return

        # =====================================================
        # TRAIN RANDOM FOREST
        # =====================================================

        model = self.train_ml_model(sequence_type)

        # =====================================================
        # PREDICT CURRENT SEQUENCE
        # =====================================================

        prediction = model.predict([features])[0]
        probabilities = model.predict_proba([features])[0]
        class_probabilities = dict(zip(model.classes_, probabilities))

        # =====================================================
        # CURRENT SEQUENCE CONFUSION MATRIX
        # =====================================================

        current_confusion = confusion_matrix([actual_class],[prediction], labels=model.classes_)

        # =====================================================
        # DISPLAY RESULT
        # =====================================================

        result = ""
        result += (f"{sequence_type.upper()} CURRENT SEQUENCE EVALUATION\n")
        result += "========================================\n\n"
        result += "INPUT SEQUENCE\n"
        result += "--------------\n"
        result += f"{sequence}\n\n"
        result += "CLASSIFICATION\n"
        result += "--------------\n"
        result += (f"Actual Class    : {actual_class}\n")
        result += (f"Predicted Class : {prediction}\n\n")
        result += "CLASS PROBABILITIES\n"
        result += "-------------------\n"

        for class_name in model.classes_:
            probability = (class_probabilities.get( class_name, 0) * 100)
            result += (
                f"{class_name:<16}: "
                f"{probability:.2f}%\n"
            )

        result += "\n"
        result += "CURRENT SEQUENCE CONFUSION MATRIX\n"
        result += "---------------------------------\n"
        result += "Actual / Predicted\n\n"
        result += "          "

        for class_name in model.classes_:
            result += f"{class_name[:12]:>14}"

        result += "\n"

        for i, actual_name in enumerate(model.classes_):
            result += f"{actual_name[:12]:>12}"

            for j in range(len(model.classes_)):
                result += (f"{current_confusion[i][j]:>14}")
            result += "\n"

        # =====================================================
        # RESULT
        # =====================================================

        if actual_class == prediction:
            result += ("\nResult: CORRECT PREDICTION ✓\n")

        else:
            result += ("\nResult: INCORRECT PREDICTION ✗\n")

        self.ml_result_box.delete("1.0", "end")
        self.ml_result_box.insert("1.0", result)

    def ml_predict(self):

        # ==================================================
        # GET SEQUENCE TYPE
        # ==================================================

        sequence_type = self.ml_type_combo.get()

        # ==================================================
        # GET USER SEQUENCE
        # ==================================================

        sequence = self.ml_sequence_box.get("1.0", "end").strip().upper()
        sequence = "".join(sequence.split())

        # ==================================================
        # EMPTY SEQUENCE
        # ==================================================

        if not sequence:
            self.ml_result_box.delete("1.0", "end")
            self.ml_result_box.insert("1.0", f"Please enter a {sequence_type} sequence.")
            return

        # ==================================================
        # DNA
        # ==================================================

        if sequence_type == "DNA":
            self.predict_dna(sequence)

        # ==================================================
        # RNA
        # ==================================================

        elif sequence_type == "RNA":
            self.predict_rna(sequence)

        # ==================================================
        # PROTEIN
        # ==================================================

        elif sequence_type == "Protein":
            self.predict_protein(sequence)

    def predict_dna(self, sequence):

        # -----------------------------------------
        # Validate DNA
        # -----------------------------------------

        if not sequence:
            self.ml_result_box.delete("1.0", "end")
            self.ml_result_box.insert("1.0", "Please enter a DNA sequence.")
            return
        
        if not set(sequence).issubset(set("ATGC")):
            self.ml_result_box.delete("1.0", "end")
            self.ml_result_box.insert(
                "1.0", "Error: DNA sequence can contain only A, T, G and C."
            )
            return

        # -----------------------------------------
        # Extract ML features
        # -----------------------------------------

        features = self.get_ml_features(sequence, "DNA")

        # -----------------------------------------
        # Check feature vector
        # -----------------------------------------

        if len(features) != 23:
            self.ml_result_box.delete("1.0", "end")
            self.ml_result_box.insert(
                "1.0", "Error: DNA feature vector must contain 23 features."
            )
            return

        # -----------------------------------------
        # Train Random Forest model
        # -----------------------------------------

        model = self.train_ml_model("DNA")

        # -----------------------------------------
        # Predict
        # -----------------------------------------

        prediction = model.predict([features])[0]

        probabilities = model.predict_proba([features])[0]

        # Get probability for each class
        class_probabilities = dict(zip(model.classes_, probabilities))
        coding_probability = class_probabilities.get("Coding", 0) * 100
        non_coding_probability = class_probabilities.get("Non-Coding", 0) * 100
        confidence = max(coding_probability, non_coding_probability)

        # -----------------------------------------
        # Basic sequence features
        # -----------------------------------------

        sequence_length = len(sequence)
        gc_percentage = ((sequence.count("G") + sequence.count("C")) / sequence_length) * 100
        at_percentage = ((sequence.count("A") + sequence.count("T")) / sequence_length) * 100

        # -----------------------------------------
        # Display result
        # -----------------------------------------

        result = ""

        result += "DNA SEQUENCE CLASSIFICATION\n"
        result += "===========================\n\n"

        result += "FEATURE-BASED CLASSIFICATION\n"
        result += "----------------------------\n"

        result += (
            f"Sequence Length : "
            f"{sequence_length}\n"
        )

        result += (
            f"GC Content      : "
            f"{gc_percentage:.2f}%\n"
        )

        result += (
            f"AT Content      : "
            f"{at_percentage:.2f}%\n\n"
        )

        result += "RANDOM FOREST PREDICTION\n"
        result += "------------------------\n"

        result += (
            f"Predicted Class : "
            f"{prediction}\n"
        )

        result += (
            f"Confidence      : "
            f"{confidence:.2f}%\n\n"
        )

        result += "CLASS PROBABILITIES\n"
        result += "-------------------\n"

        result += (
            f"Coding     : "
            f"{coding_probability:.2f}%\n"
        )

        result += (
            f"Non-Coding : "
            f"{non_coding_probability:.2f}%\n"
        )

        self.ml_result_box.delete("1.0", "end")
        self.ml_result_box.insert("1.0", result)

    def predict_rna(self, sequence):

        # -----------------------------------------
        # Validate RNA
        # -----------------------------------------

        if not sequence:
            self.ml_result_box.delete("1.0", "end")
            self.ml_result_box.insert("1.0", "Please enter an RNA sequence.")
            return
        
        if not set(sequence).issubset(set("AUGC")):
            self.ml_result_box.delete("1.0", "end")
            self.ml_result_box.insert(
                "1.0", "Error: RNA sequence can contain only A, U, G and C."
            )
            return

        # -----------------------------------------
        # Extract ML features
        # -----------------------------------------

        features = self.get_ml_features(sequence, "RNA")

        # -----------------------------------------
        # Check feature vector
        # -----------------------------------------

        if len(features) != 23:
            self.ml_result_box.delete("1.0", "end")
            self.ml_result_box.insert(
                "1.0", "Error: RNA feature vector must contain 23 features."
            )
            return

        # -----------------------------------------
        # Train Random Forest model
        # -----------------------------------------

        model = self.train_ml_model("RNA")

        # -----------------------------------------
        # Predict
        # -----------------------------------------

        prediction = model.predict([features])[0]
        probabilities = model.predict_proba([features])[0]
        class_probabilities = dict(zip(model.classes_, probabilities))
        gc_probability = class_probabilities.get("GC-rich", 0) * 100

        au_probability = class_probabilities.get("AU-rich", 0) * 100

        confidence = max(gc_probability, au_probability)

        # -----------------------------------------
        # Basic RNA features
        # -----------------------------------------

        sequence_length = len(sequence)
        gc_percentage = ((sequence.count("G") + sequence.count("C")) / sequence_length) * 100
        au_percentage = ((sequence.count("A") + sequence.count("U")) / sequence_length) * 100

        # -----------------------------------------
        # Display result
        # -----------------------------------------

        result = ""

        result += "RNA SEQUENCE CLASSIFICATION\n"
        result += "===========================\n\n"

        result += "FEATURE-BASED CLASSIFICATION\n"
        result += "----------------------------\n"

        result += (
            f"Sequence Length : "
            f"{sequence_length}\n"
        )

        result += (
            f"GC Content      : "
            f"{gc_percentage:.2f}%\n"
        )

        result += (
            f"AU Content      : "
            f"{au_percentage:.2f}%\n\n"
        )

        result += "RANDOM FOREST PREDICTION\n"
        result += "------------------------\n"

        result += (
            f"Predicted Class : "
            f"{prediction}\n"
        )

        result += (
            f"Confidence      : "
            f"{confidence:.2f}%\n\n"
        )

        result += "CLASS PROBABILITIES\n"
        result += "-------------------\n"

        result += (
            f"GC-rich : "
            f"{gc_probability:.2f}%\n"
        )

        result += (
            f"AU-rich : "
            f"{au_probability:.2f}%\n"
        )

        self.ml_result_box.delete("1.0", "end")
        self.ml_result_box.insert("1.0", result)

    def predict_protein(self, sequence):

        # -----------------------------------------
        # Valid amino acids
        # -----------------------------------------

        amino_acids = set("ACDEFGHIKLMNPQRSTVWY")

        # -----------------------------------------
        # Validate protein
        # -----------------------------------------

        if not sequence:
            self.ml_result_box.delete("1.0", "end")
            self.ml_result_box.insert(
                "1.0", "Please enter a protein sequence."
            )
            return
        
        if not set(sequence).issubset(amino_acids):
            self.ml_result_box.delete("1.0", "end")
            self.ml_result_box.insert(
            "1.0", "Error: Invalid protein sequence."
            )
            return

        # -----------------------------------------
        # Extract ML features
        # -----------------------------------------

        features = self.get_ml_features(sequence, "Protein")

        # -----------------------------------------
        # Check feature vector
        # -----------------------------------------

        if len(features) != 23:
            self.ml_result_box.delete("1.0", "end")
            self.ml_result_box.insert(
                "1.0",
                "Error: Protein feature vector must contain 23 features."
            )
            return

        # -----------------------------------------
        # Train Random Forest model
        # -----------------------------------------

        model = self.train_ml_model("Protein")

        # -----------------------------------------
        # Predict
        # -----------------------------------------

        prediction = model.predict([features])[0]
        probabilities = model.predict_proba([features])[0]
        class_probabilities = dict(zip(model.classes_, probabilities))
        hydrophobic_probability = class_probabilities.get("Hydrophobic", 0) * 100
        non_hydrophobic_probability = class_probabilities.get("Non-Hydrophobic", 0) * 100
        confidence = max(hydrophobic_probability, non_hydrophobic_probability)

        # -----------------------------------------
        # Basic protein features
        # -----------------------------------------

        sequence_length = len(sequence)
        hydrophobic = set("AVILMFWY")
        hydrophobic_count = sum(1 for aa in sequence if aa in hydrophobic)
        hydrophobic_percentage = (hydrophobic_count / sequence_length) * 100

        # -----------------------------------------
        # Display result
        # -----------------------------------------

        result = ""

        result += "PROTEIN SEQUENCE CLASSIFICATION\n"
        result += "===============================\n\n"

        result += "FEATURE-BASED CLASSIFICATION\n"
        result += "----------------------------\n"

        result += (
            f"Sequence Length       : "
            f"{sequence_length}\n"
        )

        result += (
            f"Hydrophobic Residues  : "
            f"{hydrophobic_count}\n"
        )

        result += (
            f"Hydrophobic Content   : "
            f"{hydrophobic_percentage:.2f}%\n\n"
        )

        result += "RANDOM FOREST PREDICTION\n"
        result += "------------------------\n"

        result += (
            f"Predicted Class : "
            f"{prediction}\n"
        )

        result += (
            f"Confidence      : "
            f"{confidence:.2f}%\n\n"
        )

        result += "CLASS PROBABILITIES\n"
        result += "-------------------\n"

        result += (
            f"Hydrophobic     : "
            f"{hydrophobic_probability:.2f}%\n"
        )

        result += (
            f"Non-Hydrophobic : "
            f"{non_hydrophobic_probability:.2f}%\n"
        )

        self.ml_result_box.delete("1.0", "end")
        self.ml_result_box.insert("1.0", result)

    # =========================================================
    # REPORT TAB
    # =========================================================

    def create_report_tab(self):

        label = ctk.CTkLabel(
            self.report_tab,
            text="Report Generation",
            font=("Arial", 22, "bold")
        )

        label.pack(pady=25)

        info = ctk.CTkLabel(
            self.report_tab,
            text=(
                "Generate a complete BioSeqAI analysis report.\n\n"
                "The report includes:\n"
                "• Input sequence\n"
                "• Sequence type\n"
                "• Sequence statistics\n"
                "• ORF analysis\n"
                "• Protein analysis\n"
                "• Machine Learning results"
            ),
            font=("Arial", 15),
            justify="left"
        )

        info.pack(pady=20)

        generate_button = ctk.CTkButton(
            self.report_tab,
            text="📄 Generate Report",
            width=200,
            height=45,
            command=self.generate_report
        )
        generate_button.pack(pady=15)

        self.report_result_box = ctk.CTkTextbox(
            self.report_tab, height=350, font=("Consolas", 13)
        )

        self.report_result_box.pack(fill="both", expand=True, padx=30, pady=20)

    def generate_report(self):

        from tkinter import filedialog

        # =========================================================
        # GET INPUT SEQUENCE
        # =========================================================

        sequence = self.sequence_box.get("1.0", "end").strip()
        sequence = "".join(sequence.split()).upper()

        if not sequence:
            self.report_result_box.delete("1.0", "end")
            self.report_result_box.insert("end", "Please enter and analyze a sequence first.")
            return

        # Identify sequence type
        sequence_type = identify_sequence_type(sequence)

        # =========================================================
        # GET SEQUENCE ANALYSIS RESULT
        # =========================================================

        sequence_results = self.result_box.get("1.0", "end").strip()

        # =========================================================
        # GET ORF ANALYSIS RESULT
        # =========================================================

        orf_results = self.orf_result_box.get("1.0", "end").strip()

        # =========================================================
        # GET PROTEIN ANALYSIS RESULT
        # =========================================================
        # Use the actual Protein Analysis tab result.
        # This prevents the report from becoming blank.

        protein_results = self.protein_result_box.get("1.0", "end").strip()

        if not protein_results:
            protein_results = (
                "No protein analysis result available.\n"
                "Please analyze a protein or DNA sequence first."
            )

        # =========================================================
        # GET MACHINE LEARNING RESULT
        # =========================================================
        # This gets whatever result is currently displayed in
        # the Sequence Classification tab.

        ml_results = self.ml_result_box.get("1.0", "end").strip()

        if not ml_results:
            ml_results = (
                "No machine-learning result available.\n"
                "Please perform Sequence Classification first."
            )

        # =========================================================
        # GRAPH INFORMATION
        # =========================================================

        graph_results = ""

        # ---------------------------------------------------------
        # DNA GRAPH
        # ---------------------------------------------------------

        if sequence_type == "DNA":
            gc_content = calculate_gc_content(sequence)
            at_content = calculate_at_content(sequence)
            graph_results += (
                "GC VS AT CONTENT\n"
                "----------------\n"
                f"GC Content : {gc_content:.2f}%\n"
                f"AT Content : {at_content:.2f}%\n\n"
            )   
            graph_results += (
                "Available Graph:\n"
                "• GC vs AT Content\n"
            )

        # ---------------------------------------------------------
        # RNA GRAPH
        # ---------------------------------------------------------

        elif sequence_type == "RNA":
            gc_count = sequence.count("G") + sequence.count("C")
            au_count = sequence.count("A") + sequence.count("U")
            gc_content = (gc_count / len(sequence)) * 100
            au_content = (au_count / len(sequence)) * 100
            graph_results += (
                "RNA COMPOSITION\n"
                "---------------\n"
                f"GC Content : {gc_content:.2f}%\n"
                f"AU Content : {au_content:.2f}%\n\n"
            )
            graph_results += ("Graph information can be viewed in the Graphs tab.\n")

        # ---------------------------------------------------------
        # PROTEIN GRAPHS
        # ---------------------------------------------------------

        elif sequence_type == "Protein":
            hydrophobic = set("AVILMFWY")
            hydrophobic_count = sum(1 for aa in sequence if aa in hydrophobic)
            hydrophobic_percentage = (hydrophobic_count / len(sequence)) * 100
            graph_results += (
                "PROTEIN HYDROPHOBICITY\n"
                "---------------------\n"
                f"Hydrophobic Residues : "
                f"{hydrophobic_count}\n"
                f"Hydrophobic Content  : "
                f"{hydrophobic_percentage:.2f}%\n\n"
            )
            graph_results += (
                "Available Graphs:\n"
                "• Amino Acid Composition\n"
                "• Protein Hydrophobicity\n"
            )

        # ---------------------------------------------------------
        # DNA TRANSLATED PROTEIN GRAPH INFORMATION
        # ---------------------------------------------------------

        if sequence_type == "DNA" and hasattr(self, "current_protein_sequence"):
            translated_protein = self.current_protein_sequence

            if translated_protein:
                hydrophobic = set("AVILMFWY")
                hydrophobic_count = sum(1 for aa in translated_protein if aa in hydrophobic)
                hydrophobic_percentage = (hydrophobic_count / len(translated_protein)) * 100
                graph_results += (
                    "\nTRANSLATED PROTEIN\n"
                    "------------------\n"
                    f"Hydrophobic Content : "
                    f"{hydrophobic_percentage:.2f}%\n\n"
                )
                graph_results += (
                    "Available Graphs:\n"
                    "• Amino Acid Composition\n"
                    "• Protein Hydrophobicity\n"
                )

        # =========================================================
        # CREATE COMPLETE REPORT
        # =========================================================

        report = ""
        report += ("BIOSEQAI - BIOINFORMATICS SEQUENCE ANALYZER\n")
        report += ("=============================================\n\n")

        # =========================================================
        # INPUT SEQUENCE
        # =========================================================

        report += "INPUT SEQUENCE\n"
        report += "--------------\n"
        report += f"Sequence Type : {sequence_type}\n"
        report += f"Sequence     : {sequence}\n\n"

        # =========================================================
        # SEQUENCE ANALYSIS
        # =========================================================

        report += "SEQUENCE ANALYSIS\n"
        report += "-----------------\n"

        if sequence_results:
            report += sequence_results
            report += "\n\n"
        else:
            report += ("No sequence analysis result available.\n\n")

        # =========================================================
        # ORF ANALYSIS
        # =========================================================

        report += "ORF ANALYSIS\n"
        report += "------------\n"

        if orf_results:
            report += orf_results
            report += "\n\n"
        else:
            report += ("No ORF analysis result available.\n\n")

        # =========================================================
        # PROTEIN ANALYSIS
        # =========================================================

        report += "PROTEIN ANALYSIS\n"
        report += "----------------\n"
        report += protein_results
        report += "\n\n"

        # =========================================================
        # MACHINE LEARNING ANALYSIS
        # =========================================================

        report += "MACHINE LEARNING ANALYSIS\n"
        report += "-------------------------\n"
        report += ml_results
        report += "\n\n"

        # =========================================================
        # GRAPHS & VISUALIZATION
        # =========================================================

        report += "GRAPHS & VISUALIZATION\n"
        report += "----------------------\n"
        report += graph_results
        report += "\n"

        # =========================================================
        # END OF REPORT
        # =========================================================

        report += (
            "=============================================\n"
            "End of BioSeqAI Report\n"
        )

        # =========================================================
        # DISPLAY REPORT
        # =========================================================

        self.report_result_box.delete("1.0", "end")
        self.report_result_box.insert("1.0", report)

        # =========================================================
        # SAVE REPORT
        # =========================================================

        file_path = filedialog.asksaveasfilename(
            title="Save BioSeqAI Report", defaultextension=".txt",
            filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")]
        )

        if file_path:
            with open(file_path, "w", encoding="utf-8") as file:
                file.write(report)
            messagebox.showinfo("Report Generated", "BioSeqAI report saved successfully.")

    def get_protein_report(self, sequence):

        if not sequence:
            return "No translated protein sequence available."

        try:
            length = protein_length(sequence)

            composition = amino_acid_composition(sequence)

            molecular_weight = protein_molecular_weight(sequence)

            isoelectric_point = protein_isoelectric_point(sequence)

            gravy = protein_gravy(sequence)

            result = ""

            result += "PROTEIN ANALYSIS\n"
            result += "================\n\n"

            result += (
                f"Protein Length       : "
                f"{length} amino acids\n"
            )

            result += (
                f"Sequence             : "
                f"{sequence}\n\n"
            )

            result += (
                f"Molecular Weight     : "
                f"{molecular_weight:.2f} Da\n"
            )

            result += (
                f"Isoelectric Point    : "
                f"{isoelectric_point:.2f}\n"
            )

            result += (
                f"GRAVY                : "
                f"{gravy:.3f}\n\n"
            )

            result += "AMINO ACID COMPOSITION\n"
            result += "----------------------\n"

            for amino_acid, count in sorted(composition.items()):
                result += (
                    f"{amino_acid} : "
                    f"{count}\n"
                )

            return result

        except Exception as e:
            return (
                "Protein analysis could not be completed.\n"
                f"Reason: {e}"
            )

    def get_ml_report(self, sequence, sequence_type):

        # =========================================================
        # DNA
        # =========================================================

        if sequence_type == "DNA":
            if not set(sequence).issubset(set("ATGC")):
                return "Invalid DNA sequence."

            gc = (sequence.count("G") + sequence.count("C"))
            gc_percentage = (gc / len(sequence)) * 100

            if gc_percentage >= 50:
                prediction = "Coding"
                confidence = min(95, 50 + (gc_percentage - 50))

            else:
                prediction = "Non-Coding"
                confidence = min(95, 50 + (50 - gc_percentage))

            non_confidence = (100 - confidence)

            result = ""

            result += ("DNA MACHINE LEARNING PREDICTION\n")

            result += ("================================\n\n")

            result += (
                f"Sequence Length : "
                f"{len(sequence)}\n"
            )

            result += (
                f"GC Content      : "
                f"{gc_percentage:.2f}%\n\n"
            )

            result += "PREDICTION\n"
            result += "----------\n"

            result += (
                f"Predicted Class : "
                f"{prediction}\n"
            )

            result += (
                f"Confidence      : "
                f"{confidence:.2f}%\n\n"
            )

            result += "CLASS PROBABILITIES\n"
            result += "-------------------\n"

            result += (
                f"Coding     : "
                f"{confidence:.2f}%\n"
            )

            result += (
                f"Non-Coding : "
                f"{non_confidence:.2f}%\n"
            )
            return result

        # =========================================================
        # RNA
        # =========================================================

        elif sequence_type == "RNA":
            if not set(sequence).issubset(set("AUGC")):
                return "Invalid RNA sequence."

            length = len(sequence)
            gc = (sequence.count("G") + sequence.count("C"))
            au = (sequence.count("A") + sequence.count("U"))
            gc_percentage = (gc / length) * 100
            au_percentage = (au / length) * 100

            if gc_percentage >= au_percentage:
                prediction = "GC-rich"
                confidence = gc_percentage

            else:
                prediction = "AU-rich"
                confidence = au_percentage

            result = ""

            result += ("RNA SEQUENCE CLASSIFICATION\n")

            result += ("===========================\n\n")

            result += (
                f"Sequence Length : "
                f"{length}\n"
            )

            result += (
                f"GC Content      : "
                f"{gc_percentage:.2f}%\n"
            )

            result += (
                f"AU Content      : "
                f"{au_percentage:.2f}%\n\n"
            )

            result += "PREDICTION\n"
            result += "----------\n"

            result += (
                f"Predicted Class : "
                f"{prediction}\n"
            )

            result += (
                f"Confidence      : "
                f"{confidence:.2f}%\n\n"
            )

            result += "CLASS PROBABILITIES\n"
            result += "-------------------\n"

            result += (
                f"GC-rich : "
                f"{gc_percentage:.2f}%\n"
            )

            result += (
                f"AU-rich : "
                f"{au_percentage:.2f}%\n"
            )
            return result

        # =========================================================
        # PROTEIN
        # =========================================================

        elif sequence_type == "Protein":
            amino_acids = set("ACDEFGHIKLMNPQRSTVWY")

            if not set(sequence).issubset(amino_acids):
                return "Invalid protein sequence."

            hydrophobic = set("AILMFWVY")
            hydrophobic_count = sum(1 for aa in sequence if aa in hydrophobic)
            hydrophobic_percentage = (hydrophobic_count / len(sequence)) * 100
            non_hydrophobic_percentage = (100 - hydrophobic_percentage)

            if hydrophobic_percentage >= 50:
                prediction = "Hydrophobic"
                confidence = hydrophobic_percentage

            else:
                prediction = "Non-Hydrophobic"
                confidence = non_hydrophobic_percentage

            result = ""

            result += ("PROTEIN SEQUENCE CLASSIFICATION\n")

            result += ("===============================\n\n")

            result += (
                f"Sequence Length       : "
                f"{len(sequence)}\n"
            )

            result += (
                f"Hydrophobic Residues  : "
                f"{hydrophobic_count}\n"
            )

            result += (
                f"Hydrophobic Content   : "
                f"{hydrophobic_percentage:.2f}%\n\n"
            )

            result += "PREDICTION\n"
            result += "----------\n"

            result += (
                f"Predicted Class : "
                f"{prediction}\n"
            )

            result += (
                f"Confidence      : "
                f"{confidence:.2f}%\n\n"
            )

            result += "CLASS PROBABILITIES\n"
            result += "-------------------\n"

            result += (
                f"Hydrophobic     : "
                f"{hydrophobic_percentage:.2f}%\n"
            )

            result += (
                f"Non-Hydrophobic : "
                f"{non_hydrophobic_percentage:.2f}%\n"
            )
            return result
        return "Machine Learning analysis unavailable."

    def analyze_sequence(self):

        sequence = self.sequence_box.get("1.0", "end").strip()

        # Check empty sequence
        if sequence == "":
            self.result_box.delete("1.0", "end")
            self.result_box.insert("end","⚠ Please enter a sequence.")
            return

        # Remove FASTA header if present
        if sequence.startswith(">"):
            lines = sequence.splitlines()
            sequence = "".join(
                line.strip()
                for line in lines
                if not line.startswith(">")
            )

        # Remove spaces and line breaks
        sequence = sequence.replace(" ", "").replace("\n", "")
        sequence = sequence.upper()

        # Identify sequence
        sequence_type = identify_sequence_type(sequence)

        # Clear previous results
        self.result_box.delete("1.0", "end")
        self.orf_result_box.delete("1.0", "end")

        # -----------------------------------
        # General information
        # -----------------------------------

        self.result_box.insert(
            "end",
            "BIOINFORMATICS ANALYSIS\n"
            "========================\n\n"
            f"Sequence Type: {sequence_type}\n"
            f"Sequence Length: {len(sequence)}\n"
        )

        # -----------------------------------
        # DNA analysis
        # -----------------------------------

        if sequence_type == "DNA":
            self.current_dna_sequence = sequence

            gc_content = calculate_gc_content(sequence)
            at_content = calculate_at_content(sequence)

            reverse_sequence = reverse_complement(sequence)
            rna_sequence = transcribe_dna(sequence)
            protein_sequence = translate_dna(sequence)

            self.protein_result_box.delete("1.0", "end")
            self.current_protein_sequence = protein_sequence
            self.protein_result_box.insert("1.0", self.get_protein_report(protein_sequence))
            self.result_box.insert(
                "end",
                f"\nGC Content: {gc_content:.2f}%\n"
                f"AT Content: {at_content:.2f}%\n\n"
                f"Reverse Complement:\n"
                f"{reverse_sequence}\n\n"
                f"RNA Sequence:\n"
                f"{rna_sequence}\n\n"
                f"Protein Sequence:\n"
                f"{protein_sequence}\n"
            )

            # -----------------------------------
            # ORF analysis
            # -----------------------------------

            orfs = find_orfs(sequence)

            self.orf_result_box.insert(
                "end",
                "ORF ANALYSIS\n"
                "============\n\n"
            )

            if len(orfs) == 0:
                self.orf_result_box.insert("end", "No complete ORF found.")

            else:

                for number, orf in enumerate(orfs, start=1):
                    self.orf_result_box.insert(
                        "end",
                        f"ORF {number}\n"
                        f"---------\n"
                        f"Reading Frame: +{orf['frame']}\n"
                        f"Start Position: {orf['start']}\n"
                        f"End Position: {orf['end']}\n"
                        f"Length: {orf['length']} bp\n"
                        f"Start Codon: {orf['start_codon']}\n"
                        f"Stop Codon: {orf['stop_codon']}\n"
                        f"Protein: {orf['protein']}\n\n"
                    )

        # -----------------------------------
        # RNA analysis
        # -----------------------------------

        elif sequence_type == "RNA":

            gc_content = ((sequence.count("G") + sequence.count("C")) / len(sequence)) * 100

            self.result_box.insert("end", f"\nGC Content: {gc_content:.2f}%\n")
            self.orf_result_box.insert(
                "end",
                "ORF analysis is currently "
                "available for DNA sequences."
            )

        # -----------------------------------
        # Protein analysis
        # -----------------------------------

        elif sequence_type == "Protein":

            self.protein_result_box.delete("1.0", "end")

            self.current_protein_sequence = sequence

            #Protein length
            length=protein_length(sequence)

            #Amino acid composition
            composition=amino_acid_composition(sequence)

            #Molecular weight
            molecular_weight=protein_molecular_weight(sequence)

            #Isoelectric point
            isoelectric_point=protein_isoelectric_point(sequence)

            #Gravy/hydrophobicity
            gravy=protein_gravy(sequence)

            self.protein_result_box.insert(
                "end",
                "PROTEIN ANALYSIS\n"
                "================\n\n"
                f"Protein Length: {length} amino acids\n\n"
                f"Sequence:\n{sequence}\n\n"
                f"Molecular Weight: "
                f"{molecular_weight:.2f} Da\n\n"
                f"Isoelectric Point (pI): "
                f"{isoelectric_point:.2f}\n\n"
                f"GRAVY (Hydrophobicity): "
                f"{gravy:.3f}\n\n"
                "Amino Acid Composition:\n"
                "------------------------\n"
            )

            # Display amino acid composition
            for amino_acid, count in sorted(composition.items()):
                self.protein_result_box.insert(
                    "end",
                    f"{amino_acid}: {count}\n"
                )

        # -----------------------------------
        # Invalid sequence
        # -----------------------------------

        else:

            self.result_box.insert(
                "end",
                "\n\n⚠ Invalid sequence.\n"
                "Please enter a valid DNA, RNA, "
                "or protein sequence."
            )

    def load_fasta(self):
        from tkinter import filedialog, messagebox

        file_path = filedialog.askopenfilename(
            title="Select FASTA File",
            filetypes=[("FASTA files", "*.fasta *.fa*.fna"), ("All files", "*.*")]
        )

        if not file_path:
            return

        try:
            with open(file_path, "r") as file:
                lines = file.readlines()

            sequence = ""

            for line in lines:
                line = line.strip()

                #Ignore FASTA header
                if line.startswith(">"):
                    continue

                sequence += line

            sequence = sequence.upper()

            if not sequence:
                messagebox.showerror(
                    "Error", 
                    "The selected FASTA file does not contain a valid sequence."
                )
                return

            # Put the sequence in the input box
            self.sequence_box.delete("1.0", "end")
            self.sequence_box.insert("1.0", sequence)

            messagebox.showinfo("FASTA Loaded", "FASTA file loaded successfully.")

        except Exception as e:
            messagebox.showerror(
                "Error", 
                f"Unable to read FASTA file:\n{e}"
            )

    # =========================================================
    # CLEAR
    # =========================================================

    def clear_sequence(self):

        self.sequence_box.delete(
            "1.0",
            "end"
        )

        self.result_box.delete(
            "1.0",
            "end"
        )

        self.orf_result_box.delete(
            "1.0",
            "end"
        )

        self.protein_result_box.delete(
            "1.0",
            "end"
        )

        self.protein_result_box.insert(
            "end",
            "Enter a protein sequence or analyze "
            "a DNA sequence to generate protein information."
        )

    # =========================================================
    # RUN APPLICATION
    # =========================================================

    def run(self):

        self.app.mainloop()


# =============================================================
# START PROGRAM
# =============================================================

if __name__ == "__main__":

    program = BioSeqAI()

    program.run()