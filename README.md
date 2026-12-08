# BioSeqAI – Intelligent Bioinformatics Sequence Analyzer

## About the Project

BioSeqAI is a Python-based bioinformatics application developed to perform integrated analysis of DNA, RNA and protein sequences through a graphical user interface (GUI).

It combines sequence analysis, ORF detection, protein property analysis, graphical visualization, machine-learning classification and report generation.

## Features

- DNA, RNA and protein sequence identification
- GC and AT content calculation
- Reverse complement
- DNA-to-RNA transcription
- DNA-to-protein translation
- Open Reading Frame (ORF) analysis
- Protein property analysis
- Graphical visualization
- FASTA file upload
- Random Forest-based sequence classification
- Model evaluation
- Integrated report generation

## Machine Learning

BioSeqAI uses a Random Forest classifier with extracted numerical sequence features.

Classification categories in the current implementation:

- DNA: Low GC / High GC
- RNA: Low GC / High GC
- Protein: Low Hydrophobicity / High Hydrophobicity

The model is trained using synthetically generated sequence examples.

**Note:** This is a demonstration model. Its predictions describe simplified sequence-property categories and should not be interpreted as validated biological function predictions.

## Technologies Used

- Python
- Biopython
- CustomTkinter
- Pandas
- Scikit-learn
- Matplotlib
- Tkinter

## Installation

1. Clone this repository:
   `git clone YOUR_REPOSITORY_URL`

2. Open the project folder:
   `cd BioSeqAI`

3. Install dependencies:
   `pip install -r requirements.txt`

4. Run the application:
   `python main.py`

## Project Developer

Sumedh Santosh Salvi  
M.Sc. Bioinformatics

## Future Scope

- Larger biologically validated datasets
- Additional machine-learning algorithms
- BLAST and biological database integration
- Protein structure analysis and visualization