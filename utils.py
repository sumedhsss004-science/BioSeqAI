from Bio.SeqUtils.ProtParam import ProteinAnalysis

def identify_sequence_type(sequence):
    """Identify whether a sequence is DNA, RNA, or Protein."""

    sequence = sequence.upper()

    dna_bases = set("ATGC")
    rna_bases = set("AUGC")

    # Check for invalid characters
    if not sequence.isalpha():
        return "Invalid"

    # DNA contains only A, T, G and C
    if set(sequence).issubset(dna_bases):
        return "DNA"

    # RNA contains only A, U, G and C
    if set(sequence).issubset(rna_bases):
        return "RNA"

    # If it contains other amino-acid letters, consider it protein
    protein_letters = set("ACDEFGHIKLMNPQRSTVWY")

    if set(sequence).issubset(protein_letters):
        return "Protein"

    return "Invalid"

def calculate_gc_content(sequence):
    """Calculate GC content percentage."""

    sequence = sequence.upper()

    g_count = sequence.count("G")
    c_count = sequence.count("C")

    gc_content = ((g_count + c_count) / len(sequence)) * 100

    return gc_content


def calculate_at_content(sequence):
    """Calculate AT content percentage."""

    sequence = sequence.upper()

    a_count = sequence.count("A")
    t_count = sequence.count("T")

    at_content = ((a_count + t_count) / len(sequence)) * 100

    return at_content

def reverse_complement(sequence):
    """Calculate the reverse complement of a DNA sequence."""

    sequence = sequence.upper()

    complement = {
        "A": "T",
        "T": "A",
        "G": "C",
        "C": "G"
    }

    reverse_sequence = sequence[::-1]

    reverse_complement_sequence = ""

    for base in reverse_sequence:
        reverse_complement_sequence += complement[base]

    return reverse_complement_sequence

def transcribe_dna(sequence):
    """Convert DNA sequence into complementary RNA sequence."""

    sequence = sequence.upper()

    transcription = {
        "A": "U",
        "T": "A",
        "G": "C",
        "C": "G"
    }

    rna_sequence = ""

    for base in sequence:
        rna_sequence += transcription[base]

    return rna_sequence

def translate_dna(sequence):
    """Translate a DNA coding sequence into a protein sequence."""

    sequence = sequence.upper()

    # DNA codon table
    codon_table = {
        "TTT": "F", "TTC": "F",
        "TTA": "L", "TTG": "L",

        "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
        "TAT": "Y", "TAC": "Y",
        "TAA": "*", "TAG": "*", "TGA": "*",

        "TGT": "C", "TGC": "C",
        "TGG": "W",

        "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",

        "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",

        "CAT": "H", "CAC": "H",
        "CAA": "Q", "CAG": "Q",

        "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",

        "ATT": "I", "ATC": "I", "ATA": "I",
        "ATG": "M",

        "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",

        "AAT": "N", "AAC": "N",
        "AAA": "K", "AAG": "K",

        "AGT": "S", "AGC": "S",
        "AGA": "R", "AGG": "R",

        "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",

        "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",

        "GAT": "D", "GAC": "D",
        "GAA": "E", "GAG": "E",

        "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G"
    }

    protein = ""

    # Read sequence three bases at a time
    for i in range(0, len(sequence) - 2, 3):

        codon = sequence[i:i + 3]

        amino_acid = codon_table[codon]

        if amino_acid=="*":
            break

        protein+=amino_acid

    return protein

def find_orfs(sequence):
    """Find ORFs in the three forward reading frames."""

    sequence = sequence.upper()

    stop_codons = {"TAA", "TAG", "TGA"}
    orfs = []

    # Check all three reading frames
    for frame in range(3):

        i = frame

        while i <= len(sequence) - 3:

            codon = sequence[i:i + 3]

            # Look for start codon
            if codon == "ATG":

                start = i

                # Search for an in-frame stop codon
                j = i + 3

                while j <= len(sequence) - 3:

                    stop_codon = sequence[j:j + 3]

                    if stop_codon in stop_codons:

                        end = j + 3

                        orf_sequence = sequence[start:end]

                        # Translate the ORF
                        protein = translate_dna(orf_sequence)+"*"

                        orfs.append({
                            "frame": frame + 1,
                            "start": start + 1,
                            "end": end,
                            "length": len(orf_sequence),
                            "start_codon": "ATG",
                            "stop_codon": stop_codon,
                            "sequence": orf_sequence,
                            "protein": protein
                        })

                        # Continue searching after this ORF
                        i = end
                        break

                    j += 3

                else:
                    # No stop codon found
                    i += 3

            else:
                i += 3
    return orfs

def protein_length(sequence):
    """Calculate protein sequence length."""
    return len(sequence)


def amino_acid_composition(sequence):
    """Calculate amino acid composition."""
    
    sequence = sequence.upper()

    composition = {}

    for amino_acid in sequence:
        if amino_acid in composition:
            composition[amino_acid] += 1
        else:
            composition[amino_acid] = 1

    return composition


def protein_molecular_weight(sequence):
    """Calculate protein molecular weight."""

    sequence = sequence.upper()

    analysis = ProteinAnalysis(sequence)

    return analysis.molecular_weight()

def protein_isoelectric_point(sequence):
    """Calculate protein isoelectric point (pI)."""

    sequence = sequence.upper()

    analysis = ProteinAnalysis(sequence)

    return analysis.isoelectric_point()


def protein_gravy(sequence):
    """Calculate GRAVY (Grand Average of Hydropathy)."""

    sequence = sequence.upper()

    analysis = ProteinAnalysis(sequence)

    return analysis.gravy()