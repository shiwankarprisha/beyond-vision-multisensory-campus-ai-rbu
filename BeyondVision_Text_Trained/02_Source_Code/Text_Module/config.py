"""Central configuration for the Beyond Vision Text Intelligence Module."""

from pathlib import Path

# Resolve BeyondVision_Text_Trained root and parent Beyond_Vision dataset directory
TEXT_MODULE_DIR = Path(__file__).resolve().parent
SOURCE_CODE_DIR = TEXT_MODULE_DIR.parent
PROJECT_ROOT = SOURCE_CODE_DIR.parent

DATASET_DIR = (
    PROJECT_ROOT.parent / "Document_Dataset"
    if (PROJECT_ROOT.parent / "Document_Dataset").exists()
    else PROJECT_ROOT / "Document_Dataset"
)
MODELS_DIR = PROJECT_ROOT / "03_Models" / "Text_Module"
OUTPUTS_DIR = PROJECT_ROOT / "04_Outputs" / "Text_Module"
DOCS_DIR = PROJECT_ROOT / "05_Documentation" / "Text_Module"

EXTRACTED_DIR = OUTPUTS_DIR / "extracted_text"
CLEANED_DIR = OUTPUTS_DIR / "cleaned_text"
CHUNKS_DIR = OUTPUTS_DIR / "chunks"
EVAL_DIR = OUTPUTS_DIR / "evaluation_results"
FAISS_INDEX_DIR = MODELS_DIR / "faiss_index"

for _dir in (
    EXTRACTED_DIR,
    CLEANED_DIR,
    CHUNKS_DIR,
    EVAL_DIR,
    FAISS_INDEX_DIR,
    DOCS_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)

# Document metadata mapping by subfolder name inside Document_Dataset
DOCUMENT_CATALOG = {
    "Welcome Lec1.pdf": {
        "document_name": "MIT 6.0001 Lecture 1: What is Computation?",
        "document_type": "academic_lecture",
        "topic": "Computation, Python Basics, Objects, Variables, and Types",
    },
    "Branching, Iteration Lec2.pdf": {
        "document_name": "MIT 6.0001 Lecture 2: Branching and Iteration",
        "document_type": "academic_lecture",
        "topic": "Strings, Input/Output, Branching (if/elif/else), and Loops (while/for)",
    },
    "Sting Manipulation Lec3.pdf": {
        "document_name": "MIT 6.0001 Lecture 3: String Manipulation, Guess-and-Check, Approximations, Bisection",
        "document_type": "academic_lecture",
        "topic": "String Indexing/Slicing, Guess-and-Check, Approximate Solutions, Bisection Search",
    },
    "OSHA3404LABORATORY-SAFETY-GUIDANCE.pdf": {
        "document_name": "OSHA 3404 Laboratory Safety Guidance",
        "document_type": "lab_safety",
        "topic": "Laboratory Chemical, Biological, Physical Hazards, PPE, and OSHA Standards",
    },
    "cdc_130003_DS1.pdf": {
        "document_name": "CDC HEADS UP: Concussion Safety Guide for Youth Sports Coaches",
        "document_type": "sports_safety",
        "topic": "Youth Sports Concussion Recognition, Action Plan, Recovery, and Prevention",
    },
}

# Chunking hyperparameters (measured in approximate whitespace/subword tokens)
CHUNK_MIN_WORDS = 40
CHUNK_TARGET_WORDS = 320   # ~420-480 subword tokens
CHUNK_MAX_WORDS = 420      # ~550-600 tokens
CHUNK_OVERLAP_WORDS = 55   # ~70-85 tokens overlap

# Embedding and Vector DB configuration
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_TOP_K = 5

# LLM configuration (lightweight CPU default fits ~300 MB RAM; auto-upgrades on GPU)
DEFAULT_LLM_MODEL = "google/flan-t5-small"
GPU_RECOMMENDED_LLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"
