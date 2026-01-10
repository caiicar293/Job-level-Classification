# Job Description Analyzer

This project provides a robust, AI-powered tool to extract specific details from job descriptions, such as **required years of experience** and **technical skills**, and automatically classifies the seniority level of the role.

It leverages the **FLAN-T5** model from Hugging Face for efficient, low-latency text-to-text generation.

---

## LLM Agent Design
This project implements an LLM agent where:
1. **Rules are provided as context** to the LLM (not hard-coded)
2. **The LLM makes the final classification decision** based on extracted information
3. **Robust error handling** accounts for LLM unpredictability and misclassifications

Example of LLM reasoning: When given "4+ years", the LLM should output "Mid-level" based on the provided rules, but may occasionally produce unexpected outputs like "Science/Tech", demonstrating the need for comprehensive error handling.

---

## 🚀 Features

* **AI Extraction:** Uses Natural Language Processing (NLP) to pull specific data points from unstructured text.
* **Automatic Classification:** Maps years of experience to seniority tiers (Junior, Mid-level, Senior) using logical prompting.
* **Hardware Acceleration:** Automatically detects and utilizes GPU (CUDA) if available.
* **Robust Error Handling:** Features multi-layer protection against empty files, missing files, and model inference timeouts.
* **Comprehensive Testing:** Includes a full suite of unit tests with mocked AI pipelines to ensure reliability.


---

## 🛠️ Installation

1. **Clone the repository:**
```bash
git clone <your-repo-url>
cd <repo-folder>

```


2. **Install dependencies:**
```bash
pip install torch transformers

```


3. **Model Download:**
The system will automatically download the `google/flan-t5-base` model (approx. 990MB) upon the first execution.

---

## 📖 Usage

### Basic Implementation

You can use the `JobAnalyzer` class in your own scripts:

```python
from job_analyzer import JobAnalyzer

# Initialize
analyzer = JobAnalyzer()

# Analyze a text file
results = analyzer.analyze_file("job_description.txt")

if results:
    print(f"Experience: {results['experience']}")
    print(f"Skills: {results['skills']}")
    print(f"Level: {results['level']}")

```

### Environment Configuration

You can change the model by setting an environment variable:

```bash
export MODEL_ID="google/flan-t5-large" # Optional
python job_analyzer.py

```

---

## 🧪 Testing

The project includes a `unittest` suite to verify extraction logic without consuming AI compute resources.

To run the tests:

```bash
python -m unittest test_job_analyzer.py

```

---

## ⚠️ Assumptions & Limitations

To ensure the best results, please keep the following constraints in mind:

* **Input Content:** The analyzer assumes the input file contains **only** job requirements.
* **Length Constraints:** `FLAN-T5` performs best with short to medium-length text. Very long documents may be truncated at 512 tokens.
* **Explicit Experience:** The model requires the number of years to be explicitly stated in the text (e.g., "3+ years") to accurately determine the level.
* **Model Accuracy:** While `FLAN-T5` was chosen for its speed and ease of implementation, it may occasionally misinterpret highly complex or vaguely worded descriptions.
* **Classification Rules:**
* **0-2 Years:** Junior
* **3-4 Years:** Mid-level
* **5+ Years:** Senior



---

## 📝 Logging

The system provides detailed logs for debugging. If an analysis fails, check the console output to see if it was an **IO ERROR** (file missing), **INFERENCE ERROR** (AI model failed), or **FILE ERROR** (encoding issues).


