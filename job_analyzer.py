import logging
import os
import torch
from transformers import pipeline, AutoTokenizer
from typing import Dict, Optional

# Setup logging
log_format = '%(asctime)s - %(levelname)s - %(message)s'
logging.basicConfig(
    level=logging.INFO,
    format=log_format,
    handlers=[
        logging.FileHandler("analyzer_errors.log"), # Saves to file
        logging.StreamHandler()                      # Also prints to screen
    ]
)
logger = logging.getLogger(__name__)

class JobAnalyzer:
    def __init__(self, model_id: str = "google/flan-t5-base", max_length: int = 512):
        try:
            self.device = 0 if torch.cuda.is_available() else -1
            logger.info(f"Loading model {model_id}...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, model_max_length=max_length)
            self.extractor = pipeline(
                "text2text-generation", 
                model=model_id, 
                tokenizer=self.tokenizer,
                device=self.device
            )
        except Exception as e:
            logger.critical(f"FATAL: Could not load AI model: {e}")
            raise RuntimeError("System failed to initialize AI components.")

    def analyze_file(self, filepath: str) -> Optional[Dict]:
        """Main entry point with multi-layer error handling."""
        if not os.path.exists(filepath):
            logger.error(f"IO ERROR: File not found at {filepath}")
            return None

        try:
            with open(filepath, 'r', encoding='utf-8') as file:
                job_text = file.read().strip()
            
            if not job_text:
                logger.warning(f"SKIP: File {filepath} is empty.")
                return None

            # Extract details with internal error handling
            details = self._extract_details(job_text)
            
            # Determine level with fallback
            level = self._determine_level(details.get("experience", "Unknown"))
            
            
            
            return {
                "experience": details.get("experience", "N/A"),
                "skills": details.get("skills", "N/A"),
                "level": level
            }
        except UnicodeDecodeError:
            logger.error(f"FILE ERROR: {filepath} is not a valid text file.")
        except Exception as e:
            logger.error(f"UNEXPECTED ERROR analyzing {filepath}: {e}")
        return None

    def _extract_details(self, job_text: str) -> Dict[str, str]:
        query_map = {
            "experience": "Extract ONLY the number of years of experience required.",
            "skills": "List the technical skills required for this job."
        }
        
        results = {}
        for key, q in query_map.items():
            try:
                prompt = f"question: {q} context: {job_text}"
                output = self.extractor(prompt, max_new_tokens=50, truncation=True)
                results[key] = output[0]['generated_text'].strip() or "Not found"
            except Exception as e:
                logger.error(f"INFERENCE ERROR during {key} extraction: {e}")
                results[key] = "Error during extraction"
        return results

    def _determine_level(self, exp_input: str) -> str:
        try:
                
            # We make the rules extremely clear and bulleted
            context = (
                "Rules for classification: "
                "0-2 years is Junior. "
            
                "3-4 years is Mid-level. "
              
                "5-100 years is Senior. "
            )
            
            # We tell the model to ONLY output the category name
            question = f"Input: {exp_input}. Which category does this belong to?"
            
            prompt = f"context: {context} question: {question}"
            
            result = self.extractor(prompt, max_new_tokens=10)
            return result[0]['generated_text'].strip()

        except Exception as e:
            logger.error(f"CLASSIFICATION ERROR: {e}")
            return "Classification Failed"

# --- Execution for Production ---
if __name__ == "__main__":
    # 1. Configuration (In production, use Environment Variables)
    MODEL_NAME = os.getenv("MODEL_ID", "google/flan-t5-base")
    FILE_TO_PROCESS = "test4.txt"

    # 2. Re-usable instance (Singleton-like pattern)
    analyzer = JobAnalyzer(model_id=MODEL_NAME)
    
    # 3. Safe Execution
    data = analyzer.analyze_file(FILE_TO_PROCESS)
    
    if data:
        print(f"Analysis Successful: {data}")
    else:
        print("Analysis failed. Check logs for details.")