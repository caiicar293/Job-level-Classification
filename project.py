from transformers import pipeline, AutoTokenizer

class JobAnalyzer:
    def __init__(self, filepath, model_id="google/flan-t5-base", max_length=512):
        """
        Initializes the model and immediately processes the provided text file.
        """
        # 1. Setup Model
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, model_max_length=max_length)
        self.extractor = pipeline(
            "text2text-generation", 
            model=model_id, 
            tokenizer=self.tokenizer
        )
        
        # 2. Load and Process Data
        self._run_analysis(filepath)

    def _run_analysis(self, filepath):
        """Internal method to handle the sequence of operations."""
        with open(filepath, 'r') as file:
            job_text = file.read()
            
        # Extract basic details
        details = self._ask_details(job_text)
        self.experience = details["experience"]
        self.skills = details["skills"]
        
        # Determine seniority level
        self.level = self._determine_level(self.experience)

    def _ask_details(self, job_text):
        query_map = {
            "experience": "Extract ONLY the number of years of experience.",
            "skills": "What are the specific technical skills required?"
        }
        
        answers = {}
        for key, q in query_map.items():
            prompt = f"context: {job_text} question: {q}"
            result = self.extractor(prompt, max_new_tokens=50, truncation=True)
            answers[key] = result[0]['generated_text'].strip()
        return answers

    def _determine_level(self, exp_input):
        context = (
            "Rules for classification: "
            "0-2 years is Junior. "
            "3-4 years is Mid-level. "
            "5-100 years is Senior. "
        )
        prompt = f"context: {context} question: Input: {exp_input}. Which category?"
        result = self.extractor(prompt, max_new_tokens=10)
        return result[0]['generated_text'].strip()

    def summary(self):
        """Prints a clean summary of the findings."""
        print(f"--- Job Analysis Results ---")
        print(f"Experience: {self.experience}")
        print(f"Skills:     {self.skills}")
        print(f"Level:      {self.level}")
        print(f"----------------------------")

# --- Execution ---
if __name__ == "__main__":
    # All logic runs automatically upon instantiation
    job = JobAnalyzer('test5.txt')
    
    # Access the data directly
    print(f"The detected level is: {job.level}")
    
    # Or use the summary helper
    job.summary()