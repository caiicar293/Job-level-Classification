from transformers import pipeline, AutoTokenizer

model_id = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_id, model_max_length=512)

extractor = pipeline(
    "text2text-generation", 
    model=model_id, 
    tokenizer=tokenizer
)

def ask_job_details(job_text):
    # Use simpler keys so it's easier to access the results later
    query_map = {
        "experience": "Extract ONLY the number of years of experience.'",
        "skills": "What are the specific technical skills required?"
    }
    
    answers = {}
    for key, q in query_map.items():
        # Lowercase 'context:' and 'question:' is the native FLAN format
        prompt = f"context: {job_text} question: {q}"
        result = extractor(prompt, max_new_tokens=50, truncation=True)
        answers[key] = result[0]['generated_text'].strip()
    
    return answers

def job_level(job_input):
    # We make the rules extremely clear and bulleted
    context = (
        "Rules for classification: "
        "0-2 years is Junior. "
        "3-4 years is Mid-level. "
        "5-100 years is Senior. "
    )
    
    # We tell the model to ONLY output the category name
    question = f"Input: {job_input}. Which category does this belong to?"
    
    prompt = f"context: {context} question: {question}"
    
    result = extractor(prompt, max_new_tokens=10)
    return result[0]['generated_text'].strip()

# --- Execution ---
long_job_post = """




Skills And Experience Required

Bachelor’s degree - Computer Science, Engineering or equivalent experience
MS Office - Word, Excel, Power point, Visio, Outlook and Skype. ( Advanced level );
Windows 7, 10, Windows Server 2008/2012 server administrator;
Some knowledge on MSSQL, Oracle, MariaDB.
Network setup – connectivity test, troubleshooting
Audit ISO 9001, 14001, OHSAS 18001
Perso machines ( MX6000/6100 / DC9000/DX5100 Perso Master, BH)
EMV personalization
Thales Systems (Platform, SPI, KMS, Workestra, SMS)
3+ year of Production experience.
Good communication, organizational and time management skills.
Fluent in English.
Goal oriented, possess a sense of urgency and capable to work under pressure.
Willing to work with team members inside/outside the department.
PL/SQL Programming Course
T-SQL ( SQL queries );
Oracle ( SQL queries )
MS SQL/Oracle/MariaDB database knowledge


"""

# 1. Extract Details
details = ask_job_details(long_job_post)
exp_value = details["experience"]
skills_value = details["skills"]

# 2. Categorize Level
level = job_level(exp_value)

# 3. Print Results
print(f"Extracted Experience: {exp_value}")
print(f"Extracted Skills: {skills_value}")
print(f"Final Job Level: {level}")