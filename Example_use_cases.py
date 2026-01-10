from job_analyzer import JobAnalyzer 
import os


MODEL_NAME = os.getenv("MODEL_ID", "google/flan-t5-base")


# 2. Re-usable instance (Singleton-like pattern)
analyzer = JobAnalyzer(model_id=MODEL_NAME)


# 3. Safe Execution
for FILE_TO_PROCESS in ['test1.txt','test2.txt','test3.txt','test4.txt','test5.txt','test6.txt','test7.txt']:
    data = analyzer.analyze_file(FILE_TO_PROCESS)

    if data:
        print(f"Analysis Successful: {data}")
    else:
        print("Analysis failed. Check logs for details.")