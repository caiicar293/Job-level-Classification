import unittest
from unittest.mock import MagicMock, patch
import os
from job_analyzer import JobAnalyzer 

class TestJobAnalyzer(unittest.TestCase):

    def setUp(self):
        """Sets up the mock environment."""
        # To this (assuming your file is job_analyzer.py):
        self.patcher2 = patch('job_analyzer.pipeline')
        self.patcher1 = patch('job_analyzer.AutoTokenizer.from_pretrained')
        
        self.mock_tokenizer = self.patcher1.start()
        self.mock_pipeline_factory = self.patcher2.start()
        
        self.mock_pipeline_instance = MagicMock()
        self.mock_pipeline_factory.return_value = self.mock_pipeline_instance
        
        self.analyzer = JobAnalyzer(model_id="mock-model")

    def tearDown(self):
        self.patcher1.stop()
        self.patcher2.stop()

    def test_determine_level_success(self):
        """Tests standard success path for level determination."""
        self.mock_pipeline_instance.return_value = [{'generated_text': 'Senior'}]
        result = self.analyzer._determine_level("10 years")
        self.assertEqual(result, "Senior")

    def test_determine_level_failure(self):
        """Tests that the system returns 'Classification Failed' if the model crashes."""
        self.mock_pipeline_instance.side_effect = Exception("Model Timeout")
        result = self.analyzer._determine_level("5 years")
        self.assertEqual(result, "Classification Failed")

    def test_file_not_found(self):
        result = self.analyzer.analyze_file("non_existent.txt")
        self.assertIsNone(result)

    @patch('builtins.open', new_callable=unittest.mock.mock_open, read_data="")
    @patch('os.path.exists')
    def test_empty_file(self, mock_exists, mock_file):
        """Tests that empty files return None and don't crash."""
        mock_exists.return_value = True
        result = self.analyzer.analyze_file("empty.txt")
        self.assertIsNone(result)

    @patch('builtins.open', new_callable=unittest.mock.mock_open, read_data="Valid Job Text")
    @patch('os.path.exists')
    def test_partial_inference_failure(self, mock_exists, mock_file):
        """Tests that if one extraction fails, the rest of the dictionary still returns."""
        mock_exists.return_value = True
        # First call (experience) fails, second call (skills) succeeds, third (level) succeeds
        self.mock_pipeline_instance.side_effect = [
            Exception("Model Error"), 
            [{'generated_text': 'Python'}], 
            [{'generated_text': 'Junior'}]
        ]
        
        result = self.analyzer.analyze_file("test.txt")
        self.assertEqual(result["experience"], "Error during extraction")
        self.assertEqual(result["skills"], "Python")
        self.assertEqual(result["level"], "Junior")

if __name__ == '__main__':
    unittest.main()