"""
LLM Question-and-Answering CLI Application
Accepts natural language questions and returns answers from an LLM API
"""

import os
import re
import string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk
import google.generativeai as genai
from typing import Optional

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class LLMQACli:
    """CLI interface for LLM-based Question Answering"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-2.5-pro"):
        """
        Initialize the Q&A CLI
        
        Args:
            api_key: API key for the LLM service (defaults to env variable)
            model: Model name to use (default: gemini-pro)
        """
        self.api_key = api_key or os.getenv("AIzaSyBpYVBjZscwznagNa_7CKU2aCgBKcjO5Sg")
        if not self.api_key:
            raise ValueError(
                "API key not provided. Set GEMINI_API_KEY environment variable "
                "or pass api_key parameter."
            )
        
        self.model_name = model
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(model_name=model)
        
        # Initialize stopwords
        self.stop_words = set(stopwords.words('english'))
    
    def preprocess_question(self, question: str) -> dict:
        """
        Apply basic preprocessing to the question
        
        Args:
            question: Raw question string
            
        Returns:
            Dictionary with original and processed question
        """
        # Step 1: Lowercase
        lowercase_q = question.lower()
        
        # Step 2: Remove punctuation
        no_punct = lowercase_q.translate(
            str.maketrans('', '', string.punctuation)
        )
        
        # Step 3: Tokenization
        tokens = word_tokenize(no_punct)
        
        # Step 4: Remove stopwords (optional - keep some for context)
        filtered_tokens = [
            token for token in tokens 
            if token not in self.stop_words or len(token) > 1
        ]
        
        return {
            "original": question,
            "lowercase": lowercase_q,
            "no_punctuation": no_punct,
            "tokens": tokens,
            "filtered_tokens": filtered_tokens
        }
    
    def construct_prompt(self, question: str, processed: dict) -> str:
        """
        Construct an optimized prompt for the LLM
        
        Args:
            question: Original question
            processed: Preprocessed question data
            
        Returns:
            Formatted prompt string
        """
        prompt = f"""Answer the following question clearly and concisely:

Question: {question}

Please provide a helpful, accurate, and well-structured answer."""
        
        return prompt
    
    def query_llm(self, prompt: str) -> str:
        """
        Send prompt to LLM API and get response
        
        Args:
            prompt: Formatted prompt to send
            
        Returns:
            LLM response text
        """
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error querying LLM: {str(e)}"
    
    def format_answer(self, answer: str) -> str:
        """
        Format the LLM answer for display
        
        Args:
            answer: Raw answer from LLM
            
        Returns:
            Formatted answer string
        """
        return f"\n{'='*60}\nANSWER:\n{'='*60}\n{answer}\n{'='*60}\n"
    
    def run(self):
        """Main CLI loop"""
        print("\n" + "="*60)
        print("LLM Question-and-Answering System")
        print("="*60)
        print("Type 'quit' to exit\n")
        
        while True:
            try:
                # Get user input
                user_question = input("Enter your question: ").strip()
                
                if user_question.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if not user_question:
                    print("Please enter a valid question.\n")
                    continue
                
                # Preprocess question
                print("\nProcessing question...")
                processed = self.preprocess_question(user_question)
                
                # Construct prompt
                prompt = self.construct_prompt(user_question, processed)
                
                # Query LLM
                print("Querying LLM API...")
                answer = self.query_llm(prompt)
                
                # Display answer
                formatted_answer = self.format_answer(answer)
                print(formatted_answer)
                
            except KeyboardInterrupt:
                print("\n\nInterrupted by user. Goodbye!")
                break
            except Exception as e:
                print(f"Error: {str(e)}\n")
                continue


def main():
    """Entry point for the CLI application"""
    try:
        qa_cli = LLMQACli()
        qa_cli.run()
    except ValueError as e:
        print(f"Configuration Error: {e}")
        print("\nPlease set your API key:")
        print("  export GEMINI_API_KEY='your-api-key-here'")


if __name__ == "__main__":
    main()