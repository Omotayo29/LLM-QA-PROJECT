"""
Streamlit Web GUI for LLM Question-and-Answering System
Interactive interface for asking questions and receiving LLM responses
"""

import streamlit as st
import os
import string
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk
import google.generativeai as genai
from datetime import datetime

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="LLM Q&A System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stTextInput > div > div > input {
        font-size: 16px;
    }
    .response-box {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin-top: 1rem;
    }
    .processed-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-top: 1rem;
    }
    </style>
    """, unsafe_allow_html=True)


# ============================================================================
# INITIALIZE SESSION STATE
# ============================================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

# Read API key from Streamlit secrets (set in .streamlit/secrets.toml)
st.session_state.api_key = st.secrets.get("GEMINI_API_KEY")

# Configure model initialization flag based on presence of secret
if st.session_state.api_key:
    try:
        genai.configure(api_key=st.session_state.api_key)
        st.session_state.model_initialized = True
    except Exception:
        st.session_state.model_initialized = False
else:
    st.session_state.model_initialized = False


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

class LLMQASystem:
    """LLM-based Question Answering System"""
    
    def __init__(self, api_key: str, model: str = "gemini-2.5-pro"):
        self.api_key = api_key
        self.model_name = model
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name=model)
        self.stop_words = set(stopwords.words('english'))
    
    def preprocess_question(self, question: str) -> dict:
        """Preprocess the question: lowercase, remove punctuation, tokenize"""
        lowercase_q = question.lower()
        no_punct = lowercase_q.translate(
            str.maketrans('', '', string.punctuation)
        )
        tokens = word_tokenize(no_punct)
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
    
    def query_llm(self, question: str) -> str:
        """Send question to LLM and get response"""
        prompt = f"""Answer the following question clearly and concisely:

Question: {question}

Please provide a helpful, accurate, and well-structured answer."""
        
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Error: {str(e)}"
    
    def ask(self, question: str) -> dict:
        """Process question and get answer"""
        processed = self.preprocess_question(question)
        answer = self.query_llm(question)
        
        return {
            "question": question,
            "processed": processed,
            "answer": answer,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }


# ============================================================================
# SIDEBAR CONFIGURATION
# ============================================================================

st.sidebar.title("⚙️ Configuration")



st.sidebar.markdown("---")
st.sidebar.subheader("About")
st.sidebar.info(
    """
    This is an LLM Question-and-Answering System built with Streamlit and Google Gemini API.
    
    **Features:**
    - Natural language question processing
    - Text preprocessing (tokenization, stopword removal)
    - Real-time LLM responses
    - Question history tracking
    """
)

st.sidebar.markdown("---")
st.sidebar.subheader("Question History")
if st.sidebar.button("🗑️ Clear History"):
    st.session_state.messages = []
    st.rerun()

history_count = len(st.session_state.messages)
st.sidebar.metric("Total Questions", history_count)


# ============================================================================
# MAIN INTERFACE
# ============================================================================

st.title("🤖 LLM Question-and-Answering System")
st.markdown("*Ask any question and get answers powered by Google Gemini AI*")
st.markdown("---")

# Check if API is configured
if not st.session_state.model_initialized:
    st.warning(
        "⚠️ **Please configure your API key in the sidebar to get started!**\n\n"
        "You can get a free API key from [Google AI Studio](https://aistudio.google.com/app/apikey)"
    )
else:
    # Main interaction area
    col1, col2 = st.columns([3, 1])
    
    with col1:
        user_question = st.text_input(
            "Your Question:",
            placeholder="Ask me anything...",
            label_visibility="collapsed"
        )
    
    with col2:
        submit_button = st.button("🔍 Ask", use_container_width=True)
    
    st.markdown("---")
    
    # Process question if submitted
    if submit_button and user_question.strip():
        try:
            # Initialize QA system
            qa_system = LLMQASystem(st.session_state.api_key)
            
            # Show processing status
            with st.spinner("🔄 Processing your question..."):
                result = qa_system.ask(user_question)
            
            # Add to session history
            st.session_state.messages.append(result)
            
            # Display question
            st.subheader("📝 Question")
            st.write(result["question"])
            
            # Display processed question
            with st.expander("🔍 View Processed Question"):
                st.markdown("**Preprocessing Steps:**")
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Lowercase:**", result["processed"]["lowercase"])
                    st.write("**Tokens:**", result["processed"]["tokens"])
                with col2:
                    st.write("**No Punctuation:**", result["processed"]["no_punctuation"])
                    st.write("**Filtered Tokens:**", result["processed"]["filtered_tokens"])
            
            # Display answer
            st.subheader("💡 Answer")
            st.markdown(f'<div class="response-box">{result["answer"]}</div>', 
                       unsafe_allow_html=True)
            
            st.success(f"✅ Answered at {result['timestamp']}")
            
        except Exception as e:
            st.error(f"❌ Error processing question: {str(e)}")
    
    # Display question history
    st.markdown("---")
    st.subheader("📜 Question History")
    
    if st.session_state.messages:
        for i, msg in enumerate(reversed(st.session_state.messages), 1):
            with st.expander(f"Q{len(st.session_state.messages)-i+1}: {msg['question'][:60]}..."):
                st.write("**Question:**", msg["question"])
                st.write("**Answer:**", msg["answer"])
                st.caption(f"Answered at: {msg['timestamp']}")
    else:
        st.info("No questions asked yet. Ask a question to get started!")