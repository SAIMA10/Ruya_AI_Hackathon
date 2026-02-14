# app.py - Main Streamlit Application

import streamlit as st
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

# Import agents and orchestrator
try:
    from agents.perception_agent import PerceptionAgent
    from agents.memory_agent import MemoryAgent
    from agents.planning_agent import PlanningAgent
    from agents.evaluation_agent import EvaluationAgent
    from agents.meta_learning_agent import MetaLearningAgent
    from orchestrator import MultiAgentOrchestrator
    from config import Config
except ImportError as e:
    st.error(f"❌ Import Error: {e}")
    st.info("Make sure all agent files are in the 'agents/' directory")
    st.stop()

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="IELTS Multi-Agent Tutor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS
# ============================================================================

st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .agent-log {
        background-color: #f0f2f6;
        padding: 0.5rem;
        border-radius: 0.5rem;
        margin: 0.3rem 0;
        font-size: 0.85rem;
        border-left: 3px solid #667eea;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
    }
    .warning-message {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #ffeaa7;
    }
    .stButton>button {
        width: 100%;
        border-radius: 0.5rem;
        font-weight: 500;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

def init_session_state():
    """Initialize all session state variables"""
    
    if 'orchestrator' not in st.session_state:
        st.session_state.orchestrator = MultiAgentOrchestrator()
    
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    if 'student_id' not in st.session_state:
        st.session_state.student_id = "student_123"
    
    if 'is_answer_mode' not in st.session_state:
        st.session_state.is_answer_mode = False
    
    if 'show_agent_logs' not in st.session_state:
        st.session_state.show_agent_logs = True
    
    if 'show_metrics' not in st.session_state:
        st.session_state.show_metrics = False
    
    if 'api_key_set' not in st.session_state:
        st.session_state.api_key_set = bool(Config.ANTHROPIC_API_KEY)

# ============================================================================
# SIDEBAR
# ============================================================================

def render_sidebar():
    """Render sidebar with configuration and controls"""
    
    with st.sidebar:
        st.title("⚙️ Configuration")
        st.markdown("---")
        
        # API Key Status
        st.subheader("🔑 API Configuration")
        
        if Config.ANTHROPIC_API_KEY:
            st.markdown('<div class="success-message">🟢 API Key loaded from .env</div>', unsafe_allow_html=True)
            st.session_state.api_key_set = True
        else:
            st.markdown('<div class="warning-message">⚠️ API Key not found in .env file</div>', unsafe_allow_html=True)
            st.info("Create a `.env` file with: `ANTHROPIC_API_KEY=your-key`")
            
            # Allow manual input as fallback
            manual_key = st.text_input("Or enter API key manually:", type="password")
            if manual_key:
                Config.ANTHROPIC_API_KEY = manual_key
                os.environ["ANTHROPIC_API_KEY"] = manual_key
                st.session_state.api_key_set = True
                st.session_state.orchestrator = MultiAgentOrchestrator()
                st.success("✅ API Key set manually!")
        
        st.markdown("---")
        
        # Student Selection
        st.subheader("👤 Student Profile")
        student_options = {
            "student_123": "Demo Student (Beginner)",
            "student_456": "Advanced Student",
            "student_789": "Intermediate Student"
        }
        
        selected_student = st.selectbox(
            "Select Student",
            options=list(student_options.keys()),
            format_func=lambda x: student_options[x],
            index=list(student_options.keys()).index(st.session_state.student_id)
        )
        
        if selected_student != st.session_state.student_id:
            st.session_state.student_id = selected_student
            st.session_state.messages = []
            st.rerun()
        
        # Display student info
        profile = st.session_state.orchestrator.memory_agent.get_student_profile(
            st.session_state.student_id
        )
        
        if profile:
            st.info(f"**Target Band:** {profile.get('target_band_score', 'N/A')}")
            st.info(f"**Current Band:** {profile.get('current_estimated_band', 'N/A')}")
        
        st.markdown("---")
        
        # Display Settings
        st.subheader("🎨 Display Options")
        st.session_state.show_agent_logs = st.checkbox(
            "Show Agent Logs",
            value=st.session_state.show_agent_logs,
            help="Display detailed agent decision-making process"
        )
        
        st.markdown("---")
        
        # Control Buttons
        st.subheader("🎮 Controls")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🔄 Reset", use_container_width=True):
                st.session_state.messages = []
                st.session_state.orchestrator = MultiAgentOrchestrator()
                st.rerun()
        
        with col2:
            if st.button("📊 Metrics", use_container_width=True):
                st.session_state.show_metrics = not st.session_state.show_metrics
                st.rerun()
        
        st.markdown("---")
        
        # Session Statistics
        st.subheader("📈 Session Stats")
        
        interaction_count = st.session_state.orchestrator.interaction_count
        st.metric("Total Interactions", interaction_count)
        
        if st.session_state.orchestrator.metrics_history:
            latest = st.session_state.orchestrator.metrics_history[-1]
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Current Skill", f"{latest['skill_level']:.2f}")
            
            with col2:
                if latest['evaluation_score'] is not None:
                    st.metric("Last Score", f"{latest['evaluation_score']:.2f}")

# ... (rest of the code from the previous artifact)

# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    """Main application entry point"""
    
    # Initialize session state
    init_session_state()
    
    # Render sidebar
    render_sidebar()
    
    # Main header
    st.markdown(
        '<div class="main-header">🎓 Multi-Agent IELTS Learning Tutor</div>',
        unsafe_allow_html=True
    )
    
    # Check API key before proceeding
    if not st.session_state.api_key_set:
        st.error("⚠️ Please configure your Anthropic API key to use the application")
        st.info("""
        **Setup Instructions:**
        1. Create a `.env` file in the project root
        2. Add: `ANTHROPIC_API_KEY=your-actual-key-here`
        3. Restart the application
        
        Or enter your API key manually in the sidebar.
        """)
        st.stop()
    
    # ... (rest of the main function)

if __name__ == "__main__":
    main()