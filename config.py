# config.py

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    """System configuration with environment variable support"""
    
    # API Configuration - loaded from .env file
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
    
    # Agent Parameters
    PERCEPTION_MODEL = "claude-sonnet-4-20250514"
    PLANNING_MODEL = "claude-sonnet-4-20250514"
    
    # Memory Settings
    MEMORY_DB_PATH = "./data/chroma_db"
    MEMORY_COLLECTION = "student_interactions"
    MAX_MEMORY_RESULTS = 5
    
    # Learning Parameters
    INITIAL_DIFFICULTY = 0.5
    LEARNING_RATE = 0.1
    EXPLORATION_RATE = 0.2
    
    # Evaluation Thresholds
    MASTERY_THRESHOLD = 0.8
    STRUGGLE_THRESHOLD = 0.4
    
    # Metrics & Logging
    METRICS_PATH = "./data/metrics"
    ENABLE_DETAILED_LOGGING = True
    TRACK_AGENT_PERFORMANCE = True
    
    # Self-Improvement Tracking
    IMPROVEMENT_WINDOW = 10
    BASELINE_PERIOD = 5
    
    @classmethod
    def validate(cls):
        """Validate that required configuration is set"""
        if not cls.ANTHROPIC_API_KEY:
            raise ValueError(
                "ANTHROPIC_API_KEY not set. Please create a .env file with your API key."
            )
        return True