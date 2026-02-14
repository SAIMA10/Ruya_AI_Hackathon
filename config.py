import os
class Config:
    # API Configuration
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
    
    # Agent Parameters
    PERCEPTION_MODEL = "claude-sonnet-4-20250514"
    PLANNING_MODEL = "claude-sonnet-4-20250514"
    
    # Memory Settings
    MEMORY_DB_PATH = "./data/chroma_db"
    MEMORY_COLLECTION = "student_interactions"
    MAX_MEMORY_RESULTS = 5
    
    # Learning Parameters
    INITIAL_DIFFICULTY = 0.5  # Scale 0-1
    LEARNING_RATE = 0.1
    EXPLORATION_RATE = 0.2
    
    # Evaluation Thresholds
    MASTERY_THRESHOLD = 0.8
    STRUGGLE_THRESHOLD = 0.4