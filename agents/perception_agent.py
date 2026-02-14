import anthropic
import json
from sentence_transformers import SentenceTransformer
import numpy as np


class PerceptionAgent:
    """Processes user input and extracts learning intent"""

    def __init__(self, api_key):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")

    def process_input(self, user_input, context=None):
        """
        Extract structured information from user query
        Returns: {
            'intent': str,  # 'learn', 'practice', 'help', 'assess'
            'topic': str,
            'difficulty_preference': str,
            'embedding': np.array,
            'parsed_query': dict
        }
        """

        # Create embedding for semantic search
        embedding = self.encoder.encode(user_input)

        # Use Claude to understand intent
        prompt = f"""Analyze this student query and extract:
1. Learning intent (learn_concept/practice_exercise/get_help/assessment)
2. Topic mentioned (if any)
3. Current difficulty level implied (beginner/intermediate/advanced)
4. Specific concepts or questions

Student query: {user_input}
{f"Context: {context}" if context else ""}

Return JSON only:
{{
    "intent": "...",
    "topic": "...",
    "difficulty": "...",
    "specific_concepts": [...],
    "emotional_state": "confident/confused/frustrated"
}}"""

        message = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}],
        )

        parsed = json.loads(message.content[0].text)

        return {
            "intent": parsed.get("intent", "learn_concept"),
            "topic": parsed.get("topic", "general"),
            "difficulty_preference": parsed.get("difficulty", "beginner"),
            "specific_concepts": parsed.get("specific_concepts", []),
            "emotional_state": parsed.get("emotional_state", "neutral"),
            "embedding": embedding,
            "raw_query": user_input,
        }

    def extract_features(self, perception_data):
        """Extract numerical features for ML components"""

        # Create feature vector
        features = {
            "intent_encoded": self._encode_intent(perception_data["intent"]),
            "difficulty_encoded": self._encode_difficulty(
                perception_data["difficulty_preference"]
            ),
            "emotion_encoded": self._encode_emotion(perception_data["emotional_state"]),
            "query_complexity": len(perception_data["raw_query"].split()),
            "concept_count": len(perception_data["specific_concepts"]),
        }

        return features

    def _encode_intent(self, intent):
        mapping = {
            "learn_concept": 0,
            "practice_exercise": 1,
            "get_help": 2,
            "assessment": 3,
        }
        return mapping.get(intent, 0)

    def _encode_difficulty(self, difficulty):
        mapping = {"beginner": 0, "intermediate": 1, "advanced": 2}
        return mapping.get(difficulty, 0)

    def _encode_emotion(self, emotion):
        mapping = {
            "confident": 1.0,
            "neutral": 0.5,
            "confused": 0.0,
            "frustrated": -0.5,
        }
        return mapping.get(emotion, 0.5)
