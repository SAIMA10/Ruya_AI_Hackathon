import anthropic
import json
import numpy as np

class EvaluationAgent:
    """Evaluates student responses and provides feedback"""
    
    def __init__(self, api_key):
        self.client = anthropic.Anthropic(api_key=api_key)
    
    def evaluate_response(self, student_response, expected_answer, exercise_context):
        """
        Evaluate student's answer
        Returns: {
            'score': float (0-1),
            'feedback': str,
            'misconceptions': list,
            'strengths': list,
            'next_steps': str
        }
        """
        
        prompt = f"""Evaluate this student's response to a coding exercise.

Exercise Context:
{json.dumps(exercise_context, indent=2)}

Expected Answer:
{expected_answer}

Student's Response:
{student_response}

Provide evaluation as JSON:
{{
    "score": 0.0-1.0,
    "is_correct": true/false,
    "feedback": "constructive feedback",
    "misconceptions": ["specific misunderstanding"],
    "strengths": ["what they did well"],
    "hints": ["progressive hints if incorrect"],
    "next_steps": "what to learn next"
}}"""

        message = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1500,
            messages=[{"role": "user", "content": prompt}]
        )
        
        try:
            evaluation = json.loads(message.content[0].text)
        except:
            evaluation = {
                'score': 0.5,
                'feedback': 'Unable to parse evaluation',
                'is_correct': False
            }
        
        return evaluation
    
    def calculate_learning_signal(self, evaluation, student_profile, topic):
        """
        Calculate reward signal for meta-learning
        Positive: improvement, correct answers
        Negative: repeated mistakes, frustration
        """
        
        score = evaluation.get('score', 0.5)
        current_skill = student_profile.get('skill_levels', {}).get(topic, 0.5)
        
        # Reward based on performance
        performance_reward = score
        
        # Bonus for improvement
        improvement_bonus = max(0, score - current_skill) * 2
        
        # Penalty for repeated misconceptions
        repeated_penalty = 0
        if 'misconceptions' in evaluation:
            past_misconceptions = student_profile.get('misconceptions', [])
            repeated = set(evaluation['misconceptions']) & set(past_misconceptions)
            repeated_penalty = len(repeated) * -0.1
        
        total_reward = performance_reward + improvement_bonus + repeated_penalty
        
        return {
            'reward': np.clip(total_reward, -1, 1),
            'components': {
                'performance': performance_reward,
                'improvement': improvement_bonus,
                'repeated_mistakes': repeated_penalty
            },
            'signal_strength': abs(total_reward)
        }
    
    def assess_mastery(self, student_profile, topic, threshold=0.8):
        """Determine if student has mastered a topic"""
        
        skill_level = student_profile.get('skill_levels', {}).get(topic, 0.0)
        
        # Check consistency (need several good performances)
        recent_scores = student_profile.get('interaction_history', [])[-5:]
        topic_scores = [
            s['performance'] for s in recent_scores
            if s.get('topic') == topic
        ]
        
        if len(topic_scores) >= 3:
            avg_recent = np.mean(topic_scores)
            consistency = 1 - np.std(topic_scores)
            
            mastery = (skill_level > threshold and 
                      avg_recent > threshold and 
                      consistency > 0.7)
        else:
            mastery = skill_level > threshold
        
        return {
            'is_mastered': mastery,
            'skill_level': skill_level,
            'confidence': consistency if len(topic_scores) >= 3 else 0.5
        }