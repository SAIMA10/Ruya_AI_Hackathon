import anthropic
import json
import random

class PlanningAgent:
    """Decides what learning action to take"""
    
    def __init__(self, api_key, knowledge_base_path):
        self.client = anthropic.Anthropic(api_key=api_key)
        
        with open(knowledge_base_path, 'r') as f:
            self.knowledge_base = json.load(f)
    
    def decide_action(self, perception_data, memory_context, student_profile):
        """
        Decide the best learning action
        Returns: {
            'action_type': str,  # 'teach_concept', 'provide_exercise', 'give_hint', 'assess'
            'content': dict,
            'difficulty_level': str,
            'reasoning': str
        }
        """
        
        # Extract relevant information
        topic = perception_data['topic']
        intent = perception_data['intent']
        current_skill = student_profile.get('skill_levels', {}).get(topic, 0.5)
        
        # Determine difficulty level based on skill
        difficulty_level = self._determine_difficulty(current_skill, perception_data)
        
        # Get relevant content from knowledge base
        content = self._select_content(
            topic,
            difficulty_level,
            intent,
            memory_context
        )
        
        # Use Claude for action planning
        action_plan = self._generate_action_plan(
            perception_data,
            memory_context,
            student_profile,
            content,
            difficulty_level
        )
        
        return action_plan
    
    def _determine_difficulty(self, skill_level, perception_data):
        """Adaptive difficulty selection"""
        
        # Zone of Proximal Development: slightly above current level
        if skill_level < 0.3:
            return 'beginner'
        elif skill_level < 0.7:
            return 'intermediate'
        else:
            return 'advanced'
    
    def _select_content(self, topic, difficulty, intent, memory_context):
        """Select appropriate content from knowledge base"""
        
        topics = self.knowledge_base.get('topics', {})
        
        if topic not in topics:
            # Fallback to general topic
            topic = list(topics.keys())[0] if topics else 'python_basics'
        
        topic_data = topics[topic]
        difficulty_content = topic_data.get('difficulty_levels', {}).get(
            difficulty,
            list(topic_data['difficulty_levels'].values())[0]
        )
        
        # Select based on intent
        if intent == 'learn_concept':
            return {
                'type': 'concept',
                'data': difficulty_content.get('examples', [])
            }
        elif intent == 'practice_exercise':
            return {
                'type': 'exercise',
                'data': difficulty_content.get('exercises', [])
            }
        else:
            return {
                'type': 'mixed',
                'data': difficulty_content
            }
    
    def _generate_action_plan(self, perception, memory, profile, content, difficulty):
        """Use Claude to generate detailed action plan"""
        
        prompt = f"""You are a personalized learning tutor. Create a learning action plan.

Student Profile:
- Skill levels: {profile.get('skill_levels', {})}
- Learning style: {profile.get('learning_style', 'balanced')}
- Topics struggling: {profile.get('performance_metrics', {}).get('topics_struggling', [])}

Current Query:
- Intent: {perception['intent']}
- Topic: {perception['topic']}
- Emotional state: {perception['emotional_state']}

Recent Performance:
{json.dumps(memory[:2] if memory else [], indent=2)}

Available Content:
{json.dumps(content, indent=2)}

Create a learning plan as JSON:
{{
    "action_type": "teach_concept/provide_exercise/give_hint/provide_encouragement",
    "content": {{
        "main_explanation": "...",
        "examples": [...],
        "exercise": {{...}} or null
    }},
    "difficulty_level": "{difficulty}",
    "reasoning": "why this approach",
    "follow_up_questions": [...]
}}"""

        message = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}]
        )
        
        try:
            plan = json.loads(message.content[0].text)
        except:
            # Fallback plan
            plan = {
                'action_type': 'teach_concept',
                'content': content,
                'difficulty_level': difficulty,
                'reasoning': 'Default plan due to parsing error'
            }
        
        return plan