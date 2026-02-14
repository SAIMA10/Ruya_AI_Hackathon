import json
from agents.perception_agent import PerceptionAgent
from agents.memory_agent import MemoryAgent
from agents.planning_agent import PlanningAgent
from agents.evaluation_agent import EvaluationAgent
from agents.meta_learning_agent import MetaLearningAgent
from config import Config
import os

class MultiAgentOrchestrator:
    """Coordinates all agents in the learning system"""
    
    def __init__(self):
        # Initialize configuration
        self.config = Config()
        
        # Ensure directories exist
        os.makedirs('./data', exist_ok=True)
        os.makedirs(self.config.MEMORY_DB_PATH, exist_ok=True)
        
        # Initialize all agents
        self.perception_agent = PerceptionAgent(self.config.ANTHROPIC_API_KEY)
        self.memory_agent = MemoryAgent(
            self.config.MEMORY_DB_PATH,
            self.config.MEMORY_COLLECTION
        )
        self.planning_agent = PlanningAgent(
            self.config.ANTHROPIC_API_KEY,
            './data/knowledge_base.json'
        )
        self.evaluation_agent = EvaluationAgent(self.config.ANTHROPIC_API_KEY)
        self.meta_learning_agent = MetaLearningAgent(
            learning_rate=self.config.LEARNING_RATE,
            exploration_rate=self.config.EXPLORATION_RATE
        )
        
        self.conversation_state = {}
    
    def process_learning_interaction(self, student_id, user_input, is_answer=False):
        """
        Main orchestration loop
        
        Flow:
        1. Perception: Understand input
        2. Memory: Retrieve context
        3. Meta-Learning: Get strategic recommendation
        4. Planning: Decide action
        5. (If answer) Evaluation: Assess response
        6. Memory: Store interaction
        7. Meta-Learning: Update strategy
        """
        
        print("\n=== AGENT ORCHESTRATION ===\n")
        
        # STEP 1: PERCEPTION
        print("🔍 Perception Agent: Processing input...")
        perception_data = self.perception_agent.process_input(user_input)
        print(f"   Intent: {perception_data['intent']}")
        print(f"   Topic: {perception_data['topic']}")
        print(f"   Emotional state: {perception_data['emotional_state']}")
        
        # STEP 2: MEMORY RETRIEVAL
        print("\n🧠 Memory Agent: Retrieving context...")
        student_profile = self.memory_agent.get_student_profile(
            student_id,
            './data/student_profiles.json'
        )
        
        relevant_history = self.memory_agent.retrieve_relevant_history(
            student_id,
            perception_data['embedding'],
            n_results=self.config.MAX_MEMORY_RESULTS
        )
        print(f"   Retrieved {len(relevant_history)} relevant past interactions")
        print(f"   Student skill level: {student_profile.get('skill_levels', {})}")
        
        # STEP 3: META-LEARNING RECOMMENDATION
        print("\n🎯 Meta-Learning Agent: Analyzing learning trajectory...")
        trajectory = self.meta_learning_agent.analyze_learning_trajectory(student_profile)
        print(f"   Learning trend: {trajectory['trend']}")
        print(f"   Recommendation: {trajectory['recommendation']}")
        
        meta_recommendation = self.meta_learning_agent.recommend_next_action(
            student_profile,
            perception_data
        )
        print(f"   Suggested action: {meta_recommendation['recommended_action']}")
        
        # STEP 4: PLANNING
        print("\n📋 Planning Agent: Creating learning plan...")
        action_plan = self.planning_agent.decide_action(
            perception_data,
            relevant_history,
            student_profile
        )
        print(f"   Action type: {action_plan['action_type']}")
        print(f"   Difficulty: {action_plan['difficulty_level']}")
        
        # STEP 5: EVALUATION (if this is an answer to previous question)
        evaluation_result = None
        learning_signal = None
        
        if is_answer and student_id in self.conversation_state:
            print("\n✅ Evaluation Agent: Assessing response...")
            previous_exercise = self.conversation_state[student_id].get('exercise')
            
            if previous_exercise:
                evaluation_result = self.evaluation_agent.evaluate_response(
                    user_input,
                    previous_exercise.get('solution', ''),
                    previous_exercise
                )
                print(f"   Score: {evaluation_result['score']:.2f}")
                print(f"   Feedback: {evaluation_result.get('feedback', 'N/A')}")
                
                # Calculate learning signal
                learning_signal = self.evaluation_agent.calculate_learning_signal(
                    evaluation_result,
                    student_profile,
                    perception_data['topic']
                )
                print(f"   Learning reward: {learning_signal['reward']:.3f}")
        
        # STEP 6: UPDATE MEMORY
        print("\n💾 Memory Agent: Storing interaction...")
        
        # Update skill level
        if evaluation_result:
            topic = perception_data['topic']
            current_skill = student_profile.get('skill_levels', {}).get(topic, 0.5)
            new_skill = current_skill + self.config.LEARNING_RATE * (
                evaluation_result['score'] - current_skill
            )
            student_profile.setdefault('skill_levels', {})[topic] = new_skill
        
        # Store interaction
        interaction_data = {
            'query': user_input,
            'intent': perception_data['intent'],
            'topic': perception_data['topic'],
            'action_taken': action_plan['action_type'],
            'performance': evaluation_result['score'] if evaluation_result else None,
            'timestamp': None  # Will be set by memory agent
        }
        
        if evaluation_result:
            student_profile.setdefault('interaction_history', []).append({
                'topic': perception_data['topic'],
                'performance': evaluation_result['score'],
                'action': action_plan['action_type']
            })
        
        interaction_id = self.memory_agent.store_interaction(
            student_id,
            interaction_data,
            perception_data['embedding']
        )
        
        # Update profile
        self.memory_agent.update_student_profile(
            student_id,
            student_profile,
            './data/student_profiles.json'
        )
        print(f"   Interaction stored: {interaction_id}")
        
        # STEP 7: META-LEARNING UPDATE
        if learning_signal:
            print("\n🔄 Meta-Learning Agent: Updating strategy...")
            updated_params = self.meta_learning_agent.update_strategy(
                action_plan,
                learning_signal
            )
            print(f"   Strategy updated. New parameters:")
            for key, value in updated_params.items():
                print(f"      {key}: {value:.3f}")
        
        # Store conversation state for next turn
        self.conversation_state[student_id] = {
            'last_action': action_plan,
            'exercise': action_plan.get('content', {}).get('exercise')
        }
        
        # Format response
        response = self._format_response(
            action_plan,
            evaluation_result,
            trajectory
        )
        
        return response
    
    def _format_response(self, action_plan, evaluation, trajectory):
        """Format the response to the student"""
        
        response = {
            'message': '',
            'action_type': action_plan['action_type'],
            'content': action_plan.get('content', {}),
            'evaluation': evaluation,
            'learning_insights': trajectory
        }
        
        # Build message based on action type
        if action_plan['action_type'] == 'teach_concept':
            content = action_plan['content']
            response['message'] = f"{content.get('main_explanation', '')}\n\n"
            
            if 'examples' in content and content['examples']:
                response['message'] += "Here's an example:\n"
                response['message'] += f"{content['examples'][0] if isinstance(content['examples'], list) else content['examples']}\n\n"
            
            if 'follow_up_questions' in action_plan:
                response['message'] += "To practice:\n"
                for q in action_plan['follow_up_questions'][:2]:
                    response['message'] += f"- {q}\n"
        
        elif action_plan['action_type'] == 'provide_exercise':
            exercise = action_plan['content'].get('exercise', {})
            if exercise:
                response['message'] = f"Let's practice!\n\n{exercise.get('question', '')}\n\n"
                if 'hints' in exercise and exercise['hints']:
                    response['message'] += f"Hint: {exercise['hints'][0]}"
        
        elif evaluation:
            response['message'] = f"{evaluation.get('feedback', '')}\n\n"
            if evaluation.get('is_correct'):
                response['message'] = "Great job! " + response['message']
            else:
                response['message'] += f"\nHint: {evaluation.get('hints', [''])[0]}"
        
        return response


def demo_interaction():
    """Quick demo for hackathon presentation"""
    
    orchestrator = MultiAgentOrchestrator()
    student_id = "demo_student"
    
    print("\n" + "="*60)
    print("MULTI-AGENT LEARNING TUTOR SYSTEM")
    print("="*60)
    
    # Interaction 1: Learn concept
    print("\n\n--- INTERACTION 1: Student wants to learn ---")
    response1 = orchestrator.process_learning_interaction(
        student_id,
        "I want to learn about Python functions",
        is_answer=False
    )
    print("\n📤 SYSTEM RESPONSE:")
    print(response1['message'])
    
    # Interaction 2: Practice exercise
    print("\n\n--- INTERACTION 2: Student wants to practice ---")
    response2 = orchestrator.process_learning_interaction(
        student_id,
        "Can I try an exercise?",
        is_answer=False
    )
    print("\n📤 SYSTEM RESPONSE:")
    print(response2['message'])
    
    # Interaction 3: Submit answer
    print("\n\n--- INTERACTION 3: Student submits answer ---")
    response3 = orchestrator.process_learning_interaction(
        student_id,
        "def greet(name):\n    return 'Hello ' + name",
        is_answer=True
    )
    print("\n📤 SYSTEM RESPONSE:")
    print(response3['message'])
    
    print("\n\n" + "="*60)
    print("DEMO COMPLETE")
    print("="*60)


if __name__ == "__main__":
    demo_interaction()