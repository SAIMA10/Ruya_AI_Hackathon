from orchestrator import MultiAgentOrchestrator
import json

def interactive_session():
    """Interactive learning session"""
    
    orchestrator = MultiAgentOrchestrator()
    
    print("\n" + "="*70)
    print("🎓 MULTI-AGENT PERSONALIZED LEARNING TUTOR")
    print("="*70)
    print("\nCommands:")
    print("  - Type your learning queries or answers")
    print("  - Type 'answer: <your code>' when submitting exercise solutions")
    print("  - Type 'quit' to exit")
    print("="*70 + "\n")
    
    student_id = input("Enter your student ID (or press Enter for 'demo_student'): ").strip()
    if not student_id:
        student_id = "demo_student"
    
    print(f"\nWelcome, {student_id}! Let's start learning.\n")
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Happy learning! Goodbye!")
            break
        
        if not user_input:
            continue
        
        # Determine if this is an answer
        is_answer = user_input.lower().startswith('answer:')
        if is_answer:
            user_input = user_input[7:].strip()  # Remove 'answer:' prefix
        
        try:
            response = orchestrator.process_learning_interaction(
                student_id,
                user_input,
                is_answer=is_answer
            )
            
            print(f"\n🤖 Tutor: {response['message']}\n")
            
        except Exception as e:
            print(f"\n❌ Error: {e}\n")
            print("Please try again or type 'quit' to exit.\n")


def run_evaluation_suite():
    """Run automated evaluation for hackathon judges"""
    
    orchestrator = MultiAgentOrchestrator()
    test_student = "eval_student"
    
    scenarios = [
        {
            'name': 'Beginner Learning',
            'query': 'I am new to programming. Can you teach me about variables?',
            'is_answer': False
        },
        {
            'name': 'Exercise Request',
            'query': 'Can I practice with an exercise on variables?',
            'is_answer': False
        },
        {
            'name': 'Correct Answer',
            'query': 'x = 10\nname = "Alice"',
            'is_answer': True
        },
        {
            'name': 'Help Request',
            'query': 'I don\'t understand loops. Can you explain?',
            'is_answer': False
        }
    ]
    
    print("\n" + "="*70)
    print("🧪 RUNNING EVALUATION SUITE")
    print("="*70 + "\n")
    
    results = []
    
    for i, scenario in enumerate(scenarios, 1):
        print(f"\n--- Test {i}: {scenario['name']} ---")
        print(f"Input: {scenario['query'][:50]}...")
        
        try:
            response = orchestrator.process_learning_interaction(
                test_student,
                scenario['query'],
                is_answer=scenario['is_answer']
            )
            
            results.append({
                'scenario': scenario['name'],
                'success': True,
                'action_type': response['action_type']
            })
            
            print(f"✓ Success - Action: {response['action_type']}")
            
        except Exception as e:
            results.append({
                'scenario': scenario['name'],
                'success': False,
                'error': str(e)
            })
            print(f"✗ Failed - Error: {e}")
    
    # Summary
    print("\n" + "="*70)
    print("EVALUATION SUMMARY")
    print("="*70)
    
    success_count = sum(1 for r in results if r['success'])
    print(f"\nPassed: {success_count}/{len(results)} tests")
    
    for result in results:
        status = "✓" if result['success'] else "✗"
        print(f"{status} {result['scenario']}")
    
    # Save results
    with open('./data/evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nDetailed results saved to ./data/evaluation_results.json\n")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--eval':
        run_evaluation_suite()
    else:
        interactive_session()