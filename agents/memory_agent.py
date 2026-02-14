import chromadb
from chromadb.config import Settings
import json
from datetime import datetime
import numpy as np

class MemoryAgent:
    """Manages episodic and semantic memory"""
    
    def __init__(self, db_path, collection_name):
        self.client = chromadb.PersistentClient(path=db_path)
        
        # Create or get collection
        try:
            self.collection = self.client.get_collection(collection_name)
        except:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"description": "Student interaction memory"}
            )
    
    def store_interaction(self, student_id, interaction_data, embedding):
        """Store a learning interaction"""
        
        interaction_id = f"{student_id}_{datetime.now().timestamp()}"
        
        self.collection.add(
            ids=[interaction_id],
            embeddings=[embedding.tolist()],
            metadatas=[{
                'student_id': student_id,
                'timestamp': datetime.now().isoformat(),
                'topic': interaction_data.get('topic', ''),
                'intent': interaction_data.get('intent', ''),
                'performance': interaction_data.get('performance', 0.5)
            }],
            documents=[json.dumps(interaction_data)]
        )
        
        return interaction_id
    
    def retrieve_relevant_history(self, student_id, query_embedding, n_results=5):
        """Retrieve similar past interactions"""
        
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            where={"student_id": student_id}
        )
        
        if not results['documents'][0]:
            return []
        
        history = []
        for doc, metadata, distance in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        ):
            history.append({
                'data': json.loads(doc),
                'metadata': metadata,
                'relevance': 1 - distance  # Convert distance to similarity
            })
        
        return history
    
    def get_student_profile(self, student_id, profile_path):
        """Load student profile from JSON"""
        
        try:
            with open(profile_path, 'r') as f:
                profiles = json.load(f)
                return profiles.get(student_id, self._create_default_profile(student_id))
        except FileNotFoundError:
            return self._create_default_profile(student_id)
    
    def update_student_profile(self, student_id, profile_data, profile_path):
        """Update student profile"""
        
        try:
            with open(profile_path, 'r') as f:
                profiles = json.load(f)
        except FileNotFoundError:
            profiles = {}
        
        profiles[student_id] = profile_data
        
        with open(profile_path, 'w') as f:
            json.dump(profiles, f, indent=2)
    
    def _create_default_profile(self, student_id):
        return {
            'id': student_id,
            'skill_levels': {},
            'learning_style': 'balanced',
            'interaction_history': [],
            'performance_metrics': {
                'avg_accuracy': 0.5,
                'topics_mastered': [],
                'topics_struggling': []
            }
        }
    
    def get_topic_performance(self, student_id, topic):
        """Get student's performance on specific topic"""
        
        profile = self.get_student_profile(
            student_id,
            './data/student_profiles.json'
        )
        
        return profile.get('skill_levels', {}).get(topic, 0.5)