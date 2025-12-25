import openai
import json
import os
from typing import Dict, List, Any
from .prompts import PromptTemplates

class LLMCoordinator:
    """Coordinateur LLM pour la planification multi-agents"""
    
    def __init__(self, 
                 model: str = "gpt-4o-mini",
                 temperature: float = 0.3,
                 api_key: str = None):
        
        self.model = model
        self.temperature = temperature
        
        # API Key
        if api_key:
            openai.api_key = api_key
        else:
            openai.api_key = os.getenv("OPENAI_API_KEY")
        
        if not openai.api_key:
            print("⚠️ WARNING: No OpenAI API key found!")
            print("   Set OPENAI_API_KEY environment variable or pass api_key parameter")
            print("   LLM coordination will be disabled")
            self.enabled = False
        else:
            self.enabled = True
            print(f"✅ LLM Coordinator initialized with model: {model}")
        
        self.prompt_templates = PromptTemplates()
        self.plan_history = []
    
    def plan_tasks(self, state_info: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Génère un plan d'action pour tous les robots"""
        
        if not self.enabled:
            # Fallback: random/simple strategy
            return self._fallback_plan(state_info)
        
        try:
            # Créer le prompt
            user_prompt = self.prompt_templates.create_state_prompt(state_info)
            
            # Appeler l'API OpenAI
            response = openai.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.prompt_templates.SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature,
                max_tokens=500
            )
            
            # Parser la réponse
            content = response.choices[0].message.content
            
            # Extraire le JSON
            plan = self._parse_llm_response(content)
            
            # Sauvegarder dans l'historique
            self.plan_history.append({
                'step': state_info['step'],
                'plan': plan
            })
            
            return plan['tasks']
        
        except Exception as e:
            print(f"❌ Error in LLM planning: {e}")
            return self._fallback_plan(state_info)
    
    def _parse_llm_response(self, content: str) -> Dict[str, Any]:
        """Parse la réponse JSON du LLM"""
        try:
            # Nettoyer les markdown code blocks si présents
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            # Parser le JSON
            plan = json.loads(content.strip())
            return plan
        
        except json.JSONDecodeError as e:
            print(f"⚠️ Failed to parse LLM response: {e}")
            print(f"Response was: {content}")
            return {'reasoning': 'parsing failed', 'tasks': []}
    
    def _fallback_plan(self, state_info: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Plan simple si LLM non disponible"""
        tasks = []
        
        # Stratégie simple: chaque robot va vers l'item le plus proche
        for i, robot in enumerate(state_info['robots']):
            if robot['carrying']:
                # Va vers drop zone
                tasks.append({
                    'robot_id': i,
                    'task': 'deliver_item',
                    'target': [state_info['drop_zone']['x'], state_info['drop_zone']['y']],
                    'priority': 5
                })
            else:
                # Cherche item non collecté le plus proche
                closest_item = None
                min_dist = float('inf')
                
                for item in state_info['items']:
                    if not item['collected']:
                        dist = abs(robot['x'] - item['x']) + abs(robot['y'] - item['y'])
                        if dist < min_dist:
                            min_dist = dist
                            closest_item = item
                
                if closest_item:
                    tasks.append({
                        'robot_id': i,
                        'task': 'collect_item',
                        'target': [closest_item['x'], closest_item['y']],
                        'priority': 3
                    })
                else:
                    tasks.append({
                        'robot_id': i,
                        'task': 'wait',
                        'target': [robot['x'], robot['y']],
                        'priority': 1
                    })
        
        return tasks
    
    def should_replan(self, current_step: int, replan_frequency: int = 50) -> bool:
        """Détermine si on doit replanner"""
        return current_step % replan_frequency == 0
    
    def get_plan_history(self) -> List[Dict[str, Any]]:
        """Retourne l'historique des plans"""
        return self.plan_history
