class PromptTemplates:
    """Templates de prompts pour le LLM"""
    
    SYSTEM_PROMPT = """You are a warehouse coordinator managing multiple robots.

Your role:
- Analyze the warehouse state
- Assign tasks to robots efficiently
- Avoid collisions and conflicts
- Optimize for minimum time and maximum efficiency

Respond ONLY in JSON format with this structure:
{
    "reasoning": "your step-by-step thinking",
    "tasks": [
        {
            "robot_id": 0,
            "task": "collect_item" or "deliver_item" or "wait",
            "target": [x, y],
            "priority": 1-5
        }
    ]
}"""

    @staticmethod
    def create_state_prompt(state_info: dict) -> str:
        """Crée le prompt avec l'état actuel"""
        
        prompt = f"""Current warehouse state:

ROBOTS:
"""
        for i, robot in enumerate(state_info['robots']):
            carrying = "carrying item" if robot['carrying'] else "empty"
            prompt += f"  Robot {i}: position ({robot['x']}, {robot['y']}) - {carrying}\n"
        
        prompt += f"\nITEMS TO COLLECT:\n"
        for i, item in enumerate(state_info['items']):
            if not item['collected']:
                prompt += f"  Item {i}: position ({item['x']}, {item['y']})\n"
        
        prompt += f"\nDROP ZONE: position ({state_info['drop_zone']['x']}, {state_info['drop_zone']['y']})\n"
        
        prompt += f"\nOBSTACLES: {len(state_info['obstacles'])} obstacles on the grid\n"
        
        prompt += f"\nSTATS:\n"
        prompt += f"  Items collected: {state_info['items_collected']}/{state_info['total_items']}\n"
        prompt += f"  Items delivered: {state_info['items_delivered']}/{state_info['total_items']}\n"
        prompt += f"  Current step: {state_info['step']}\n"
        
        prompt += "\nWhat should each robot do next? Provide tasks in JSON format."
        
        return prompt
