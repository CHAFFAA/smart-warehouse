from typing import Dict, Any

class CurriculumScheduler:
    """Gère le curriculum learning progressif"""
    
    def __init__(self):
        self.current_phase = 0
        self.phases = [
            {
                'name': 'Phase 1: Simple Grid',
                'grid_size': (5, 5),
                'n_robots': 1,
                'n_items': 2,
                'n_obstacles': 2,
                'max_steps': 100,
                'target_success_rate': 0.7
            },
            {
                'name': 'Phase 2: Add Obstacles',
                'grid_size': (8, 8),
                'n_robots': 1,
                'n_items': 3,
                'n_obstacles': 5,
                'max_steps': 200,
                'target_success_rate': 0.6
            },
            {
                'name': 'Phase 3: Multiple Items',
                'grid_size': (10, 10),
                'n_robots': 2,
                'n_items': 5,
                'n_obstacles': 8,
                'max_steps': 300,
                'target_success_rate': 0.5
            },
            {
                'name': 'Phase 4: Full Environment',
                'grid_size': (15, 15),
                'n_robots': 3,
                'n_items': 8,
                'n_obstacles': 12,
                'max_steps': 500,
                'target_success_rate': 0.4
            }
        ]
    
    def get_current_config(self) -> Dict[str, Any]:
        """Retourne la configuration de la phase actuelle"""
        return self.phases[self.current_phase]
    
    def should_advance(self, success_rate: float, episodes_in_phase: int, min_episodes: int = 50) -> bool:
        """Détermine si on doit passer à la phase suivante"""
        if episodes_in_phase < min_episodes:
            return False
        
        current_phase = self.phases[self.current_phase]
        return success_rate >= current_phase['target_success_rate']
    
    def advance_phase(self) -> bool:
        """Avance à la phase suivante"""
        if self.current_phase < len(self.phases) - 1:
            self.current_phase += 1
            print(f"\n🎓 Advancing to {self.phases[self.current_phase]['name']}")
            return True
        return False
    
    def is_final_phase(self) -> bool:
        """Vérifie si on est à la dernière phase"""
        return self.current_phase == len(self.phases) - 1
    
    def get_phase_info(self) -> str:
        """Retourne les infos de la phase actuelle"""
        phase = self.phases[self.current_phase]
        return f"{phase['name']} - Grid: {phase['grid_size']}, Robots: {phase['n_robots']}, Items: {phase['n_items']}"
