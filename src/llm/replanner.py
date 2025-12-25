from typing import Dict, List, Any

class Replanner:
    """Gère le replanning dynamique en cas de problème"""
    
    def __init__(self):
        self.failed_attempts = {}  # robot_id -> count
        self.blocked_positions = set()
    
    def detect_issues(self, state_info: Dict[str, Any], previous_state: Dict[str, Any] = None) -> List[str]:
        """Détecte les problèmes nécessitant un replan"""
        issues = []
        
        # Détecter robots bloqués (même position depuis plusieurs steps)
        if previous_state:
            for i, robot in enumerate(state_info['robots']):
                prev_robot = previous_state['robots'][i]
                if robot['x'] == prev_robot['x'] and robot['y'] == prev_robot['y']:
                    self.failed_attempts[i] = self.failed_attempts.get(i, 0) + 1
                    if self.failed_attempts[i] > 5:
                        issues.append(f"Robot {i} blocked at ({robot['x']}, {robot['y']})")
                else:
                    self.failed_attempts[i] = 0
        
        # Détecter collisions potentielles (2 robots ciblent même position)
        robot_targets = {}
        for i, robot in enumerate(state_info['robots']):
            target = (robot['x'], robot['y'])
            if target in robot_targets:
                issues.append(f"Collision risk: Robot {i} and {robot_targets[target]} at {target}")
            robot_targets[target] = i
        
        return issues
    
    def suggest_alternative_path(self, robot_id: int, current_pos: tuple, target_pos: tuple, obstacles: List[tuple]) -> List[tuple]:
        """Suggère un chemin alternatif simple (A* simplifié)"""
        # Pour l'instant, juste un détour simple
        cx, cy = current_pos
        tx, ty = target_pos
        
        # Essayer de contourner par la droite ou gauche
        alternative_path = []
        
        if (cx + 1, cy) not in obstacles:
            alternative_path.append((cx + 1, cy))
        elif (cx, cy + 1) not in obstacles:
            alternative_path.append((cx, cy + 1))
        else:
            alternative_path.append((cx - 1, cy))  # Reculer
        
        return alternative_path
    
    def reset_robot_stats(self, robot_id: int):
        """Reset les stats d'un robot"""
        if robot_id in self.failed_attempts:
            self.failed_attempts[robot_id] = 0
    
    def get_blocked_robots(self) -> List[int]:
        """Retourne la liste des robots bloqués"""
        return [rid for rid, count in self.failed_attempts.items() if count > 5]
