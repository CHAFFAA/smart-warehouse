from typing import List, Dict, Any
from .message_protocol import TaskMessage, FeedbackMessage, TaskType, AgentStatus

class CoordinatorAgentCommunication:
    """Gère la communication entre le LLM Coordinator et les agents RL"""
    
    def __init__(self):
        self.pending_tasks = {}  # robot_id -> TaskMessage
        self.feedback_history = []  # List[FeedbackMessage]
        self.task_history = []  # List[TaskMessage]
    
    def send_tasks(self, llm_plan: List[Dict[str, Any]]) -> List[TaskMessage]:
        """Convertit le plan LLM en TaskMessages"""
        tasks = []
        
        for task_data in llm_plan:
            task = TaskMessage(
                robot_id=task_data['robot_id'],
                task_type=TaskType(task_data['task']),
                target=tuple(task_data['target']),
                priority=task_data.get('priority', 3),
                constraints=task_data.get('constraints'),
                deadline=task_data.get('deadline')
            )
            
            self.pending_tasks[task.robot_id] = task
            self.task_history.append(task)
            tasks.append(task)
        
        return tasks
    
    def receive_feedback(self, robot_id: int, feedback_data: Dict[str, Any]) -> FeedbackMessage:
        """Reçoit le feedback d'un agent"""
        feedback = FeedbackMessage(
            robot_id=robot_id,
            status=AgentStatus(feedback_data['status']),
            position=tuple(feedback_data['position']),
            task_completed=feedback_data['task_completed'],
            items_collected=feedback_data['items_collected'],
            obstacles_encountered=feedback_data.get('obstacles_encountered', []),
            time_taken=feedback_data['time_taken'],
            request_help=feedback_data.get('request_help', False),
            message=feedback_data.get('message')
        )
        
        self.feedback_history.append(feedback)
        
        # Si tâche complétée, retirer des pending
        if feedback.task_completed and robot_id in self.pending_tasks:
            del self.pending_tasks[robot_id]
        
        return feedback
    
    def get_task_for_robot(self, robot_id: int) -> TaskMessage:
        """Récupère la tâche assignée à un robot"""
        return self.pending_tasks.get(robot_id)
    
    def get_all_pending_tasks(self) -> Dict[int, TaskMessage]:
        """Retourne toutes les tâches en attente"""
        return self.pending_tasks.copy()
    
    def get_feedback_summary(self) -> Dict[str, Any]:
        """Résumé des feedbacks récents"""
        if not self.feedback_history:
            return {
                'total_feedbacks': 0,
                'success_rate': 0,
                'blocked_robots': [],
                'help_requests': 0
            }
        
        recent_feedback = self.feedback_history[-10:]  # 10 derniers
        
        success_count = sum(1 for f in recent_feedback if f.status == AgentStatus.SUCCESS)
        blocked_robots = [f.robot_id for f in recent_feedback if f.status == AgentStatus.BLOCKED]
        help_requests = sum(1 for f in recent_feedback if f.request_help)
        
        return {
            'total_feedbacks': len(recent_feedback),
            'success_rate': success_count / len(recent_feedback) if recent_feedback else 0,
            'blocked_robots': list(set(blocked_robots)),
            'help_requests': help_requests,
            'avg_time': sum(f.time_taken for f in recent_feedback) / len(recent_feedback)
        }
    
    def clear_completed_tasks(self):
        """Nettoie les tâches complétées"""
        completed = [rid for rid, task in self.pending_tasks.items() 
                     if any(f.robot_id == rid and f.task_completed 
                           for f in self.feedback_history[-5:])]
        
        for rid in completed:
            if rid in self.pending_tasks:
                del self.pending_tasks[rid]
    
    def get_communication_stats(self) -> Dict[str, Any]:
        """Statistiques de communication"""
        return {
            'total_tasks_sent': len(self.task_history),
            'pending_tasks': len(self.pending_tasks),
            'total_feedbacks': len(self.feedback_history),
            'feedback_summary': self.get_feedback_summary()
        }
