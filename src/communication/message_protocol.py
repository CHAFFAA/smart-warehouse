from dataclasses import dataclass
from typing import Tuple, Optional
from enum import Enum

class MessageType(Enum):
    """Types de messages"""
    TASK_ASSIGNMENT = "task_assignment"
    FEEDBACK = "feedback"
    STATUS_UPDATE = "status_update"
    REPLAN_REQUEST = "replan_request"

class TaskType(Enum):
    """Types de tâches"""
    COLLECT_ITEM = "collect_item"
    DELIVER_ITEM = "deliver_item"
    MOVE_TO = "move_to"
    WAIT = "wait"
    AVOID = "avoid"

class AgentStatus(Enum):
    """Status d'un agent"""
    IDLE = "idle"
    EXECUTING = "executing"
    BLOCKED = "blocked"
    SUCCESS = "success"
    FAILED = "failed"

@dataclass
class TaskMessage:
    """Message de tâche du LLM vers un agent"""
    robot_id: int
    task_type: TaskType
    target: Tuple[int, int]
    priority: int  # 1 (low) to 5 (high)
    constraints: Optional[list] = None  # Contraintes additionnelles
    deadline: Optional[int] = None  # Nombre de steps max
    
    def to_dict(self):
        return {
            "robot_id": self.robot_id,
            "task_type": self.task_type.value,
            "target": self.target,
            "priority": self.priority,
            "constraints": self.constraints,
            "deadline": self.deadline
        }
    
    @classmethod
    def from_dict(cls, data: dict):
        return cls(
            robot_id=data["robot_id"],
            task_type=TaskType(data["task_type"]),
            target=tuple(data["target"]),
            priority=data["priority"],
            constraints=data.get("constraints"),
            deadline=data.get("deadline")
        )

@dataclass
class FeedbackMessage:
    """Message de feedback d'un agent vers le LLM"""
    robot_id: int
    status: AgentStatus
    position: Tuple[int, int]
    task_completed: bool
    items_collected: int
    obstacles_encountered: list
    time_taken: int
    request_help: bool
    message: Optional[str] = None
    
    def to_dict(self):
        return {
            "robot_id": self.robot_id,
            "status": self.status.value,
            "position": self.position,
            "task_completed": self.task_completed,
            "items_collected": self.items_collected,
            "obstacles_encountered": self.obstacles_encountered,
            "time_taken": self.time_taken,
            "request_help": self.request_help,
            "message": self.message
        }
    
    @classmethod
    def from_dict(cls, data: dict):
        return cls(
            robot_id=data["robot_id"],
            status=AgentStatus(data["status"]),
            position=tuple(data["position"]),
            task_completed=data["task_completed"],
            items_collected=data["items_collected"],
            obstacles_encountered=data["obstacles_encountered"],
            time_taken=data["time_taken"],
            request_help=data["request_help"],
            message=data.get("message")
        )
