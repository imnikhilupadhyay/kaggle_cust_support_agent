
from typing import Optional
from pydantic import BaseModel

class UserQuery(BaseModel):
    query: str
    thread_id: str = ""
    hitl_attempt: int = 0
    