from typing import Optional

from pydantic import BaseModel, Field

EMAIL_PATTERN = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


class Credentials(BaseModel):
    email: str = Field(pattern=EMAIL_PATTERN, max_length=255)
    password: str = Field(min_length=8, max_length=128)


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    email: str


class FeedbackIn(BaseModel):
    rating: int = Field(description="1 for thumbs up, -1 for thumbs down")
    comment: Optional[str] = Field(default="", max_length=500)
