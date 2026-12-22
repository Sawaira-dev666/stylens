from datetime import datetime, timezone

from sqlalchemy import JSON, Column, DateTime, ForeignKey, Integer, LargeBinary, String, Text
from sqlalchemy.orm import relationship

from .db import Base


def _now():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime(timezone=True), default=_now)
    scans = relationship("Scan", back_populates="user", cascade="all, delete-orphan")


class Scan(Base):
    __tablename__ = "scans"
    __table_args__ = {"sqlite_autoincrement": True}   # never hand a deleted scan's id to a new scan (new databases only)
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False)
    image_data = Column(LargeBinary, nullable=False)  # re-encoded JPEG, stored in the DB (ephemeral-disk safe)
    detections = Column(JSON, nullable=False)
    colours = Column(JSON, nullable=False)
    advice_text = Column(Text, nullable=False)
    latency_ms = Column(JSON, nullable=False)
    occasion = Column(String(40), default="casual")
    mode = Column(String(20), default="demo")
    engine = Column(String(40), default="rules")
    width = Column(Integer, default=0)
    height = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), default=_now, index=True)
    user = relationship("User", back_populates="scans")
    feedback = relationship("Feedback", back_populates="scan", cascade="all, delete-orphan")


class Feedback(Base):
    __tablename__ = "feedback"
    id = Column(Integer, primary_key=True)
    scan_id = Column(Integer, ForeignKey("scans.id", ondelete="CASCADE"), index=True, nullable=False)
    rating = Column(Integer, nullable=False)  # 1 = thumbs up, -1 = thumbs down
    comment = Column(Text, default="")
    created_at = Column(DateTime(timezone=True), default=_now)
    scan = relationship("Scan", back_populates="feedback")
