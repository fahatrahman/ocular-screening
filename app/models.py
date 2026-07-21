"""ORM models -- see website_plan.md section 3 "Data model" for the reasoning
behind each field (e.g. why model_checkpoint_used is stored per-scan)."""
import datetime
import json
import uuid

from sqlalchemy import Column, String, Integer, Float, Boolean, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship

from .database import Base


def _uuid():
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id = Column(String, primary_key=True, default=_uuid)
    email = Column(String, unique=True, nullable=False, index=True)
    password_hash = Column(String, nullable=False)
    display_name = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    scans = relationship("Scan", back_populates="user", cascade="all, delete-orphan")


class Scan(Base):
    __tablename__ = "scans"

    id = Column(String, primary_key=True, default=_uuid)
    user_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)

    original_image_path = Column(String, nullable=False)
    gradcam_image_path = Column(String, nullable=True)

    predicted_class = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    class_probabilities_json = Column(Text, nullable=False)  # JSON-encoded dict

    is_low_confidence = Column(Boolean, default=False)
    is_likely_non_fundus = Column(Boolean, default=False)
    ood_score = Column(Float, nullable=True)

    model_checkpoint_used = Column(String, nullable=False)  # registry key, e.g. "convnext_swint_01"
    notes = Column(Text, nullable=True)

    created_at = Column(DateTime, default=datetime.datetime.utcnow, index=True)

    user = relationship("User", back_populates="scans")

    @property
    def class_probabilities(self) -> dict:
        return json.loads(self.class_probabilities_json)
