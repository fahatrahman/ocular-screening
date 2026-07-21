"""SQLAlchemy engine/session setup. SQLite for now (capstone-demo scope, per
website_plan.md) -- swapping to Postgres later (e.g. Neon, for the free-hosting
plan) only needs DATABASE_URL changed, since SQLAlchemy abstracts the rest."""
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

from . import config

DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{config.DATABASE_PATH}")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """FastAPI dependency -- yields a session, always closes it after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    from . import models  # noqa: F401 -- ensures models are registered on Base
    Base.metadata.create_all(bind=engine)
