from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Iterator

from app.config import Settings

LOGGER = logging.getLogger(__name__)


class Database:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.engine = None
        self.SessionLocal = None
        self.available = False

    def connect(self) -> bool:
        try:
            from sqlalchemy import create_engine, text
            from sqlalchemy.orm import sessionmaker

            from app.storage.models import Base

            self.engine = create_engine(self.settings.database_url, pool_pre_ping=True, future=True)
            self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False, future=True)
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            Base.metadata.create_all(bind=self.engine)
            self.available = True
            LOGGER.info("Database connected and tables are ready")
            return True
        except Exception as exc:
            self.available = False
            LOGGER.warning("Database unavailable; metadata logging will be disabled: %s", exc)
            return False

    @contextmanager
    def session(self) -> Iterator[object | None]:
        if not self.available or self.SessionLocal is None:
            yield None
            return
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            LOGGER.exception("Database transaction failed")
            raise
        finally:
            session.close()
