"""Operation E: Rule-based Dynamic Team Assignment via PostgreSQL `teams` table.

Queries active teams using SELECT only:
    SELECT team_name, categories
    FROM teams
    WHERE is_active = TRUE
    ORDER BY id ASC

Important constraints:
- Never hardcodes team names or categories in Python.
- Never inserts or updates email records in PostgreSQL.
- Deterministically selects the first active matching team (`ORDER BY id ASC`).
- Returns "Unassigned" if no active team handles the predicted category.
"""

import logging
from typing import List, Optional, Sequence, Tuple

from psycopg import errors as pg_errors

from app.database.connection import DatabaseManager

logger = logging.getLogger(__name__)

UNASSIGNED_TEAM = "Unassigned"


class TeamAssignmentService:
    """Assigns emails to active teams dynamically from PostgreSQL."""

    def __init__(self, db: Optional[DatabaseManager] = None) -> None:
        self._db = db
        self.status = "postgres_dynamic_lookup" if db is not None else "no_database_configured"

    def _fetch_active_teams(self) -> List[Tuple[str, List[str]]]:
        """Fetch all active teams and their handled categories from PostgreSQL."""
        if self._db is None:
            return []

        query = """
            SELECT team_name, categories
            FROM teams
            WHERE is_active = TRUE
            ORDER BY id ASC
        """
        try:
            with self._db.connection() as conn:
                rows = conn.execute(query).fetchall()
            return [
                (
                    str(team_name),
                    [str(cat).strip().upper() for cat in (categories or []) if str(cat).strip()],
                )
                for team_name, categories in rows
            ]
        except pg_errors.UndefinedTable:
            logger.warning(
                "PostgreSQL table 'teams' does not exist in database. Returning '%s'.",
                UNASSIGNED_TEAM,
            )
            return []
        except Exception as exc:
            logger.warning(
                "Failed to fetch active teams (%s). Returning '%s'.",
                exc,
                UNASSIGNED_TEAM,
            )
            return []

    def assign_team(
        self,
        email_category: str,
        cached_teams: Optional[List[Tuple[str, List[str]]]] = None,
    ) -> str:
        """Assign an email to the first matching active team, or 'Unassigned'."""
        teams = cached_teams if cached_teams is not None else self._fetch_active_teams()
        normalized_category = email_category.strip().upper()
        for team_name, categories in teams:
            if normalized_category in categories:
                return team_name
        return UNASSIGNED_TEAM

    def assign_batch(self, email_categories: Sequence[str]) -> List[str]:
        """Assign teams for a batch of classified emails using one SELECT query."""
        if not email_categories:
            return []
        teams = self._fetch_active_teams()
        return [
            self.assign_team(email_category=category, cached_teams=teams)
            for category in email_categories
        ]
