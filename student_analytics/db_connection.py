
import os
from dotenv import load_dotenv
load_dotenv()

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


def get_engine():
    """Create a connection engine for PostgreSQL."""

    db_url = URL.create(
        drivername="postgresql+psycopg",
        username=os.getenv("DB_USER", "insightforge"),
        password=os.environ["DB_PASSWORD"],
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "5432")),
        database=os.getenv("DB_NAME", "student_analytics"),
    )

    return create_engine(db_url)


if __name__ == "__main__":
    engine = get_engine()

    with engine.connect() as conn:
        result = conn.execute(
            text("SELECT COUNT(*) FROM students")
        )

        student_count = result.scalar_one()
        print(f"Total students: {student_count}")

    engine.dispose()
