from pathlib import Path
from sqlalchemy import create_engine


#Determine project root and database location
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATABASE_PATH = (PROJECT_ROOT / "data" / "heart_disease.db")

#Ensure the data directory exists
DATABASE_PATH.parent.mkdir(parents = True, exist_ok = True)

database_url = (f"sqlite:///{DATABASE_PATH.as_posix()}")

#Now we create the SQLalchemy engine
engine = create_engine(database_url, connect_args = {"check_same_thread": False})