import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import RAW_DIR
from src.data.load_fastf1_data import enable_cache, load_session

def main():
    print("starting script...")

    cache_dir = RAW_DIR / "cache"
    enable_cache(str(cache_dir))

    session = load_session(2024, 1, "Q")

    print("loaded session")
    print(session.event["EventName"])
    print(session.results[["Abbreviation", "TeamName", "Position"]].head())

if __name__ == "__main__":
    main()