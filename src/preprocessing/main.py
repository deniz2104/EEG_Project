from src.preprocessing import clean_csv_data
from src.preprocessing import associate_participants

def run():
    clean_csv_data.run()
    associate_participants.run()

if __name__ == "__main__": run()