from src.data_utils import load_or_download_data, prepare_weekly_series

if __name__ == "__main__":
    daily = load_or_download_data("^NSEI", "2015-01-01")
    weekly = prepare_weekly_series(daily)
    weekly.rename("Close").to_csv("data/nifty50_weekly.csv", header=True)
    print("Daily rows:", len(daily))
    print("Weekly rows:", len(weekly))
    print(weekly.head())
    print("Saved data/nifty50_weekly.csv")
