import pandas as pd
import requests

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
PREVIOUS_RUNS_START = pd.Timestamp("2024-01-01")
WEATHER_VARIABLES = ["temperature_2m", "direct_normal_irradiance", "global_tilted_irradiance", "wind_speed_10m", "wind_speed_100m", "cloud_cover"]


def load_data_from_open_meteo(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    latitude: float = 52.5200,
    longitude: float = 13.4050,
    timezone: str = "Europe/Berlin",
    timeout: float = 10,
    lead_days: int = 2,
) -> pd.DataFrame:
    """
    Fetch hourly weather forecasts, as they were known before delivery, from Open-Meteo's Previous Runs API.

    Each value was forecast ``lead_days`` x 24 hours before its own hour. Day-ahead bids are due around noon of the day
    before, so with one day of lead the forecasts for the afternoon would be newer than the bid. Two days are safe for
    every hour. Weather from the archive API is not used: it is known only afterwards.

    :param start_date: Start timestamp for data retrieval.
    :param end_date: End timestamp for data retrieval.
    :param latitude: Target latitude coordinate, defaults to 52.5200.
    :param longitude: Target longitude coordinate, defaults to 13.4050.
    :param timezone: Target timezone for data, defaults to "Europe/Berlin".
    :param timeout: Timeout for data retrieval, defaults to 10.
    :param lead_days: Age of the forecast in days (1 to 7), defaults to 2.
    :raises ValueError: If lead_days is out of range or the dates are before the start of the forecast archive.
    :return: DataFrame containing weather features indexed by timezone-aware
      pd.Timestamp.
    """
    # 1. Normalize dates for Open-Meteo string formatting
    start_dt = pd.Timestamp(start_date).tz_localize(None) if pd.Timestamp(start_date).tzinfo else pd.Timestamp(start_date)
    end_dt = pd.Timestamp(end_date).tz_localize(None) if pd.Timestamp(end_date).tzinfo else pd.Timestamp(end_date)

    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    # 2. Check that the archive covers the request
    if lead_days not in range(1, 8):
        raise ValueError("lead_days must be between 1 and 7")
    if start_dt < PREVIOUS_RUNS_START:
        raise ValueError(f"Past forecasts are only archived from {PREVIOUS_RUNS_START.date()}")

    suffix = f"_previous_day{lead_days}"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_str,
        "end_date": end_str,
        "timezone": timezone,
        "hourly": [f"{variable}{suffix}" for variable in WEATHER_VARIABLES],
    }

    response = requests.get(PREVIOUS_RUNS_URL, params=params, timeout=timeout)
    response.raise_for_status()

    # 3. Build DataFrame and set timezone-aware DatetimeIndex
    raw_json = response.json()["hourly"]
    df = pd.DataFrame(raw_json).rename(columns=lambda name: name.removesuffix(suffix))

    # Convert ISO strings to timezone-aware timestamps matching target timezone
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(timezone, ambiguous="NaT", nonexistent="shift_forward")
    df.set_index("time", inplace=True)

    return df
