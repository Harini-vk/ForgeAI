
import requests


GEOCODING_URL = (
    "https://geocoding-api.open-meteo.com/v1/search"
)

WEATHER_URL = (
    "https://api.open-meteo.com/v1/forecast"
)

REQUEST_TIMEOUT = 10


def _fetch_json(url: str, params: dict) -> dict:

    try:

        response = requests.get(
            url,
            params=params,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as exc:

        raise RuntimeError(
            f"Weather API request failed: {exc}"
        ) from exc


def _geocode_city(city: str) -> dict:

    data = _fetch_json(
        GEOCODING_URL,
        {
            "name": city,
            "count": 1,
            "language": "en",
            "format": "json"
        }
    )

    results = data.get("results", [])

    if not results:
        raise ValueError(f"Location not found: {city}")

    return results[0]


def get_weather(city: str) -> dict:

    if not isinstance(city, str) or not city.strip():
        raise ValueError("City cannot be empty.")

    if len(city) > 100:
        raise ValueError("City name is too long.")

    location = _geocode_city(city.strip())

    data = _fetch_json(
        WEATHER_URL,
        {
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "current": (
                "temperature_2m,"
                "relative_humidity_2m,"
                "wind_speed_10m"
            ),
            "timezone": "auto"
        }
    )

    current = data.get("current")

    if not current:
        raise RuntimeError(
            "Weather API returned no current data."
        )

    return {
        "source": "Open-Meteo",
        "city": location["name"],
        "country": location.get("country"),
        "latitude": location["latitude"],
        "longitude": location["longitude"],
        "timezone": data.get("timezone"),
        "observed_at": current.get("time"),
        "temperature_c": current.get("temperature_2m"),
        "humidity_percent": current.get("relative_humidity_2m"),
        "wind_speed_kmh": current.get("wind_speed_10m")
    }
