from __future__ import annotations

from datetime import datetime, timezone
from html import escape
from urllib.parse import quote

import pandas as pd
import requests
from IPython.display import HTML, display


USGS_QUERY_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
TABLE_COLUMNS = ["Time (UTC)", "Magnitude", "Location", "Event ID", "USGS page"]


def _query_time(value: datetime | str) -> str:
    if not isinstance(value, datetime):
        return str(value)
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value.strftime("%Y-%m-%dT%H:%M:%S")


def _features_to_table(features: list[dict]) -> pd.DataFrame:
    rows = []
    for feature in features:
        properties = feature.get("properties", {})
        event_id = str(feature.get("id", ""))
        event_time = datetime.fromtimestamp(properties["time"] / 1000, tz=timezone.utc)
        rows.append(
            {
                "Time (UTC)": event_time.strftime("%Y-%m-%d %H:%M:%S"),
                "Magnitude": properties.get("mag"),
                "Location": properties.get("place") or properties.get("title") or "",
                "Event ID": event_id,
                "USGS page": f"https://earthquake.usgs.gov/earthquakes/eventpage/{event_id}/executive",
            }
        )
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def _display_event_table(table: pd.DataFrame) -> None:
    visible = table.copy()
    for column in ("Location", "Event ID"):
        visible[column] = visible[column].map(lambda value: escape(str(value)))
    visible["USGS page"] = visible.apply(
        lambda row: (
            f'<a href="{escape(row["USGS page"])}" target="_blank">'
            f'{escape(row["Event ID"])} details</a>'
        ),
        axis=1,
    )
    display(HTML(visible.to_html(escape=False, index=False)))


def search_and_display_events(
    starttime: datetime | str,
    endtime: datetime | str,
    minmagnitude: float = 6.0,
    maxmagnitude: float = 10.0,
    minlatitude: float | None = None,
    maxlatitude: float | None = None,
    minlongitude: float | None = None,
    maxlongitude: float | None = None,
    limit: int = 200,
) -> pd.DataFrame:
    """Search the USGS earthquake catalog and display event IDs in a table."""
    parameters = {
        "format": "geojson",
        "starttime": _query_time(starttime),
        "endtime": _query_time(endtime),
        "minmagnitude": float(minmagnitude),
        "maxmagnitude": float(maxmagnitude),
        "orderby": "time",
        "limit": int(limit),
    }
    optional_bounds = {
        "minlatitude": minlatitude,
        "maxlatitude": maxlatitude,
        "minlongitude": minlongitude,
        "maxlongitude": maxlongitude,
    }
    parameters.update({key: value for key, value in optional_bounds.items() if value is not None})

    response = requests.get(USGS_QUERY_URL, params=parameters, timeout=30)
    response.raise_for_status()
    table = _features_to_table(response.json().get("features", []))
    print(f"Found {len(table)} earthquake event(s)")
    _display_event_table(table)
    return table


def print_event_info(event_id: str) -> dict:
    """Fetch and print a compact summary for one USGS event ID."""
    event_id = event_id.strip()
    response = requests.get(
        USGS_QUERY_URL,
        params={"eventid": event_id, "format": "geojson"},
        timeout=30,
    )
    response.raise_for_status()
    feature = response.json()
    properties = feature["properties"]
    event_time = datetime.fromtimestamp(properties["time"] / 1000, tz=timezone.utc)
    event_url = f"https://earthquake.usgs.gov/earthquakes/eventpage/{quote(event_id)}/executive"
    print(f"Event ID:   {event_id}")
    print(f"Name:       {properties['title']}")
    print(f"Magnitude:  {properties['mag']}")
    print(f"Date (UTC): {event_time:%Y-%m-%d %H:%M:%S}")
    print(f"Link:       {event_url}")
    return feature
