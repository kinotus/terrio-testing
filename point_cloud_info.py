"""Describe LAS/LAZ point clouds read with terrio as a text, JSON or GeoJSON report."""

import argparse
import datetime
import json
import math
import os
import re
import statistics
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import terrio
from terrio.errors import TerrioError

DEFAULT_INPUT_DIR = Path("data") / "laz"
DEFAULT_OUTPUT_DIR = Path("output")
POINT_CLOUD_SUFFIXES = (".las", ".laz")
OUTPUT_FORMATS = ("txt", "json", "geojson")
AXES = ("X", "Y", "Z")
JSON_SCHEMA = "terrio-testing/point-cloud-info"
JSON_SCHEMA_VERSION = 1
GEOJSON_CRS = "OGC:CRS84"  # RFC 7946: WGS84 longitude, latitude
GEOJSON_DECIMALS = 8  # about 1 mm
EDGE_SEGMENTS = 8

SUMMARY_SCHEMA = "terrio-testing/point-cloud-summary"
SUMMARY_SCHEMA_VERSION = 1
FINDING_LEVELS = ("ERROR", "WARNING", "NOTICE")  # most severe first; a file without findings is "OK"
UNCLASSIFIED_NOTICE_PERCENT = 25.0
DENSITY_LOW_RATIO = 0.5  # of the median point density
DENSITY_HIGH_RATIO = 2.0
HEIGHT_OUTLIER_MADS = 6  # median absolute deviations from the median z min / z max
HEIGHT_OUTLIER_MIN_DISTANCE = 30.0
OVERLAP_MIN_FRACTION = 0.01  # of the smaller tile's area
TILE_SIZE_TOLERANCE = 0.01  # of the common tile size
MAX_LISTED = 20
# Helsinki 0.5 x 0.5 km map sheets (Karttalehtijako_05x05_km) in GK25, e.g. 672494c: N 672 km, E 494 km, quadrant c.
HELSINKI_CRS = "EPSG:3879"
HELSINKI_SHEET_SIZE = 500
HELSINKI_SHEET_PATTERN = re.compile(r"(?<![0-9])([0-9]{6}[a-d])(?![0-9a-z])", re.IGNORECASE)

# ASPRS LAS 1.4 standard classes; producers may assign their own meaning to others.
ASPRS_CLASSES = {
    0: "Created, never classified",
    1: "Unclassified",
    2: "Ground",
    3: "Low vegetation",
    4: "Medium vegetation",
    5: "High vegetation",
    6: "Building",
    7: "Low point (noise)",
    8: "Reserved (model key-point in LAS 1.0-1.3)",
    9: "Water",
    10: "Rail",
    11: "Road surface",
    12: "Reserved (overlap in LAS 1.0-1.3)",
    13: "Wire - guard (shield)",
    14: "Wire - conductor (phase)",
    15: "Transmission tower",
    16: "Wire-structure connector",
    17: "Bridge deck",
    18: "High noise",
}


def find_default_input(folder: Path = DEFAULT_INPUT_DIR) -> Path:
    candidates = point_cloud_files(folder) if folder.is_dir() else []
    if not candidates:
        raise FileNotFoundError(f"No .las or .laz files found in {folder}")
    return candidates[0]


def scale_decimals(scale: float) -> int:
    if scale <= 0 or not math.isfinite(scale):
        return 6
    return max(0, math.ceil(-math.log10(scale) - 1e-9))


def format_coordinate(value: float, scale: float) -> str:
    return f"{value:.{scale_decimals(scale)}f}"


def format_count(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def creation_date(day_of_year: int, year: int) -> str | None:
    """ISO date of a LAS creation day, or None if it is unset or invalid."""
    if not year or not day_of_year:
        return None
    try:
        date = datetime.date(year, 1, 1) + datetime.timedelta(days=day_of_year - 1)
    except (OverflowError, ValueError):
        return None
    return date.isoformat() if date.year == year else None


def is_on_scale_grid(value: float, scale: float, offset: float) -> bool:
    steps = (value - offset) / scale
    return abs(steps - round(steps)) <= 1e-3


def section(title: str) -> list[str]:
    return ["", title, "-" * len(title)]


def key_values(rows: Sequence[tuple[str, object]]) -> list[str]:
    width = max(len(key) for key, _ in rows)
    return [f"{key:<{width}} : {value}" for key, value in rows]


def class_name(code: int) -> str:
    return ASPRS_CLASSES.get(code, "User defined / reserved")


def check(name: str, status: str, message: str) -> dict[str, str]:
    return {"check": name, "status": status, "message": message}


def consistency_checks(info: Mapping[str, Any], header: Mapping[str, Any]) -> list[dict[str, str]]:
    """Compare the LAS header with statistics computed from the points."""
    results = []
    stats = info.get("statistics") or {}
    scale = header["scale"]
    offset = header["offset"]

    class_total = sum(count for _, count in stats.get("classification_counts", []))
    if stats.get("classification_counts"):
        status = "OK" if class_total == header["point_count"] else "MISMATCH"
        results.append(
            check(
                "point_count",
                status,
                f"header point count {format_count(header['point_count'])}, "
                f"points counted by class {format_count(class_total)}",
            )
        )

    actual_returns = {int(number): int(count) for number, count in stats.get("return_counts", [])}
    header_returns = {
        index + 1: int(count) for index, count in enumerate(header.get("points_by_return", [])) if count
    }
    if actual_returns:
        if actual_returns == header_returns:
            results.append(
                check("points_by_return", "OK", "header points by return match the return numbers of the points")
            )
        else:
            slots = len(header.get("points_by_return", []))
            for number in sorted(set(actual_returns) | set(header_returns)):
                in_header = header_returns.get(number, 0)
                in_points = actual_returns.get(number, 0)
                if number > slots:
                    message = (
                        f"{format_count(in_points)} points have return number {number}, "
                        f"but the header has only {slots} points-by-return slots"
                    )
                    results.append(check("points_by_return", "MISMATCH", message))
                elif number == 0:
                    message = f"{format_count(in_points)} points have return number 0, which is invalid (returns start at 1)"
                    results.append(check("points_by_return", "MISMATCH", message))
                elif in_header != in_points:
                    message = (
                        f"return {number}: header {format_count(in_header)}, points {format_count(in_points)}"
                    )
                    results.append(check("points_by_return", "MISMATCH", message))

    dimension_stats = {item["name"]: item for item in stats.get("dimensions", [])}
    for axis_index, axis in enumerate(AXES):
        item = dimension_stats.get(axis.lower())
        if item is None:
            continue
        tolerance = scale[axis_index] / 2
        for bound in ("min", "max"):
            header_value = header[bound][axis_index]
            point_value = item[bound]
            status = "OK" if abs(header_value - point_value) <= tolerance else "MISMATCH"
            message = (
                f"{axis} {bound} header {format_coordinate(header_value, scale[axis_index])}, "
                f"points {format_coordinate(point_value, scale[axis_index])}"
            )
            results.append(check(f"extent_{axis.lower()}_{bound}", status, message))

    for axis_index, axis in enumerate(AXES):
        values = [header["min"][axis_index], header["max"][axis_index]]
        on_grid = all(is_on_scale_grid(value, scale[axis_index], offset[axis_index]) for value in values)
        results.append(
            check(
                f"scale_grid_{axis.lower()}",
                "OK" if on_grid else "WARNING",
                f"{axis} header extent lies on the {axis} scale/offset grid",
            )
        )
    return results


def collect_report(
    path: Path, file_size: int, file_format: str, info: Mapping[str, Any], header: Mapping[str, Any]
) -> dict[str, Any]:
    """Gather all report data as JSON-compatible values; both output formats render this."""
    scale = header["scale"]
    offset = header["offset"]
    version = header["version"]
    stats = info.get("statistics") or {}
    point_count = header["point_count"]

    axes = {}
    for index, axis in enumerate("xyz"):
        decimals = scale_decimals(scale[index])
        axes[axis] = {
            "scale": scale[index],
            "offset": offset[index],
            "decimals": decimals,
            "min": round(header["min"][index], decimals),
            "max": round(header["max"][index], decimals),
            "span": round(header["max"][index] - header["min"][index], decimals),
        }

    dimension_stats = {item["name"]: item for item in stats.get("dimensions", [])}
    dimensions = []
    for dimension in info.get("dimensions", []):
        name = dimension["name"]
        item = dimension_stats.get(name)
        low = high = mean = None
        if item is not None:
            low, high, mean = item["min"], item["max"], item["mean"]
            if name in axes:
                low = round(low, axes[name]["decimals"])
                high = round(high, axes[name]["decimals"])
            elif not dimension["type"].startswith("float"):
                low, high = int(low), int(high)
        dimensions.append(
            {
                "name": name,
                "type": dimension["type"],
                "extra": bool(dimension.get("extra")),
                "min": low,
                "max": high,
                "mean": mean,
            }
        )

    header_returns = list(header.get("points_by_return", []))
    actual_returns = {int(number): int(count) for number, count in stats.get("return_counts", [])}
    return_counts = [
        {
            "return_number": number,
            "header_count": header_returns[number - 1] if number <= len(header_returns) else None,
            "point_count": actual_returns.get(number, 0),
        }
        for number in range(1, max([len(header_returns), *actual_returns]) + 1)
    ]

    crs = info.get("crs") or {}
    creation_day = header.get("creation_day", 0)
    creation_year = header.get("creation_year", 0)
    return {
        "schema": JSON_SCHEMA,
        "schema_version": JSON_SCHEMA_VERSION,
        "file": {
            "name": path.name,
            "path": str(path.resolve()),
            "size_bytes": file_size,
            "format": file_format,
            "compressed": bool(header.get("compressed")),
            "terrio_version": terrio.__version__,
        },
        "header": {
            "las_version": f"{version[0]}.{version[1]}",
            "point_data_format": header["point_format"],
            "point_record_length": header["point_record_length"],
            "point_count": point_count,
            "header_size": header["header_size"],
            "offset_to_point_data": header["offset_to_point_data"],
            "system_identifier": header.get("system_identifier") or "",
            "generating_software": header.get("generating_software") or "",
            "creation": {
                "day_of_year": creation_day,
                "year": creation_year,
                "date": creation_date(creation_day, creation_year),
            },
            "file_source_id": header.get("file_source_id"),
            "global_encoding": header.get("global_encoding", 0),
            "guid": header.get("guid"),
        },
        "axes": axes,
        "wgs84_bounds": info.get("wgs84_bounds") or None,
        "crs": {
            "horizontal": {
                "epsg": crs.get("epsg"),
                "name": crs.get("name"),
                "wkt": crs.get("wkt"),
            },
            "vertical": {
                "epsg": info.get("vertical_epsg"),
                "name": info.get("vertical_crs"),
            },
        },
        "vlrs": [vlr_record(record) for record in info.get("vlrs") or []],
        "evlrs": [vlr_record(record) for record in info.get("evlrs") or []],
        "dimensions": dimensions,
        "classification_counts": [
            {
                "code": code,
                "name": class_name(code),
                "count": count,
                "percent": 100 * count / (point_count or 1),
            }
            for code, count in stats.get("classification_counts", [])
        ],
        "return_counts": return_counts,
        "consistency_checks": consistency_checks(info, header),
    }


def vlr_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "user_id": record.get("user_id", ""),
        "record_id": record.get("record_id"),
        "length": record.get("length"),
        "description": record.get("description", ""),
    }


def render_text(report: Mapping[str, Any]) -> str:
    file_info = report["file"]
    header = report["header"]
    axes = report["axes"]
    title = f"Point cloud report: {file_info['name']}"
    lines = [title, "=" * len(title)]

    lines += section("File")
    size = file_info["size_bytes"]
    lines += key_values(
        [
            ("Path", file_info["path"]),
            ("Size", f"{format_count(size)} bytes ({size / 1024**2:.1f} MiB)"),
            ("Format", file_info["format"]),
            ("Compressed", "yes (LAZ)" if file_info["compressed"] else "no"),
            ("terrio version", file_info["terrio_version"]),
        ]
    )

    creation = header["creation"]
    if creation["date"]:
        created = f"{creation['date']} (day {creation['day_of_year']} of {creation['year']})"
    elif creation["year"] and creation["day_of_year"]:
        created = f"invalid (day {creation['day_of_year']}, year {creation['year']})"
    else:
        created = "not set"
    lines += section("LAS header")
    lines += key_values(
        [
            ("LAS version", header["las_version"]),
            ("Point data format", header["point_data_format"]),
            ("Point record length", f"{header['point_record_length']} bytes"),
            ("Point count", format_count(header["point_count"])),
            ("Header size", f"{header['header_size']} bytes"),
            ("Offset to point data", f"{header['offset_to_point_data']} bytes"),
            ("System identifier", header["system_identifier"] or "(empty)"),
            ("Generating software", header["generating_software"] or "(empty)"),
            ("Creation date", created),
            ("File source ID", header["file_source_id"]),
            ("Global encoding", f"{header['global_encoding']} (0x{header['global_encoding']:04X})"),
            ("GUID", header["guid"]),
        ]
    )

    lines += section("Scale factors and offsets")
    lines.append("Stored integer coordinates are converted as: value = integer * scale + offset")
    for axis, values in axes.items():
        lines.append(
            f"{axis.upper()}: scale {values['scale']!r} ({values['decimals']} decimals), "
            f"offset {values['offset']!r}"
        )

    lines += section("Extent (header)")
    for axis, values in axes.items():
        decimals = values["decimals"]
        lines.append(
            f"{axis.upper()}: min {values['min']:.{decimals}f}, max {values['max']:.{decimals}f}, "
            f"span {values['span']:.{decimals}f}"
        )
    wgs84 = report["wgs84_bounds"]
    lines.append(f"WGS84 bounds: {wgs84 if wgs84 else 'not available (no CRS)'}")

    lines += section("Coordinate reference system")
    horizontal = report["crs"]["horizontal"]
    vertical = report["crs"]["vertical"]
    missing = "not defined in file"
    lines += key_values(
        [
            ("Horizontal EPSG", horizontal["epsg"] or missing),
            ("Horizontal name", horizontal["name"] or missing),
            ("Vertical EPSG", vertical["epsg"] or missing),
            ("Vertical CRS", vertical["name"] or missing),
        ]
    )
    if horizontal["wkt"]:
        lines += ["WKT:", horizontal["wkt"]]

    lines += section("Variable length records")
    for label, records in (("VLR", report["vlrs"]), ("EVLR", report["evlrs"])):
        if not records:
            lines.append(f"{label}s: none")
        for record in records:
            length = f", {record['length']} bytes" if record["length"] is not None else ""
            lines.append(
                f"{label} {record['user_id']!r} record {record['record_id']}{length}: {record['description']}"
            )

    lines += section("Dimensions")
    lines.append(f"{'Name':<22}{'Type':<9}{'Extra':<7}{'Min':>20}{'Max':>20}{'Mean':>22}")
    for dimension in report["dimensions"]:
        name = dimension["name"]
        if dimension["mean"] is None:
            low = high = mean = "-"
        else:
            if name in axes:
                decimals = axes[name]["decimals"]
            elif dimension["type"].startswith("float"):
                decimals = 6
            else:
                decimals = 0
            low = f"{dimension['min']:.{decimals}f}"
            high = f"{dimension['max']:.{decimals}f}"
            mean = f"{dimension['mean']:.6f}"
        extra = "yes" if dimension["extra"] else "no"
        lines.append(f"{name:<22}{dimension['type']:<9}{extra:<7}{low:>20}{high:>20}{mean:>22}")

    lines += section("Classification counts")
    lines.append("Names are ASPRS LAS 1.4 standard classes; the data producer may define others.")
    for item in report["classification_counts"]:
        lines.append(
            f"{item['code']:>4}  {item['name']:<42}{format_count(item['count']):>14}  {item['percent']:6.2f} %"
        )

    lines += section("Return counts")
    lines.append(f"{'Return':>6}{'Header':>16}{'Points':>16}")
    for item in report["return_counts"]:
        in_header = "-" if item["header_count"] is None else format_count(item["header_count"])
        lines.append(f"{item['return_number']:>6}{in_header:>16}{format_count(item['point_count']):>16}")

    lines += section("Consistency checks")
    lines += [f"{item['status']}: {item['message']}" for item in report["consistency_checks"]]
    return "\n".join(lines) + "\n"


def render_json(report: Mapping[str, Any]) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False) + "\n"



def crs_value(report: Mapping[str, Any], assumed_crs: str | None = None) -> tuple[str | None, str | None]:
    """The CRS as a single value, e.g. 'EPSG:3879', and whether it came from the file or was assumed."""
    horizontal = report["crs"]["horizontal"]
    if horizontal["epsg"]:
        return f"EPSG:{horizontal['epsg']}", "file"
    if horizontal["name"] or horizontal["wkt"]:
        return horizontal["name"] or horizontal["wkt"], "file"
    if assumed_crs:
        return assumed_crs, "assumed"
    return None, None


def worst_status(checks: Sequence[Mapping[str, str]]) -> str:
    statuses = {item["status"] for item in checks}
    for status in ("MISMATCH", "WARNING"):
        if status in statuses:
            return status
    return "OK"


def geojson_attribute_groups(
    report: Mapping[str, Any], assumed_crs: str | None = None
) -> dict[str, dict[str, Any]]:
    """Flat feature attributes, grouped so a layer of many tiles can share one field order."""
    file_info = report["file"]
    failed = "read_error" in report
    status = {"read_status": "FAILED" if failed else "OK", "read_error": report.get("read_error")}
    if "header" not in report:
        base = {"file_name": file_info["name"], **status}
        base["file_path"] = file_info["path"]
        base["file_size_bytes"] = file_info["size_bytes"]
        return {"base": base, "returns": {}, "dimensions": {}, "classes": {}, "checks": {}}

    header = report["header"]
    axes = report["axes"]
    crs, crs_source = crs_value(report, assumed_crs)
    horizontal = report["crs"]["horizontal"]
    vertical = report["crs"]["vertical"]

    base = {
        "file_name": file_info["name"],
        **status,
        "file_path": file_info["path"],
        "file_size_bytes": file_info["size_bytes"],
        "format": file_info["format"],
        "compressed": file_info["compressed"],
        "terrio_version": file_info["terrio_version"],
        "report_schema_version": report["schema_version"],
        "las_version": header["las_version"],
        "point_data_format": header["point_data_format"],
        "point_record_length": header["point_record_length"],
        "point_count": header["point_count"],
        "header_size": header["header_size"],
        "offset_to_point_data": header["offset_to_point_data"],
        "system_identifier": header["system_identifier"],
        "generating_software": header["generating_software"],
        "creation_day": header["creation"]["day_of_year"],
        "creation_year": header["creation"]["year"],
        "creation_date": header["creation"]["date"],
        "file_source_id": header["file_source_id"],
        "global_encoding": header["global_encoding"],
        "guid": header["guid"],
        "crs": crs,
        "crs_source": crs_source,
        "crs_epsg": horizontal["epsg"],
        "crs_name": horizontal["name"],
        "crs_wkt": horizontal["wkt"],
        "vertical_crs_epsg": vertical["epsg"],
        "vertical_crs_name": vertical["name"],
        "map_sheet": helsinki_map_sheet(axes, crs),
    }
    for axis, values in axes.items():
        for key in ("scale", "offset", "decimals", "min", "max", "span"):
            base[f"{axis}_{key}"] = values[key]
    area = axes["x"]["span"] * axes["y"]["span"]
    base["area"] = area
    base["point_density"] = header["point_count"] / area if area else None
    base["vlr_count"] = len(report["vlrs"])
    base["evlr_count"] = len(report["evlrs"])
    base["vlrs"] = "; ".join(
        f"{record['user_id']} {record['record_id']}" for record in [*report["vlrs"], *report["evlrs"]]
    )
    base["dimensions"] = ", ".join(f"{item['name']}:{item['type']}" for item in report["dimensions"])

    returns = {}
    for item in report["return_counts"]:
        returns[f"return_{item['return_number']}_header_count"] = item["header_count"]
        # Without point statistics a failed file's per-return point counts are unknown, not zero.
        returns[f"return_{item['return_number']}_point_count"] = None if failed else item["point_count"]

    dimensions = {}
    for item in report["dimensions"]:
        for key in ("min", "max", "mean"):
            dimensions[f"dim_{item['name']}_{key}"] = item[key]

    classes = {}
    for item in report["classification_counts"]:
        classes[f"class_{item['code']}_count"] = item["count"]
        classes[f"class_{item['code']}_percent"] = item["percent"]
    base["classification_names"] = None if failed else "; ".join(
        f"{item['code']}={item['name']}" for item in report["classification_counts"]
    )

    checks = report["consistency_checks"]
    problems = [item for item in checks if item["status"] != "OK"]
    check_attributes = {
        "check_status": None if failed else worst_status(checks),
        "check_issue_count": None if failed else len(problems),
        "check_issues": None if failed else "; ".join(f"{item['status']}: {item['message']}" for item in problems),
    }
    return {
        "base": base,
        "returns": returns,
        "dimensions": dimensions,
        "classes": classes,
        "checks": check_attributes,
    }


def numbered_key(key: str) -> tuple[int, str]:
    return int(key.split("_")[1]), key


def extent_ring(axes: Mapping[str, Any]) -> tuple[list[float], list[float]]:
    """The header extent as a closed, counterclockwise ring, densified so edges stay true after reprojection."""
    x_min, x_max, y_min, y_max = axes["x"]["min"], axes["x"]["max"], axes["y"]["min"], axes["y"]["max"]
    corners = [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
    xs, ys = [], []
    for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1]):
        for step in range(EDGE_SEGMENTS):
            fraction = step / EDGE_SEGMENTS
            xs.append(x0 + (x1 - x0) * fraction)
            ys.append(y0 + (y1 - y0) * fraction)
    return xs + xs[:1], ys + ys[:1]


def geojson_feature(report: Mapping[str, Any], properties: dict[str, Any], feature_id: str) -> dict[str, Any]:
    """An RFC 7946 feature: the header extent reprojected from the cloud's CRS to WGS84 longitude/latitude.

    A file whose header extent or CRS is unknown gets a null geometry, so it stays in the attribute table.
    """
    if "axes" not in report or not properties.get("crs"):
        return {"type": "Feature", "id": feature_id, "properties": properties, "geometry": None}
    xs, ys = extent_ring(report["axes"])
    lons, lats = terrio.transform_points(xs, ys, properties["crs"], GEOJSON_CRS)
    ring = [[round(float(lon), GEOJSON_DECIMALS), round(float(lat), GEOJSON_DECIMALS)] for lon, lat in zip(lons, lats)]
    ring[-1] = ring[0]
    return {
        "type": "Feature",
        "id": feature_id,
        "bbox": [
            min(point[0] for point in ring),
            min(point[1] for point in ring),
            max(point[0] for point in ring),
            max(point[1] for point in ring),
        ],
        "properties": properties,
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }


def build_geojson(
    reports: Sequence[Mapping[str, Any]],
    assumed_crs: str | None = None,
    name: str = "point_cloud_tiles",
    summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """An RFC 7946 FeatureCollection with one extent polygon per point cloud and the same fields on every feature.

    Geometries are WGS84 longitude/latitude, so clouds in different CRSs can share a layer; each
    cloud's own CRS and source-CRS extent stay in its attributes. Reports of files that could not be
    read (with a 'read_error') are kept as features with read_status FAILED. Each feature also gets
    the summary findings of its file (see summarize), which compare it with the other files.
    """
    if not reports:
        raise ValueError("No point clouds to export")
    groups = [geojson_attribute_groups(report, assumed_crs) for report in reports]
    missing = [
        report["file"]["name"]
        for report, group in zip(reports, groups)
        if "read_error" not in report and not group["base"]["crs"]
    ]
    if missing:
        raise ValueError(
            "GeoJSON needs each point cloud's CRS to reproject it to WGS84, but these define none: "
            f"{', '.join(missing)}; pass --crs, e.g. --crs EPSG:3879"
        )
    summary = summary or summarize(reports, assumed_crs)
    for group, entry in zip(groups, summary["files"]):
        group["checks"].update(
            {
                "finding_level": entry["level"],
                "finding_count": len(entry["findings"]),
                "findings": " | ".join(f"{item['level']}: {item['message']}" for item in entry["findings"]),
            }
        )

    # Fields that exist on only some tiles: a missing class or return has no points, other values are unknown.
    # Fully read files go first so they set the field order; failed files may lack most fields.
    zero_fill = ("classes", "returns")
    ordered_groups = [group for report, group in zip(reports, groups) if "read_error" not in report]
    ordered_groups += [group for report, group in zip(reports, groups) if "read_error" in report]
    field_order: dict[str, list[str]] = {}
    for section_name in groups[0]:
        keys = list(dict.fromkeys(key for group in ordered_groups for key in group[section_name]))
        if section_name in zero_fill:
            keys.sort(key=numbered_key)
        field_order[section_name] = keys

    features = []
    feature_ids = unique_names([Path(report["file"]["path"]) for report in reports])
    for report, group, feature_id in zip(reports, groups, feature_ids):
        properties = {}
        for section_name, keys in field_order.items():
            for key in keys:
                if key in group[section_name]:
                    properties[key] = group[section_name][key]
                elif "read_error" not in report and (section_name == "classes" or key.endswith("_point_count")):
                    properties[key] = 0.0 if key.endswith("_percent") else 0
                else:
                    properties[key] = None
        features.append(geojson_feature(report, properties, feature_id))

    collection: dict[str, Any] = {"type": "FeatureCollection", "name": name}
    boxes = [feature["bbox"] for feature in features if "bbox" in feature]
    if boxes:
        collection["bbox"] = [
            min(box[0] for box in boxes),
            min(box[1] for box in boxes),
            max(box[2] for box in boxes),
            max(box[3] for box in boxes),
        ]
    collection["features"] = features
    return collection


def render_geojson(collection: Mapping[str, Any]) -> str:
    return json.dumps(collection, indent=2, ensure_ascii=False) + "\n"


def helsinki_map_sheet(axes: Mapping[str, Any], crs: str | None) -> str | None:
    """The Helsinki 0.5 x 0.5 km map sheet code (e.g. 672494c) that holds the centre of a GK25 extent."""
    if not crs or crs.upper() != HELSINKI_CRS:
        return None
    x = (axes["x"]["min"] + axes["x"]["max"]) / 2
    y = (axes["y"]["min"] + axes["y"]["max"]) / 2
    east, north = int(x // 1000) % 1000, int(y // 1000) % 1000
    # Quadrants of the 1 km square: a south-west, b north-west, c south-east, d north-east.
    quadrant = 2 * (x % 1000 >= HELSINKI_SHEET_SIZE) + (y % 1000 >= HELSINKI_SHEET_SIZE)
    return f"{north:03d}{east:03d}{'abcd'[quadrant]}"


def finding(level: str, code: str, message: str) -> dict[str, str]:
    return {"level": level, "code": code, "message": message}


def worst_level(findings: Sequence[Mapping[str, str]]) -> str:
    levels = {item["level"] for item in findings}
    return next((level for level in FINDING_LEVELS if level in levels), "OK")


def summary_entry(report: Mapping[str, Any], name: str, assumed_crs: str | None) -> dict[str, Any]:
    """The values of one file that the summary compares across files."""
    file_info = report["file"]
    read_ok = "read_error" not in report
    entry: dict[str, Any] = {
        "name": name,
        "path": file_info["path"],
        "size_bytes": file_info["size_bytes"],
        "read_status": "OK" if read_ok else "FAILED",
        "read_error": report.get("read_error"),
    }
    if "header" in report:
        header, axes = report["header"], report["axes"]
        crs, crs_source = crs_value(report, assumed_crs)
        vertical = report["crs"]["vertical"]
        area = axes["x"]["span"] * axes["y"]["span"]
        percents = {item["code"]: item["percent"] for item in report["classification_counts"]}
        entry.update(
            {
                "point_count": header["point_count"],
                "las_version": header["las_version"],
                "point_data_format": header["point_data_format"],
                "scale": [axes[axis]["scale"] for axis in "xyz"],
                "crs": crs,
                "crs_source": crs_source,
                "vertical_crs": f"EPSG:{vertical['epsg']}" if vertical["epsg"] else vertical["name"],
                "generating_software": header["generating_software"],
                "creation_date": header["creation"]["date"],
                "dimensions": [item["name"] for item in report["dimensions"]],
                "extent": {
                    "x_min": axes["x"]["min"],
                    "y_min": axes["y"]["min"],
                    "x_max": axes["x"]["max"],
                    "y_max": axes["y"]["max"],
                    "z_min": axes["z"]["min"],
                    "z_max": axes["z"]["max"],
                },
                "area": area,
                "point_density": header["point_count"] / area if area else None,
                "map_sheet": helsinki_map_sheet(axes, crs),
                "ground_percent": percents.get(2, 0.0) if read_ok else None,
                "unclassified_percent": percents.get(0, 0.0) + percents.get(1, 0.0) if read_ok else None,
            }
        )
    entry["findings"] = []
    return entry


def file_findings(report: Mapping[str, Any], entry: dict[str, Any]) -> None:
    """Findings about one file on its own."""
    findings = entry["findings"]
    if entry["read_status"] == "FAILED":
        findings.append(finding("ERROR", "read_failed", f"could not be read: {entry['read_error']}"))
    if "header" not in report:
        return
    if entry["read_status"] == "OK":
        if entry["crs_source"] == "assumed":
            findings.append(finding("WARNING", "crs_missing", f"no CRS in the file; {entry['crs']} assumed (--crs)"))
        elif not entry["crs"]:
            findings.append(finding("WARNING", "crs_missing", "no CRS in the file"))
        for item in report["consistency_checks"]:
            if item["status"] != "OK":
                findings.append(finding("WARNING", item["check"], item["message"]))
        if entry["point_count"] == 0:
            findings.append(finding("ERROR", "empty", "the file has no points"))
        elif not any(item["code"] not in (0, 1) for item in report["classification_counts"]):
            findings.append(finding("NOTICE", "not_classified", "all points are in class 0 or 1 (not classified)"))
        else:
            if entry["unclassified_percent"] >= UNCLASSIFIED_NOTICE_PERCENT:
                findings.append(
                    finding(
                        "NOTICE",
                        "unclassified",
                        f"{entry['unclassified_percent']:.1f} % of the points are unclassified (class 0/1)",
                    )
                )
            if not entry["ground_percent"]:
                findings.append(finding("WARNING", "no_ground", "no ground points (class 2)"))
    if not entry["creation_date"]:
        findings.append(finding("NOTICE", "creation_date", "the creation date is not set in the header"))
    named = HELSINKI_SHEET_PATTERN.search(Path(entry["path"]).stem)
    if named and entry["map_sheet"] and named.group(1).lower() != entry["map_sheet"]:
        findings.append(
            finding(
                "WARNING",
                "map_sheet",
                f"the name refers to map sheet {named.group(1).lower()}, but the extent is on map sheet "
                f"{entry['map_sheet']}",
            )
        )


def parameter_text(value: Any) -> str:
    if value is None or value == "":
        return "none"
    if isinstance(value, list) and value and isinstance(value[0], float):
        return " / ".join(f"{item:g}" for item in value)
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)


def compare_parameters(entries: Sequence[dict[str, Any]], dataset_findings: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Values shared by the files; a file that differs from the majority gets a finding."""
    parameters = (
        ("las_version", "LAS version", "WARNING"),
        ("point_data_format", "point data format", "WARNING"),
        ("scale", "scale x/y/z", "WARNING"),
        ("crs", "CRS", "WARNING"),
        ("vertical_crs", "vertical CRS", "WARNING"),
        ("dimensions", "dimensions", "WARNING"),
        ("generating_software", "generating software", "NOTICE"),
        ("creation_date", "creation date", None),
    )
    with_header = [entry for entry in entries if "extent" in entry]
    common = []
    for key, label, level in parameters:
        values = Counter(parameter_text(entry[key]) for entry in with_header)
        common.append(
            {"parameter": label, "values": [{"value": value, "files": count} for value, count in values.most_common()]}
        )
        if not level or len(values) < 2:
            continue
        majority, majority_count = values.most_common(1)[0]
        dataset_findings.append(
            finding(
                level,
                f"mixed_{key}",
                f"{len(values)} different {label} values: "
                + ", ".join(f"{value} ({count} files)" for value, count in values.most_common(MAX_LISTED)),
            )
        )
        majority_entry = next(entry for entry in with_header if parameter_text(entry[key]) == majority)
        for entry in with_header:
            value = parameter_text(entry[key])
            if value == majority:
                continue
            if key == "dimensions":
                missing = [name for name in majority_entry[key] if name not in entry[key]]
                extra = [name for name in entry[key] if name not in majority_entry[key]]
                value = "; ".join(
                    part
                    for part in (
                        f"missing {', '.join(missing)}" if missing else "",
                        f"extra {', '.join(extra)}" if extra else "",
                    )
                    if part
                ) or "in a different order"
                message = f"dimensions differ from {majority_count} of {len(with_header)} files: {value}"
            else:
                message = f"{label} is {value}, but {majority_count} of {len(with_header)} files have {majority}"
            entry["findings"].append(finding(level, f"different_{key}", message))
    return common


def value_range(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def find_outliers(entries: Sequence[dict[str, Any]]) -> None:
    """Point density and height values far from the other files' values."""
    dense = [entry for entry in entries if entry["point_density"]]
    if len(dense) >= 3:
        median = statistics.median(entry["point_density"] for entry in dense)
        for entry in dense:
            ratio = entry["point_density"] / median
            text = f"point density {entry['point_density']:.1f} is {ratio:.0%} of the median {median:.1f}"
            if ratio < DENSITY_LOW_RATIO:
                entry["findings"].append(finding("WARNING", "density_low", text))
            elif ratio > DENSITY_HIGH_RATIO:
                entry["findings"].append(finding("NOTICE", "density_high", text))
    if len(entries) < 3:
        return
    for bound, label in (("z_min", "lowest"), ("z_max", "highest")):
        values = [entry["extent"][bound] for entry in entries]
        median = statistics.median(values)
        deviation = statistics.median(abs(value - median) for value in values)
        limit = max(HEIGHT_OUTLIER_MADS * deviation, HEIGHT_OUTLIER_MIN_DISTANCE)
        for entry, value in zip(entries, values):
            if abs(value - median) > limit:
                entry["findings"].append(
                    finding(
                        "NOTICE",
                        f"height_{bound}",
                        f"the {label} point z {value:.2f} is {value - median:+.1f} from the median {median:.2f} "
                        "of all files; check for noise points",
                    )
                )


def grid_cell_label(column: int, row: int, width: float, height: float, crs: str) -> str:
    x, y = column * width, row * height
    if crs.upper() == HELSINKI_CRS and width == height == HELSINKI_SHEET_SIZE:
        axes = {"x": {"min": x, "max": x + width}, "y": {"min": y, "max": y + height}}
        return f"map sheet {helsinki_map_sheet(axes, crs)}"
    return f"x {x:g}, y {y:g}"


def check_tile_grid(entries: Sequence[dict[str, Any]], dataset_findings: list[dict[str, str]]) -> dict[str, Any] | None:
    """Tile sizes, alignment to the common tile grid, gaps in it, and overlapping or duplicate tiles."""
    tiles = [entry for entry in entries if "extent" in entry and entry["crs"]]
    if not tiles or len({entry["crs"] for entry in tiles}) > 1:
        return None
    crs = tiles[0]["crs"]
    find_overlaps(tiles)

    def span(entry: Mapping[str, Any], axis: str) -> float:
        return entry["extent"][f"{axis}_max"] - entry["extent"][f"{axis}_min"]

    # The header extent spans the points, e.g. 0 ... 499.999 with scale 0.001 on a 500 m tile.
    sizes = Counter(
        (round(span(entry, "x") + entry["scale"][0]), round(span(entry, "y") + entry["scale"][1])) for entry in tiles
    )
    (width, height), count = sizes.most_common(1)[0]
    # Below ~10 units the rounding to whole units says nothing about a tile grid (or the CRS is in degrees).
    if width < 10 or height < 10 or count < len(tiles) / 2:
        return None

    cells: dict[tuple[int, int], list[dict[str, Any]]] = {}
    off_grid = []
    for entry in tiles:
        extent = entry["extent"]
        x_span, y_span = span(entry, "x"), span(entry, "y")
        if x_span > width * (1 + TILE_SIZE_TOLERANCE) or y_span > height * (1 + TILE_SIZE_TOLERANCE):
            entry["findings"].append(
                finding(
                    "WARNING",
                    "tile_size",
                    f"the extent {x_span:.1f} x {y_span:.1f} is larger than the {width} x {height} tile size "
                    "of most files",
                )
            )
        elif x_span < width * (1 - TILE_SIZE_TOLERANCE) or y_span < height * (1 - TILE_SIZE_TOLERANCE):
            entry["findings"].append(
                finding(
                    "NOTICE",
                    "partial_tile",
                    f"the points cover only {x_span:.1f} x {y_span:.1f} of the {width} x {height} tile size "
                    "(e.g. at a shoreline or the edge of the area)",
                )
            )
        column = math.floor((extent["x_min"] + entry["scale"][0]) / width)
        row = math.floor((extent["y_min"] + entry["scale"][1]) / height)
        inside = (
            extent["x_max"] <= (column + 1) * width + entry["scale"][0]
            and extent["y_max"] <= (row + 1) * height + entry["scale"][1]
        )
        if inside:
            cells.setdefault((column, row), []).append(entry)
        else:
            off_grid.append(entry)

    on_grid = len(tiles) - len(off_grid)
    gaps = []
    if on_grid >= len(tiles) / 2:
        for entry in off_grid:
            entry["findings"].append(
                finding("WARNING", "off_grid", f"the extent crosses the edges of the {width} x {height} tile grid")
            )
        rows: dict[int, list[int]] = {}
        columns: dict[int, list[int]] = {}
        for column, row in cells:
            rows.setdefault(row, []).append(column)
            columns.setdefault(column, []).append(row)
        missing = set()
        for row, row_columns in rows.items():
            missing |= {(column, row) for column in range(min(row_columns) + 1, max(row_columns))}
        for column, column_rows in columns.items():
            missing |= {(column, row) for row in range(min(column_rows) + 1, max(column_rows))}
        for column, row in sorted(missing - set(cells), key=lambda cell: (-cell[1], cell[0])):
            gaps.append(
                {
                    "label": grid_cell_label(column, row, width, height, crs),
                    "x_min": column * width,
                    "y_min": row * height,
                    "x_max": (column + 1) * width,
                    "y_max": (row + 1) * height,
                }
            )
        if gaps:
            labels = [gap["label"] for gap in gaps]
            listed = ", ".join(labels[:MAX_LISTED]) + (", ..." if len(labels) > MAX_LISTED else "")
            dataset_findings.append(
                finding(
                    "NOTICE",
                    "grid_gaps",
                    f"{len(gaps)} cell(s) of the {width} x {height} tile grid have no file but files on both "
                    f"sides: {listed}",
                )
            )
    return {
        "crs": crs,
        "tile_width": width,
        "tile_height": height,
        "tiles_on_grid": on_grid if on_grid >= len(tiles) / 2 else 0,
        "tiles": len(tiles),
        "gaps": gaps,
    }


def find_overlaps(tiles: Sequence[dict[str, Any]]) -> None:
    """Tiles whose extents overlap; equal extents with equal point counts are likely duplicate files."""
    ordered = sorted(tiles, key=lambda entry: entry["extent"]["x_min"])
    for index, first in enumerate(ordered):
        a = first["extent"]
        for second in ordered[index + 1 :]:
            b = second["extent"]
            if b["x_min"] >= a["x_max"]:
                break
            overlap_x = min(a["x_max"], b["x_max"]) - max(a["x_min"], b["x_min"])
            overlap_y = min(a["y_max"], b["y_max"]) - max(a["y_min"], b["y_min"])
            if overlap_x <= 0 or overlap_y <= 0:
                continue
            tolerance = max(first["scale"][:2])
            same_extent = all(abs(a[key] - b[key]) <= tolerance for key in ("x_min", "y_min", "x_max", "y_max"))
            pairs = ((first, second), (second, first))
            if same_extent and first["point_count"] == second["point_count"]:
                for entry, other in pairs:
                    entry["findings"].append(
                        finding(
                            "ERROR",
                            "duplicate",
                            f"same extent and point count as {other['name']}; probably a duplicate file",
                        )
                    )
                continue
            smaller = min(first["area"], second["area"])
            fraction = overlap_x * overlap_y / smaller if smaller else 1.0
            if fraction >= OVERLAP_MIN_FRACTION:
                for entry, other in pairs:
                    entry["findings"].append(
                        finding("WARNING", "overlap", f"overlaps {other['name']} by {fraction:.1%} of the smaller tile")
                    )


def lift_shared_findings(
    entries: Sequence[dict[str, Any]], dataset_findings: list[dict[str, str]], codes: Sequence[str]
) -> None:
    """Report a finding that every readable file has once for the dataset, so it does not mark every tile."""
    readable = [entry for entry in entries if entry["read_status"] == "OK"]
    if len(readable) < 2:
        return
    for code in codes:
        found = [next((item for item in entry["findings"] if item["code"] == code), None) for entry in readable]
        if not all(found):
            continue
        messages = Counter(item["message"] for item in found)
        message, _ = messages.most_common(1)[0]
        dataset_findings.append(finding(found[0]["level"], code, f"all {len(readable)} readable files: {message}"))
        for entry in readable:
            entry["findings"] = [item for item in entry["findings"] if item["code"] != code]


def summarize(reports: Sequence[Mapping[str, Any]], assumed_crs: str | None = None) -> dict[str, Any]:
    """A summary of all processed point clouds, with findings that point out possible errors.

    Each file gets its own findings (read errors, consistency mismatches, missing CRS, classification)
    and findings from comparing it with the other files (differing parameters, outliers, tile grid,
    overlaps). Findings about the whole set, such as gaps in the tile grid, are dataset findings.
    """
    names = unique_names([Path(report["file"]["path"]) for report in reports]) if reports else []
    entries = [summary_entry(report, name, assumed_crs) for report, name in zip(reports, names)]
    for report, entry in zip(reports, entries):
        file_findings(report, entry)
    dataset_findings: list[dict[str, str]] = []
    common = compare_parameters(entries, dataset_findings)
    readable = [entry for entry in entries if entry["read_status"] == "OK" and entry["point_count"]]
    find_outliers(readable)
    grid = check_tile_grid(entries, dataset_findings)
    lift_shared_findings(entries, dataset_findings, ("crs_missing",))

    for entry in entries:
        entry["findings"].sort(key=lambda item: FINDING_LEVELS.index(item["level"]))
        entry["level"] = worst_level(entry["findings"])
    dataset_findings.sort(key=lambda item: FINDING_LEVELS.index(item["level"]))
    all_findings = [item for entry in entries for item in entry["findings"]] + dataset_findings
    finding_counts = Counter(
        pair for entry in entries for pair in {(item["level"], item["code"]) for item in entry["findings"]}
    )

    with_header = [entry for entry in entries if "extent" in entry]
    crss = {entry["crs"] for entry in with_header}
    extent = None
    if with_header and len(crss) == 1:
        extent = {"crs": next(iter(crss))}
        for key, pick in (("x_min", min), ("y_min", min), ("z_min", min), ("x_max", max), ("y_max", max), ("z_max", max)):
            extent[key] = pick(entry["extent"][key] for entry in with_header)

    return {
        "schema": SUMMARY_SCHEMA,
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "generated": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "terrio_version": terrio.__version__,
        "totals": {
            "files": len(entries),
            "read_ok": sum(entry["read_status"] == "OK" for entry in entries),
            "read_failed": sum(entry["read_status"] == "FAILED" for entry in entries),
            "point_count": sum(entry["point_count"] for entry in with_header),
            "size_bytes": sum(entry["size_bytes"] or 0 for entry in entries),
            "area": sum(entry["area"] for entry in with_header),
            "files_by_level": {
                level: sum(entry["level"] == level for entry in entries) for level in (*FINDING_LEVELS, "OK")
            },
            "findings_by_level": {
                level: sum(item["level"] == level for item in all_findings) for level in FINDING_LEVELS
            },
        },
        "extent": extent,
        "parameters": common,
        "statistics": {
            "point_count": value_range([entry["point_count"] for entry in readable]),
            "point_density": value_range([entry["point_density"] for entry in readable if entry["point_density"]]),
            "z_min": value_range([entry["extent"]["z_min"] for entry in readable]),
            "z_max": value_range([entry["extent"]["z_max"] for entry in readable]),
        },
        "tile_grid": grid,
        "dataset_findings": dataset_findings,
        "finding_counts": [
            {"level": level, "code": code, "files": count}
            for (level, code), count in sorted(
                finding_counts.items(), key=lambda item: (FINDING_LEVELS.index(item[0][0]), -item[1], item[0][1])
            )
        ],
        "files": entries,
    }


def text_table(headers: Sequence[str], rows: Sequence[Sequence[Any]], right: Sequence[int] = ()) -> list[str]:
    cells = [[str(header) for header in headers]] + [["" if value is None else str(value) for value in row] for row in rows]
    widths = [max(len(row[index]) for row in cells) for index in range(len(headers))]

    def line(row: Sequence[str]) -> str:
        return "  ".join(
            value.rjust(width) if index in right else value.ljust(width)
            for index, (value, width) in enumerate(zip(row, widths))
        ).rstrip()

    return [line(cells[0]), line(["-" * width for width in widths]), *(line(row) for row in cells[1:])]


def format_range(values: Mapping[str, float] | None, decimals: int = 2) -> str:
    if not values:
        return "n/a"
    return ", ".join(f"{key} {values[key]:,.{decimals}f}".replace(",", " ") for key in ("min", "median", "max"))


def render_summary_text(summary: Mapping[str, Any]) -> str:
    totals = summary["totals"]
    by_level = totals["findings_by_level"]
    files_by_level = totals["files_by_level"]
    lines = ["Point cloud summary", "==================="]
    rows: list[tuple[str, object]] = [
        ("Generated", summary["generated"]),
        ("terrio version", summary["terrio_version"]),
        ("Files", f"{totals['files']} ({totals['read_ok']} read, {totals['read_failed']} failed)"),
        (
            "Findings",
            f"{by_level['ERROR']} errors, {by_level['WARNING']} warnings, {by_level['NOTICE']} notices",
        ),
        (
            "Files by level",
            ", ".join(f"{level} {files_by_level[level]}" for level in (*FINDING_LEVELS, "OK")),
        ),
        ("Total points", format_count(totals["point_count"])),
        ("Total size", f"{totals['size_bytes'] / 1e6:,.1f} MB".replace(",", " ")),
        ("Total area", f"{format_count(round(totals['area']))} square CRS units (sum of the header extents)"),
    ]
    extent = summary["extent"]
    if extent:
        rows += [
            (f"Extent ({extent['crs']})", f"x {extent['x_min']} ... {extent['x_max']}"),
            ("", f"y {extent['y_min']} ... {extent['y_max']}"),
            ("", f"z {extent['z_min']} ... {extent['z_max']}"),
        ]
    lines += key_values(rows)

    lines += section("Parameters")
    parameter_rows = []
    for item in summary["parameters"]:
        values = item["values"]
        text = ", ".join(f"{value['value']} ({value['files']})" for value in values[:MAX_LISTED])
        if len(values) > MAX_LISTED:
            text += f", ... ({len(values)} values)"
        parameter_rows.append((item["parameter"], text or "n/a"))
    lines += key_values(parameter_rows)

    lines += section("Statistics of the readable files")
    stats = summary["statistics"]
    lines += key_values(
        [
            ("Points per file", format_range(stats["point_count"], 0)),
            ("Point density", format_range(stats["point_density"])),
            ("Lowest z", format_range(stats["z_min"])),
            ("Highest z", format_range(stats["z_max"])),
        ]
    )

    lines += section("Tile grid")
    grid = summary["tile_grid"]
    if grid:
        lines += key_values(
            [
                ("Tile size", f"{grid['tile_width']} x {grid['tile_height']} ({grid['crs']})"),
                ("Tiles on the grid", f"{grid['tiles_on_grid']} of {grid['tiles']}"),
                ("Gaps", ", ".join(gap["label"] for gap in grid["gaps"]) or "none"),
            ]
        )
    else:
        lines.append("No common tile grid (mixed CRSs, no CRS, or no common tile size).")

    lines += section("Dataset findings")
    lines += [f"{item['level']:<8} {item['code']}: {item['message']}" for item in summary["dataset_findings"]] or [
        "None."
    ]

    lines += section("Findings by type")
    if summary["finding_counts"]:
        lines += text_table(
            ["Level", "Finding", "Files"],
            [[item["level"], item["code"], item["files"]] for item in summary["finding_counts"]],
            right=(2,),
        )
    else:
        lines.append("None.")

    lines += section("Findings by file")
    flagged = [entry for entry in summary["files"] if entry["findings"]]
    for entry in flagged:
        lines.append(f"{entry['name']} [{entry['level']}]")
        lines += [f"  {item['level']:<8} {item['code']}: {item['message']}" for item in entry["findings"]]
    if not flagged:
        lines.append("None.")

    lines += section("Files")
    table_rows = []
    for entry in summary["files"]:
        has_header = "extent" in entry
        table_rows.append(
            [
                entry["name"],
                entry["read_status"],
                entry["level"],
                len(entry["findings"]),
                format_count(entry["point_count"]) if has_header else None,
                f"{entry['point_density']:.1f}" if has_header and entry["point_density"] else None,
                entry.get("las_version"),
                entry.get("point_data_format"),
                parameter_text(entry["scale"]) if has_header else None,
                entry.get("crs"),
                entry.get("map_sheet"),
                f"{entry['extent']['z_min']:.2f}" if has_header else None,
                f"{entry['extent']['z_max']:.2f}" if has_header else None,
                f"{entry['ground_percent']:.1f}" if entry.get("ground_percent") is not None else None,
            ]
        )
    lines += text_table(
        ["File", "Read", "Level", "Findings", "Points", "Density", "LAS", "PDRF", "Scale x/y/z", "CRS", "Sheet",
         "Z min", "Z max", "Ground %"],
        table_rows,
        right=(3, 4, 5, 11, 12, 13),
    )
    return "\n".join(lines) + "\n"


def render_summary(summary: Mapping[str, Any], output_format: str) -> str:
    if output_format == "json":
        return json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    return render_summary_text(summary)


def write_summary(path: Path, summary: Mapping[str, Any]) -> Path:
    output_format = "json" if path.suffix.lower() == ".json" else "txt"
    return write_text_file(path, render_summary(summary, output_format))


def summary_note(summary: Mapping[str, Any]) -> str:
    by_level = summary["totals"]["findings_by_level"]
    return f"{by_level['ERROR']} errors, {by_level['WARNING']} warnings, {by_level['NOTICE']} notices"


def describe_point_cloud(path: Path) -> dict[str, Any]:
    cloud = terrio.open_points(str(path))
    info = cloud.info(stats=True)
    return collect_report(path, path.stat().st_size, cloud.format, info, cloud.header)


def point_cloud_files(folder: Path, recursive: bool = False) -> list[Path]:
    candidates = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(
        (path for path in candidates if path.is_file() and path.suffix.lower() in POINT_CLOUD_SUFFIXES),
        key=lambda path: str(path).lower(),
    )


def expand_inputs(paths: Sequence[Path], recursive: bool = False) -> list[Path]:
    """Point cloud files from the given files and folders; folders are searched recursively only on request."""
    files = []
    for path in paths:
        if path.is_dir():
            found = point_cloud_files(path, recursive)
            if not found:
                where = "in or below" if recursive else "in"
                raise FileNotFoundError(f"No .las or .laz files found {where} {path}")
            files += found
        elif not path.exists():
            raise FileNotFoundError(f"Input not found: {path}")
        elif path.suffix.lower() in POINT_CLOUD_SUFFIXES:
            files.append(path)
        else:
            raise ValueError(f"Input must be a .las or .laz file or a folder: {path}")
    return list(dict.fromkeys(path.resolve() for path in files))


def unique_names(paths: Sequence[Path]) -> list[str]:
    """Short unique names: file names, or paths relative to the shared folder if file names repeat."""
    names = [path.name for path in paths]
    if len(set(name.lower() for name in names)) == len(names):
        return names
    root = Path(os.path.commonpath([str(path.parent) for path in paths]))
    return [path.relative_to(root).as_posix() for path in paths]


def report_output_path(output_dir: Path, name: str, output_format: str) -> Path:
    relative = Path(name)
    return output_dir / relative.parent / f"{relative.stem}_info.{output_format}"


def write_text_file(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def render_report(report: Mapping[str, Any], output_format: str) -> str:
    if output_format not in ("txt", "json"):
        raise ValueError(f"Unsupported single-file report format: {output_format!r}")
    return render_json(report) if output_format == "json" else render_text(report)


def write_report(input_path: Path, output_path: Path, output_format: str = "txt") -> Path:
    report = describe_point_cloud(input_path)
    return write_text_file(output_path, render_report(report, output_format))


def failed_report(path: Path, error: str) -> dict[str, Any]:
    """A report for a file that could not be read: its header data if the header is readable, else file details."""
    report: dict[str, Any]
    try:
        cloud = terrio.open_points(str(path))
        report = collect_report(path, path.stat().st_size, cloud.format, cloud.info(), cloud.header)
        report["consistency_checks"] = []
    except (TerrioError, OSError, ValueError):
        report = {
            "schema": JSON_SCHEMA,
            "schema_version": JSON_SCHEMA_VERSION,
            "file": {
                "name": path.name,
                "path": str(path.resolve()),
                "size_bytes": path.stat().st_size if path.is_file() else None,
            },
        }
    report["read_error"] = error
    return report


def read_reports(
    input_paths: Sequence[Path],
    assumed_crs: str | None = None,
    require_crs: bool = False,
    keep_failed: bool = False,
) -> tuple[list[dict[str, Any]], list[tuple[Path, str]]]:
    """Read each point cloud, skipping (and returning) the ones that fail instead of stopping.

    With keep_failed, the reports also include a failed_report for each failure, in input order.
    """
    reports, failures = [], []
    for index, path in enumerate(input_paths, start=1):
        print(f"[{index}/{len(input_paths)}] Reading {path} ...")
        try:
            # Checked from the header first, so a run without --crs fails fast instead of after reading every tile.
            if require_crs and not assumed_crs and not terrio.open_points(str(path)).crs:
                raise ValueError("no CRS in the file; pass --crs, e.g. --crs EPSG:3879")
            reports.append(describe_point_cloud(path))
        except (TerrioError, OSError, ValueError) as error:
            print(f"  {'Failed, marked in output' if keep_failed else 'Skipped'}: {error}")
            failures.append((path, str(error)))
            if keep_failed:
                reports.append(failed_report(path, str(error)))
    return reports, failures


def write_reports(
    input_paths: Sequence[Path],
    output_dir: Path,
    output_format: str = "txt",
    summary_path: Path | None = None,
) -> tuple[list[Path], list[tuple[Path, str]]]:
    """One report per point cloud in output_dir, named after each file; failing files are skipped.

    With summary_path, a summary of all files (failed ones included) is written there too.
    """
    outputs = []
    all_reports, failures = read_reports(input_paths, keep_failed=summary_path is not None)
    reports = [report for report in all_reports if "read_error" not in report]
    names = unique_names([Path(report["file"]["path"]) for report in reports]) if reports else []
    for report, name in zip(reports, names):
        output_path = report_output_path(output_dir, name, output_format)
        outputs.append(write_text_file(output_path, render_report(report, output_format)))
    if summary_path is not None:
        summary = summarize(all_reports)
        write_summary(summary_path, summary)
        print(f"Wrote summary {summary_path}: {summary_note(summary)}")
    return outputs, failures


def write_geojson(
    input_paths: Sequence[Path],
    output_path: Path,
    assumed_crs: str | None = None,
    summary_path: Path | None = None,
) -> tuple[Path, list[tuple[Path, str]]]:
    """One tile index for all inputs; files that cannot be read are included with read_status FAILED.

    With summary_path, the summary whose findings the features carry is written there too.
    """
    reports, failures = read_reports(input_paths, assumed_crs, require_crs=True, keep_failed=True)
    summary = summarize(reports, assumed_crs)
    collection = build_geojson(reports, assumed_crs, name=output_path.stem, summary=summary)
    written = write_text_file(output_path, render_geojson(collection))
    if summary_path is not None:
        write_summary(summary_path, summary)
        print(f"Wrote summary {summary_path}: {summary_note(summary)}")
    return written, failures


def infer_format(output: Path | None) -> str:
    suffix = output.suffix.lower() if output is not None else ""
    return {".json": "json", ".geojson": "geojson"}.get(suffix, "txt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help=(
            "LAS/LAZ files and/or folders whose .las/.laz files are all read (default: for txt and json "
            f"the first file in {DEFAULT_INPUT_DIR}, for geojson all files in it)"
        ),
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="also read .las/.laz files in subfolders of input folders",
    )
    parser.add_argument(
        "--format",
        choices=OUTPUT_FORMATS,
        help="report format (default: from the --output suffix .json or .geojson, otherwise txt)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "output file for a single txt/json report or for geojson "
            f"(default: {DEFAULT_OUTPUT_DIR}\\<input name>_info.<format>, or point_cloud_tiles.geojson)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "folder for txt/json reports, one <file name>_info.<format> per input file "
            f"(default: {DEFAULT_OUTPUT_DIR})"
        ),
    )
    parser.add_argument(
        "--crs",
        help="geojson only: CRS of point clouds that do not define one, e.g. EPSG:3879 (needed to reproject to WGS84)",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        help=(
            "summary report of all processed files with their possible errors, as .txt or .json "
            "(default for runs of several files: <geojson name>_summary.txt next to the GeoJSON, or "
            "point_cloud_summary.<format> in the report folder)"
        ),
    )
    args = parser.parse_args()
    output_format = args.format or infer_format(args.output)
    if args.crs and output_format != "geojson":
        parser.error("--crs is only used with --format geojson")
    if args.output and args.output_dir:
        parser.error("use either --output or --output-dir, not both")
    if output_format == "geojson" and args.output_dir:
        parser.error("--output-dir is for txt/json reports; use --output for the geojson file")

    try:
        if args.inputs:
            input_paths = expand_inputs(args.inputs, args.recursive)
        elif output_format == "geojson":
            input_paths = expand_inputs([DEFAULT_INPUT_DIR], args.recursive)
        else:
            input_paths = [find_default_input()]
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    several = len(input_paths) > 1
    if output_format == "geojson":
        default_name = f"{input_paths[0].stem}_info" if len(input_paths) == 1 else "point_cloud_tiles"
        output_path = args.output or DEFAULT_OUTPUT_DIR / f"{default_name}.geojson"
        summary_path = args.summary or (
            output_path.with_name(f"{output_path.stem}_summary.txt") if several else None
        )
        try:
            written, failures = write_geojson(input_paths, output_path, args.crs, summary_path)
        except ValueError as error:
            parser.error(str(error))
        read_count = len(input_paths) - len(failures)
        failed_note = f" and {len(failures)} unreadable file(s) marked read_status FAILED" if failures else ""
        print(f"Wrote {written} with {read_count} tile(s){failed_note}")
    elif args.output:
        if len(input_paths) != 1:
            parser.error(
                f"--output takes one {output_format} report but {len(input_paths)} files were found; "
                "use --output-dir for one report per file, or --format geojson for one tile index"
            )
        outputs, failures = write_reports(input_paths, args.output.parent, output_format, args.summary)
        if outputs:
            outputs[0].replace(args.output)
            print(f"Wrote {args.output}")
    else:
        output_dir = args.output_dir or DEFAULT_OUTPUT_DIR
        summary_path = args.summary or (
            output_dir / f"point_cloud_summary.{output_format}" if several else None
        )
        outputs, failures = write_reports(input_paths, output_dir, output_format, summary_path)
        for output in outputs:
            print(f"Wrote {output}")

    if failures:
        sys.stdout.flush()
        print(f"{len(failures)} of {len(input_paths)} file(s) could not be read:", file=sys.stderr)
        for path, message in failures:
            print(f"  {path}: {message}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
