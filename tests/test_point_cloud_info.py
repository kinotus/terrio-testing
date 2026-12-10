import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import terrio

from point_cloud_info import (
    JSON_SCHEMA_VERSION,
    build_geojson,
    consistency_checks,
    describe_point_cloud,
    expand_inputs,
    find_default_input,
    render_text,
    write_geojson,
    write_report,
    write_reports,
)


def write_sample(path, crs="EPSG:3879", classes=(2, 2, 6), x0=25496200.123, repeat=1):
    cloud = terrio.PointCloud.from_dict(
        {
            "x": np.tile([x0, x0 + 1.333, x0 + 2.666], repeat),
            "y": np.tile([6672700.10, 6672701.20, 6672702.30], repeat),
            "z": np.tile([10.5, 11.25, 12.0001], repeat),
            "classification": np.tile(np.array(classes, dtype=np.uint8), repeat),
            "return_number": np.tile(np.array([1, 1, 2], dtype=np.uint8), repeat),
            "number_of_returns": np.tile(np.array([1, 2, 2], dtype=np.uint8), repeat),
        },
        crs=crs,
    )
    cloud.write(str(path), scale=(0.001, 0.01, 0.0001), offset=(round(x0, -3), 6672000, 0))


def write_tile(path, x0, y0, size=500, scale=0.001, return_number=(1, 1, 1, 1)):
    """Four points in the corners of a size x size tile, without a CRS."""
    edge = size - 0.001
    cloud = terrio.PointCloud.from_dict(
        {
            "x": np.array([x0, x0 + edge, x0, x0 + edge]),
            "y": np.array([y0, y0, y0 + edge, y0 + edge]),
            "z": np.array([1.0, 2.0, 3.0, 4.0]),
            "classification": np.array([2, 2, 6, 5], dtype=np.uint8),
            "return_number": np.array(return_number, dtype=np.uint8),
            "number_of_returns": np.ones(4, dtype=np.uint8),
        },
        crs=None,
    )
    cloud.write(str(path), scale=(scale, scale, 0.001), offset=(x0, y0, 0))


class PointCloudInfoTests(unittest.TestCase):
    def test_text_report_contains_per_axis_scale_offset_and_counts(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.laz"
            write_sample(path)
            report = render_text(describe_point_cloud(path))

        self.assertIn("X: scale 0.001 (3 decimals), offset 25496000.0", report)
        self.assertIn("Y: scale 0.01 (2 decimals), offset 6672000.0", report)
        self.assertIn("Z: scale 0.0001 (4 decimals), offset 0.0", report)
        self.assertIn("Z: min 10.5000, max 12.0001, span 1.5001", report)
        self.assertIn("Horizontal EPSG : 3879", report)
        self.assertIn("Compressed     : yes (LAZ)", report)
        self.assertRegex(report, r"\n\s+2  Ground\s+2\s+66\.67 %")
        self.assertRegex(report, r"\n\s+6  Building\s+1\s+33\.33 %")
        self.assertNotIn("MISMATCH", report)

    def test_json_report_holds_the_text_report_data(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.laz"
            write_sample(path)
            output = write_report(path, Path(tmp) / "sample_info.json", "json")
            data = json.loads(output.read_text(encoding="utf-8"))
            text = render_text(describe_point_cloud(path))

        self.assertEqual(data["schema_version"], JSON_SCHEMA_VERSION)
        self.assertEqual(
            data["axes"]["z"],
            {"scale": 0.0001, "offset": 0.0, "decimals": 4, "min": 10.5, "max": 12.0001, "span": 1.5001},
        )
        self.assertEqual(data["axes"]["y"]["scale"], 0.01)
        self.assertEqual(data["crs"]["horizontal"]["epsg"], 3879)
        self.assertEqual(
            [(item["code"], item["name"], item["count"]) for item in data["classification_counts"]],
            [(2, "Ground", 2), (6, "Building", 1)],
        )
        classification = next(item for item in data["dimensions"] if item["name"] == "classification")
        self.assertEqual((classification["min"], classification["max"]), (2, 6))
        self.assertEqual({item["status"] for item in data["consistency_checks"]}, {"OK"})
        # The text report is rendered only from the JSON data, so this proves nothing is missing.
        self.assertEqual(render_text(data), text)

    def test_checks_flag_returns_beyond_header_slots(self):
        header = {
            "point_count": 3,
            "points_by_return": [2, 0, 0, 0, 0],
            "scale": [0.001] * 3,
            "offset": [0.0] * 3,
            "min": [0.0] * 3,
            "max": [1.0] * 3,
        }
        info = {"statistics": {"classification_counts": [[2, 3]], "return_counts": [[1, 2], [6, 1]]}}

        results = consistency_checks(info, header)

        self.assertIn(
            {
                "check": "points_by_return",
                "status": "MISMATCH",
                "message": "1 points have return number 6, but the header has only 5 points-by-return slots",
            },
            results,
        )

    def test_geojson_is_rfc7946_wgs84_with_shared_fields(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_sample(folder / "a.laz", classes=(2, 2, 6))
            write_sample(folder / "b.laz", classes=(2, 9, 9), x0=25496700.123)
            with contextlib.redirect_stdout(io.StringIO()):
                output, failures = write_geojson(expand_inputs([folder]), folder / "tiles.geojson")
            data = json.loads(output.read_text(encoding="utf-8"))

        self.assertNotIn("crs", data)
        first, second = data["features"]
        self.assertEqual(list(first["properties"]), list(second["properties"]))
        ring = first["geometry"]["coordinates"][0]
        self.assertEqual(ring[0], ring[-1])
        signed_area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:]))
        self.assertGreater(signed_area, 0, "RFC 7946 exterior rings are counterclockwise")
        lon, lat = terrio.transform_points([25496200.123], [6672700.1], "EPSG:3879", "EPSG:4326")
        self.assertAlmostEqual(ring[0][0], float(lon[0]), places=7)
        self.assertAlmostEqual(ring[0][1], float(lat[0]), places=7)
        self.assertTrue(24.9 < ring[0][0] < 25.0 and 60.1 < ring[0][1] < 60.2)
        lons = [point[0] for point in ring]
        lats = [point[1] for point in ring]
        self.assertEqual(first["bbox"], [min(lons), min(lats), max(lons), max(lats)])
        self.assertLess(data["bbox"][0], second["bbox"][0])

        properties = first["properties"]
        self.assertEqual((properties["file_name"], properties["crs"], properties["crs_source"]), ("a.laz", "EPSG:3879", "file"))
        self.assertEqual((properties["x_min"], properties["y_max"]), (25496200.123, 6672702.3))
        self.assertEqual((properties["x_scale"], properties["y_scale"], properties["z_scale"]), (0.001, 0.01, 0.0001))
        self.assertEqual((properties["dim_z_min"], properties["dim_z_max"]), (10.5, 12.0001))
        self.assertEqual((properties["class_2_count"], properties["class_6_count"], properties["class_9_count"]), (2, 1, 0))
        self.assertEqual(properties["class_9_percent"], 0.0)
        self.assertEqual(second["properties"]["class_9_count"], 2)
        self.assertEqual(properties["check_status"], "OK")
        self.assertAlmostEqual(properties["point_density"], 3 / (2.666 * 2.2))

    def test_geojson_crs_fallback_mixed_crs_and_missing_crs(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_sample(folder / "none.laz", crs=None)
            write_sample(folder / "tm35.laz", crs="EPSG:3067", x0=385000.123)
            without_crs = describe_point_cloud(folder / "none.laz")
            tm35 = describe_point_cloud(folder / "tm35.laz")

        mixed = build_geojson([without_crs, tm35], assumed_crs="EPSG:3879")
        self.assertNotIn("crs", mixed)
        self.assertEqual(
            [(item["properties"]["crs"], item["properties"]["crs_source"]) for item in mixed["features"]],
            [("EPSG:3879", "assumed"), ("EPSG:3067", "file")],
        )
        for feature in mixed["features"]:
            lon, lat = feature["geometry"]["coordinates"][0][0]
            self.assertTrue(24 < lon < 26 and 60 < lat < 61)
        with self.assertRaisesRegex(ValueError, "none.laz; pass --crs"):
            build_geojson([without_crs, tm35])

    def test_default_input_and_report_file(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "notes.txt").write_text("not a cloud")
            write_sample(folder / "b.LAZ")
            write_sample(folder / "a.las")
            source = find_default_input(folder)
            output = write_report(source, folder / "out" / "a_info.txt")
            text = output.read_text(encoding="utf-8")

        self.assertEqual(source.name, "a.las")
        self.assertIn("Compressed     : no", text)
        with TemporaryDirectory() as empty, self.assertRaises(FileNotFoundError):
            find_default_input(Path(empty))

    def test_folder_input_writes_one_report_per_file_and_skips_unreadable_files(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "tiles"
            (folder / "sub").mkdir(parents=True)
            write_sample(folder / "a.laz")
            write_sample(folder / "B.LAS")
            write_sample(folder / "sub" / "a.laz")
            (folder / "broken.laz").write_bytes(b"not a point cloud")
            (folder / "notes.txt").write_text("ignored")

            top_level = expand_inputs([folder])
            recursive = expand_inputs([folder], recursive=True)
            with contextlib.redirect_stdout(io.StringIO()):
                outputs, failures = write_reports(recursive, Path(tmp) / "out", "json")
            written = sorted(path.relative_to(Path(tmp) / "out").as_posix() for path in outputs)
            names = {json.loads(path.read_text(encoding="utf-8"))["file"]["name"] for path in outputs}

        self.assertEqual([path.name for path in top_level], ["a.laz", "B.LAS", "broken.laz"])
        self.assertEqual(len(recursive), 4)
        # Two files are named a.laz, so reports mirror the folder layout instead of overwriting each other.
        self.assertEqual(written, ["B_info.json", "a_info.json", "sub/a_info.json"])
        self.assertEqual(names, {"a.laz", "B.LAS"})
        self.assertEqual([path.name for path, _ in failures], ["broken.laz"])
        with TemporaryDirectory() as empty, self.assertRaisesRegex(FileNotFoundError, "No .las or .laz"):
            expand_inputs([Path(empty)])

    def test_geojson_from_folder_marks_unreadable_files_and_keeps_ids_unique(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "north").mkdir()
            write_sample(folder / "tile.laz")
            write_sample(folder / "north" / "tile.laz", x0=25496700.123)
            write_sample(folder / "no_crs.laz", crs=None)
            (folder / "broken.laz").write_bytes(b"not a point cloud")
            truncated = folder / "truncated.laz"
            write_sample(truncated, x0=25497200.123, repeat=2000)
            header = terrio.open_points(str(truncated)).header
            with truncated.open("r+b") as file:
                file.truncate(header["offset_to_point_data"] + 100)
            with contextlib.redirect_stdout(io.StringIO()):
                output, failures = write_geojson(
                    expand_inputs([folder], recursive=True), folder / "tiles.geojson"
                )
                data = json.loads(output.read_text(encoding="utf-8"))

        features = {feature["id"]: feature for feature in data["features"]}
        self.assertEqual(
            list(features), ["broken.laz", "no_crs.laz", "north/tile.laz", "tile.laz", "truncated.laz"]
        )
        self.assertEqual(
            sorted(path.name for path, _ in failures), ["broken.laz", "no_crs.laz", "truncated.laz"]
        )
        self.assertEqual(
            len({tuple(feature["properties"]) for feature in data["features"]}), 1, "all features share the fields"
        )

        ok = features["tile.laz"]["properties"]
        self.assertEqual((ok["read_status"], ok["read_error"], ok["check_status"]), ("OK", None, "OK"))

        # The header is readable but the points are not: the tile is still on the map, with header values.
        truncated_feature = features["truncated.laz"]
        props = truncated_feature["properties"]
        self.assertEqual(truncated_feature["geometry"]["type"], "Polygon")
        self.assertEqual(props["read_status"], "FAILED")
        self.assertIn("LAZ", props["read_error"])
        self.assertEqual((props["point_count"], props["crs"], props["x_min"]), (6000, "EPSG:3879", 25497200.123))
        self.assertEqual(
            (props["dim_z_max"], props["class_2_count"], props["return_1_point_count"], props["check_status"]),
            (None, None, None, None),
        )

        # No CRS to place the tile: null geometry, but the header values are kept.
        no_crs = features["no_crs.laz"]
        self.assertIsNone(no_crs["geometry"])
        self.assertIn("pass --crs", no_crs["properties"]["read_error"])
        self.assertEqual(no_crs["properties"]["point_count"], 3)

        # Not readable at all: only the file details and the error.
        broken = features["broken.laz"]
        self.assertIsNone(broken["geometry"])
        self.assertEqual(broken["properties"]["read_status"], "FAILED")
        self.assertIn("LASF", broken["properties"]["read_error"])
        self.assertEqual(broken["properties"]["file_size_bytes"], 17)
        self.assertIsNone(broken["properties"]["las_version"])

        lons = [point[0] for feature in data["features"] if feature["geometry"] for point in feature["geometry"]["coordinates"][0]]
        self.assertEqual((data["bbox"][0], data["bbox"][2]), (min(lons), max(lons)))

    def test_geojson_of_only_unreadable_files_is_still_written(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_sample(folder / "no_crs.laz", crs=None)
            with contextlib.redirect_stdout(io.StringIO()):
                output, failures = write_geojson(expand_inputs([folder]), folder / "tiles.geojson")
            data = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(len(failures), 1)
        self.assertNotIn("bbox", data)
        self.assertEqual(
            [(feature["geometry"], feature["properties"]["read_status"]) for feature in data["features"]],
            [(None, "FAILED")],
        )

    def test_summary_points_out_findings_per_file_and_for_the_dataset(self):
        x0, y0 = 25496000, 6672000
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "tiles"
            folder.mkdir()
            write_tile(folder / "t1_672496a.laz", x0, y0)
            (folder / "t1_copy.laz").write_bytes((folder / "t1_672496a.laz").read_bytes())
            write_tile(folder / "t2.laz", x0 + 500, y0)
            # No tile at x0 + 1000: a gap between t2 and t4 in the same row.
            write_tile(folder / "t4.laz", x0 + 1500, y0)
            write_tile(folder / "coarse.laz", x0, y0 + 500, scale=0.01)
            # Named after sheet 672496a, but lies on sheet 672496d.
            write_tile(folder / "wrong_672496a.laz", x0 + 500, y0 + 500)
            (folder / "broken.laz").write_bytes(b"not a point cloud")
            with contextlib.redirect_stdout(io.StringIO()):
                output, _ = write_geojson(
                    expand_inputs([folder]), Path(tmp) / "tiles.geojson", "EPSG:3879", Path(tmp) / "summary.json"
                )
            summary = json.loads((Path(tmp) / "summary.json").read_text(encoding="utf-8"))
            data = json.loads(output.read_text(encoding="utf-8"))

        def codes(findings):
            return {item["code"] for item in findings} - {"creation_date"}

        files = {entry["name"]: entry for entry in summary["files"]}
        self.assertEqual(codes(summary["dataset_findings"]), {"crs_missing", "mixed_scale", "grid_gaps"})
        dataset = {item["code"]: item["message"] for item in summary["dataset_findings"]}
        self.assertIn("all 6 readable files", dataset["crs_missing"])
        self.assertEqual(codes(files["t1_672496a.laz"]["findings"]), {"duplicate"})
        self.assertEqual(files["t1_copy.laz"]["level"], "ERROR")
        self.assertEqual(codes(files["coarse.laz"]["findings"]), {"different_scale"})
        self.assertEqual(codes(files["wrong_672496a.laz"]["findings"]), {"map_sheet"})
        self.assertIn("extent is on map sheet 672496d", files["wrong_672496a.laz"]["findings"][0]["message"])
        self.assertEqual(codes(files["t2.laz"]["findings"]), set())
        self.assertEqual(codes(files["broken.laz"]["findings"]), {"read_failed"})
        self.assertEqual(summary["tile_grid"]["tile_width"], 500)
        self.assertEqual(summary["totals"]["read_failed"], 1)

        # The GeoJSON features carry the same findings, so QGIS can style the tiles by them.
        props = {feature["id"]: feature["properties"] for feature in data["features"]}
        self.assertEqual(props["wrong_672496a.laz"]["map_sheet"], "672496d")
        self.assertEqual(props["broken.laz"]["finding_level"], "ERROR")
        self.assertIn("WARNING: the name refers to map sheet 672496a", props["wrong_672496a.laz"]["findings"])

    def test_text_summary_from_reports_lists_findings_by_file(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_tile(folder / "a.laz", 25496000, 6672000, return_number=(1, 0, 1, 1))
            write_tile(folder / "b.laz", 25496500, 6672000)
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                write_reports(expand_inputs([folder]), folder / "out", "txt", folder / "summary.txt")
            text = (folder / "summary.txt").read_text(encoding="utf-8")

        self.assertIn("Wrote summary", stdout.getvalue())
        for section in ("Dataset findings", "Findings by type", "Findings by file"):
            self.assertIn(section, text)
        self.assertIn("1 points have return number 0, which is invalid (returns start at 1)", text)
        self.assertIn("crs_missing: all 2 readable files: no CRS in the file", text)


if __name__ == "__main__":
    unittest.main()
