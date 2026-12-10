"""Build a styled QGIS project from a point cloud tile index GeoJSON made by point_cloud_info.py.

Run it with the Python that comes with QGIS, for example:

    & "C:\\Program Files\\QGIS 4.2.2\\bin\\python-qgis.bat" .\\make_qgis_project.py .\\output\\helsinki_tiles.geojson
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from qgis.core import (
    Qgis,
    QgsApplication,
    QgsCategorizedSymbolRenderer,
    QgsClassificationPrettyBreaks,
    QgsCoordinateReferenceSystem,
    QgsCoordinateTransform,
    QgsExpression,
    QgsExpressionContext,
    QgsExpressionContextUtils,
    QgsFeatureRequest,
    QgsFillSymbol,
    QgsGraduatedSymbolRenderer,
    QgsLayerTreeLayer,
    QgsLayoutExporter,
    QgsLayoutFrame,
    QgsLayoutItemAttributeTable,
    QgsLayoutItemLabel,
    QgsLayoutItemLegend,
    QgsLayoutItemMap,
    QgsLayoutItemPage,
    QgsLayoutItemPicture,
    QgsLayoutItemScaleBar,
    QgsLayoutMultiFrame,
    QgsLayoutPoint,
    QgsLayoutSize,
    QgsLayoutTable,
    QgsLayoutUtils,
    QgsLegendRenderer,
    QgsLegendStyle,
    QgsLinePatternFillSymbolLayer,
    QgsMapThemeCollection,
    QgsPalLayerSettings,
    QgsPrintLayout,
    QgsProject,
    QgsRectangle,
    QgsReferencedRectangle,
    QgsRendererCategory,
    QgsRuleBasedRenderer,
    QgsSimpleFillSymbolLayer,
    QgsSimpleLineSymbolLayer,
    QgsStyle,
    QgsTextBufferSettings,
    QgsTextFormat,
    QgsVectorLayer,
    QgsRasterLayer,
    QgsReadWriteContext,
    QgsVectorLayerSimpleLabeling,
)
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QColor, QFont
from qgis.PyQt.QtXml import QDomDocument

FONT = "Arial"
LEVELS = (
    ("ERROR", "#d7191c", "Error: unreadable, empty or duplicate file"),
    ("WARNING", "#f07c19", "Warning: possible error, check the file"),
    ("NOTICE", "#f2c80f", "Notice: unusual values, worth a look"),
    ("OK", "#1a9641", "OK: no findings"),
)
CATEGORY_COLORS = ("#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7")
HELSINKI_WMS = "https://kartta.hel.fi/ws/geoserver/avoindata/wms"
HELSINKI_WFS = "https://kartta.hel.fi/ws/geoserver/avoindata/wfs"
HELSINKI_GUIDE_MAP = "avoindata:Opaskartta_Helsinki_harmaa"
HELSINKI_SHEETS = "avoindata:Karttalehtijako_05x05_km"
HELSINKI_ATTRIBUTION = (
    "Background: City of Helsinki open data (Opaskartta_Helsinki_harmaa, Karttalehtijako_05x05_km), CC BY 4.0"
)
FINDINGS_THEME = "Findings"
FINDINGS_FILTER = '"finding_count" > 0 OR "read_status" = \'FAILED\''

# (layer name, expression, required fields, colour ramp, label decimals). Class shares sum the classes present.
GRADUATED = (
    ("Point density (points/m²)", '"point_density"', ("point_density",), "Viridis", 1),
    ("Points (millions)", '"point_count" / 1000000', ("point_count",), "Blues", 1),
    ("Ground, class 2 (%)", "class:2", (), "YlOrBr", 0),
    ("Buildings, class 6 (%)", "class:6", (), "Reds", 0),
    ("High vegetation, class 5 (%)", "class:5", (), "Greens", 0),
    ("Unclassified, class 0/1 (%)", "class:0,1", (), "Purples", 0),
    ("Highest point z (m)", '"z_max"', ("z_max",), "Magma", 0),
    ("Lowest point z (m)", '"z_min"', ("z_min",), "Blues", 1),
)
CATEGORIZED = (
    (
        "LAS format and scale",
        "'LAS ' || \"las_version\" || ', PDRF ' || \"point_data_format\" || ', scale ' || "
        "\"x_scale\" || ' / ' || \"y_scale\" || ' / ' || \"z_scale\"",
        ("las_version", "point_data_format", "x_scale", "y_scale", "z_scale"),
    ),
    ("CRS", "coalesce(\"crs\", 'none') || ' (' || coalesce(\"crs_source\", 'unknown') || ')'", ("crs", "crs_source")),
    ("Creation date", "coalesce(\"creation_date\", 'not set')", ("creation_date",)),
    ("Generating software", "coalesce(nullif(\"generating_software\", ''), 'not set')", ("generating_software",)),
)


def text_format(size: float, color: str = "#222222", bold: bool = False, buffer: bool = False) -> QgsTextFormat:
    font = QFont(FONT)
    font.setBold(bold)
    fmt = QgsTextFormat()
    fmt.setFont(font)
    fmt.setSize(size)
    fmt.setColor(QColor(color))
    if buffer:
        settings = QgsTextBufferSettings()
        settings.setEnabled(True)
        settings.setSize(0.8)
        settings.setColor(QColor(255, 255, 255, 220))
        fmt.setBuffer(settings)
    return fmt


def fill_symbol(color: str, outline: str = "#ffffff", outline_width: float = 0.3, alpha: int = 255) -> QgsFillSymbol:
    fill = QColor(color)
    fill.setAlpha(alpha)
    layer = QgsSimpleFillSymbolLayer(fill, Qt.BrushStyle.SolidPattern, QColor(outline))
    layer.setStrokeWidth(outline_width)
    return QgsFillSymbol([layer])


def outline_symbol(color: str, width: float, dashed: bool = False) -> QgsFillSymbol:
    line = QgsSimpleLineSymbolLayer(QColor(color), width)
    if dashed:
        line.setPenStyle(Qt.PenStyle.DashLine)
    symbol = QgsFillSymbol()
    symbol.changeSymbolLayer(0, line)
    return symbol


def hatched_symbol(color: str, alpha: int = 90) -> QgsFillSymbol:
    """A light fill with diagonal hatching and a strong outline, for things that need attention."""
    symbol = fill_symbol(color, outline=color, outline_width=0.6, alpha=alpha)
    hatch = QgsLinePatternFillSymbolLayer()
    hatch.setLineAngle(45)
    hatch.setDistance(2.0)
    hatch.setColor(QColor(color))
    hatch.setLineWidth(0.3)
    symbol.appendSymbolLayer(hatch)
    return symbol


def set_labels(layer: QgsVectorLayer, expression: str, size: float = 8, min_scale: float | None = None) -> None:
    settings = QgsPalLayerSettings()
    settings.fieldName = expression
    settings.isExpression = True
    settings.setFormat(text_format(size, buffer=True))
    settings.placement = Qgis.LabelPlacement.OverPoint
    settings.multilineAlign = Qgis.LabelMultiLineAlignment.Center
    if min_scale:
        settings.scaleVisibility = True
        settings.minimumScale = min_scale
    layer.setLabeling(QgsVectorLayerSimpleLabeling(settings))
    layer.setLabelsEnabled(True)


def tile_label() -> str:
    return "regexp_replace(\"file_name\", '\\\\.[^.]+$', '')"


def load_tiles(path: Path, name: str) -> QgsVectorLayer:
    layer = QgsVectorLayer(str(path), name, "ogr")
    if not layer.isValid():
        raise SystemExit(f"QGIS cannot read {path}")
    layer.setDisplayExpression('"file_name"')
    layer.setMapTipTemplate(
        "<b>[% \"file_name\" %]</b> &ndash; [% \"finding_level\" %]<br>"
        "[% format_number(\"point_count\", 0) %] points, "
        "[% format_number(\"point_density\", 1) %] points/m²<br>"
        "LAS [% \"las_version\" %], point format [% \"point_data_format\" %], "
        "CRS [% \"crs\" %] ([% \"crs_source\" %])<br>"
        "[% CASE WHEN \"findings\" <> '' THEN '<ul><li>' || replace(\"findings\", ' | ', '</li><li>') "
        "|| '</li></ul>' ELSE 'No findings' END %]"
    )
    return layer


def style_findings(layer: QgsVectorLayer) -> None:
    categories = []
    for level, color, label in LEVELS:
        symbol = hatched_symbol(color, alpha=110) if level == "ERROR" else fill_symbol(color, "#555555", 0.4, 150)
        categories.append(QgsRendererCategory(level, symbol, label))
    layer.setRenderer(QgsCategorizedSymbolRenderer('"finding_level"', categories))
    set_labels(
        layer,
        f"{tile_label()} || CASE WHEN \"finding_count\" > 0 "
        "THEN '\\n' || \"finding_count\" || ' finding' || CASE WHEN \"finding_count\" > 1 THEN 's' ELSE '' END "
        "ELSE '' END",
    )


def class_share_expression(fields: set[str], codes: str) -> str | None:
    present = [f'coalesce("class_{code}_percent", 0)' for code in codes.split(",") if f"class_{code}_percent" in fields]
    if not present:
        return None
    return f"CASE WHEN \"read_status\" = 'OK' THEN {' + '.join(present)} END"


def style_graduated(layer: QgsVectorLayer, expression: str, ramp: str, decimals: int) -> None:
    renderer = QgsGraduatedSymbolRenderer(expression)
    renderer.setSourceSymbol(fill_symbol("#999999", "#ffffff", 0.3, 235))
    method = QgsClassificationPrettyBreaks()
    method.setLabelFormat("%1 – %2")
    method.setLabelPrecision(decimals)
    method.setLabelTrimTrailingZeroes(True)
    renderer.setClassificationMethod(method)
    renderer.updateClasses(layer, 5)
    renderer.updateColorRamp(QgsStyle.defaultStyle().colorRamp(ramp))
    layer.setRenderer(renderer)
    set_labels(layer, f"format_number({expression}, {decimals})", size=7.5)


def expression_values(layer: QgsVectorLayer, expression: str) -> list[str]:
    parsed = QgsExpression(expression)
    context = QgsExpressionContext(QgsExpressionContextUtils.globalProjectLayerScopes(layer))
    values = set()
    for feature in layer.getFeatures(QgsFeatureRequest().setFilterExpression("\"read_status\" = 'OK'")):
        context.setFeature(feature)
        value = parsed.evaluate(context)
        if value is not None:
            values.add(str(value))
    return sorted(values)


def style_categorized(layer: QgsVectorLayer, expression: str) -> None:
    values = expression_values(layer, expression)
    categories = [
        QgsRendererCategory(value, fill_symbol(CATEGORY_COLORS[index % len(CATEGORY_COLORS)], "#ffffff", 0.3, 220), value)
        for index, value in enumerate(values)
    ]
    layer.setRenderer(QgsCategorizedSymbolRenderer(expression, categories))
    set_labels(layer, tile_label(), size=7)


def sheet_rules(tiles: QgsVectorLayer) -> tuple[str, str]:
    """Expressions for map sheets that have a tile, and sheets without one inside the tiles' extent."""
    tiles_id = tiles.id()
    has_tile = f"array_contains(aggregate('{tiles_id}', 'array_agg', \"map_sheet\"), \"tunnus\")"
    inside = (
        f"x(centroid($geometry)) BETWEEN aggregate('{tiles_id}', 'min', \"x_min\") "
        f"AND aggregate('{tiles_id}', 'max', \"x_max\") "
        f"AND y(centroid($geometry)) BETWEEN aggregate('{tiles_id}', 'min', \"y_min\") "
        f"AND aggregate('{tiles_id}', 'max', \"y_max\")"
    )
    return has_tile, f"NOT {has_tile} AND {inside}"


def helsinki_layers(tiles: QgsVectorLayer, fields: set[str]) -> tuple[QgsVectorLayer | None, QgsRasterLayer | None]:
    guide = QgsRasterLayer(
        f"contextualWMSLegend=0&crs=EPSG:3879&dpiMode=7&format=image/png&layers={HELSINKI_GUIDE_MAP}"
        f"&styles&url={HELSINKI_WMS}",
        "Helsinki guide map, grey",
        "wms",
    )
    if not guide.isValid():
        print(f"Warning: could not load the Helsinki guide map from {HELSINKI_WMS}", file=sys.stderr)
        guide = None

    sheets = QgsVectorLayer(
        f"pagingEnabled='true' preferCoordinatesForWfsT11='false' restrictToRequestBBOX='1' "
        f"srsname='EPSG:3879' typename='{HELSINKI_SHEETS}' url='{HELSINKI_WFS}' version='auto'",
        "Helsinki map sheets 0.5 km",
        "WFS",
    )
    if not sheets.isValid():
        print(f"Warning: could not load the Helsinki map sheets from {HELSINKI_WFS}", file=sys.stderr)
        return None, guide
    root = QgsRuleBasedRenderer.Rule(None)
    if "map_sheet" in fields:
        has_tile, missing = sheet_rules(tiles)
        root.appendChild(
            QgsRuleBasedRenderer.Rule(hatched_symbol("#7b3294", alpha=40), 0, 0, missing, "Map sheet without a file")
        )
        root.appendChild(QgsRuleBasedRenderer.Rule(outline_symbol("#555555", 0.3), 0, 0, has_tile, "Map sheet with a file"))
        root.appendChild(QgsRuleBasedRenderer.Rule(outline_symbol("#9a9a9a", 0.15, dashed=True), 0, 0, "ELSE", "Other map sheets"))
        set_labels(sheets, f"CASE WHEN {missing} THEN \"tunnus\" || '\\nno file' END", size=7.5)
    else:
        root.appendChild(QgsRuleBasedRenderer.Rule(outline_symbol("#9a9a9a", 0.15, dashed=True), 0, 0, "", "Map sheets"))
    sheets.setRenderer(QgsRuleBasedRenderer(root))
    return sheets, guide


def tiles_extent(layer: QgsVectorLayer, crs: QgsCoordinateReferenceSystem, project: QgsProject) -> QgsRectangle:
    transform = QgsCoordinateTransform(layer.crs(), crs, project)
    extent = transform.transformBoundingBox(layer.extent())
    extent.scale(1.12)
    return extent


def project_crs(layer: QgsVectorLayer) -> QgsCoordinateReferenceSystem:
    """The most common CRS of the tiles, so the map is shown in the point clouds' own system."""
    counts: dict[str, int] = {}
    for feature in layer.getFeatures():
        value = feature["crs"]
        if value:
            counts[value] = counts.get(value, 0) + 1
    crs = QgsCoordinateReferenceSystem(max(counts, key=counts.get)) if counts else QgsCoordinateReferenceSystem()
    return crs if crs.isValid() else QgsCoordinateReferenceSystem("EPSG:3857")


def add_theme(project: QgsProject, name: str, layers: list) -> None:
    record = QgsMapThemeCollection.MapThemeRecord()
    record.setLayerRecords([QgsMapThemeCollection.MapThemeLayerRecord(layer) for layer in layers if layer])
    project.mapThemeCollection().insert(name, record)


def read_summary(path: Path | None) -> tuple[list[str], list[str]]:
    """Overview lines and dataset findings of a summary written by point_cloud_info.py (.txt or .json)."""
    if not path or not path.is_file():
        return [], []
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        summary = json.loads(text)
        totals = summary["totals"]
        levels = totals["findings_by_level"]
        overview = [
            f"Files: {totals['files']} ({totals['read_ok']} read, {totals['read_failed']} failed)",
            f"Findings: {levels['ERROR']} errors, {levels['WARNING']} warnings, {levels['NOTICE']} notices",
        ]
        dataset = [f"{item['level']} {item['code']}: {item['message']}" for item in summary["dataset_findings"]]
        return overview, dataset
    lines = text.splitlines()
    overview = [line for line in lines[2 : lines.index("")] if line.split(":")[0].strip() in ("Files", "Findings", "Total points")]
    overview = [" ".join(line.split(" : ", 1)[0].split()) + ": " + line.split(" : ", 1)[1] for line in overview]
    dataset = []
    if "Dataset findings" in lines:
        start = lines.index("Dataset findings") + 2
        for line in lines[start:]:
            if not line.strip():
                break
            if line != "None.":
                dataset.append(" ".join(line.split()))
    return overview, dataset


def add_label(layout: QgsPrintLayout, text: str, x: float, y: float, width: float, height: float, fmt: QgsTextFormat) -> QgsLayoutItemLabel:
    label = QgsLayoutItemLabel(layout)
    label.setText(text)
    label.setTextFormat(fmt)
    label.attemptMove(QgsLayoutPoint(x, y, Qgis.LayoutUnit.Millimeters))
    label.attemptResize(QgsLayoutSize(width, height, Qgis.LayoutUnit.Millimeters))
    layout.addLayoutItem(label)
    return label


def new_layout(project: QgsProject, name: str) -> QgsPrintLayout:
    manager = project.layoutManager()
    existing = manager.layoutByName(name)
    if existing:
        manager.removeLayout(existing)
    layout = QgsPrintLayout(project)
    layout.initializeDefaults()
    layout.setName(name)
    layout.pageCollection().page(0).setPageSize("A3", QgsLayoutItemPage.Orientation.Landscape)
    manager.addLayout(layout)
    return layout


def add_map(layout: QgsPrintLayout, theme: str, extent: QgsRectangle, crs, x: float, y: float, width: float, height: float) -> QgsLayoutItemMap:
    item = QgsLayoutItemMap(layout)
    item.attemptMove(QgsLayoutPoint(x, y, Qgis.LayoutUnit.Millimeters))
    item.attemptResize(QgsLayoutSize(width, height, Qgis.LayoutUnit.Millimeters))
    item.setCrs(crs)
    item.zoomToExtent(extent)
    item.setFollowVisibilityPreset(True)
    item.setFollowVisibilityPresetName(theme)
    item.setFrameEnabled(True)
    item.setFrameStrokeColor(QColor("#9a9a9a"))
    layout.addLayoutItem(item)
    return item


def add_legend(layout: QgsPrintLayout, map_item: QgsLayoutItemMap, layers: list, x: float, y: float, title: str = "", hide_layer_names: bool = False, size: float = 8, compact: bool = False) -> QgsLayoutItemLegend:
    legend = QgsLayoutItemLegend(layout)
    legend.setTitle(title)
    legend.setLinkedMap(map_item)
    legend.setSyncMode(Qgis.LegendSyncMode.Manual)
    group = legend.model().rootGroup()
    group.removeAllChildren()
    for layer in layers:
        if layer:
            node = group.addLayer(layer)
            if hide_layer_names:
                QgsLegendRenderer.setNodeLegendStyle(node, QgsLegendStyle.Style.Hidden)
    for style in (QgsLegendStyle.Style.SymbolLabel, QgsLegendStyle.Style.Subgroup, QgsLegendStyle.Style.Title):
        legend.rstyle(style).setTextFormat(text_format(size, bold=style != QgsLegendStyle.Style.SymbolLabel))
    legend.setSymbolWidth(4 if compact else 6)
    legend.setSymbolHeight(3 if compact else 4)
    if compact:
        legend.setBoxSpace(0)
        legend.rstyle(QgsLegendStyle.Style.Symbol).setMargin(QgsLegendStyle.Side.Top, 1)
        legend.rstyle(QgsLegendStyle.Style.SymbolLabel).setMargin(QgsLegendStyle.Side.Left, 1.5)
    legend.setFrameEnabled(False)
    legend.setBackgroundEnabled(False)
    legend.attemptMove(QgsLayoutPoint(x, y, Qgis.LayoutUnit.Millimeters))
    layout.addLayoutItem(legend)
    legend.adjustBoxSize()
    return legend


def legend_height(layout: QgsPrintLayout, legend: QgsLayoutItemLegend) -> float:
    """Legend height in mm; the item itself only knows its size after it has been painted."""
    renderer = QgsLegendRenderer(legend.model(), legend.legendSettings())
    return renderer.minimumSize(QgsLayoutUtils.createRenderContextForLayout(layout, None)).height()


def set_table_columns(table: QgsLayoutItemAttributeTable, specs) -> None:
    """Set (expression, heading, width) columns through the table XML.

    Calling setColumns() with QgsLayoutTableColumn objects from Python corrupts the heap in QGIS 4.2,
    so the columns that setVectorLayer() created are rewritten in XML and read back in C++.
    """
    document = QDomDocument()
    context = QgsReadWriteContext()
    root = document.createElement("root")
    document.appendChild(root)
    table.writeXml(root, document, context)
    element = root.firstChildElement()
    display = element.firstChildElement("displayColumns")
    columns = display.elementsByTagName("column")
    elements = [columns.item(index).toElement() for index in range(columns.count())]
    if len(elements) < len(specs):
        raise SystemExit("The tile layer has too few fields for the findings table")
    for column, (expression, heading, width) in zip(elements, specs):
        column.setAttribute("attribute", expression)
        column.setAttribute("heading", heading)
        column.setAttribute("width", str(width))
    for column in elements[len(specs) :]:
        display.removeChild(column)
    table.readXml(element, document, context)


def findings_layout(project, tiles, sheets, title, overview, dataset_findings, extent, crs, attribution) -> QgsPrintLayout:
    layout = new_layout(project, "Findings overview")
    add_label(layout, title, 10, 8, 300, 10, text_format(20, bold=True))
    add_label(layout, "   ·   ".join(overview), 10, 19, 300, 6, text_format(10, "#555555"))
    map_item = add_map(layout, FINDINGS_THEME, extent, crs, 10, 28, 255, 245)

    scale_bar = QgsLayoutItemScaleBar(layout)
    scale_bar.setStyle("Single Box")
    scale_bar.setLinkedMap(map_item)
    scale_bar.applyDefaultSize()
    scale_bar.attemptMove(QgsLayoutPoint(12, 262, Qgis.LayoutUnit.Millimeters))
    layout.addLayoutItem(scale_bar)
    north = QgsLayoutItemPicture(layout)
    north.setPicturePath(":/images/north_arrows/layout_default_north_arrow.svg")
    north.setLinkedMap(map_item)
    north.attemptMove(QgsLayoutPoint(253, 31, Qgis.LayoutUnit.Millimeters))
    north.attemptResize(QgsLayoutSize(9, 13, Qgis.LayoutUnit.Millimeters))
    layout.addLayoutItem(north)
    add_label(layout, attribution, 10, 275, 255, 12, text_format(7, "#666666"))

    legend = add_legend(layout, map_item, [tiles, sheets], 272, 28, "Legend")
    legend_bottom = 28 + legend_height(layout, legend) + 4
    add_label(layout, "Dataset findings", 272, legend_bottom, 138, 6, text_format(10, bold=True))
    dataset_text = "\n".join(dataset_findings) or "None."
    dataset_height = 5 + 4.2 * sum(1 + len(line) // 95 for line in dataset_text.splitlines())
    add_label(layout, dataset_text, 272, legend_bottom + 6, 138, dataset_height, text_format(7.5))
    table_top = legend_bottom + 8 + dataset_height
    add_label(layout, "Files with findings", 272, table_top, 138, 6, text_format(10, bold=True))

    table = QgsLayoutItemAttributeTable.create(layout)
    layout.addMultiFrame(table)
    table.setVectorLayer(tiles)
    table.setDisplayOnlyVisibleFeatures(False)
    table.setFilterFeatures(True)
    table.setFeatureFilter(FINDINGS_FILTER)
    table.setMaximumNumberOfFeatures(10000)
    set_table_columns(
        table,
        (
            (tile_label(), "File", 26),
            ('"finding_level"', "Level", 16),
            ("replace(\"findings\", ' | ', '\\n')", "Findings", 90),
        ),
    )
    table.setWrapBehavior(QgsLayoutTable.WrapBehavior.WrapText)
    table.setHeaderTextFormat(text_format(7.5, bold=True))
    table.setContentTextFormat(text_format(7))
    table.setEmptyTableBehavior(QgsLayoutTable.EmptyTableMode.ShowMessage)
    table.setEmptyTableMessage("No file has findings.")
    table.setResizeMode(QgsLayoutMultiFrame.ResizeMode.ExtendToNextPage)
    frame = QgsLayoutFrame(layout, table)
    frame.attemptMove(QgsLayoutPoint(272, table_top + 7, Qgis.LayoutUnit.Millimeters))
    frame.attemptResize(QgsLayoutSize(138, max(30, 287 - table_top - 7), Qgis.LayoutUnit.Millimeters))
    table.addFrame(frame)
    return layout


def parameters_layout(project, parameter_layers, title, extent, crs, attribution) -> QgsPrintLayout:
    """Small multiples: one map and legend per tile parameter, all with the same extent."""
    layout = new_layout(project, "Tile parameters")
    add_label(layout, title, 10, 8, 400, 10, text_format(20, bold=True))
    columns, rows = 4, 2
    gap = 5
    cell_width = (400 - gap * (columns - 1)) / columns
    cell_height = (297 - 25 - 14 - gap * (rows - 1)) / rows
    map_width = cell_width * 0.62
    map_height = cell_height - 8
    for index, layer in enumerate(parameter_layers[: columns * rows]):
        x = 10 + (index % columns) * (cell_width + gap)
        y = 24 + (index // columns) * (cell_height + gap)
        add_label(layout, layer.name(), x, y, cell_width, 6, text_format(10, bold=True))
        map_item = add_map(layout, layer.name(), extent, crs, x, y + 7, map_width, map_height)
        add_legend(layout, map_item, [layer], x + map_width + 1, y + 7, hide_layer_names=True, size=7, compact=True)
    add_label(layout, attribution, 10, 284, 400, 8, text_format(7, "#666666"))
    return layout


def export_preview(layout: QgsPrintLayout, path: Path) -> None:
    settings = QgsLayoutExporter.ImageExportSettings()
    settings.dpi = 110
    result = QgsLayoutExporter(layout).exportToImage(str(path), settings)
    if result != QgsLayoutExporter.ExportResult.Success:
        print(f"Warning: could not export {path}", file=sys.stderr)
    else:
        print(f"Wrote {path}")


def build_project(geojson: Path, output: Path, summary_path: Path | None, title: str, helsinki: bool, preview: bool) -> None:
    project = QgsProject.instance()
    project.clear()
    project.setFilePathStorage(Qgis.FilePathType.Relative)
    project.setTitle(title)

    tiles = load_tiles(geojson, "Tiles by finding level")
    fields = set(tiles.fields().names())
    missing = {"finding_level", "finding_count", "findings"} - fields
    if missing:
        raise SystemExit(
            f"{geojson} has no {', '.join(sorted(missing))} fields; export it again with point_cloud_info.py"
        )
    crs = project_crs(tiles)
    project.setCrs(crs)
    style_findings(tiles)

    parameter_layers = []
    for name, expression, required, ramp, decimals in GRADUATED:
        if expression.startswith("class:"):
            expression = class_share_expression(fields, expression.removeprefix("class:"))
        if not expression or not set(required) <= fields:
            continue
        layer = load_tiles(geojson, name)
        style_graduated(layer, expression, ramp, decimals)
        parameter_layers.append(layer)
    for name, expression, required in CATEGORIZED:
        if not set(required) <= fields:
            continue
        layer = load_tiles(geojson, name)
        style_categorized(layer, expression)
        parameter_layers.append(layer)

    sheets = guide = None
    if helsinki:
        sheets, guide = helsinki_layers(tiles, fields)
    background = [layer for layer in (sheets, guide) if layer]

    root = project.layerTreeRoot()
    findings_group = root.addGroup("Findings")
    parameters_group = root.addGroup("Tile parameters (one at a time)")
    for layer in (tiles, *parameter_layers):
        project.addMapLayer(layer, False)
    node = findings_group.addLayer(tiles)
    node.setCustomProperty("showFeatureCount", True)
    for layer in parameter_layers:
        parameters_group.addLayer(layer).setItemVisibilityChecked(False)
    parameters_group.setIsMutuallyExclusive(True, -1)
    parameters_group.setExpanded(False)
    if background:
        background_group = root.addGroup("Helsinki open data")
        for layer in background:
            project.addMapLayer(layer, False)
            background_group.addLayer(layer)

    add_theme(project, FINDINGS_THEME, [tiles, *background])
    for layer in parameter_layers:
        add_theme(project, layer.name(), [layer, *background])

    extent = tiles_extent(tiles, crs, project)
    project.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(extent, crs))

    overview, dataset_findings = read_summary(summary_path)
    attribution = f"Tiles: {geojson.name}, made with point_cloud_info.py (terrio)."
    if background:
        attribution += " " + HELSINKI_ATTRIBUTION
    findings = findings_layout(project, tiles, sheets, title, overview, dataset_findings, extent, crs, attribution)
    parameters = parameters_layout(project, parameter_layers, f"{title}: tile parameters", extent, crs, attribution)

    output.parent.mkdir(parents=True, exist_ok=True)
    if not project.write(str(output)):
        raise SystemExit(f"Could not write {output}: {project.error()}")
    print(f"Wrote {output}")
    if preview:
        export_preview(findings, output.with_name(f"{output.stem}_findings.png"))
        export_preview(parameters, output.with_name(f"{output.stem}_parameters.png"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "geojson",
        nargs="?",
        type=Path,
        default=Path("output") / "point_cloud_tiles.geojson",
        help="tile index from point_cloud_info.py --format geojson (default: output\\point_cloud_tiles.geojson)",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        help="summary .txt or .json from point_cloud_info.py (default: <geojson name>_summary.txt if it exists)",
    )
    parser.add_argument("--output", type=Path, help="project file (default: <geojson name>.qgz next to the GeoJSON)")
    parser.add_argument("--title", help="map title (default: Point cloud findings: <geojson name>)")
    parser.add_argument(
        "--no-helsinki",
        action="store_true",
        help="leave out the City of Helsinki guide map and map sheet layers (e.g. offline or outside Helsinki)",
    )
    parser.add_argument("--preview", action="store_true", help="also export both print layouts as PNG images")
    args = parser.parse_args()

    geojson = args.geojson.resolve()
    if not geojson.is_file():
        parser.error(f"GeoJSON not found: {geojson}")
    summary = args.summary or geojson.with_name(f"{geojson.stem}_summary.txt")
    output = (args.output or geojson.with_suffix(".qgz")).resolve()
    title = args.title or f"Point cloud findings: {geojson.stem}"

    # A temporary profile keeps QGIS from writing its style database into the working folder.
    with tempfile.TemporaryDirectory() as profile:
        app = QgsApplication([], False, profile)
        app.initQgis()
        try:
            build_project(geojson, output, summary, title, not args.no_helsinki, args.preview)
        finally:
            QgsProject.instance().clear()
            app.exitQgis()


if __name__ == "__main__":
    main()
