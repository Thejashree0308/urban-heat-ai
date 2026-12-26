"""Read saved QGIS layouts on demand without importing Qt into Streamlit."""
import base64
import json
import os
import subprocess
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile, BadZipFile

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "qgis/projects/urban_heat_final.qgz"


def project_info():
    with ZipFile(PROJECT) as archive:
        xml = archive.read(next(n for n in archive.namelist() if n.endswith(".qgs")))
    root = ElementTree.fromstring(xml)
    names = sorted(node.attrib["name"] for node in root.findall("./Layouts/Layout"))
    paths = {PROJECT, ROOT / "dashboard/services/qgis_worker.py"}
    for node in root.findall("./projectlayers/maplayer"):
        if node.findtext("provider") != "ogr":
            continue
        source = node.findtext("datasource", "").split("|", 1)[0]
        if source.lower().endswith(".gpkg") and not source.startswith(("//", chr(92))):
            path = (PROJECT.parent / source).resolve()
            if path.is_relative_to(ROOT):
                paths.update((path, Path(str(path) + "-wal")))
    return names, tuple(sorted(paths))


def layouts():
    return project_info()[0]


def revision(paths):
    stamps = []
    for path in paths:
        try:
            stat = path.stat()
            stamps.append((str(path), stat.st_mtime_ns, stat.st_size))
        except FileNotFoundError:
            stamps.append((str(path), None, None))
    return tuple(stamps)


@st.fragment(run_every=10)
def watch_project(paths, version):
    # Leave the map viewport alone unless a saved input changes.
    if revision(paths) != version:
        st.rerun()


@st.cache_data(max_entries=12, show_spinner="Rendering QGIS layoutâ€¦")
def cached_layout(name, version):
    return render_layout(name)


def render_layout(name):
    programs = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    launchers = sorted(programs.glob("QGIS 3.*/bin/python-qgis*.bat"))
    launcher = next((p for p in reversed(launchers)
                     if p.name in {"python-qgis-ltr.bat", "python-qgis.bat"}), None)
    if launcher is None:
        raise FileNotFoundError("QGIS Python launcher unavailable")
    # The Qt offscreen plugin replaces Windows glyphs with solid boxes.
    env = dict(os.environ, QT_QPA_PLATFORM="windows", URBAN_LAYOUT=name,
               PYTHONDONTWRITEBYTECODE="1",
               QGIS_CUSTOM_CONFIG_PATH=str(ROOT / "audit_reports/dashboard_qgis_profile"))
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
        env.pop(key, None)
    result = subprocess.run([str(launcher), "dashboard/services/qgis_worker.py"],
                            cwd=ROOT, env=env, capture_output=True, timeout=120,
                            creationflags=subprocess.CREATE_NO_WINDOW, check=True)
    data = next(line[10:] for line in result.stdout.splitlines() if line.startswith(b"URBAN_PNG="))
    png = base64.b64decode(data, validate=True)
    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid preview")
    points = next(line for line in result.stdout.splitlines() if line.startswith(b"URBAN_POINTS="))
    return png, json.loads(points.partition(b"=")[2])


def preview(name):
    return render_layout(name)[0]


def interactive_map(points):
    import pydeck as pdk
    from dashboard.components.maps import CARTO_LIGHT

    layer = pdk.Layer("ScatterplotLayer", data=points, get_position="position",
                      get_fill_color="colour", get_radius=7, radius_units="pixels",
                      stroked=True, line_width_min_pixels=1, pickable=True, auto_highlight=True)
    return pdk.Deck(layers=[layer], views=[pdk.View(type="MapView", controller=True)],
                    initial_view_state=pdk.ViewState(latitude=14, longitude=16, zoom=0.4),
                    map_style=CARTO_LIGHT, tooltip={"text": "{city}\n{layer}: {value}"})


def project_panel(draw, selection):
    st.subheader("Saved QGIS layers")
    st.write("Cloud snapshot of the saved project. Desktop changes require a new export.")
    layers = json.loads((ROOT / "dashboard/layout_points.json").read_text(encoding="utf8"))
    cities_tab, layout_tab = st.tabs(["Interactive cities", "Layout"])
    with cities_tab:
        draw(interactive_map(layers[selection]))
    with layout_tab:
        st.image(str(ROOT / "outputs/maps" / f"Urban_Heat_{selection}.png"), use_container_width=True)
