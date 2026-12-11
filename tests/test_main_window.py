import re
import time

import cv2
import numpy as np
import pytest
from fake_backend import FakeBackend
from PyQt5.QtCore import QEvent, QPointF, QSettings, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtWidgets import QApplication, QFileDialog, QGroupBox, QInputDialog, QMenu, QMessageBox, QShortcut

from gui_segesferoides import main_window as main_window_module
from gui_segesferoides import model_update
from gui_segesferoides.config import BackendSpec
from gui_segesferoides.image_canvas import (
    TOOL_ANALYZE,
    TOOL_BRUSH,
    TOOL_DELETE,
    TOOL_EDIT_MEASURE,
    TOOL_ERASER,
    TOOL_LASSO,
    TOOL_LASSO_REMOVE,
    TOOL_MEASURE,
    TOOL_RECLASS,
    TOOL_REFINE,
    TOOL_ZONE,
)
from gui_segesferoides.main_window import MainWindow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def wait_idle(qapp, window, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        qapp.processEvents()
        if not window.busy and (window.worker is None or not window.worker.isRunning()):
            break
        time.sleep(0.01)
    qapp.processEvents()
    assert not window.busy, "el backend no respondió a tiempo"


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path / "qs"))
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: errors.append(a[2])))
    monkeypatch.setattr(main_window_module, "create_backend", FakeBackend)
    errors.clear()
    w = MainWindow([BackendSpec("fake")],
                   calibration_path=str(tmp_path / "calibration.json"),
                   postprocess_path=str(tmp_path / "postprocess.json"),
                   stats_path=str(tmp_path / "dataset_stats.json"))
    wait_idle(qapp, w)
    yield w
    w.dirty = False
    w.close()


errors = []


@pytest.fixture
def image_path(tmp_path):
    p = tmp_path / "cel_1.png"
    cv2.imwrite(str(p), np.full((300, 400, 3), 90, np.uint8))
    return str(p)


def test_window_takes_classes_and_magnifications_from_backend(window):
    assert window.palette == {1: (0, 255, 0), 2: (255, 255, 0), 5: (0, 255, 255)}
    assert [window.combo_class.itemData(i) for i in range(window.combo_class.count())] == [1, 2, 5]
    assert [window.combo_magnification.itemText(i) for i in range(window.combo_magnification.count())] == ["4x", "10x"]
    assert window.combo_model.count() == 2 and not window.model_loaded
    assert not window.predict_button.isEnabled()  # sin modelo cargado


def test_predict_needs_model_then_fills_mask_and_marks_origin(qapp, window, image_path):
    window.open_image(image_path)
    wait_idle(qapp, window)
    window._load_model("a")
    wait_idle(qapp, window)
    assert window.model_loaded and window.predict_button.isEnabled()

    window._on_predict_clicked()
    wait_idle(qapp, window)
    assert window.mask.shape == (300, 400) and set(np.unique(window.mask)) == {0, 2}
    assert window.origin == "modelo" and window.dirty

    window.canvas.tool = "reclass"  # el combo apunta a la clase 1
    window._on_object_clicked(200, 150)
    assert set(np.unique(window.mask)) == {0, 1}
    window.canvas.tool = "delete"
    window._on_object_clicked(200, 150)
    assert not window.mask.any()
    window._undo()
    window._undo()
    assert set(np.unique(window.mask)) == {0, 2}  # vuelve a lo que predijo el backend


def test_zone_prediction_only_touches_zone(qapp, window, image_path):
    window.open_image(image_path)
    window._load_model("a")
    wait_idle(qapp, window)
    window.radio_zone.setChecked(True)
    window.canvas.selection = (10.0, 20.0, 80.0, 60.0)
    window._on_predict_clicked()
    wait_idle(qapp, window)
    ys, xs = np.nonzero(window.mask)
    assert xs.min() >= 10 and xs.max() < 90 and ys.min() >= 20 and ys.max() < 80


def test_lasso_zone_prediction_only_touches_inside_the_lasso(qapp, window, image_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
    window.open_image(image_path)
    window._load_model("a")
    wait_idle(qapp, window)
    window.mask[:] = 0
    window.mask[20:80, 10:90] = 3                      # lo que había: dentro y fuera del lazo
    window.radio_zone_lasso.setChecked(True)
    assert window.canvas.tool == "zone_lasso"
    window._on_predict_clicked()                       # sin lazo todavía: no predice
    assert window.undo_stack.undo(window.mask) is None
    triangle = np.array([[10.0, 20.0], [90.0, 20.0], [10.0, 80.0]])
    window.canvas.lasso_finished.emit(triangle)
    assert window.canvas.zone_polygon is not None
    window.dirty = False
    window._on_predict_clicked()
    wait_idle(qapp, window)
    outside = np.zeros(window.mask.shape, bool)
    outside[20:80, 10:90] = True
    inside = np.zeros_like(outside)
    cv2.fillPoly(inside.view(np.uint8), [np.round(triangle).astype(np.int32)], 1)
    assert (window.mask[outside & ~inside] == 3).all()   # el resto del bbox queda como estaba
    assert not (window.mask[inside] == 3).all()          # y adentro se pisó con la predicción


def test_leaving_lasso_zone_mode_drops_the_zone(qapp, window, image_path):
    window.open_image(image_path)
    window.radio_zone_lasso.setChecked(True)
    window.canvas.lasso_finished.emit(np.array([[10.0, 20.0], [90.0, 20.0], [10.0, 80.0]]))
    window.radio_full.setChecked(True)
    assert window.canvas.zone_polygon is None and window.canvas.tool != "zone_lasso"


def test_save_writes_id_mask(qapp, window, image_path, tmp_path):
    window.open_image(image_path)
    window._load_model("b")
    wait_idle(qapp, window)
    window._on_predict_clicked()
    wait_idle(qapp, window)
    out = str(tmp_path / "cel_1_Taggeada.png")
    window.save_to(out)
    saved = cv2.imread(out, cv2.IMREAD_UNCHANGED)
    assert saved.ndim == 2 and (saved == window.mask).all()
    assert not (tmp_path / "cel_1_Taggeada.origin.json").exists()
    assert not window.dirty


def test_failed_model_load_keeps_window_usable(qapp, window, image_path):
    window.open_image(image_path)
    window._load_model("a")
    wait_idle(qapp, window)
    window._load_model("malo")
    wait_idle(qapp, window)
    assert errors and "no existe" in errors[-1]
    assert not window.busy


def _window_with_two_particles(window, image_path):
    window.open_image(image_path)
    window.mask[20:60, 20:60] = 2
    window.mask[30:40, 30:40] = 0       # hueco
    window.mask[100:140, 100:140] = 1
    window.canvas.tool = "analyze"
    window.canvas.mask = window.mask


def test_analyze_selects_toggles_and_switches(window, image_path):
    _window_with_two_particles(window, image_path)
    window._on_object_clicked(25, 25)
    assert window.particle is not None and window.particle_dialog.isVisible()
    assert window.particle_dialog.label_area.text() == "1500 px²"
    assert window.particle_dialog.combo_class.currentData() == 2 and window.canvas.highlight
    window._on_object_clicked(120, 120)           # otra partícula: actualiza el popup
    assert window.particle_dialog.combo_class.currentData() == 1
    assert window.particle_dialog.label_area.text() == "1600 px²"
    window._on_object_clicked(120, 120)           # mismo objeto: deselecciona
    assert window.particle is None and not window.canvas.highlight
    assert not window.particle_dialog.isVisible()


def test_analyze_actions_change_only_selected_particle(window, image_path, monkeypatch):
    _window_with_two_particles(window, image_path)
    window._on_object_clicked(25, 25)
    window.particle_dialog.combo_class.setCurrentIndex(window.particle_dialog.combo_class.findData(5))
    window.particle_dialog.class_changed.emit(5)
    assert set(np.unique(window.mask[20:60, 20:60])) == {0, 5} and window.dirty
    assert np.all(window.mask[100:140, 100:140] == 1)

    window.particle_dialog.fill_button.click()
    assert np.all(window.mask[20:60, 20:60] == 5)
    assert window.particle_dialog.label_area.text() == "1600 px²"

    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    window.particle_dialog.delete_button.click()
    assert window.particle is not None and window.mask[25, 25] == 5   # canceló
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    window.particle_dialog.delete_button.click()
    assert not window.mask[20:60, 20:60].any() and np.all(window.mask[100:140, 100:140] == 1)
    assert window.particle is None and not window.particle_dialog.isVisible()
    window._undo()
    assert np.all(window.mask[20:60, 20:60] == 5)


def test_closing_dialog_deselects(window, image_path):
    _window_with_two_particles(window, image_path)
    window._on_object_clicked(25, 25)
    window.particle_dialog.close_button.click()
    assert window.particle is None and not window.canvas.highlight


def test_export_results_writes_csv_and_id_png(qapp, window, image_path, tmp_path):
    import csv

    window.open_image(image_path)
    window._load_model("b")
    wait_idle(qapp, window)
    window.mask[:] = 0
    window.mask[10:20, 10:20] = 1
    window.mask[30:40, 30:50] = 5
    window.mask[60:70, 60:70] = 5
    assert window.export_button.isEnabled()
    out = str(tmp_path / "res.csv")
    window.export_results(out)
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert [(r["class_id"], r["class_name"], r["area_px"]) for r in rows] == [
        ("1", "chicas", "100"), ("5", "raras", "200"), ("5", "raras", "100")]
    assert rows[0]["backend"] == "fake" and rows[0]["circularity"]
    ids = cv2.imread(str(tmp_path / "cel_1-Mask.png"), cv2.IMREAD_UNCHANGED)
    assert ids.ndim == 2 and set(np.unique(ids)) == {0, 1, 5}


def test_magnification_taken_from_file_name(qapp, window, image_path, tmp_path):
    import shutil

    def opened(name):
        p = tmp_path / name
        shutil.copy(image_path, p)
        window.combo_magnification.setCurrentIndex(0)
        window.open_image(str(p))
        return window.combo_magnification.currentText()

    assert opened("prueba_10X.png") == "10x"
    assert opened("prueba-10x.png") == "10x"
    assert opened("prueba_4x_b.png") == "4x"
    assert opened("prueba_8x.png") == "4x"       # no está en el combo: no toca nada
    assert opened("prueba_210x.png") == "4x"     # 210x no es 10x


def test_mask_filename_matches_what_training_expects(qapp, window, image_path, tmp_path):
    import shutil

    for name, expected in [("nombreimg_10x.png", "nombreimg-Mask.png"),
                           ("nombreimg-4X.png", "nombreimg-Mask.png"),
                           ("20 - 4d 3T3.tiff", "20 - 4d 3T3-Mask.png"),
                           ("a_10x_b.png", "a_10x_b-Mask.png")]:
        p = tmp_path / name
        shutil.copy(image_path, p)
        window.image_path = str(p)
        assert window._mask_filename() == expected


def _set_reference(window):
    """Estadística del dataset de la GUI, solo a 4x: la clase 2 con 4 métricas y la 1 solo con n."""
    window.dataset_stats.set({"version": 1, "updated": "hoy", "n_images": 3, "stats": {
        "4x": {"2": {"n": 10, "area": {"mean": 1500, "p5": 1000, "p95": 2000},
                     "perimeter": {"mean": 160, "p5": 120, "p95": 200},
                     "circularity": {"mean": 0.9, "p5": 0.8, "p95": 0.95}},
               "1": {"n": 30}}}})


def test_analyze_shows_reference_bars_when_the_dataset_has_stats(window, image_path):
    _set_reference(window)
    _window_with_two_particles(window, image_path)
    window.combo_magnification.setCurrentText("4x")
    window._on_object_clicked(25, 25)              # clase 2, área 1500: dentro de [1000, 2000]
    dialog = window.particle_dialog
    assert dialog.bars["area"].isVisibleTo(dialog) and dialog.bars["area"].inside
    assert dialog.bars["circularity"].isVisibleTo(dialog)
    assert not dialog.bars["equivalent_diameter"].isVisibleTo(dialog)   # la estadística no la trae
    assert dialog._counts == [("chicas", 30), ("grandes", 10)]
    window._on_object_clicked(120, 120)            # clase 1: solo trae n, sin métricas
    assert not any(b.isVisibleTo(dialog) for b in dialog.bars.values())
    window.combo_magnification.setCurrentText("10x")   # sin estadística a 10x: nada que mostrar
    window._on_object_clicked(25, 25)
    assert not any(b.isVisibleTo(dialog) for b in dialog.bars.values())


def test_calibration_changes_displayed_units_and_persists(window, image_path, tmp_path):
    _window_with_two_particles(window, image_path)
    window.combo_magnification.setCurrentText("4x")
    window._on_object_clicked(25, 25)
    assert window.particle_dialog.label_area.text() == "1500 px²"
    window.calibration.set("4x", 2, "µm")          # 1 px = 2 µm
    window.calibration.display_unit = "mm"
    window.calibration.save()
    window._refresh_particle()
    assert window.particle_dialog.label_area.text() == "0.006000 mm²"
    window.combo_magnification.setCurrentText("10x")   # sin calibrar: píxeles
    window._refresh_particle()
    assert window.particle_dialog.label_area.text() == "1500 px²"
    from gui_segesferoides.calibration import Calibration
    again = Calibration(str(tmp_path / "calibration.json"))
    assert again.entries == {"4x": (2.0, "µm")} and again.display_unit == "mm"
    assert again.um_per_px("4x") == 2.0


def test_calibration_dialog_edits_calibration(qapp, tmp_path):
    from gui_segesferoides.calibration import Calibration
    from gui_segesferoides.calibration_dialog import CalibrationDialog
    cal = Calibration(str(tmp_path / "c.json"))
    d = CalibrationDialog(cal)
    spin, unit = d.rows["10x"]
    spin.setValue(1)
    unit.setCurrentText("mm")
    d.combo_display.setCurrentText("µm")
    d._accept()
    assert cal.um_per_px("10x") == 1000 and cal.um_per_px("4x") is None
    assert cal.scale("10x").factor == 1000 and cal.scale("4x").unit == "px"


def test_export_attaches_reference_stats_only_when_enabled(qapp, window, image_path, tmp_path):
    import csv

    _set_reference(window)
    window.open_image(image_path)
    window.combo_magnification.setCurrentText("4x")
    window.mask[:] = 0
    window.mask[10:50, 10:50] = 2          # área 1600, dentro de [1000, 2000]
    window.mask[100:110, 100:110] = 5      # el modelo no tiene estadística de esta clase
    off, on = str(tmp_path / "off.csv"), str(tmp_path / "on.csv")
    window.export_results(off)
    assert "ref_n" not in csv.DictReader(open(off, encoding="utf-8")).fieldnames
    window.calibration.csv_stats = True
    window.export_results(on)
    rows = list(csv.DictReader(open(on, encoding="utf-8")))
    assert (rows[0]["ref_n"], rows[0]["ref_area_p5"], rows[0]["ref_area_p95"],
            rows[0]["ref_area_in_range"]) == ("10", "1000", "2000", "yes")
    assert rows[0]["ref_diameter_p5"] == ""          # la estadística no la trae
    # el perímetro de un cuadrado de 40 px es 156: dentro de [120, 200]
    assert (rows[0]["perimeter_px"], rows[0]["ref_perimeter_p5"], rows[0]["ref_perimeter_mean"],
            rows[0]["ref_perimeter_p95"], rows[0]["ref_perimeter_in_range"]) == (
        "156.00", "120", "160", "200", "yes")
    assert rows[1]["ref_perimeter_p5"] == "" and rows[1]["ref_perimeter_in_range"] == ""
    fields = csv.DictReader(open(on, encoding="utf-8")).fieldnames
    assert [f for f in fields if f.startswith("ref_perimeter")] == [
        "ref_perimeter_p5", "ref_perimeter_mean", "ref_perimeter_p95", "ref_perimeter_in_range"]
    assert rows[1]["ref_n"] == "" and rows[1]["ref_area_in_range"] == ""


def test_csv_stats_option_persists(qapp, tmp_path):
    from gui_segesferoides.calibration import Calibration
    from gui_segesferoides.calibration_dialog import CalibrationDialog
    cal = Calibration(str(tmp_path / "c.json"))
    d = CalibrationDialog(cal)
    d.check_csv_stats.setChecked(True)
    d._accept()
    cal.save()
    assert Calibration(str(tmp_path / "c.json")).csv_stats is True


TEST_STATS = {"version": 1, "updated": "hoy", "n_images": 3, "stats": {
    mag: {"2": {"n": 10, "diameter": {"mean": 20.0, "p5": 10.0, "p95": 30.0}}} for mag in ("4x", "10x")}}
TEST_RULES = {"rules": [{"name": "regla de prueba", "enabled": True, "class": 2, "action": "delete",
                         "conditions": [{"metric": "diameter", "op": "gt", "value": "c2.p5"}]}],
              "fill_holes": []}


def _predict_and_spy(qapp, window, image_path, rules=TEST_RULES):
    """Predice con el backend falso (círculo de clase 2 en el centro) y las reglas dadas
    (por defecto una que lo descarta, así hay un objeto descartado en el centro)."""
    window.dataset_stats.set(TEST_STATS)
    window.postprocess_store.set(rules)
    sent = []
    original = window.backend.predict

    def spy(image_path, magnification, bbox=None):
        sent.append({"image": image_path, "magnification": magnification, "bbox": bbox})
        return original(image_path, magnification, bbox)

    window.backend.predict = spy
    window.open_image(image_path)
    window._load_model("a")
    wait_idle(qapp, window)
    window.radio_full.setChecked(True)
    window._on_predict_clicked()
    wait_idle(qapp, window)
    return sent


def test_predict_shows_discarded_contours_only_when_checked(qapp, window, image_path):
    sent = _predict_and_spy(qapp, window, image_path)
    assert len(sent) == 1                                                    # el backend da la máscara cruda
    assert window.discarded is not None and window.discarded[150, 200] == 2  # el círculo central
    assert not window.mask.any()                                             # y ya no está en la máscara
    assert window.canvas.discarded == []                                     # checkbox apagado
    window.check_discarded.setChecked(True)
    assert len(window.canvas.discarded) == 1
    window.check_discarded.setChecked(False)
    assert window.canvas.discarded == []


def test_hovering_a_discarded_object_says_why(qapp, window, image_path):
    _predict_and_spy(qapp, window, image_path)
    text = window._discarded_text_at(200, 150)           # adentro del círculo descartado
    assert "regla de prueba" in text and "Diámetro equivalente = 15" in text and "> 10.0 px" in text
    assert "[c2.p5]" in text and "Clase 2" in text
    assert f"estadística de {window.combo_magnification.currentText()}" in text
    assert window._discarded_text_at(2, 2) is None       # fuera de lo descartado


def test_discarded_reasons_follow_a_zone_prediction(qapp, window, image_path):
    window.dataset_stats.set(TEST_STATS)
    window.postprocess_store.set(TEST_RULES)
    window.open_image(image_path)
    window._load_model("a")
    wait_idle(qapp, window)
    window.radio_zone.setChecked(True)
    window.canvas.selection = (10.0, 20.0, 80.0, 60.0)
    window._on_predict_clicked()
    wait_idle(qapp, window)
    (reason,) = window.discarded_reasons
    assert 10 <= reason["x"] < 90 and 20 <= reason["y"] < 80                  # coords de la imagen
    assert "regla de prueba" in window._discarded_text_at(reason["x"], reason["y"])
    assert window._discarded_text_at(2, 2) is None


def test_rules_without_stats_are_skipped_and_reported(qapp, window, image_path):
    _predict_and_spy(qapp, window, image_path)
    window.dataset_stats.data = None
    window._on_predict_clicked()
    wait_idle(qapp, window)
    assert window.mask.any() and "Sin estadística" in window.status_label.text()


def test_user_rules_are_saved_and_applied(qapp, window, image_path, tmp_path):
    from gui_segesferoides.postprocess_store import PostprocessStore
    rules = {"rules": [{"name": "mía", "enabled": True, "class": 2, "action": "keep",
                        "conditions": [{"metric": "area", "op": "gt", "value": 10}]}], "fill_holes": []}
    _predict_and_spy(qapp, window, image_path, rules)
    assert PostprocessStore(str(tmp_path / "postprocess.json")).get() == rules
    assert window.mask.any() and not window.discarded.any()


def test_postprocess_can_be_turned_off_to_see_the_raw_mask(qapp, window, image_path):
    window.check_postprocess.setChecked(False)
    _predict_and_spy(qapp, window, image_path)
    assert window.mask.any() and window.discarded is None


def test_postprocess_button_does_not_depend_on_the_backend(qapp, window):
    assert window.postprocess_button.isEnabled()


def test_postprocess_dialog_edits_rules(qapp):
    from gui_segesferoides.postprocess_dialog import PostprocessDialog
    base = {"rules": [{"name": "a", "enabled": True, "class": "any", "action": "delete",
                       "conditions": [{"metric": "diameter", "op": "lt", "value": "c1.p5"}]},
                      {"name": "b", "enabled": False, "class": 1, "action": "reclass", "to": 2,
                       "conditions": [{"metric": "area", "op": "gt", "value": 500}]}],
            "fill_holes": [2]}
    d = PostprocessDialog(base, base, [(1, "chicas"), (2, "grandes")])
    assert d.config() == base                       # abrir y aceptar no cambia nada
    d.list.setCurrentRow(1)
    d.table.cellWidget(0, 2).setEditText("750")
    d.combo_to.setCurrentIndex(d.combo_to.findData(1))
    d.list.item(1).setCheckState(Qt.Checked)
    d._move(-1)                                     # b pasa a ser la primera
    d.check_holes[2].setChecked(False)
    cfg = d.config()
    assert [r["name"] for r in cfg["rules"]] == ["b", "a"]
    assert cfg["rules"][0]["conditions"][0]["value"] == 750.0 and cfg["rules"][0]["to"] == 1
    assert cfg["rules"][0]["enabled"] is True and cfg["fill_holes"] == []


# ---------- Panel lateral: grupos, herramientas y modo de predicción ----------

def _group_title(widget):
    """Título del QGroupBox que contiene a `widget`, o None si está fuera de los grupos."""
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QGroupBox):
            return parent.title()
        parent = parent.parentWidget()
    return None


def test_side_panel_has_one_group_per_function(window):
    titles = sorted(g.title() for g in window.findChildren(QGroupBox))
    assert titles == ["Análisis", "Edición", "Predicción", "Vista"]


def test_each_control_lives_in_its_function_group(window):
    expected = {
        "Predicción": [window.radio_full, window.radio_zone, window.combo_magnification,
                       window.predict_button, window.postprocess_button, window.check_discarded],
        "Edición": [window.tool_buttons[t] for t in (TOOL_BRUSH, TOOL_ERASER, TOOL_DELETE, TOOL_RECLASS)]
                   + [window.combo_class, window.slider_brush, window.slider_eraser],
        "Análisis": [window.tool_buttons[TOOL_ANALYZE], window.calibrate_button],
        "Vista": [window.check_show_mask, window.slider_alpha],
    }
    for title, widgets in expected.items():
        for w in widgets:
            assert _group_title(w) == title, f"{w} debería estar en «{title}»"
    # archivo, historial, modelo y zoom no pertenecen a ningún grupo
    for w in (window.accept_button, window.export_button, window.undo_button, window.redo_button,
              window.combo_backend, window.combo_model, window.label_zoom):
        assert _group_title(w) is None


def test_window_starts_in_full_image_mode_with_the_brush(window):
    assert window.radio_full.isChecked() and not window.radio_zone.isChecked()
    assert window.canvas.tool == TOOL_BRUSH and window.tool_buttons[TOOL_BRUSH].isChecked()
    assert window.zone_hint.isHidden()


@pytest.mark.parametrize("tool, class_row, brush_row, eraser_row", [
    (TOOL_BRUSH, True, True, False),
    (TOOL_ERASER, False, False, True),
    (TOOL_DELETE, False, False, False),
    (TOOL_RECLASS, True, False, False),
    (TOOL_ANALYZE, False, False, False),
])
def test_each_tool_shows_only_its_own_options(window, tool, class_row, brush_row, eraser_row):
    window.tool_buttons[tool].setChecked(True)
    assert window.canvas.tool == tool
    assert (not window.row_class.isHidden()) == class_row
    assert (not window.row_brush.isHidden()) == brush_row
    assert (not window.row_eraser.isHidden()) == eraser_row


def test_tools_are_exclusive_across_groups(window):
    """Pincel (Edición) y Analizar (Análisis) están en grupos distintos pero comparten selección."""
    window.tool_buttons[TOOL_ANALYZE].setChecked(True)
    assert window.canvas.tool == TOOL_ANALYZE
    assert not window.tool_buttons[TOOL_BRUSH].isChecked()
    window.tool_buttons[TOOL_ERASER].setChecked(True)
    assert window.canvas.tool == TOOL_ERASER
    assert not window.tool_buttons[TOOL_ANALYZE].isChecked()


def test_zone_mode_activates_the_zone_tool_and_full_image_releases_it(window):
    window.radio_zone.setChecked(True)
    assert window.canvas.tool == TOOL_ZONE and not window.zone_hint.isHidden()
    for hidden in (window.row_class, window.row_brush, window.row_eraser):
        assert hidden.isHidden()            # la herramienta Zona no tiene opciones de edición
    window.radio_full.setChecked(True)
    assert window.canvas.tool == TOOL_BRUSH and window.zone_hint.isHidden()


def test_zone_tool_has_no_button_of_its_own(window):
    assert window.tool_buttons[TOOL_ZONE].parentWidget() is not None
    assert window.tool_buttons[TOOL_ZONE].isHidden()      # oculto aunque la ventana se muestre
    window.show()
    assert not window.tool_buttons[TOOL_ZONE].isVisible()
    window.hide()
    assert _group_title(window.tool_buttons[TOOL_ZONE]) is None


def test_z_shortcut_selects_zone_mode(window):
    z = [sc for sc in window.findChildren(QShortcut) if sc.key().toString() == "Z"]
    assert len(z) == 1
    z[0].activated.emit()
    assert window.radio_zone.isChecked() and window.canvas.tool == TOOL_ZONE


def test_leaving_the_zone_tool_clears_the_drawn_selection(window):
    window.radio_zone.setChecked(True)
    window.canvas.selection = (10.0, 20.0, 80.0, 60.0)
    window.tool_buttons[TOOL_BRUSH].setChecked(True)
    assert window.canvas.selection is None


def test_predict_in_zone_mode_without_a_drawn_zone_asks_for_it(qapp, window, image_path, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: shown.append(a[2])))
    window.open_image(image_path)
    window._load_model("a")
    wait_idle(qapp, window)
    window.radio_zone.setChecked(True)
    window._on_predict_clicked()
    assert shown and "rectángulo" in shown[0]
    assert window.canvas.tool == TOOL_ZONE and window.radio_zone.isChecked()
    assert not window.busy and not np.any(window.mask)    # no llegó a predecir


# ---------- Tooltip de descartados en el canvas ----------

def _move_mouse(canvas, x=50, y=50):
    canvas.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, QPointF(x, y), Qt.NoButton,
                                      Qt.NoButton, Qt.NoModifier))


def test_canvas_asks_for_hover_text_only_while_discards_are_shown(qapp, window, image_path):
    calls = []
    window.canvas.hover_text = lambda ix, iy: calls.append((ix, iy)) or None
    _predict_and_spy(qapp, window, image_path)
    _move_mouse(window.canvas)
    assert calls == []                                    # checkbox apagado: sin contornos rojos
    window.check_discarded.setChecked(True)
    _move_mouse(window.canvas)
    assert len(calls) == 1 and all(isinstance(v, int) for v in calls[0])
    window.check_discarded.setChecked(False)
    _move_mouse(window.canvas)
    assert len(calls) == 1


def test_hover_text_is_connected_to_the_window_lookup(window):
    assert window.canvas.hover_text == window._discarded_text_at


def test_discarded_text_without_reason_from_the_backend_says_so(qapp, window, image_path):
    _predict_and_spy(qapp, window, image_path)
    window.discarded_texts.clear()                        # objeto sin motivo registrado
    assert "no informó el motivo" in window._discarded_text_at(200, 150)


def test_discarded_text_mentions_a_reclassification_before_the_delete(qapp, window, image_path):
    _predict_and_spy(qapp, window, image_path)
    reason = {**window.discarded_reasons[0], "class": 1, "as_class": 2}
    text = window._discarded_text(reason)
    assert "reclasificado antes como 2" in text and "Clase 1" in text


def test_opening_an_image_shows_its_name_in_a_label_on_the_canvas(qapp, window, image_path):
    assert window.canvas.name_label.isHidden()
    window.open_image(image_path)
    assert not window.canvas.name_label.isHidden()
    assert window.canvas.name_label.text() == "cel_1.png"          # solo el nombre, no la ruta
    assert not np.any(window.mask)                                 # y no toca la máscara


def test_particle_popup_is_wide_and_its_range_bars_stretch(qapp, window):
    from PyQt5.QtWidgets import QSizePolicy

    from gui_segesferoides.particle_dialog import ParticleDialog, RangeBar
    d = ParticleDialog([(1, "células sueltas")])
    assert d.minimumWidth() >= 600
    bar = d.bars["area"]
    assert bar.minimumWidth() >= 240
    assert bar.sizePolicy().horizontalPolicy() == QSizePolicy.Expanding
    narrow = RangeBar()
    narrow.set_data(15, 10, 20, 15, "10 – 20")
    lo, hi = narrow._scale()
    assert (20 - 10) / (hi - lo) >= 0.5          # el intervalo ocupa más de la mitad de la barra


# ---------- CSV en la unidad de calibración ----------

def _export_csv(qapp, window, image_path, tmp_path, name="u.csv"):
    import csv
    window.open_image(image_path)
    window.combo_magnification.setCurrentText("4x")
    window.mask[:] = 0
    window.mask[10:50, 10:50] = 2          # cuadrado de 40 px: área 1600, perímetro 156
    out = str(tmp_path / name)
    window.export_results(out)
    reader = csv.DictReader(open(out, encoding="utf-8"))
    return reader.fieldnames, list(reader)


def test_csv_without_calibration_is_in_pixels_and_says_so(qapp, window, image_path, tmp_path):
    fields, rows = _export_csv(qapp, window, image_path, tmp_path)
    assert {"area_px", "perimeter_px", "equivalent_diameter_px"} <= set(fields)
    r = rows[0]
    assert (r["unit"], r["magnification"], r["area_px"], r["perimeter_px"]) == ("px", "4x", "1600", "156.00")
    assert r["um_per_px_4x"] == "" and r["um_per_px_10x"] == ""      # sin calibrar


def test_csv_measures_use_the_display_unit_chosen_in_calibration(qapp, window, image_path, tmp_path):
    window.calibration.set("4x", 2.0, "µm")                          # 1 px = 2 µm
    window.calibration.display_unit = "mm"
    fields, rows = _export_csv(qapp, window, image_path, tmp_path)
    assert {"area_mm2", "perimeter_mm", "equivalent_diameter_mm"} <= set(fields)
    assert not {"area_px", "perimeter_px", "equivalent_diameter_px"} & set(fields)
    r = rows[0]
    assert r["unit"] == "mm"
    assert float(r["area_mm2"]) == pytest.approx(1600 * 0.002 ** 2)   # px² -> mm²
    assert float(r["perimeter_mm"]) == pytest.approx(156 * 0.002)
    assert float(r["equivalent_diameter_mm"]) == pytest.approx(2 * (1600 / np.pi) ** 0.5 * 0.002, rel=1e-4)
    assert "e" not in r["area_mm2"].lower()                          # nunca notación científica
    assert (r["bbox_x"], r["bbox_w"]) == ("10", "40")                # posiciones: siguen en píxeles


def test_csv_always_carries_both_calibrations_in_um_per_px(qapp, window, image_path, tmp_path):
    window.calibration.set("4x", 2.0, "µm")
    window.calibration.set("10x", 0.5, "mm")                         # 1 px = 0.5 mm = 500 µm
    window.calibration.display_unit = "nm"                           # la unidad de las medidas no cambia las columnas
    _fields, rows = _export_csv(qapp, window, image_path, tmp_path)
    assert (rows[0]["um_per_px_4x"], rows[0]["um_per_px_10x"]) == ("2", "500")
    assert rows[0]["unit"] == "nm" and float(rows[0]["perimeter_nm"]) == pytest.approx(156 * 2000)


def test_csv_is_in_pixels_when_that_magnification_has_no_calibration(qapp, window, image_path, tmp_path):
    window.calibration.set("10x", 1.0, "µm")                         # solo 10x calibrado; se exporta 4x
    window.calibration.display_unit = "µm"
    fields, rows = _export_csv(qapp, window, image_path, tmp_path)
    assert "area_px" in fields and rows[0]["unit"] == "px"
    assert rows[0]["um_per_px_10x"] == "1" and rows[0]["um_per_px_4x"] == ""


def test_csv_reference_columns_follow_the_same_unit(qapp, window, image_path, tmp_path):
    import csv
    window.calibration.set("4x", 2.0, "µm")
    window.calibration.display_unit = "µm"
    window.calibration.csv_stats = True
    _set_reference(window)
    window.open_image(image_path)
    window.combo_magnification.setCurrentText("4x")
    window.mask[:] = 0
    window.mask[10:50, 10:50] = 2
    out = str(tmp_path / "ref.csv")
    window.export_results(out)
    r = list(csv.DictReader(open(out, encoding="utf-8")))[0]
    assert float(r["ref_area_p5"]) == pytest.approx(1000 * 4)         # px² -> µm² (x2²)
    assert float(r["ref_perimeter_p95"]) == pytest.approx(200 * 2)    # px -> µm
    assert r["ref_area_in_range"] == "yes" and r["ref_perimeter_in_range"] == "yes"


def test_scale_bar_follows_magnification_and_calibration(qapp, window, image_path):
    window.calibration.set("4x", 2.0, "µm")
    window.calibration.display_unit = "µm"
    window.open_image(image_path)
    window.combo_magnification.setCurrentText("10x")      # sin calibrar: en píxeles
    assert window.canvas.scale.unit == "px"
    window.combo_magnification.setCurrentText("4x")
    assert window.canvas.scale.unit == "µm"
    n, text = window.canvas.scale_bar()
    assert text == f"{n} px = {n * 2:,} µm"
    window.calibration.display_unit = "mm"
    window._update_scale()                                # lo que hace el diálogo de calibración al aceptar
    assert window.canvas.scale.unit == "mm"
    assert window.canvas.scale_bar()[1].endswith("mm")


# ---------- Una sola cosa activa a la vez: zona o herramienta ----------

EDIT_AND_ANALYSIS = [TOOL_BRUSH, TOOL_ERASER, TOOL_DELETE, TOOL_RECLASS, TOOL_ANALYZE]


def _checked_tools(window):
    return [t for t, b in window.tool_buttons.items() if b.isChecked()]


def test_zone_mode_leaves_every_edit_and_analysis_tool_unchecked(window):
    for tool in EDIT_AND_ANALYSIS:
        window.tool_buttons[tool].setChecked(True)
        window.radio_zone.setChecked(True)
        assert _checked_tools(window) == [TOOL_ZONE]               # ninguna de edición ni análisis
        assert window.canvas.tool == TOOL_ZONE and window.radio_zone.isChecked()


@pytest.mark.parametrize("tool", EDIT_AND_ANALYSIS)
def test_choosing_a_tool_releases_the_zone_mode(window, tool):
    window.radio_zone.setChecked(True)
    window.tool_buttons[tool].setChecked(True)
    assert window.canvas.tool == tool
    assert not window.radio_zone.isChecked() and window.radio_full.isChecked()
    assert window.zone_hint.isHidden()
    assert _checked_tools(window) == [tool]


def test_the_zone_and_a_tool_are_never_checked_together(window):
    """El caso de la captura: «Zona seleccionada» junto con «Analizar objeto»."""
    window.radio_zone.setChecked(True)
    window.tool_buttons[TOOL_ANALYZE].setChecked(True)
    assert not (window.radio_zone.isChecked() and window.tool_buttons[TOOL_ANALYZE].isChecked())
    window.radio_zone.setChecked(True)                       # y para volver a la zona hay que elegirla
    assert not window.tool_buttons[TOOL_ANALYZE].isChecked() and window.canvas.tool == TOOL_ZONE


def test_cannot_paint_while_the_zone_is_selected(qapp, window, image_path):
    window.open_image(image_path)
    window.radio_zone.setChecked(True)
    canvas = window.canvas
    canvas.mousePressEvent(QMouseEvent(QEvent.MouseButtonPress, QPointF(50, 50), Qt.LeftButton,
                                       Qt.LeftButton, Qt.NoModifier))
    canvas.mouseReleaseEvent(QMouseEvent(QEvent.MouseButtonRelease, QPointF(50, 50), Qt.LeftButton,
                                         Qt.LeftButton, Qt.NoModifier))
    assert not np.any(window.mask)                           # no pintó nada: arrastrar dibuja una zona


def test_painting_works_again_after_choosing_the_brush(qapp, window, image_path):
    window.open_image(image_path)
    window.radio_zone.setChecked(True)
    window.tool_buttons[TOOL_BRUSH].setChecked(True)
    window.combo_class.setCurrentIndex(0)
    canvas = window.canvas
    canvas.mousePressEvent(QMouseEvent(QEvent.MouseButtonPress, QPointF(50, 50), Qt.LeftButton,
                                       Qt.LeftButton, Qt.NoModifier))
    canvas.mouseReleaseEvent(QMouseEvent(QEvent.MouseButtonRelease, QPointF(50, 50), Qt.LeftButton,
                                         Qt.LeftButton, Qt.NoModifier))
    assert np.any(window.mask)


def test_predicting_after_leaving_the_zone_mode_covers_the_whole_image(qapp, window, image_path,
                                                                       monkeypatch):
    # si la zona siguiera activa, predecir sin rectángulo abriría este aviso: que no cuelgue el test
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
    sent = _predict_and_spy_after(qapp, window, image_path)
    assert sent[0]["bbox"] is None


def _predict_and_spy_after(qapp, window, image_path):
    """Modo zona -> elige el pincel -> predice: lo que se manda es la imagen completa."""
    sent = []
    original = window.backend.predict

    def spy(image_path, magnification, bbox=None):
        sent.append({"image": image_path, "magnification": magnification, "bbox": bbox})
        return original(image_path, magnification, bbox)

    window.backend.predict = spy
    window.open_image(image_path)
    window._load_model("a")
    wait_idle(qapp, window)
    window.radio_zone.setChecked(True)
    window.canvas.selection = (10.0, 20.0, 80.0, 60.0)
    window.tool_buttons[TOOL_BRUSH].setChecked(True)         # suelta la zona (y su rectángulo)
    window._on_predict_clicked()
    wait_idle(qapp, window)
    return sent


# ---------- Resaltado del grupo activo y nombre de la herramienta de análisis ----------

from gui_segesferoides.particle_dialog import SELECTED  # noqa: E402


def _framed_groups(window):
    """Títulos de los grupos del panel enmarcados con el color de selección."""
    return [title for title, g in window.group_boxes.items() if SELECTED.name() in g.styleSheet()]


@pytest.mark.parametrize("tool, group", [
    (TOOL_ZONE, "Predicción"), (TOOL_BRUSH, "Edición"), (TOOL_ERASER, "Edición"),
    (TOOL_DELETE, "Edición"), (TOOL_RECLASS, "Edición"), (TOOL_ANALYZE, "Análisis"),
])
def test_the_group_of_the_active_tool_is_framed(window, tool, group):
    if tool == TOOL_ZONE:
        window.radio_zone.setChecked(True)
    else:
        window.tool_buttons[tool].setChecked(True)
    assert window.active_group == group
    assert _framed_groups(window) == [group]                 # uno solo a la vez; Vista nunca


def test_the_frame_moves_with_the_selection(window):
    assert _framed_groups(window) == ["Edición"]             # al abrir: pincel
    window.radio_zone.setChecked(True)
    assert _framed_groups(window) == ["Predicción"]
    window.tool_buttons[TOOL_ANALYZE].setChecked(True)
    assert _framed_groups(window) == ["Análisis"]
    window.radio_full.setChecked(True)                       # «imagen completa» deja el pincel activo
    assert _framed_groups(window) == ["Análisis"]            # (no cambia la herramienta)


def test_framing_a_group_does_not_change_its_size(window):
    """El borde mide lo mismo con y sin resaltado: el panel no se mueve al cambiar de herramienta."""
    window.show()
    for group in window.group_boxes.values():
        window._style_group(group, active=False)
        plain = group.sizeHint()
        window._style_group(group, active=True)
        assert group.sizeHint() == plain
    window.hide()


def test_vista_group_is_never_framed(window):
    for tool in (TOOL_BRUSH, TOOL_ANALYZE, TOOL_DELETE):
        window.tool_buttons[tool].setChecked(True)
        assert "Vista" not in _framed_groups(window)


def test_analysis_tool_is_called_analizar_objeto(window):
    assert window.tool_buttons[TOOL_ANALYZE].text() == "Analizar objeto (A)"


# ---------- Medir distancia / Editar medida ----------

from gui_segesferoides.measures import MEASURE_COLORS, Measure  # noqa: E402

RED_RGB, GREEN_RGB, BLUE_RGB = (255, 0, 0), (0, 200, 0), (0, 90, 255)


def _drag_measure(window, start, end):
    c = window.canvas
    for kind, pos in ((QEvent.MouseButtonPress, start), (QEvent.MouseMove, end),
                      (QEvent.MouseButtonRelease, end)):
        button = Qt.NoButton if kind == QEvent.MouseMove else Qt.LeftButton
        event = QMouseEvent(kind, QPointF(*pos), button, button, Qt.NoModifier)
        {QEvent.MouseButtonPress: c.mousePressEvent, QEvent.MouseMove: c.mouseMoveEvent,
         QEvent.MouseButtonRelease: c.mouseReleaseEvent}[kind](event)


def _pick(menu, text):
    """La acción `text` del menú o de sus submenús."""
    for action in menu.actions():
        if action.text() == text:
            return action
        if action.menu() is not None:
            found = _pick(action.menu(), text)
            if found is not None:
                return found
    return None


def _choose_in_menu(monkeypatch, text):
    """Hace que el menú de la medida «elija» `text` (None = lo cierra sin elegir)."""
    monkeypatch.setattr(QMenu, "exec_", lambda self, *a: _pick(self, text) if text else None)


@pytest.fixture
def measured(qapp, window, image_path):
    window.open_image(image_path)
    window.tool_buttons[TOOL_MEASURE].setChecked(True)
    _drag_measure(window, (20, 40), (80, 40))
    window.tool_buttons[TOOL_EDIT_MEASURE].setChecked(True)
    return window


def test_measure_tools_live_in_analysis_with_the_color_combo_to_the_right(window):
    assert _group_title(window.tool_buttons[TOOL_MEASURE]) == "Análisis"
    assert _group_title(window.tool_buttons[TOOL_EDIT_MEASURE]) == "Análisis"
    assert window.tool_buttons[TOOL_MEASURE].text() == "Medir distancia"
    assert window.tool_buttons[TOOL_EDIT_MEASURE].text() == "Editar medida"
    # el combo de color comparte fila con «Medir distancia» y queda a su derecha
    assert window.combo_measure_color.parentWidget() is window.tool_buttons[TOOL_MEASURE].parentWidget()
    layout = window.combo_measure_color.parentWidget().layout()
    assert layout.indexOf(window.combo_measure_color) > layout.indexOf(window.tool_buttons[TOOL_MEASURE])


def test_color_combo_offers_the_palette_and_sets_the_next_measure_color(window):
    names = [window.combo_measure_color.itemText(i) for i in range(window.combo_measure_color.count())]
    assert names == [name for name, _rgb in MEASURE_COLORS]
    assert window.canvas.measure_color == window.combo_measure_color.itemData(0)
    window.combo_measure_color.setCurrentIndex(names.index("Azul"))
    assert window.canvas.measure_color == BLUE_RGB
    assert not window.combo_measure_color.itemIcon(0).isNull()      # cada color con su cuadradito


def test_each_measure_takes_the_color_selected_when_it_was_drawn(qapp, window, image_path):
    window.open_image(image_path)
    window.tool_buttons[TOOL_MEASURE].setChecked(True)
    _drag_measure(window, (10, 10), (60, 10))
    window.combo_measure_color.setCurrentIndex(1)                   # Verde
    _drag_measure(window, (10, 30), (60, 30))
    assert [m.color for m in window.canvas.measures] == [RED_RGB, GREEN_RGB]


@pytest.mark.parametrize("tool", [TOOL_MEASURE, TOOL_EDIT_MEASURE])
def test_measure_tools_are_exclusive_with_the_zone_and_frame_analysis(window, tool):
    window.radio_zone.setChecked(True)
    window.tool_buttons[tool].setChecked(True)
    assert window.canvas.tool == tool and not window.radio_zone.isChecked()
    assert _checked_tools(window) == [tool] and _framed_groups(window) == ["Análisis"]


def test_edit_menu_offers_delete_change_color_and_move(qapp, measured, monkeypatch):
    seen = []

    def fake_exec(menu, *_):
        seen.append(([a.text() for a in menu.actions()],
                     [a.text() for a in _pick(menu, "Cambiar color").menu().actions()]))
        return None

    monkeypatch.setattr(QMenu, "exec_", fake_exec)
    _drag_measure(measured, (50, 41), (50, 41))                        # un click sobre la medida
    options, colors = seen[0]
    assert options == ["Eliminar", "Cambiar color", "Mover"]
    assert colors == [name for name, _rgb in MEASURE_COLORS]


def test_edit_menu_delete(qapp, measured, monkeypatch):
    _choose_in_menu(monkeypatch, "Eliminar")
    _drag_measure(measured, (50, 41), (50, 41))
    assert measured.canvas.measures == []


def test_edit_menu_change_color_only_changes_that_measure(qapp, measured, monkeypatch):
    measured.tool_buttons[TOOL_MEASURE].setChecked(True)
    measured.combo_measure_color.setCurrentIndex(1)                     # una segunda medida, verde
    _drag_measure(measured, (20, 80), (80, 80))
    measured.tool_buttons[TOOL_EDIT_MEASURE].setChecked(True)
    first = measured.canvas.measures[0]
    _choose_in_menu(monkeypatch, "Azul")
    _drag_measure(measured, (50, 41), (50, 41))                         # la primera (roja)
    assert [m.color for m in measured.canvas.measures] == [BLUE_RGB, GREEN_RGB]
    assert (measured.canvas.measures[0].p1, measured.canvas.measures[0].p2) == (first.p1, first.p2)


def test_edit_menu_move_keeps_length_and_color(qapp, measured, monkeypatch):
    before = measured.canvas.measures[0]
    _choose_in_menu(monkeypatch, "Mover")
    _drag_measure(measured, (50, 41), (50, 41))
    assert measured.canvas.cursor().shape() == Qt.SizeAllCursor        # lista para moverse
    zoom = measured.canvas.zoom                                         # (la vista no está a escala 1:1)
    _drag_measure(measured, (50, 41), (70, 61))                         # +20 px de pantalla en x e y
    after = measured.canvas.measures[0]
    assert after.p1 == pytest.approx((before.p1[0] + 20 / zoom, before.p1[1] + 20 / zoom))
    assert after.p2 == pytest.approx((before.p2[0] + 20 / zoom, before.p2[1] + 20 / zoom))
    assert after.length == pytest.approx(before.length) and after.color == before.color
    assert after.p2[1] == after.p1[1]                                   # sigue horizontal


def test_closing_the_menu_without_choosing_changes_nothing(qapp, measured, monkeypatch):
    before = list(measured.canvas.measures)
    _choose_in_menu(monkeypatch, None)
    _drag_measure(measured, (50, 41), (50, 41))
    assert measured.canvas.measures == before and measured.canvas.selected_measure is None


def test_measures_do_not_touch_the_mask_or_mark_the_work_as_modified(qapp, window, image_path):
    window.open_image(image_path)
    mask_before = window.mask.copy()
    window.tool_buttons[TOOL_MEASURE].setChecked(True)
    _drag_measure(window, (20, 40), (80, 40))
    assert len(window.canvas.measures) == 1
    assert np.array_equal(window.mask, mask_before) and not window.dirty


def test_opening_another_image_clears_the_measures(qapp, window, image_path, tmp_path):
    window.open_image(image_path)
    window.tool_buttons[TOOL_MEASURE].setChecked(True)
    _drag_measure(window, (20, 40), (80, 40))
    other = tmp_path / "otra.png"
    cv2.imwrite(str(other), np.full((100, 100, 3), 50, np.uint8))
    window.dirty = False
    window.open_image(str(other))
    assert window.canvas.measures == []


# ---------- Guardar imagen ----------

@pytest.fixture
def colorful(qapp, window, tmp_path):
    """Imagen 200x300 de un color vivo, abierta en la ventana."""
    p = tmp_path / "color_4x.png"
    bgr = np.zeros((200, 300, 3), np.uint8)
    bgr[:] = (20, 60, 200)                                            # BGR: rojizo/naranja
    cv2.imwrite(str(p), bgr)
    window.open_image(str(p))
    return window


def test_save_controls_are_in_vista_and_offer_the_formats_and_channels(window):
    assert _group_title(window.save_image_button) == "Vista"
    assert _group_title(window.combo_save_format) == "Vista"
    assert _group_title(window.combo_save_channels) == "Vista"
    assert window.save_image_button.text() == "Guardar imagen"
    formats = [window.combo_save_format.itemText(i) for i in range(window.combo_save_format.count())]
    assert formats == ["PNG", "JPEG", "TIFF", "BMP"]
    channels = [window.combo_save_channels.itemText(i) for i in range(window.combo_save_channels.count())]
    assert channels == ["Color", "Escala de grises"]
    # el formato está a la derecha del botón, en la misma fila
    layout = window.combo_save_format.parentWidget().layout()
    assert window.combo_save_format.parentWidget() is window.save_image_button.parentWidget()
    assert layout.indexOf(window.combo_save_format) > layout.indexOf(window.save_image_button)


def test_save_image_button_needs_an_image(qapp, window, image_path):
    assert not window.save_image_button.isEnabled()
    window.open_image(image_path)
    assert window.save_image_button.isEnabled()


@pytest.mark.parametrize("ext", [".png", ".jpg", ".tif", ".bmp"])
def test_save_image_writes_each_format_at_native_resolution(colorful, tmp_path, ext):
    path = str(tmp_path / f"salida{ext}")
    assert colorful.save_image(path)
    saved = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    assert saved is not None and saved.shape == (200, 300, 3)           # misma resolución, 3 canales


def test_save_in_color_keeps_the_image_and_draws_the_measures(colorful, tmp_path):
    colorful.canvas.measures.append(Measure((20.0, 100.0), (280.0, 100.0), BLUE_RGB))   # coords de imagen
    path = str(tmp_path / "c.png")
    colorful.save_image(path)
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    assert tuple(rgb[10, 10]) == (200, 60, 20)                          # la imagen, sin tocar (en RGB)
    assert tuple(rgb[100, 150]) == BLUE_RGB                              # la medida, con su color


def test_save_in_grayscale_turns_the_image_gray_but_keeps_the_measure_colors(colorful, tmp_path):
    colorful.canvas.measures.append(Measure((20.0, 100.0), (280.0, 100.0), RED_RGB))
    colorful.combo_save_channels.setCurrentIndex(1)                     # Escala de grises
    path = str(tmp_path / "g.png")
    colorful.save_image(path)
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    assert rgb[10, 10, 0] == rgb[10, 10, 1] == rgb[10, 10, 2]           # fondo en grises
    assert tuple(rgb[100, 150]) == RED_RGB                               # la línea sigue roja


def test_save_in_grayscale_without_measures_is_all_gray(colorful, tmp_path):
    colorful.combo_save_channels.setCurrentIndex(1)
    path = str(tmp_path / "g2.png")
    colorful.save_image(path)
    img = cv2.imread(path)
    assert np.all(img[..., 0] == img[..., 1]) and np.all(img[..., 1] == img[..., 2])


def _saved_rgb(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def _paint_class(window, class_id=2, box=(50, 150, 50, 150)):
    y0, y1, x0, x1 = box
    window.mask[y0:y1, x0:x1] = class_id


def test_save_image_includes_the_mask_as_shown_on_screen(colorful, tmp_path):
    _paint_class(colorful)
    colorful.slider_alpha.setValue(100)                                 # máscara opaca: color exacto de la clase
    path = str(tmp_path / "conmask.png")
    colorful.save_image(path)
    rgb = _saved_rgb(path)
    assert tuple(rgb[100, 100]) == tuple(colorful.palette[2])           # adentro de la máscara: el color de la clase
    assert tuple(rgb[10, 10]) == (200, 60, 20)                          # afuera: la imagen intacta


def test_save_image_blends_the_mask_with_the_chosen_transparency(colorful, tmp_path):
    _paint_class(colorful)
    colorful.slider_alpha.setValue(50)
    path = str(tmp_path / "mitad.png")
    colorful.save_image(path)
    got = _saved_rgb(path)[100, 100].astype(int)
    expected = np.round(0.5 * np.array((200, 60, 20)) + 0.5 * np.array(colorful.palette[2])).astype(int)
    assert np.all(np.abs(got - expected) <= 1)                          # mitad imagen, mitad clase


def test_save_image_with_zero_transparency_slider_keeps_the_image(colorful, tmp_path):
    _paint_class(colorful)
    colorful.slider_alpha.setValue(0)
    path = str(tmp_path / "alfa0.png")
    colorful.save_image(path)
    assert tuple(_saved_rgb(path)[100, 100]) == (200, 60, 20)


def test_save_image_follows_the_ver_mascara_checkbox(colorful, tmp_path):
    _paint_class(colorful)
    colorful.slider_alpha.setValue(100)
    colorful.check_show_mask.setChecked(False)                          # «Ver máscara» apagado: se guarda sin ella
    path = str(tmp_path / "sinmask.png")
    colorful.save_image(path)
    assert tuple(_saved_rgb(path)[100, 100]) == (200, 60, 20)
    colorful.check_show_mask.setChecked(True)
    colorful.save_image(path)
    assert tuple(_saved_rgb(path)[100, 100]) == tuple(colorful.palette[2])


def test_save_image_in_grayscale_keeps_the_mask_color_over_a_gray_image(colorful, tmp_path):
    _paint_class(colorful)
    colorful.slider_alpha.setValue(100)
    colorful.combo_save_channels.setCurrentIndex(1)                     # Escala de grises
    path = str(tmp_path / "gris.png")
    colorful.save_image(path)
    rgb = _saved_rgb(path)
    assert tuple(rgb[100, 100]) == tuple(colorful.palette[2])           # la máscara conserva su color
    assert rgb[10, 10, 0] == rgb[10, 10, 1] == rgb[10, 10, 2]           # y el fondo está en grises


def test_save_image_draws_the_measures_over_the_mask(colorful, tmp_path):
    _paint_class(colorful)
    colorful.slider_alpha.setValue(100)
    colorful.canvas.measures.append(Measure((20.0, 100.0), (280.0, 100.0), BLUE_RGB))
    path = str(tmp_path / "ambas.png")
    colorful.save_image(path)
    rgb = _saved_rgb(path)
    assert tuple(rgb[100, 100]) == BLUE_RGB                             # la medida, encima de la máscara
    assert tuple(rgb[70, 100]) == tuple(colorful.palette[2])            # y la máscara, alrededor


def test_saved_image_matches_what_the_canvas_shows(colorful, tmp_path):
    """La mezcla de la máscara es la misma que en pantalla (ver viewport.blend_mask)."""
    from gui_segesferoides import viewport
    _paint_class(colorful, 2)
    _paint_class(colorful, 1, box=(120, 180, 160, 260))
    colorful.slider_alpha.setValue(40)
    path = str(tmp_path / "igual.png")
    colorful.save_image(path)
    saved = _saved_rgb(path)
    shown = viewport.render_view(colorful.canvas.levels, colorful.mask, colorful.palette, (0.0, 0.0), 1.0,
                                 300, 200, alpha=0.4, show_mask=True)
    assert np.abs(saved.astype(int) - shown.astype(int)).max() <= 1


def test_save_image_without_any_mask_is_just_the_image(colorful, tmp_path):
    path = str(tmp_path / "vacia.png")
    colorful.save_image(path)
    assert np.all(_saved_rgb(path) == (200, 60, 20))


def test_save_image_dialog_uses_the_format_from_the_combo(qapp, colorful, tmp_path, monkeypatch):
    asked = []

    def fake_dialog(parent, title, default, filt):
        asked.append((default, filt))
        return str(tmp_path / "elegido.png"), ""                        # el usuario tipeó .png

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(fake_dialog))
    colorful.combo_save_format.setCurrentIndex(1)                       # JPEG
    colorful._on_save_image()
    assert asked[0][0].endswith("color_4x_copia.jpg")                   # sin medidas: «_copia», nunca pisa el original
    assert (tmp_path / "elegido.jpg").exists() and not (tmp_path / "elegido.png").exists()


def test_save_image_default_name_mentions_the_measures(qapp, colorful, tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a: asked.append(a[2]) or ("", "")))
    colorful.tool_buttons[TOOL_MEASURE].setChecked(True)
    _drag_measure(colorful, (20, 100), (280, 100))
    colorful._on_save_image()
    assert asked[0].endswith("color_4x_medidas.png")


def test_save_image_with_a_dotted_name_keeps_it(qapp, colorful, tmp_path, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a: (str(tmp_path / "muestra v2.1"), "")))
    colorful._on_save_image()
    assert (tmp_path / "muestra v2.1.png").exists()                     # no le comió «.1» como extensión


def test_save_image_labels_use_the_calibration(colorful, tmp_path):
    """Con calibración, la etiqueta dice la distancia en la unidad elegida (no en px)."""
    from gui_segesferoides.measures import label_text
    colorful.calibration.set("4x", 2.0, "µm")
    colorful.calibration.display_unit = "µm"
    colorful.combo_magnification.setCurrentText("4x")
    colorful.canvas.measures.append(Measure((20.0, 100.0), (120.0, 100.0), RED_RGB))     # 100 px
    scale = colorful.calibration.scale("4x")
    assert label_text(colorful.canvas.measures[0], scale) == scale.length(100.0) == "200.0 µm"
    assert colorful.save_image(str(tmp_path / "cal.png"))


def test_edit_menu_acts_on_the_clicked_measure_among_several(qapp, measured, monkeypatch):
    measured.tool_buttons[TOOL_MEASURE].setChecked(True)
    _drag_measure(measured, (20, 80), (80, 80))                         # segunda medida, más abajo
    measured.tool_buttons[TOOL_EDIT_MEASURE].setChecked(True)
    first, second = measured.canvas.measures
    _choose_in_menu(monkeypatch, "Eliminar")
    _drag_measure(measured, (50, 81), (50, 81))                         # click sobre la segunda
    assert measured.canvas.measures == [first]


def test_move_from_the_menu_lets_you_drag_the_label_or_the_line(qapp, measured, monkeypatch):
    """«Mover» sirve para las dos cosas: según dónde se empiece a arrastrar."""
    _choose_in_menu(monkeypatch, "Mover")
    canvas = measured.canvas
    before = canvas.measures[0]
    _drag_measure(measured, (50, 41), (50, 41))                         # elige «Mover»
    cx, cy = canvas._label_rect_view(0).center().x(), canvas._label_rect_view(0).center().y()
    _drag_measure(measured, (cx, cy), (cx + 30, cy + 30))               # arrastra la etiqueta
    labeled = canvas.measures[0]
    assert (labeled.p1, labeled.p2) == (before.p1, before.p2) and labeled.label_offset != (0.0, 0.0)
    _drag_measure(measured, (50, 41), (50, 41))                         # vuelve a elegir «Mover»
    _drag_measure(measured, (50, 41), (70, 61))                         # ahora arrastra la línea
    after = canvas.measures[0]
    assert after.p1 != before.p1 and after.length == pytest.approx(before.length)
    assert after.label_offset == labeled.label_offset                   # la etiqueta acompañó a la línea


def test_saved_image_draws_the_label_where_it_was_moved(colorful, tmp_path):
    from gui_segesferoides.measures import label_rect, label_text
    m = Measure((20.0, 100.0), (120.0, 100.0), RED_RGB)
    colorful.canvas.measures.append(m.with_label_offset((100.0, 60.0)))
    path = str(tmp_path / "etiqueta.png")
    colorful.save_image(path)
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    scale = colorful.calibration.scale("4x")
    h, w = rgb.shape[:2]
    rect = label_rect(m.p1, m.p2, max(3.0, max(h, w) / 500), label_text(m, scale),
                      max(16.0, max(h, w) / 70), (100.0, 60.0))
    x, y = int(rect.center().x()), int(rect.center().y())
    assert tuple(rgb[y, x]) != (200, 60, 20)                            # ahí está la caja oscura de la etiqueta


def test_status_after_predicting_counts_detections_not_pixels(qapp, window, image_path):
    window.open_image(image_path)
    window._load_model("a")
    wait_idle(qapp, window)
    window._on_predict_clicked()
    wait_idle(qapp, window)
    text = window.status_label.text()
    assert "Píxeles" not in text
    # el backend de prueba dibuja un círculo de clase 2: es UNA detección, aunque tenga miles de píxeles
    assert int(np.sum(window.mask == 2)) > 100
    cls2 = next(c.name for c in window.backend.info.classes if c.id == 2)
    assert re.search(rf"{re.escape(cls2)}: 1(?!\d)", text)           # exacto: «1», no «17671»
    others = [c.name for c in window.backend.info.classes if c.id != 2]
    assert all(re.search(rf"{re.escape(n)}: 0(?!\d)", text) for n in others)


# ---------- Lazo ----------

def _image_to_view(window, x, y):
    from gui_segesferoides import viewport
    return viewport.image_to_view(window.canvas.offset, window.canvas.zoom, x, y)


def _click_image(window, x, y):
    """Clic del mouse sobre el punto (x, y) de la imagen (pasando por las coordenadas de pantalla)."""
    vx, vy = _image_to_view(window, x, y)
    _drag_measure(window, (vx, vy), (vx, vy))


def _lasso_triangle(window, points=((60, 40), (160, 50), (110, 140))):
    for x, y in points:
        _click_image(window, x, y)
    _click_image(window, *points[0])                       # clic sobre el primero: cierra


def test_lasso_is_a_tool_in_edicion_right_after_the_brush(window):
    assert window.tool_buttons[TOOL_LASSO].text() == "Lazo (L)"
    assert _group_title(window.tool_buttons[TOOL_LASSO]) == "Edición"
    layout = window.tool_buttons[TOOL_BRUSH].parentWidget().layout()
    assert layout.indexOf(window.tool_buttons[TOOL_LASSO]) == layout.indexOf(window.tool_buttons[TOOL_BRUSH]) + 1


def test_lasso_shows_the_class_selector_and_a_hint_but_no_size_sliders(window):
    window.tool_buttons[TOOL_LASSO].setChecked(True)
    assert window.canvas.tool == TOOL_LASSO
    assert not window.row_class.isHidden() and not window.lasso_hint.isHidden()
    assert window.row_brush.isHidden() and window.row_eraser.isHidden()
    window.tool_buttons[TOOL_BRUSH].setChecked(True)
    assert window.lasso_hint.isHidden() and not window.row_class.isHidden()      # la pista es solo del lazo
    window.tool_buttons[TOOL_ERASER].setChecked(True)
    assert window.lasso_hint.isHidden() and window.row_class.isHidden()


def test_lasso_hint_explains_how_to_close_it(window):
    text = window.lasso_hint.text()
    assert "primer punto" in text and "doble clic" in text and "Enter" in text and "Esc" in text


def test_lasso_shortcut_and_group_frame(window):
    shortcuts = [sc for sc in window.findChildren(QShortcut) if sc.key().toString() == "L"]
    assert len(shortcuts) == 1
    shortcuts[0].activated.emit()
    assert window.canvas.tool == TOOL_LASSO and _framed_groups(window) == ["Edición"]
    assert _checked_tools(window) == [TOOL_LASSO]


def test_closing_a_lasso_adds_an_object_of_the_selected_class(qapp, window, image_path):
    window.open_image(image_path)
    window.tool_buttons[TOOL_LASSO].setChecked(True)
    window.combo_class.setCurrentIndex(1)
    class_id = window.combo_class.currentData()
    _lasso_triangle(window)
    inside = (110, 80)
    assert window.mask[inside[1], inside[0]] == class_id
    assert window.mask[5, 5] == 0 and window.mask[250, 350] == 0
    assert set(np.unique(window.mask)) == {0, class_id}
    assert window.dirty and "lazo" in window.status_label.text().lower()


def test_the_lasso_object_uses_the_class_chosen_in_the_combo(qapp, window, image_path):
    window.open_image(image_path)
    window.tool_buttons[TOOL_LASSO].setChecked(True)
    for index in range(window.combo_class.count()):
        window.mask[:] = 0
        window.combo_class.setCurrentIndex(index)
        _lasso_triangle(window)
        assert window.mask[80, 110] == window.combo_class.itemData(index)


def test_a_lasso_replaces_what_was_under_it(qapp, window, image_path):
    window.open_image(image_path)
    window.mask[:] = 0
    window.mask[30:150, 50:170] = window.combo_class.itemData(0)         # un objeto de la primera clase
    window.tool_buttons[TOOL_LASSO].setChecked(True)
    window.combo_class.setCurrentIndex(1)
    _lasso_triangle(window)
    assert window.mask[80, 110] == window.combo_class.itemData(1)        # lo de adentro, pisado
    assert window.mask[35, 55] == window.combo_class.itemData(0)         # lo de afuera del lazo, intacto


def test_lasso_is_one_undo_step(qapp, window, image_path):
    window.open_image(image_path)
    before = window.mask.copy()
    window.tool_buttons[TOOL_LASSO].setChecked(True)
    _lasso_triangle(window)
    assert np.any(window.mask)
    window._undo()
    assert np.array_equal(window.mask, before)                           # un solo Ctrl+Z lo deshace
    window._redo()
    assert np.any(window.mask)


def test_a_degenerate_lasso_changes_nothing(qapp, window, image_path):
    window.open_image(image_path)
    window.tool_buttons[TOOL_LASSO].setChecked(True)
    window._on_lasso_finished(np.array([(10.0, 10.0), (10.2, 10.0), (10.0, 10.2)]))   # menos de 1 px²
    assert not np.any(window.mask) and not window.dirty


def test_lasso_without_an_image_does_nothing(window):
    window._on_lasso_finished(np.array([(10.0, 10.0), (60.0, 10.0), (35.0, 60.0)]))
    assert window.mask is None or not np.any(window.mask)


def test_class_combo_shows_each_class_color(window):
    for i in range(window.combo_class.count()):
        class_id = window.combo_class.itemData(i)
        icon = window.combo_class.itemIcon(i)
        assert not icon.isNull()
        rgb = window.palette[class_id]
        pixel = icon.pixmap(14, 14).toImage().pixelColor(7, 7)
        assert (pixel.red(), pixel.green(), pixel.blue()) == tuple(rgb)


def test_lasso_preview_uses_the_selected_class_color(window):
    for i in range(window.combo_class.count()):
        window.combo_class.setCurrentIndex(i)
        assert window.canvas.lasso_color == tuple(window.palette[window.combo_class.currentData()])


def test_lasso_curve_is_curved_in_the_mask_not_a_straight_edge(qapp, window, image_path):
    """Marcar las 4 esquinas de un cuadrado deja un objeto redondeado: los lados abultan
    hacia afuera de la recta que uniría los puntos (con rectas, nada saldría de y=60)."""
    window.open_image(image_path)
    window.tool_buttons[TOOL_LASSO].setChecked(True)
    _lasso_triangle(window, points=((100, 60), (200, 60), (200, 160), (100, 160)))
    class_id = window.combo_class.currentData()
    above = np.flatnonzero(window.mask[:60, 150] == class_id)             # por encima del lado superior recto
    assert len(above) >= 3                                                # abulta al menos 3 px sobre la recta
    assert window.mask[80, 150] == class_id and window.mask[10, 10] == 0


# ---------- Repasar segmentación ----------

def _window_with_a_square(qapp, window, image_path):
    window.open_image(image_path)
    window._load_model("a")
    wait_idle(qapp, window)
    window.check_postprocess.setChecked(False)
    window.mask[100:140, 100:140] = 2              # el backend falso devuelve un círculo de radio 15 en el centro
    window.tool_buttons[TOOL_REFINE].setChecked(True)


def test_refine_tool_shows_its_hint_and_buttons_only_when_selected(qapp, window):
    assert window.refine_hint.isHidden() and window.refine_row.isHidden()
    window.tool_buttons[TOOL_REFINE].setChecked(True)
    assert not window.refine_hint.isHidden() and not window.refine_row.isHidden()
    assert window.refine_hint.text().startswith("Tocar los objetos a repasar o presionar \"Repasar todos\"")
    assert window.refine_button.text() == "Repasar todos"
    assert window.refine_selected_button.isHidden()                  # sin objetos seleccionados
    window.tool_buttons[TOOL_BRUSH].setChecked(True)
    assert window.refine_hint.isHidden() and window.refine_row.isHidden()


def test_touching_objects_selects_them_with_a_box_and_the_selected_button_follows(qapp, window, image_path):
    _window_with_a_square(qapp, window, image_path)
    window.mask[200:230, 300:330] = 2
    window._on_object_clicked(120, 120)
    assert window.canvas.refine_boxes == [(60, 60, 120, 120)]        # el objeto + 40 px por lado
    assert not window.refine_selected_button.isHidden()
    assert window.refine_selected_button.text() == "Repasar seleccionados (1)"
    assert window.mask[101, 101] == 2                                # tocar solo marca: no repasa
    window._on_object_clicked(315, 215)
    assert window.refine_selected_button.text() == "Repasar seleccionados (2)"
    window._on_object_clicked(120, 120)                              # tocar uno ya marcado lo desmarca
    assert window.canvas.refine_boxes == [(260, 160, 110, 110)]
    window._on_object_clicked(315, 215)
    assert window.canvas.refine_boxes == [] and window.refine_selected_button.isHidden()


def test_refine_selected_only_touches_the_selected_objects(qapp, window, image_path):
    _window_with_a_square(qapp, window, image_path)
    window.mask[200:230, 300:330] = 2
    assert window.mask[145, 120] == 0
    window._on_object_clicked(120, 120)
    window.refine_selected_button.click()
    wait_idle(qapp, window)
    assert window.mask[145, 120] == 2                                # el círculo del modelo sobre el primero
    assert window.mask[235, 315] == 0 and window.mask[201, 301] == 2   # el segundo ni se tocó
    assert "Repasados 1 de 1" in window.status_label.text() and "Modelo A" in window.status_label.text()
    assert window.canvas.refine_boxes == [] and window.refine_selected_button.isHidden()
    window._undo()
    assert window.mask[145, 120] == 0 and window.mask[101, 101] == 2   # un solo paso de deshacer


def test_refine_all_goes_through_every_object_in_one_undo_step(qapp, window, image_path):
    _window_with_a_square(qapp, window, image_path)
    window.mask[200:230, 300:330] = 2
    window.refine_button.click()
    assert len(window.canvas.refine_boxes) == 2
    wait_idle(qapp, window)
    assert "Repasados 2 de 2" in window.status_label.text()
    assert window.mask[145, 120] == 2 and window.mask[235, 315] == 2
    window._undo()
    assert window.mask[145, 120] == 0 and window.mask[235, 315] == 0


def test_selection_is_dropped_when_leaving_the_tool(qapp, window, image_path):
    _window_with_a_square(qapp, window, image_path)
    window._on_object_clicked(120, 120)
    window.tool_buttons[TOOL_BRUSH].setChecked(True)
    window.tool_buttons[TOOL_REFINE].setChecked(True)
    assert window.refine_selected == [] and window.canvas.refine_boxes == []


def test_refine_on_background_does_nothing(qapp, window, image_path):
    _window_with_a_square(qapp, window, image_path)
    window._on_object_clicked(10, 10)
    assert window.canvas.refine_boxes == [] and "No hay ningún objeto" in window.status_label.text()


def test_switching_backend_keeps_the_magnification_of_the_image(qapp, window, tmp_path):
    p = tmp_path / "muestra_10x.png"
    cv2.imwrite(str(p), np.full((300, 400, 3), 90, np.uint8))
    window.open_image(str(p))
    assert window.combo_magnification.currentText() == "10x"       # sale del nombre de la imagen
    window._connect_backend(window.specs[0])                       # "cambiar" de backend: se reconecta
    wait_idle(qapp, window)
    assert window.combo_magnification.currentText() == "10x"
    window.combo_magnification.setCurrentText("4x")                # una elección manual también se conserva
    window._connect_backend(window.specs[0])
    wait_idle(qapp, window)
    assert window.combo_magnification.currentText() == "4x"


# ---------- Edición: Agregar / Remover / (línea) ----------

def _edicion_layout(window):
    return window.tool_buttons[TOOL_BRUSH].parentWidget().layout()


def _edicion_order(window):
    """Los widgets del grupo Edición en el orden en que aparecen: textos de sección, herramientas y líneas."""
    from PyQt5.QtWidgets import QFrame, QLabel, QRadioButton
    layout, order = _edicion_layout(window), []
    for i in range(layout.count()):
        w = layout.itemAt(i).widget()
        if isinstance(w, QRadioButton):
            order.append(w.text())
        elif isinstance(w, QLabel) and w.text().startswith("<b>"):
            order.append(w.text()[3:-4])
        elif isinstance(w, QFrame) and w.frameShape() == QFrame.HLine:
            order.append("---")
    return order


def test_edicion_is_split_in_add_remove_and_the_rest(window):
    assert _edicion_order(window) == [
        "Agregar", "Pincel (B)", "Lazo (L)",
        "Remover", "Borrador (E)", "Borrar objeto (D)", "Lazo",
        "---", "Cambiar clase de objeto (R)", "Repasar segmentación", "---"]


def test_class_selector_sliders_and_fill_holes_sit_below_every_tool(window):
    layout = _edicion_layout(window)
    index = layout.indexOf
    last_tool = max(index(window.tool_buttons[t]) for t in window.tool_buttons
                    if _group_title(window.tool_buttons[t]) == "Edición")
    shared = [window.row_class, window.row_brush, window.row_eraser]
    assert all(index(w) > last_tool for w in shared)
    fill = [layout.itemAt(i).widget() for i in range(layout.count())][-1]
    assert fill.text().startswith("Rellenar huecos") and index(fill) > index(window.row_class)


def test_the_removing_lasso_erases_what_is_inside_and_is_one_undo_step(qapp, window, image_path):
    window.open_image(image_path)
    window.mask[:] = 0
    window.mask[30:160, 40:200] = 2                         # un objeto grande
    window.tool_buttons[TOOL_LASSO_REMOVE].setChecked(True)
    assert window.canvas.tool == TOOL_LASSO_REMOVE and window.lasso_hint.text().endswith("Lo de adentro se borra.")
    assert window.row_class.isHidden()                       # no usa clase
    _lasso_triangle(window)
    assert window.mask[70, 110] == 0                         # lo de adentro del lazo se borró
    assert window.mask[140, 190] == 2 and window.mask[40, 50] == 2   # lo de afuera sigue
    assert window.dirty and "Zona borrada" in window.status_label.text()
    window._undo()
    assert window.mask[70, 110] == 2


def test_the_removing_lasso_over_background_changes_nothing(qapp, window, image_path):
    window.open_image(image_path)
    window.mask[:] = 0
    window.tool_buttons[TOOL_LASSO_REMOVE].setChecked(True)
    _lasso_triangle(window)
    assert not window.mask.any() and not window.dirty


def test_manifest_options_become_controls_and_reach_the_backend(qapp, window):
    from gui_segesferoides.backend import OptionSpec
    window.backend.info.options = [OptionSpec("tta", "checkbox", "Utilizar TTA", True),
                                   OptionSpec("conf", "number", "Confianza", 0.25, 0.01, 0.99)]
    window._rebuild_option_controls()
    box = window.option_widgets["tta"]
    assert box.text() == "Utilizar TTA" and box.isChecked()
    box.setChecked(False)
    assert window.backend.options_set == [("tta", False)]
    window.option_widgets["conf"].setValue(0.4)
    assert window.backend.options_set[-1][0] == "conf" and abs(window.backend.options_set[-1][1] - 0.4) < 1e-9
    window.backend.info.options = []           # un modelo sin opciones no deja controles
    window._rebuild_option_controls()
    assert window.option_widgets == {}



def test_private_models_repo_asks_for_the_token_once_and_keeps_it(window, qapp, monkeypatch):
    used, asked = [], []

    def fetch_index(url, token=None):
        used.append(token)
        if token != "secreto":
            raise model_update.AccessDenied("El repositorio de modelos pide un token de acceso.")
        return []

    def get_text(*args, **kwargs):
        asked.append(args)
        return " secreto ", True

    monkeypatch.setattr(model_update, "fetch_index", fetch_index)
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(get_text))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
    window.settings.remove("models_token")
    window._on_check_updates()
    wait_idle(qapp, window)
    window._on_check_updates()
    wait_idle(qapp, window)
    assert used == [None, "secreto", "secreto"] and len(asked) == 1
    window.settings.remove("models_token")
