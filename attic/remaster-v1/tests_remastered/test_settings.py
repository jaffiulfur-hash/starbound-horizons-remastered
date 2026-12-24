import json

from remastered.settings import RemasterSettings, load_settings, save_settings


def test_round_trip(tmp_path):
    path = tmp_path / "remastered.json"
    s = RemasterSettings(camera_mode="chase", msaa=2, render_scale=0.75, fov=60)
    assert save_settings(s, path)
    assert load_settings(path) == s


def test_bad_values_fall_back_to_defaults(tmp_path):
    path = tmp_path / "remastered.json"
    path.write_text(json.dumps({"version": 1, "settings": {"camera_mode": "orbit", "msaa": 3, "render_scale": 9,
                                                           "fov": "wide", "nebula": "yes", "unknown": 1}}))
    s = load_settings(path)
    d = RemasterSettings()
    assert (s.camera_mode, s.msaa, s.render_scale, s.fov, s.nebula) == (d.camera_mode, d.msaa, d.render_scale,
                                                                       d.fov, d.nebula)


def test_unreadable_file_gives_defaults(tmp_path):
    path = tmp_path / "remastered.json"
    path.write_text("{not json")
    assert load_settings(path) == RemasterSettings()
