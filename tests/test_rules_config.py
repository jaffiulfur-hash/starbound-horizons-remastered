import json

from starbound_remastered.core.config import (
    CONFIG_VERSION,
    DEFAULT_BINDINGS,
    Config,
    load_config,
    save_config,
)
from starbound_remastered.core.fileio import write_text_atomic


def test_defaults_round_trip(tmp_path):
    path = tmp_path / "config.json"
    cfg = Config()
    cfg.display.msaa = 8
    cfg.display.quality = "low"
    cfg.controls.bindings["thrust"] = ["i"]
    assert save_config(cfg, path)
    loaded = load_config(path)
    assert loaded == cfg
    assert json.loads(path.read_text())["version"] == CONFIG_VERSION


def test_missing_file_gives_defaults(tmp_path):
    assert load_config(tmp_path / "nope.json") == Config()


def test_invalid_values_are_repaired():
    cfg = Config.from_dict({
        "display": {
            "render_scale": 3,  # clamped
            "fps_cap": 61,  # not an allowed choice → default
            "quality": "cinematic",  # not allowed → default
            "fullscreen": "yes",  # wrong type → default
            "fov": -3,  # clamped
            "msaa": 3,  # not an allowed choice → default
            "mystery": 1,  # ignored
        },
        "audio": {"master_volume": 2},
        "gameplay": "garbage",
    })
    assert cfg.display.render_scale == 1.0
    assert cfg.display.fps_cap == Config().display.fps_cap
    assert cfg.display.quality == "high"
    assert cfg.display.fullscreen is False
    assert cfg.display.fov == 45.0
    assert cfg.display.msaa == Config().display.msaa
    assert cfg.audio.master_volume == 1.0
    assert cfg.gameplay.pause_on_focus_loss is True


def test_bool_is_not_accepted_as_int():
    cfg = Config.from_dict({"display": {"width": True}})
    assert cfg.display.width == Config().display.width


def test_bindings_validation():
    cfg = Config.from_dict({"controls": {"bindings": {
        "thrust": ["I", " k ", "j"],  # normalised and truncated to two keys
        "reverse": "s",  # wrong type → default
        "unknown_action": ["q"],
    }}})
    assert cfg.controls.bindings["thrust"] == ["i", "k"]
    assert cfg.controls.bindings["reverse"] == DEFAULT_BINDINGS["reverse"]
    assert "unknown_action" not in cfg.controls.bindings


def test_corrupt_file_is_moved_aside(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{ not json")
    cfg = load_config(path)
    assert cfg == Config()
    assert not path.exists()
    assert (tmp_path / "config.corrupt.json").read_text() == "{ not json"


def test_non_object_root(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("[1, 2, 3]")
    assert load_config(path) == Config()


def test_atomic_write_leaves_no_temp_files(tmp_path):
    target = tmp_path / "sub" / "file.txt"
    write_text_atomic(target, "one")
    write_text_atomic(target, "two")
    assert target.read_text() == "two"
    assert [p.name for p in target.parent.iterdir()] == ["file.txt"]


def test_save_failure_returns_false(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    # The parent "directory" is a file, so the save cannot succeed.
    assert save_config(Config(), blocker / "config.json") is False


def test_config_copy_is_deep():
    cfg = Config()
    clone = cfg.copy()
    clone.controls.bindings["thrust"].append("z")
    assert cfg.controls.bindings["thrust"] == DEFAULT_BINDINGS["thrust"]


def test_foot_and_flight_actions_may_share_a_key() -> None:
    from starbound_remastered.core.config import DEFAULT_BINDINGS, exclusive_group
    from starbound_remastered.core.input import rebind

    bindings = {a: list(k) for a, k in DEFAULT_BINDINGS.items()}
    assert "space" in bindings["mine"] and "space" in bindings["leap"]
    # Jump on foot may share the mining laser's key, but not a walking key.
    assert rebind(bindings, "leap", 0, "f", exclusive_group("leap")) == []
    assert rebind(bindings, "leap", 0, "w", exclusive_group("leap")) == ["thrust"]


def test_older_config_keeps_its_mix_when_the_new_volumes_arrive():
    """A config from before the ambience and interface volumes had them inside the effects volume."""
    old = Config.from_dict({"audio": {"master_volume": 0.9, "sfx_volume": 0.3}})
    assert old.audio.ambience_volume == 0.3 and old.audio.ui_volume == 0.3
    new = Config.from_dict({"audio": {"sfx_volume": 0.3, "ambience_volume": 0.7, "ui_volume": 0.0}})
    assert new.audio.ambience_volume == 0.7 and new.audio.ui_volume == 0.0
    assert Config.from_dict(new.to_dict()).audio == new.audio  # and they round-trip
    assert Config.from_dict({"audio": {"ui_volume": 5}}).audio.ui_volume == 1.0  # clamped like the others
