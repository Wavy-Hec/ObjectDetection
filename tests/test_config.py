"""Reading config.yaml."""

from pathlib import Path

import pytest

from flowcount.config import AppConfig, load_config

REPO_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


def test_the_shipped_file_spells_out_exactly_the_defaults():
    """config.yaml is the documentation of the defaults, so the two must agree."""
    assert load_config(REPO_CONFIG) == AppConfig()


def test_the_shipped_file_lists_every_setting():
    text = REPO_CONFIG.read_text(encoding="utf-8")
    for section in vars(AppConfig()).values():
        for name in vars(section):
            assert f"  {name}:" in text


def test_given_settings_win_and_the_rest_keep_their_defaults():
    config = AppConfig.from_dict({"tracker": {"max_age": 99}})
    assert (config.tracker.max_age, config.tracker.min_hits) == (99, 3)


@pytest.mark.parametrize("empty", [None, {}, {"tracker": None}])
def test_an_empty_file_or_section_means_defaults(empty):
    assert AppConfig.from_dict(empty) == AppConfig()


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"traker": {}}, "no section 'traker'; there are detector, tracker"),
        ({"tracker": {"max_agee": 9}}, "tracker has no setting 'max_agee'; it has max_age"),
        ({"tracker": {"max_age": "9"}}, "max_age should be a whole number, 0 or more, got '9'"),
        ({"tracker": {"class_aware": 1}}, "tracker.class_aware should be true or false"),
        ({"tracker": {"min_hits": True}}, "tracker.min_hits should be a whole number"),
        ({"tracker": {"max_age": -1}}, "tracker.max_age should be a whole number, 0 or more"),
        ({"tracker": {"track_high_thresh": 35}}, "should be a number from 0 to 1, got 35"),
        # A list without its dash would otherwise look for classes "c", "a" and "r".
        ({"detector": {"target_classes": "car"}}, "target_classes should be a list"),
        ({"detector": {"target_classes": ["car", 5]}}, "target_classes should be a list"),
        ({"video": {"fps_limit": -1}}, "fps_limit should be a number, 0 or more"),
        ({"tracker": 5}, "tracker should contain settings, got 5"),
        ({"detector": {"model_name": None}}, "detector.model_name should be text"),
        ({"detector": {"image_size": 0}}, "image_size should be a whole number, 32 or more"),
        (["a", "list"], "expected the sections detector"),
    ],
)
def test_mistakes_name_the_setting(data, message):
    with pytest.raises(ValueError, match=message):
        AppConfig.from_dict(data)


def test_a_file_that_was_asked_for_must_exist(tmp_path):
    with pytest.raises(ValueError, match="no such config file"):
        load_config(tmp_path / "nope.yaml")


def test_no_file_at_all_is_fine(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_config() == AppConfig()


def test_a_mistake_in_a_file_names_the_file(tmp_path):
    (tmp_path / "night.yaml").write_text("tracker: {max_agee: 9}")
    with pytest.raises(ValueError, match="night.yaml: tracker has no setting"):
        load_config(tmp_path / "night.yaml")
