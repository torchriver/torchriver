from torchriver import RiverProject


def test_synthetic_generation():
    project = RiverProject()
    project.make_synthetic(days=80, station_codes=["A", "B"])
    project.clean()
    assert len(project.data) == 160
    assert "target_lowflow" in project.data.columns
    assert project.data["station_code"].nunique() == 2
