from torchriver import RiverProject


def test_custom_mapping_cleaning():
    project = RiverProject()
    project.make_synthetic(
        days=80,
        station_codes=["R1", "R2"],
        column_names={
            "date": "day",
            "station": "gauge_id",
            "station_name": "gauge_name",
            "discharge": "Q_m3s",
            "low_flow_threshold": "Q10",
            "target": "low_flow_flag",
        },
    )
    project.clean()
    assert "date" in project.data.columns
    assert "station_code" in project.data.columns
    assert "discharge_m3s" in project.data.columns
    assert "target_lowflow" in project.data.columns
    assert len(project.feature_cols) > 0
