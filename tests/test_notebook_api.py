from torchriver import RiverProject


def test_df_and_show_summary_before_and_after_clean():
    project = RiverProject()
    project.make_synthetic(days=80, station_codes=["A", "B"])
    assert len(project.df) == 160
    summary = project.show_summary()
    assert "rows" in summary["item"].tolist()
    project.clean()
    assert "target_lowflow" in project.df.columns
    summary2 = project.show_summary()
    assert bool(summary2.loc[summary2["item"] == "cleaned", "value"].iloc[0]) is True
