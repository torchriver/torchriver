def test_import():
    import torchriver
    from torchriver import RiverProject

    assert torchriver.__version__
    assert RiverProject is not None
