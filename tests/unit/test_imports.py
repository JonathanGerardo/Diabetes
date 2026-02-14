def test_import_helpers_module():
    # Soporta ambas estructuras: helpers en raíz o en utils/
    try:
        import helpers as H
    except ModuleNotFoundError:
        from utils import helpers as H
    assert H is not None
