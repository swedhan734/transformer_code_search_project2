def list_python_files(root):
    return list(pathlib.Path(root).rglob("*.py"))
