def file_sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
