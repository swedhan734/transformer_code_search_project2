def parse_boolean(value):
    return value.strip().lower() in {"true", "yes", "1", "on"}
