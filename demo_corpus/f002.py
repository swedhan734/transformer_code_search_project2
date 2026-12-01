def slugify_title(title):
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
