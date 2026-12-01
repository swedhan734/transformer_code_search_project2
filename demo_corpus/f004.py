def truncate_text(text, limit):
    return text if len(text) <= limit else text[:max(0, limit-3)] + "..."
