def strip_markup(html):
    return re.sub(r"<[^>]+>", "", html)
