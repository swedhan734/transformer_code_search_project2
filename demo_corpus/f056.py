def extract_ipv4(text):
    return re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text)
