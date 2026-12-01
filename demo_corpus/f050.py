def extract_domain(url):
    return urllib.parse.urlparse(url).hostname
