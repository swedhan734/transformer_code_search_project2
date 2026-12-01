def parse_query_params(url):
    return urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
