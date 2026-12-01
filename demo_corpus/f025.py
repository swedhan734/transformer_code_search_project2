def group_by_key(rows, key):
    out = collections.defaultdict(list)
    for row in rows: out[row[key]].append(row)
    return dict(out)
