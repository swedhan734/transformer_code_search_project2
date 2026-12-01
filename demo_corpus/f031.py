def sort_by_field(rows, field):
    return sorted(rows, key=lambda row: row[field])
