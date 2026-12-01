def paginate_records(records, page, size):
    return records[(page-1)*size:page*size]
