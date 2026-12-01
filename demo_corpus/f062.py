def rotate_list(items, k):
    k %= len(items)
    return items[-k:] + items[:-k]
