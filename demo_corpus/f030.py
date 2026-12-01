def linear_search(items, target):
    return next((i for i, x in enumerate(items) if x == target), -1)
