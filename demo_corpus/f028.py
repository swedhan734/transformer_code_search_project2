def top_k_frequent(items, k):
    return collections.Counter(items).most_common(k)
