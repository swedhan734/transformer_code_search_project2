def constant_time_equal(left, right):
    return hmac.compare_digest(left, right)
