def is_prime(n):
    return n >= 2 and all(n%i for i in range(2, math.isqrt(n)+1))
