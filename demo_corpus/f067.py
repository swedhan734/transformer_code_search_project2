def least_common_multiple(a, b):
    return abs(a*b)//math.gcd(a,b) if a and b else 0
