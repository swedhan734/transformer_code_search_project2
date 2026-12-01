def sieve_primes(n):
    sieve = [True]*(n+1)
    sieve[:2] = [False, False]
    for p in range(2, math.isqrt(n)+1):
        if sieve[p]: sieve[p*p:n+1:p] = [False]*len(range(p*p,n+1,p))
    return [i for i, ok in enumerate(sieve) if ok]
