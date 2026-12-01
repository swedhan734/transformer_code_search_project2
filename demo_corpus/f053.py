def retry_call(func, attempts):
    for i in range(attempts):
        try: return func()
        except OSError:
            if i == attempts-1: raise
            time.sleep(2**i)
