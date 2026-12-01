def haversine_distance(lat1, lon1, lat2, lon2):
    p1, p2 = map(math.radians, (lat1,lat2))
    dp = p2-p1
    dl = math.radians(lon2-lon1)
    a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 6371*2*math.asin(math.sqrt(a))
