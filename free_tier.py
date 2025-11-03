import redis

r = redis.Redis.from_url("redis://upstash-url")
r.lpush("usage", "query_1")  # Track usage

def check_free_tier():
    used = r.llen("usage")
    remaining = max(0, 10000 - used)
    return f"Free tokens left: {remaining}/10k"

print(check_free_tier())