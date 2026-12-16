import os

# The OpenShift edge Route terminates TLS and forwards plain HTTP.
bind = f"0.0.0.0:{os.environ.get('LOGDETECTIVE_SERVER_PORT', '8080')}"
worker_class = "uvicorn.workers.UvicornWorker"

workers = int(os.environ.get("WEB_CONCURRENCY", "1"))
if workers < 1:
    raise ValueError("WEB_CONCURRENCY must be a positive integer")

timeout = 60
graceful_timeout = 20
accesslog = "-"
errorlog = "-"

# Gunicorn reads FORWARDED_ALLOW_IPS and passes it to UvicornWorker.
# Keep its loopback default unless the deployment supplies its router peers.
