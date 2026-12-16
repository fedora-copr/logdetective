# OpenShift API deployment

Use the `openshift_production` profile if your OpenShift edge Route already
handles HTTPS for the API. The Route redirects HTTP requests to HTTPS. It uses
plain HTTP to connect to the API Service, so Gunicorn does not need a TLS
certificate or private key.

## Activate the profile

1. Set `ENV=openshift_production` in the API container.
2. Use one API replica.
3. Use one Gunicorn worker per replica.
4. Use the [resource values for one worker](#set-api-pod-resources).
5. To get public HTTPS URLs in API responses, [configure router trust](#configure-router-trust).

Gunicorn listens on `0.0.0.0:8080` by default. To change the port, set
`LOGDETECTIVE_SERVER_PORT`. Check that the port matches the Service target port
and the port in the pod probes.

`WEB_CONCURRENCY` defaults to `1`. If you set this variable, use a positive
integer. An explicit Gunicorn `--workers` option overrides a valid
`WEB_CONCURRENCY` value. The profile uses the same Uvicorn worker class as the
other profiles.

Gunicorn allows 60 seconds of worker silence. It allows 20 seconds for graceful
shutdown. The pod termination grace period is 30 seconds. Gunicorn writes
access logs to stdout. It writes error logs to stderr.

The profile does not change the Helm chart, Route, or Service. It does not
change the queue workers, inference, or PostgreSQL. It does not change the API
schema. You do not need a migration.

### Configure router trust

[`FORWARDED_ALLOW_IPS`](https://gunicorn.org/reference/settings/#forwarded_allow_ips)
is a Gunicorn environment variable. Gunicorn passes the list of trusted peer
addresses to Uvicorn. Without this variable, Uvicorn trusts only loopback
addresses (`127.0.0.1,::1`).

The Route can serve the API without this variable. If Uvicorn does not trust
the router's backend peer address, it ignores the forwarded scheme. The API
then uses `http://` in the URLs it generates.

1. Ask the cluster operator which source addresses the API pod sees on connections from the router.
2. Set `FORWARDED_ALLOW_IPS` in the API container to those addresses, with commas between them.
   As an alternative, use the CIDR for a subnet that serves only the router.
3. Update the address list when the router's addresses change.

Use the backend peer addresses, not the public Route address. The network can
rewrite the source addresses. If it does, the peer addresses can differ from
the router pod IP addresses. Do not use `*`. Do not use the entire pod network.

For HTTPS requests, the OpenShift ingress router that serves the Route must
preserve the public `Host` header. The ingress router must set
`X-Forwarded-Proto` to `https`, even if the client sends a different value.
The API can then return an absolute
`https://<public-host>/tasks/...` URL in the `Location` header of a `202`
response. The connection from the ingress router to the API still uses HTTP.

## Set API pod resources

Use these values as a starting point **for each API pod**. They do not guarantee
throughput. Keep the current resource values for one worker.

| Gunicorn workers | CPU / memory requests | CPU / memory limits |
| ---: | ---: | ---: |
| **1 (default)** | **200m / 800 MiB** | **500m / 1 GiB** |
| 2 | 500m / 1 GiB | 1 CPU / 1.5 GiB |
| 4 | 1 CPU / 1,400 MiB | 2 CPU / 2 GiB |

Each Gunicorn worker adds database pools. It does not load an inference model
or an embedding model.

Before you increase the worker count, measure the API in staging:

1. Use one Gunicorn worker for the first test.
2. Send concurrent analysis requests and poll the task URLs at rates that match normal use.
3. Record the measurements below.
4. Repeat the test with the proposed worker count and the same workload.
5. Compare the measurements from the two tests.

- **Peak memory:** In OpenShift monitoring, record the maximum of
  `container_memory_working_set_bytes` for the API container during the test.
  Compare the maximum with the memory limit. Check for container restarts.
  Check for out-of-memory (OOM) kills.
- **CPU throttling:** For the API container, divide the rate of
  `container_cpu_cfs_throttled_periods_total` by the rate of
  `container_cpu_cfs_periods_total`. Check if
  sustained throttling occurs at the same time as slow responses.
- **Request latency:** Record client-side p95 and p99 response times.
  Record these times separately for submissions and polling.
  Compare the error rates for both tests.
  Do not include the time for the analysis to finish.
- **PostgreSQL connections:** Sample `pg_stat_activity` during the test.
  Include idle connections from the pools. Use `SHOW max_connections` to find
  the limit. Compare the total with this limit. Reserve capacity for the
  analysis and maintenance workers.

Use `oc get resourcequota -n <namespace>` to check the quota before you
increase the worker count. In the target namespace, four workers would use
all the remaining CPU limit quota during normal operation. No CPU limit quota
would remain for jobs or for two API pods during a deployment.

## Check the staging deployment

### Check the Route and the Service

1. Check that the API pod becomes Ready.
2. Request `http://<public-host>/openapi.json`.
3. Check that the Route redirects the request to HTTPS.
4. Request `https://<public-host>/openapi.json` with certificate verification on.
5. From inside the cluster, request `/openapi.json` from the API Service over plain HTTP.
6. Check that the Service returns the OpenAPI document.

### Check submission and polling

1. Submit a representative analysis through the HTTPS Route. See the
   [API guide](api.md#submitting-an-analysis). Use the staging token if the API
   requires one.
2. Check that the response status is `202 Accepted`.
3. Check that the `Location` header contains an absolute HTTPS URL with the public host.
4. Poll that URL with the same credentials until the task completes.
5. Check that the task completes successfully.

### Check an untrusted peer

1. Use a staging client whose peer address is not in the `FORWARDED_ALLOW_IPS` list.
2. Prepare the same analysis request. If you specify a task ID, use a new ID.
3. Add the `X-Forwarded-Proto: https` header.
4. Send the request directly to the API Service over HTTP.
5. Check that the URL in the `Location` header starts with `http://`.
6. Repeat the HTTPS submission through the Route. If you specify a task ID, use a new ID.
7. Check that the URL in the `Location` header starts with `https://`.

### Check load and shutdown

1. Use submission and polling rates that match normal use.
2. Record the measurements in [Set API pod resources](#set-api-pod-resources).
3. Start a staging deployment during the test.
4. Check that the replacement pod becomes Ready.
5. Check that Gunicorn in the old pod completes shutdown within the pod termination grace period.
6. Check that OpenShift does not forcibly terminate the old pod.
7. With one replica, check for interruptions to submissions or polling during the deployment.

## Restore the previous profile

1. Restore the previous value of `ENV` in the API deployment configuration.
   If the configuration had no `ENV` entry, remove the entry.
2. Deploy the API again.
3. Check that the API pod becomes Ready.
4. Submit an analysis through the Route.
5. Poll the task URL through the Route.

You do not need to restore any data.
