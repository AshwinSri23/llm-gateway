"""The gateway and a fake model server on Kubernetes. One function builds every service the same safe way."""
import pulumi
import pulumi_kubernetes as k8s

cfg = pulumi.Config()
image = cfg.require("image")                      # e.g. llm-gateway:1
replicas = cfg.get_int("replicas") or 2

GATEWAY_CONFIG = """
listen: 0.0.0.0:9000
backends:
  main:
    url: http://fake-backend:8000/v3
    model: real-model
    max_concurrency: 4        # per replica: 2 replicas can send 8 at once
    read_timeout_s: 10
    max_queue: 20
models: {default: main}
records: {dir: /data/records}
"""


def service(name, command, port, path, replicas, node_port=None, volumes=(), mounts=()):
    labels = {"app": name}
    probe = {"http_get": {"path": path, "port": port}, "period_seconds": 5}
    k8s.apps.v1.Deployment(name, metadata={"name": name}, spec={
        "replicas": replicas,
        "selector": {"match_labels": labels},
        # start a new pod and wait until it is ready before stopping an old one
        "strategy": {"type": "RollingUpdate", "rolling_update": {"max_surge": 1, "max_unavailable": 0}},
        "template": {"metadata": {"labels": labels}, "spec": {
            "automount_service_account_token": False,
            "termination_grace_period_seconds": 75,
            "security_context": {"run_as_non_root": True, "run_as_user": 10001, "fs_group": 10001,
                                 "seccomp_profile": {"type": "RuntimeDefault"}},
            "containers": [{
                "name": name, "image": image, "image_pull_policy": "IfNotPresent", "command": command,
                "ports": [{"container_port": port}],
                "readiness_probe": probe,
                "liveness_probe": {**probe, "failure_threshold": 6},
                # keep serving for 5 s while Kubernetes stops sending new traffic here
                "lifecycle": {"pre_stop": {"exec_": {"command": ["sleep", "5"]}}},
                "resources": {"requests": {"cpu": "50m", "memory": "64Mi"}, "limits": {"memory": "256Mi"}},
                "security_context": {"allow_privilege_escalation": False, "read_only_root_filesystem": True,
                                     "capabilities": {"drop": ["ALL"]}},
                "volume_mounts": list(mounts)}],
            "volumes": list(volumes)}}})
    k8s.core.v1.Service(name, metadata={"name": name}, spec={
        "selector": labels, "type": "NodePort" if node_port else "ClusterIP",
        "ports": [{"port": port, "target_port": port, **({"node_port": node_port} if node_port else {})}]})


service("fake-backend", ["python", "-m", "tests.fake_backend"], 8000, "/v3/models", 1)

# Pulumi gives this a new name when the text changes, so a config change also rolls out safely
config = k8s.core.v1.ConfigMap("gateway-config", data={"config.yaml": GATEWAY_CONFIG})
service("gateway", ["python", "-m", "gateway", "--config", "/etc/gateway/config.yaml"], 9000, "/healthz", replicas,
        node_port=30900,
        volumes=[{"name": "config", "config_map": {"name": config.metadata["name"]}}, {"name": "data", "empty_dir": {}}],
        mounts=[{"name": "config", "mount_path": "/etc/gateway"}, {"name": "data", "mount_path": "/data"}])

pulumi.export("url", "http://127.0.0.1:9080")
