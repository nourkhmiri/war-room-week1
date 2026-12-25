from pathlib import Path
import yaml

K8S = Path(__file__).resolve().parent.parent / "k8s"

def load(name):
    return yaml.safe_load((K8S / name).read_text(encoding="utf-8"))

def test_deployment_laws():
    spec = load("deployment.yaml")["spec"]
    c = spec["template"]["spec"]["containers"][0]
    assert spec["replicas"] >= 3
    assert c["image"] == "warroom-api:v1" and c["imagePullPolicy"] == "Never"
    assert "requests" in c["resources"] and "limits" in c["resources"]
    assert c["readinessProbe"]["httpGet"]["path"] == "/health"
    assert c["livenessProbe"]["httpGet"]["path"] == "/health"
    assert c["volumeMounts"][0]["readOnly"] is True

def test_service_matches_deployment():
    svc = load("service.yaml")["spec"]
    assert svc["type"] == "NodePort" and svc["ports"][0]["nodePort"] == 30080
    assert svc["selector"] == load("deployment.yaml")["spec"]["selector"]["matchLabels"]
