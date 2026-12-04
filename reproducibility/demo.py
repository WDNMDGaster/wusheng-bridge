import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json

import joblib
import numpy as np

from features import extract
from verify_scores import ROOT, read_report

LABELS = {"水": "饮水", "帮": "求助", "歇": "休息"}


def simulate(seed):
    rng = np.random.default_rng(seed)
    t = np.arange(900) / 300
    phase = rng.uniform(0, 2 * np.pi, (4, 1))
    return np.sin(2 * np.pi * 10 * t + phase) + 0.3 * rng.standard_normal((4, 900))


def predict(bundle, wave):
    config = bundle["config"]
    features = np.concatenate([extract(wave, key) for key in config["features"]])
    x = features[config["columns"]][None]
    model = bundle["model"]
    return LABELS[str(model.predict(x)[0])], float(model.predict_proba(x).max())


def main():
    report = read_report("basic")
    weight = (ROOT / report["weight_file"]).read_bytes()
    if hashlib.sha256(weight).hexdigest() != report["weights_sha256"]:
        raise ValueError("模型权重校验失败")
    bundle = joblib.load(ROOT / report["weight_file"])
    page = (ROOT / "index.html").read_bytes()

    class Demo(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                body, kind = page, "text/html"
            elif self.path == "/predict":
                seed = int(np.random.default_rng().integers(0, 2**32))
                label, score = predict(bundle, simulate(seed))
                body = json.dumps({"label": label, "score": score, "seed": seed},
                                  ensure_ascii=False).encode("utf-8")
                kind = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 8765), Demo) as server:
        print("http://127.0.0.1:8765", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
