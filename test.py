from pathlib import Path
import json
import numpy as np

if __name__ == "__main__":
    events_path = Path("results/Pipeline/l4_i1d/detected_events.json")
    with open(events_path) as f:
        event_dt = json.load(f)
    event_002 = event_dt["events"][5]
    agg_windows = event_002["aggregation_windows"]
    det_probs = [float(w["det_prob"]) for w in agg_windows if w["det_prob"]]
    arr = np.asarray(det_probs, dtype=np.float64)
    print(np.mean(arr))
    print(list(map(float, [f"{prob:.2f}" for prob in det_probs])))

