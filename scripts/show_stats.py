"""Quick stats script."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json
from src.utils.db import SSDPDatabase

db = SSDPDatabase("data/metadata/ssdp.db")
stats = db.get_stats()

print("=" * 55)
print("  SSDP PIPELINE RESULTS")
print("=" * 55)

q = stats.get("quality", {})
print(f"Total samples: {q.get('total', 0)}")
print(f"Avg quality:   {q.get('avg_q', 0):.3f}")
print(f"Min quality:   {q.get('min_q', 0):.3f}")
print(f"Max quality:   {q.get('max_q', 0):.3f}")

print("\nReview Status:")
for s, c in stats.get("review_status", {}).items():
    icon = "Y" if s == "accepted" else "X" if s == "rejected" else "?"
    print(f"  [{icon}] {s}: {c}")

print("\nScenarios:")
for s, c in stats.get("scenario", {}).items():
    print(f"  {s}: {c}")

print("\nVoices:")
for s, c in stats.get("voice_id", {}).items():
    print(f"  {s}: {c}")

print("\nSample texts (first 8):")
samples = db.get_all_samples()[:8]
for s in samples:
    qs = s.get("quality_score") or 0
    print(f"  [{s['id']}] score={qs:.2f} | {s.get('review_status','?'):10s} | {s.get('text','')[:60]}")

print("\nExported datasets:")
export_dir = "data/exports"
if os.path.exists(export_dir):
    for d in os.listdir(export_dir):
        info_path = os.path.join(export_dir, d, "dataset_info.json")
        if os.path.exists(info_path):
            with open(info_path, "r", encoding="utf-8") as f:
                info = json.load(f)
            print(f"  {d}: {info.get('total_samples',0)} samples")

db.close()
