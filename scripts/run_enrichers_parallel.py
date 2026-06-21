import subprocess
import os
import time
import sys

# Windows UTF-8 support
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

files = [
    "DE_FR.json",
    "DE_IT.json",
    "DE_LA.json",
    "DE_MK.json",
    "DE_PT.json",
    "DE_RO.json",
    "DE_RU.json",
    "DE_SR.json",
    "DE_TR.json"
]

log_dir = os.path.join("data", "logs")
os.makedirs(log_dir, exist_ok=True)

processes = {}

print("Starting parallel enrichers (Limit: 10 terms)...")
for f in files:
    log_path = os.path.join(log_dir, f"{f}_console.log")
    print(f"Starting enricher for {f}, logging to {log_path}...")
    
    log_file = open(log_path, "w", encoding="utf-8")
    
    cmd = [
        "py", "-3.11", "scripts/enricher.py",
        "--file", f,
        "--skip-existing",
        "--limit", "10",
        "--batch-size", "10",
        "--provider", "nvidia,nvidia_2",
        "--model", "all",
        "--semaphore", "1"
    ]
    
    p = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True
    )
    processes[f] = (p, log_file)

# Monitor the processes
active = list(processes.keys())
while active:
    still_active = []
    for f in active:
        p, log_file = processes[f]
        ret = p.poll()
        if ret is not None:
            print(f"Process for {f} finished with code {ret}")
            log_file.close()
        else:
            still_active.append(f)
    active = still_active
    if active:
        # Print progress summary by looking at the progress json files
        print(f"\n--- Status at {time.strftime('%H:%M:%S')} (Active: {len(active)}) ---")
        for f in files:
            file_base = os.path.splitext(f)[0]
            progress_path = os.path.join("data", "progress", "enricher", f"{file_base}_enrich_progress.json")
            if os.path.exists(progress_path):
                try:
                    with open(progress_path, "rb") as fh:
                        import orjson
                        data = orjson.loads(fh.read())
                    status = data.get("status", {})
                    ratio = status.get("progress_ratio", 0.0) * 100
                    comp = status.get("completed_count", 0)
                    total = status.get("total_terms", 0)
                    print(f"  {f}: {status.get('state')} ({comp}/{total} - {ratio:.2f}%)")
                except Exception as e:
                    print(f"  {f}: Reading progress... ({e})")
            else:
                print(f"  {f}: Not started yet")
        time.sleep(15)

print("All processes completed!")
