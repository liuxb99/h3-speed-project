import re, sys
path = sys.argv[1] if len(sys.argv) > 1 else None
for line in open(path or __import__("os").path.expanduser("~/.hermes/.env")):
    m = re.match(r"^HF_TOKEN\s*=\s*(.*)$", line.strip())
    if m:
        print(m.group(1).strip().strip('"').strip("'"))
        break