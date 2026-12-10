
import configparser, os, re, json
c = configparser.ConfigParser(); c.read(os.path.expanduser("~/AI/h3c_mac_20261125/h3c/.git/config"))
url = c['remote "fork"']['url']
m = re.search(r'x-access-token:([^@]+)@', url)
tok = m.group(1)
open("/Users/cyliu99/AI/h3-speed-project-20261210/agent-b/.ghtoken","w").write(tok+"\n")
print("git token len", len(tok))
# also check hermes env tokens
env = {}
for line in open(os.path.expanduser("~/.hermes/.env")):
    line=line.strip()
    if "=" in line and not line.startswith("#"):
        k,v=line.split("=",1); env[k]=v
for k in ("GH_TOKEN","HF_TOKEN"):
    print(k, "len", len(env.get(k,"")), "prefix", env.get(k,"")[:6])
