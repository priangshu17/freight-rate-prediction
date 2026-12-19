"""Run the spatial suite locally without spawning worker processes or using Python networking."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

def restrict(event,args):
    if event in {"socket.connect","socket.getaddrinfo","socket.sendto","socket.gethostbyname",
                 "subprocess.Popen","os.system","os.startfile"}:
        raise PermissionError("Network and external commands are disabled for this local fit")


def main():
    os.environ["OTEL_SDK_DISABLED"]="true"
    os.environ["DOTNET_CLI_TELEMETRY_OPTOUT"]="1"
    sys.addaudithook(restrict)
    from .train import RUNS,development,folds,run,STAGES
    RUNS.mkdir(exist_ok=True)
    tasks=[]
    for f,tag,a,b in folds(development(),True):
        if "--resume" in sys.argv and all((RUNS/f"D_{f}_{tag}{suffix}.csv").is_file() for suffix in ("","_fits")):
            continue
        tasks.append(("D",f,tag,a,b,STAGES["D"]))
    tasks.sort(key=lambda j:not j[2].startswith(("masked","c16-2025")))
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(run,tasks))


if __name__=="__main__":main()
