"""Prints the start, end and running time of every notebook cell and appends its output to log/<notebook>results.txt."""
import datetime, os, re, sys, time, traceback

class Tee:
    """Writes to the notebook and to the log."""
    def __init__(self, out, log): self.out, self.log = out, log
    def write(self, x): self.out.write(x); self.log.write(x); self.log.flush(); return len(x)
    def flush(self): self.out.flush()
    def __getattr__(self, k): return getattr(self.out, k)

class CellLog:
    log = None
    def __init__(self, shell, name): self.shell, self.name, self.path = shell, name, f"log/{name}results.txt"
    def now(self): return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    def start(self, info=None):
        self.close(); src = getattr(info, "raw_cell", None) or self.shell.user_ns["In"][-1]; m = re.match(r"\s*#\s*(Cell\s+\w+)", src or "")
        os.makedirs("log", exist_ok=True); first = not os.path.exists(self.path); self.log = open(self.path, "a", encoding="utf-8")
        self.log.write((f"{self.name} results-\n" if first else "") + f"\n{m[1] if m else 'Other cell'}:\n")
        self.out, sys.stdout, self.t = sys.stdout, Tee(sys.stdout, self.log), time.time(); print(f"[start {self.now()}]", flush=True)
    def stop(self, res=None):
        if self.log is None: return
        if getattr(res, "result", None) is not None: self.log.write(f"{res.result}\n")
        e = getattr(res, "error_before_exec", None) or getattr(res, "error_in_exec", None)
        if e is not None: self.log.write("ERROR\n" + "".join(traceback.format_exception(type(e), e, e.__traceback__))[-3000:])
        s = int(round(time.time() - self.t)); print(f"[end   {self.now()} | elapsed {s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}]", flush=True); self.close()
    def close(self):
        if self.log is not None: sys.stdout = self.out; self.log.close(); self.log = None

_active = None

def start_log(name):
    """Call once in Cell 1. Does nothing outside Jupyter."""
    global _active
    try: from IPython import get_ipython
    except ImportError: return
    shell = get_ipython()
    if shell is None: return
    if _active is not None:
        _active.close(); shell.events.unregister("pre_run_cell", _active.start); shell.events.unregister("post_run_cell", _active.stop)
    _active = CellLog(shell, name); shell.events.register("pre_run_cell", _active.start); shell.events.register("post_run_cell", _active.stop); _active.start()
