import os, sys, runpy, inspect
sys.path.insert(0, os.getcwd())
import ocmg.config as c
names = [p for p in inspect.signature(c.RetrievalConfig.__init__).parameters if p != "self"]
d = list(c.RetrievalConfig.__init__.__defaults__)
d[len(d) - len(names) + names.index("utility_weight")] = 0.0
c.RetrievalConfig.__init__.__defaults__ = tuple(d)
print(">>> utility_weight for this run:", c.RetrievalConfig().utility_weight)
sys.argv = ["sweep_budget.py"] + sys.argv[1:]
runpy.run_path("scripts/sweep_budget.py", run_name="__main__")
