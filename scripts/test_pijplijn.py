"""Draait de volledige datapijplijn op een steekproef.

Als los bestand met een __main__-guard, want multiprocessing gebruikt op Windows
`spawn`: elk werkerproces importeert het hoofdmodule opnieuw. Zonder guard start
dat script zichzelf in elke werker en loopt alles vast.
"""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    from src.data import build_corpus
    testdir = pathlib.Path("data/corpus_test")
    build_corpus.CORPUS_DIR = testdir
    t0 = time.time()
    r = build_corpus.bouw(bronnen=sorted(testdir.glob("*.jsonl.gz")),
                          processen=int(sys.argv[1]) if len(sys.argv) > 1 else None)
    dt = time.time() - t0
    print(f"\n>>> {r['documenten']:,} docs in {dt:.0f}s = "
          f"{r['bronnen'] and sum(c.get('ingelezen',0) for c in r['bronnen'].values())/dt:.0f} docs/s")
