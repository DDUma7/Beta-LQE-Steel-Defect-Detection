"""Verify release checksums, split identity, and saved test metric consistency."""
import argparse, csv, hashlib, json, math
from pathlib import Path
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument("--manifest",nargs=2,metavar=("DATASET","PATH"));a=p.parse_args()
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def obj(f):return json.loads(f.read_text())
def rows(f):
 with f.open(newline="") as h:return list(csv.DictReader(h))
if a.manifest:
 ds, path=a.manifest
 assert ds in ("NEU_DET","GC10_DET"), ds
 assert sha(Path(path))==obj(R/"datasets"/ds/"dataset_metadata.json")["full_manifest_sha256"], "Manifest differs"
 print("Original full split manifest verified.")
for line in (R/"SHA256SUMS.txt").read_text().splitlines():
 h,name=line.split("  ",1)
 assert sha(R/name)==h, name
for ds,expected in [("NEU_DET",{"train":1440,"val":180,"test":180}),("GC10_DET",{"train":1825,"val":234,"test":232})]:
 d=R/"datasets"/ds; meta=obj(d/"dataset_metadata.json"); rr=rows(d/"split_membership.csv")
 assert len({r["image_id"] for r in rr})==len(rr)
 membership={}
 for r in rr:
  for k in ["image_sha256","group"]:
   if r[k]:
    key=(k,r[k]); assert membership.setdefault(key,r["split"])==r["split"],key
 assert {s:sum(r["split"]==s for r in rr) for s in expected}==expected
 for f in (R/"configs"/ds).rglob("config.json"):
  c=obj(f);assert c["split_sha256"]==meta["full_manifest_sha256"];assert c["seed"]==42 and c["epochs"]==100
 print(ds,"split and configs OK",expected)
 def get_metrics(variant):
  if ds=="NEU_DET":
   f=next((R/"results"/ds/"experiments").glob(variant+"_seed42_*/test_metrics.json"))
  else:f=R/"results"/ds/"final_test_evaluation"/variant/"test_metrics.json"
  return obj(f)
 final=R/"results"/ds/"final_test_evaluation"/("final_test_metrics.csv" if ds=="NEU_DET" else "final_test_results.csv")
 for row in rows(final):
  m=get_metrics(row["Model"])
  for k in ["AP50_95","AP50","AP75","AR100"]:
   assert math.isclose(float(row[k]),float(m[k]),abs_tol=1e-7),(ds,row["Model"],k,row[k],m[k])
 print(ds,"saved headline test metrics match")
print("Release checks passed. No GPU run or COCO recomputation performed.")
