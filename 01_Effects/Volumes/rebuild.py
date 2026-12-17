"""Recompute sparse animated volume frames outside Blender with its Python.
Usage: python rebuild.py impact 21
       python rebuild.py impact 18-24 --step 2
The default voxel spacing is the shot spacing. A larger step saves memory.
"""
import argparse, json, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
FIELD=ROOT/'fields'
def build(tag,first,last,step=1.0):
 sys.path.insert(0,str(FIELD))
 sys.path.append(str(ROOT/'lib'))
 import oven
 lo,hi,dx=oven.fx[tag]
 if not (2*lo-1<=first<=last<=2*hi):
  raise ValueError(f'{tag} frames are {2*lo-1} to {2*hi}, inclusive')
 if not 1.0<=step<=5.0:raise ValueError('step must be 1 to 5')
 oven.cache_root=ROOT/'generated'/f'x{step:g}'
 data=json.loads((FIELD/(tag+'.json')).read_text(encoding='utf8'))
 for frame in range(first,last+1):
  f=oven.cache(tag,frame)
  f.parent.mkdir(exist_ok=True,parents=True)
  if f.exists():
   print('Exists, keeping',f)
   continue
  size=oven.expose(tag,frame,data[str(frame)],dx*step)
  print(f'{tag} {frame:04d}  {size} MiB  {f}',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
 p.add_argument('tag',choices=['ignition','charge','ascent','impact','seven'])
 p.add_argument('frames',help='One exposure (e.g. 21) or an inclusive interval (18-24)')
 p.add_argument('--step',type=float,default=1.,help='Voxel spacing multiplier from 1 to 5. Default 1.')
 a=p.parse_args()
 parts=a.frames.split('-')
 if len(parts)>2 or not all(x.isdigit() for x in parts):p.error('Expected a frame number or first-last')
 build(a.tag,int(parts[0]),int(parts[-1]),a.step)
